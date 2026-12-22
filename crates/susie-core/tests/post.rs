//! PR5's credible sets, PIPs, getters, `summary`, `coef`, `predict`, `pnorm` and the Rfast
//! kernels against the x86_64 Linux oracle, on the cases `oracle/post/gen.sh` writes. Every value,
//! error text and message must be bit-identical.
#![cfg(all(oracle_profile, not(kani)))]

use parity::{Case, Node, R_NA_INT};
use susie_core::data::params::NPurity;
use susie_core::post::cs::{CredibleSets, CsCorr, CsOptions, susie_get_cs};
use susie_core::post::outcome::RArg;
use susie_core::post::predict::{PredictType, coef, predict};
use susie_core::post::purity::{safe_cor, safe_cov2cor};
use susie_core::post::{FitView, Messages, getters, pip, summary};
use susie_core::rmath::mat::{Mat, MatRef};
use susie_core::rmath::matprod::{self, Operand, Product};
use susie_core::rmath::pnorm::pnorm;
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::rfast;
use susie_core::rmath::rng::MersenneTwister;
use susie_test_harness::post_common::*;

/// Calls where susieR's output has a shape the port refuses to reproduce.
const DEPARTURES: &[(&str, &str)] = &[("one-variable", "none"), ("one-variable", "X")];

/// The arrays of one fit, owned, as read from a case's inputs.
struct Fit {
    alpha: Mat,
    mu: Mat,
    mu2: Mat,
    v: Option<Vec<f64>>,
    lbf: Vec<f64>,
    null_index: Option<usize>,
    elbo: Vec<f64>,
    niter: i32,
    sigma2: f64,
    intercept: Option<f64>,
    scale: Option<Vec<f64>>,
    fitted: Option<Vec<f64>>,
}

impl Fit {
    fn read(inputs: &Node) -> Fit {
        let opt_vec = |name: &str| opt_field(inputs, name).map(|n| f64s(n).to_vec());
        let null_index = int_1(field(inputs, "null_index"));
        Fit {
            alpha: mat(field(inputs, "alpha")),
            mu: mat(field(inputs, "mu")),
            mu2: mat(field(inputs, "mu2")),
            v: opt_vec("V"),
            lbf: f64s(field(inputs, "lbf")).to_vec(),
            null_index: (null_index > 0).then(|| null_index as usize - 1),
            elbo: f64s(field(inputs, "elbo")).to_vec(),
            niter: int_1(field(inputs, "niter")) as i32,
            sigma2: f64_1(field(inputs, "sigma2")),
            // A logical NA is NA too.
            intercept: opt_field(inputs, "intercept").map(|n| match &n.value {
                parity::Value::Lgl { .. } => susie_core::rmath::NA_REAL,
                _ => f64_1(n),
            }),
            scale: opt_vec("X_column_scale_factors"),
            fitted: opt_vec("fitted"),
        }
    }

    fn view<'a>(&'a self, sets: Option<&'a CredibleSets>, pip: &'a [f64]) -> FitView<'a> {
        FitView {
            alpha: self.alpha.as_ref(),
            mu: self.mu.as_ref(),
            mu2: self.mu2.as_ref(),
            v: self.v.as_deref(),
            lbf: &self.lbf,
            null_index: self.null_index,
            elbo: &self.elbo,
            niter: (self.niter != R_NA_INT).then_some(self.niter),
            sigma2: self.sigma2,
            intercept: self.intercept,
            x_column_scale_factors: self.scale.as_deref(),
            fitted: self.fitted.as_deref(),
            sets,
            pip,
            slot_weights: None,
            theta: None,
        }
    }
}

/// The matrices a case offers to `susie_get_cs` and `predict`. The p by p ones stay golden nodes
/// until a call needs one: data_small's are 441 MB each once expanded.
struct Data<'a> {
    x: Option<Mat>,
    xcorr: Option<&'a Node>,
    xtx: Option<&'a Node>,
    newx: Option<Mat>,
}

impl<'a> Data<'a> {
    fn read(inputs: &'a Node) -> Data<'a> {
        Data {
            x: opt_field(inputs, "X").map(mat),
            xcorr: opt_field(inputs, "Xcorr"),
            xtx: opt_field(inputs, "data_XtX"),
            newx: opt_field(inputs, "newx").map(mat),
        }
    }

    /// Runs `f` on the correlation input `name`, expanding a p by p input only for the call.
    fn with_corr<T>(&self, name: &str, f: impl FnOnce(Option<CsCorr<'_>>) -> T) -> T {
        let expand = |n: Option<&Node>| {
            square(n.unwrap_or_else(|| panic!("no {name} input"))).expect("not NULL")
        };
        let built = match name {
            "Xcorr" => Some(expand(self.xcorr)),
            "XtX" => Some(expand(self.xtx)),
            _ => None,
        };
        let corr = match (name, &built) {
            ("none", _) => None,
            ("X", _) => Some(CsCorr::X(self.x.as_ref().expect("no X input").as_ref())),
            ("Xcorr", Some(m)) => Some(CsCorr::Xcorr(m.as_ref())),
            ("XtX", Some(m)) => Some(CsCorr::ScaledXtX(m.as_ref())),
            (other, _) => panic!("unknown corr {other}"),
        };
        f(corr)
    }

    fn matrix(&self, name: &str) -> MatRef<'_> {
        match name {
            "newx" => self.newx.as_ref(),
            "X" => self.x.as_ref(),
            other => panic!("unknown matrix {other}"),
        }
        .unwrap_or_else(|| panic!("no {name} input"))
        .as_ref()
    }
}

fn n_purity(n: &Node) -> NPurity {
    match &n.value {
        parity::Value::Str { .. } if str_1(n) == "auto" => NPurity::Auto,
        parity::Value::Lgl { .. } => NPurity::Value(f64::NAN),
        _ => NPurity::Value(f64_1(n)),
    }
}

/// `susie_get_cs` options from the arguments a call passed, with R's defaults for the rest.
fn cs_options(args: &Node) -> CsOptions {
    let mut o = CsOptions::default();
    if let Some(n) = args.get("coverage") {
        o.coverage = f64_1(n);
    }
    if let Some(n) = args.get("min_abs_corr") {
        o.min_abs_corr = (!is_null(n)).then(|| f64_1(n));
    }
    if let Some(n) = args.get("median_abs_corr") {
        o.median_abs_corr = (!is_null(n)).then(|| f64_1(n));
    }
    if let Some(n) = args.get("dedup") {
        o.dedup = lgl_1(n);
    }
    if let Some(n) = args.get("squared") {
        o.squared = lgl_1(n);
    }
    if let Some(n) = args.get("check_symmetric") {
        o.check_symmetric = lgl_1(n);
    }
    if let Some(n) = args.get("n_purity") {
        o.n_purity = n_purity(n);
    }
    o
}

fn seeded(args: &Node) -> MersenneTwister {
    MersenneTwister::set_seed(opt_field(args, "seed").map_or(1, int_1) as i32)
}

fn arg_f64(args: &Node, name: &str, default: f64) -> f64 {
    args.get(name).map_or(default, f64_1)
}

/// Strips `_seed<k>` so the tally groups sampled calls by cap.
fn group_of(fn_name: &str, call: &str) -> String {
    let base = call.split("_seed").next().unwrap_or(call);
    if fn_name == "susie_get_cs" {
        format!("susie_get_cs/{base}")
    } else {
        fn_name.to_owned()
    }
}

fn run_call(
    fit: &Fit,
    data: &Data,
    sets: Option<&CredibleSets>,
    pip: &[f64],
    call: &Node,
) -> Outcome {
    let fn_name = str_1(field(call, "fn"));
    let args = field(call, "args");
    let view = fit.view(sets, pip);
    let mut msgs = Messages::new();
    match fn_name {
        "susie_get_cs" => {
            let r = data.with_corr(str_1(field(args, "corr")), |corr| {
                susie_get_cs::<P>(
                    fit.alpha.as_ref(),
                    fit.v.as_deref(),
                    fit.null_index,
                    corr,
                    &cs_options(args),
                    &mut seeded(args),
                    &mut msgs,
                )
            });
            Outcome::from_result(r, msgs, |s| render_sets(&s))
        }
        "susie_get_pip" => {
            let prune = args.get("prune_by_cs").is_some_and(lgl_1);
            let r = pip::susie_get_pip::<P>(
                fit.alpha.as_ref(),
                fit.v.as_deref(),
                fit.null_index,
                sets,
                prune,
                arg_f64(args, "prior_tol", 1e-9),
                None,
            );
            Outcome::from_result(r, msgs, f64v)
        }
        "susie_get_pip_alpha" => {
            Outcome::ok(f64v(pip::pip_from_alpha::<P>(fit.alpha.as_ref())), msgs)
        }
        "susie_get_posterior_mean" => {
            let r =
                getters::posterior_mean::<P>(&view, arg_f64(args, "prior_tol", 1e-9), &mut msgs);
            Outcome::from_result(r, msgs, f64v)
        }
        "susie_get_posterior_sd" => {
            let r = getters::posterior_sd::<P>(&view, arg_f64(args, "prior_tol", 1e-9), &mut msgs);
            Outcome::from_result(r, msgs, f64v)
        }
        "susie_get_lfsr" => {
            let r = getters::lfsr::<P>(&view, &mut msgs);
            Outcome::ok(f64v(r), msgs)
        }
        "susie_get_objective" => {
            let last_only = args.get("last_only").is_none_or(lgl_1);
            let r = getters::objective_from_elbo(
                view.elbo,
                last_only,
                arg_f64(args, "warning_tol", 1e-6),
                &mut msgs,
            );
            Outcome::from_result(r, msgs, f64v)
        }
        "susie_get_niter" => Outcome::ok(i32v(vec![view.niter.unwrap_or(R_NA_INT)]), msgs),
        "susie_get_prior_variance" => {
            Outcome::ok(view.v.map_or_else(null, |v| f64v(v.to_vec())), msgs)
        }
        "susie_get_residual_variance" => Outcome::ok(f64v(vec![view.sigma2]), msgs),
        "summary" => Outcome::from_result(summary::summary(&view), msgs, |s| render_summary(&s)),
        "coef" => {
            let r = coef::<P>(&view, &mut msgs);
            Outcome::ok(f64v(r), msgs)
        }
        "predict" => {
            let newx = opt_field(args, "newx").map(|n| data.matrix(str_1(n)));
            let type_ = opt_field(args, "type").map_or(RArg::Null, |n| {
                RArg::Character(vec![Some(str_1(n).to_owned())])
            });
            let r = PredictType::matched(&type_, newx.is_some()).and_then(|kind| match kind {
                PredictType::Coefficients => Ok(Some(coef::<P>(&view, &mut msgs))),
                PredictType::Response => predict::<P>(&view, newx, &mut msgs),
            });
            Outcome::from_result(r, msgs, |v| v.map_or_else(null, f64v))
        }
        other => panic!("no Rust driver for {other}"),
    }
}

fn check_calls(
    t: &mut Tally,
    case: &Case,
    fit: &Fit,
    data: &Data,
    sets: Option<&CredibleSets>,
    pip: &[f64],
) {
    let Some(parity::Value::List(calls)) = case.output.get("calls").map(|c| &c.value) else {
        panic!("{}: no calls", case.case_id);
    };
    let names = calls.names.as_ref().expect("named calls");
    for (name, call) in names.iter().zip(&calls.items) {
        let name = name.as_deref().unwrap_or("");
        if DEPARTURES.contains(&(case.case_id.as_str(), name)) {
            t.departure(&format!("{}/{name}", case.case_id));
            continue;
        }
        let group = group_of(str_1(field(call, "fn")), name);
        let outcome = run_call(fit, data, sets, pip, call);
        t.call(&group, &format!("{}/{name}", case.case_id), call, &outcome);
    }
}

/// A fit case: the fit's own `sets` and `pip` from what susie_get_cs saw inside the fit, then
/// every getter call.
fn check_fit_case(t: &mut Tally, case: &Case) {
    let inputs = &case.inputs;
    let fit = Fit::read(inputs);
    let data = Data::read(inputs);
    let fa = field(inputs, "fit_args");
    let opts = CsOptions {
        coverage: f64_1(field(fa, "coverage")),
        min_abs_corr: opt_field(fa, "min_abs_corr").map(f64_1),
        median_abs_corr: opt_field(fa, "median_abs_corr").map(f64_1),
        check_symmetric: lgl_1(field(fa, "check_symmetric")),
        n_purity: n_purity(field(fa, "n_purity")),
        ..CsOptions::default()
    };
    assert!(
        lgl_1(field(inputs, "rng_untouched")),
        "{}: the fit drew random numbers before susie_get_cs",
        case.case_id
    );
    if let Some(n) = opt_field(inputs, "sampled_in_fit") {
        assert!(
            lgl_1(n),
            "{}: no set inside the fit was subsampled",
            case.case_id
        );
    }
    // What susie_get_cs saw inside the fit, expanded only while the fit's sets are computed.
    let data_x = opt_field(inputs, "data_X").map(mat);
    let seen = opt_field(inputs, "data_Xcorr").map(|n| (false, square(n).expect("not NULL")));
    let seen = seen.or_else(|| data.xtx.map(|n| (true, square(n).expect("not NULL"))));
    let corr = match (&data_x, &seen) {
        (Some(x), _) => Some(CsCorr::X(x.as_ref())),
        (_, Some((false, m))) => Some(CsCorr::Xcorr(m.as_ref())),
        (_, Some((true, m))) => Some(CsCorr::ScaledXtX(m.as_ref())),
        _ => panic!("{}: no data for sets", case.case_id),
    };
    let seed = case.seed.expect("fit cases record their seed") as i32;
    let mut msgs = Messages::new();
    let sets = susie_get_cs::<P>(
        fit.alpha.as_ref(),
        fit.v.as_deref(),
        fit.null_index,
        corr,
        &opts,
        &mut MersenneTwister::set_seed(seed),
        &mut msgs,
    )
    .unwrap_or_else(|e| panic!("{}: fit sets failed: {e}", case.case_id));
    drop(seen);
    let label = format!("{}/fit$sets", case.case_id);
    t.node(
        "fit$sets",
        &label,
        field(&case.output, "sets"),
        &render_sets(&sets),
    );
    let fit_pip = pip::susie_get_pip::<P>(
        fit.alpha.as_ref(),
        fit.v.as_deref(),
        fit.null_index,
        Some(&sets),
        false,
        1e-9,
        None,
    )
    .unwrap_or_else(|e| panic!("{}: fit pip failed: {e}", case.case_id));
    let label = format!("{}/fit$pip", case.case_id);
    t.node(
        "fit$pip",
        &label,
        field(&case.output, "pip"),
        &f64v(fit_pip.clone()),
    );
    check_calls(t, case, &fit, &data, Some(&sets), &fit_pip);
}

fn check_fits(cases: impl Iterator<Item = Case>, what: &str) {
    let mut t = Tally::default();
    for c in cases {
        check_fit_case(&mut t, &c);
    }
    t.finish(what);
}

fn check_crafted(cases: impl Iterator<Item = Case>, what: &str) {
    let mut t = Tally::default();
    for c in cases {
        let fit = Fit::read(&c.inputs);
        let data = Data::read(&c.inputs);
        // A fit that carries sets gets them, and its pip, from the arguments R used.
        let Some(args) = opt_field(&c.inputs, "sets_args") else {
            check_calls(&mut t, &c, &fit, &data, None, &[]);
            continue;
        };
        let sets = data
            .with_corr(str_1(field(args, "corr")), |corr| {
                susie_get_cs::<P>(
                    fit.alpha.as_ref(),
                    fit.v.as_deref(),
                    fit.null_index,
                    corr,
                    &cs_options(args),
                    &mut MersenneTwister::set_seed(1),
                    &mut Messages::new(),
                )
            })
            .unwrap_or_else(|e| panic!("{}: sets failed: {e}", c.case_id));
        let pip = pip::susie_get_pip::<P>(
            fit.alpha.as_ref(),
            fit.v.as_deref(),
            fit.null_index,
            Some(&sets),
            false,
            1e-9,
            None,
        )
        .unwrap_or_else(|e| panic!("{}: pip failed: {e}", c.case_id));
        check_calls(&mut t, &c, &fit, &data, Some(&sets), &pip);
    }
    t.finish(what);
}

fn check_pnorm(cases: impl Iterator<Item = Case>, what: &str) {
    let mut t = Tally::default();
    for c in cases {
        let i = &c.inputs;
        let run = |q: &[f64], mean: &[f64], sd: &[f64], lower: bool, log: bool| {
            let (v, nans) = pnorm::<P>(q, mean, sd, lower, log);
            let mut msgs = Messages::new();
            if nans {
                msgs.push(susie_core::data::Message {
                    class: susie_core::data::Class::Warning,
                    text: "NaNs produced".into(),
                });
            }
            Outcome::ok(f64v(v), msgs)
        };
        if c.case_id == "pnorm-vectorized" {
            let (mu, sd) = (f64s(field(i, "mu")), f64s(field(i, "sd")));
            for (name, q) in [
                ("zero", 0.0),
                ("inf", f64::INFINITY),
                ("neginf", f64::NEG_INFINITY),
                ("nan", f64::NAN),
            ] {
                let label = format!("{}/{name}", c.case_id);
                t.call(
                    "pnorm/vectorized",
                    &label,
                    field(&c.output, name),
                    &run(&[q], mu, sd, true, false),
                );
            }
            continue;
        }
        let (q, mean, sd) = (
            f64s(field(i, "q")),
            f64s(field(i, "mean")),
            f64s(field(i, "sd")),
        );
        for (name, lower, log) in [
            ("lower_p", true, false),
            ("lower_log", true, true),
            ("upper_p", false, false),
            ("upper_log", false, true),
        ] {
            let label = format!("{}/{name}", c.case_id);
            t.call(
                &format!("pnorm/{name}"),
                &label,
                field(&c.output, name),
                &run(q, mean, sd, lower, log),
            );
        }
    }
    t.finish(what);
}

fn square_node(m: &Mat) -> Node {
    f64m(m.nrow(), m.ncol(), m.data().to_vec())
}

fn crossprod(x: MatRef<'_>) -> Mat {
    matprod::product::<P>(Product::CrossProd, Operand::Matrix(x), None, 1)
        .unwrap()
        .z
}

fn check_rfast(cases: impl Iterator<Item = Case>, what: &str) {
    let mut t = Tally::default();
    for c in cases {
        let (i, o, id) = (&c.inputs, &c.output, c.case_id.as_str());
        let mut check = |name: &str, actual: Node| {
            t.node(
                &format!("rfast/{name}"),
                &format!("{id}/{name}"),
                field(o, name),
                &actual,
            );
        };
        match id {
            "rfast-colmeans-overflow" => {
                check(
                    "colmeans",
                    f64v(rfast::colmeans(mat(field(i, "x")).as_ref())),
                );
            }
            "rfast-med" => {
                let lens = match &field(i, "lens").value {
                    parity::Value::I32 { data, .. } => data.clone(),
                    _ => panic!("lens must be integer"),
                };
                let vals = f64s(field(i, "values"));
                let mut at = 0;
                let meds = lens
                    .iter()
                    .map(|&n| {
                        let m = rfast::med(&vals[at..at + n as usize]);
                        at += n as usize;
                        m
                    })
                    .collect();
                check("med", f64v(meds));
            }
            "rfast-symmetric" => {
                let names = [
                    "S",
                    "one_ulp",
                    "nan_pair",
                    "zeros",
                    "diag_nan",
                    "M",
                    "tall",
                    "tall_asym",
                    "wide",
                    "wide_const",
                ];
                let flags = names
                    .iter()
                    .map(|n| {
                        rfast::is_symmetric(mat(field(i, n)).as_ref())
                            .expect("no fixture matrix is wide enough to read past its end")
                    })
                    .collect();
                let named_flags = with_attrs(
                    lglv(flags),
                    vec![("names", strv(names.iter().map(|s| s.to_string()).collect()))],
                );
                check("is_symmetric", named_flags);
                check(
                    "upper_tri_M",
                    f64v(rfast::upper_tri(mat(field(i, "M")).as_ref())),
                );
            }
            _ => {
                let x = mat(field(i, "x"));
                let xc = mat(field(i, "xc"));
                let m2 = mat(field(i, "m2"));
                let mut msgs = Messages::new();
                check("colmeans", f64v(rfast::colmeans(x.as_ref())));
                check("rowsums", f64v(rfast::rowsums(m2.as_ref())));
                let cr = rfast::cora::<P>(x.as_ref(), 1);
                check("cora", square_node(&cr));
                check("upper_tri", f64v(rfast::upper_tri(cr.as_ref())));
                check(
                    "safe_cor",
                    square_node(&safe_cor::<P>(x.as_ref(), &mut msgs).unwrap()),
                );
                check(
                    "safe_cor_const",
                    square_node(&safe_cor::<P>(xc.as_ref(), &mut msgs).unwrap()),
                );
                check(
                    "safe_cov2cor",
                    square_node(&safe_cov2cor(crossprod(x.as_ref()).as_ref(), &mut msgs)),
                );
                let shifted: Vec<f64> = xc.data().iter().map(|v| v - 2.5).collect();
                let shifted = MatRef::new(xc.nrow(), xc.ncol(), &shifted).unwrap();
                check(
                    "safe_cov2cor_const",
                    square_node(&safe_cov2cor(crossprod(shifted).as_ref(), &mut msgs)),
                );
                assert!(msgs.is_empty(), "{id}: unexpected messages {msgs:?}");
            }
        }
    }
    t.finish(what);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn post_fits_match_oracle_fixtures() {
    check_fits(fixture_cases("fits"), "fit cases, committed fixtures");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn post_sampled_fits_match_oracle_fixtures() {
    check_fits(
        fixture_cases("sampled"),
        "fits that subsample purity, committed fixtures",
    );
}

#[test]
#[ignore = "needs corpus/post, written by oracle/post/gen.sh full"]
fn post_sampled_fits_match_oracle_corpus() {
    check_fits(
        corpus_cases("sampled"),
        "fits that subsample purity, generated corpus",
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn cs_crafted_cases_match_oracle_fixtures() {
    check_crafted(
        fixture_cases("crafted"),
        "crafted cases, committed fixtures",
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn post_pnorm_matches_oracle_fixtures() {
    check_pnorm(fixture_cases("pnorm"), "pnorm, committed fixtures");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn post_rfast_matches_oracle_fixtures() {
    check_rfast(fixture_cases("rfast"), "Rfast kernels, committed fixtures");
}

#[test]
#[ignore = "needs corpus/post, written by oracle/post/gen.sh full"]
fn post_fits_match_oracle_corpus() {
    check_fits(corpus_cases("fits"), "fit cases, generated corpus");
}

#[test]
#[ignore = "needs corpus/post, written by oracle/post/gen.sh full"]
fn cs_crafted_cases_match_oracle_corpus() {
    check_crafted(corpus_cases("crafted"), "crafted cases, generated corpus");
}

#[test]
#[ignore = "needs corpus/post, written by oracle/post/gen.sh full"]
fn post_pnorm_matches_oracle_corpus() {
    check_pnorm(corpus_cases("pnorm"), "pnorm, generated corpus");
}

#[test]
#[ignore = "needs corpus/post, written by oracle/post/gen.sh full"]
fn post_rfast_matches_oracle_corpus() {
    check_rfast(corpus_cases("rfast"), "Rfast kernels, generated corpus");
}

/// The perf probe's Rust side: `susie_get_cs` with X on unmappable_data, seven rounds, from the
/// case `oracle/post/perf.R` writes. `SUSIE_POST_PERF`, at run or build time, names that case's
/// directory; `oracle/post/perf.sh rust` sets it.
#[test]
#[ignore = "perf probe; needs SUSIE_POST_PERF from oracle/post/perf.R"]
fn post_perf_get_cs() {
    let dir = std::env::var("SUSIE_POST_PERF")
        .ok()
        .or_else(|| option_env!("SUSIE_POST_PERF").map(str::to_owned))
        .expect("SUSIE_POST_PERF");
    let case = parity::load_case(std::path::Path::new(&dir)).unwrap();
    let i = &case.inputs;
    let alpha = mat(field(i, "alpha"));
    let v = f64s(field(i, "V")).to_vec();
    let x = mat(field(i, "X"));
    let mut elapsed = Vec::new();
    let mut sets = None;
    for _ in 0..7 {
        let mut msgs = Messages::new();
        let start = std::time::Instant::now();
        let s = susie_get_cs::<P>(
            alpha.as_ref(),
            Some(&v),
            None,
            Some(CsCorr::X(x.as_ref())),
            &CsOptions::default(),
            &mut MersenneTwister::set_seed(1),
            &mut msgs,
        )
        .unwrap();
        elapsed.push(start.elapsed().as_secs_f64());
        sets = Some(s);
    }
    let mut sorted = elapsed.clone();
    sorted.sort_by(f64::total_cmp);
    let oracle = f64s(field(&case.output, "elapsed")).to_vec();
    let mut oracle_sorted = oracle.clone();
    oracle_sorted.sort_by(f64::total_cmp);
    println!(
        "susie_get_cs with X on unmappable_data: Rust median {:.4} s {:?}; oracle median {:.4} s {:?}",
        sorted[3], elapsed, oracle_sorted[3], oracle
    );
    let mut t = Tally::default();
    t.node(
        "perf/sets",
        "unmappable/sets",
        field(&case.output, "sets"),
        &render_sets(&sets.unwrap()),
    );
    t.finish("perf probe result");
}

/// `safe_cor` gives the same bits on one thread as on the budget's four, with and without a
/// constant column, so purity can run its cross product on the caller's threads.
#[test]
fn post_safe_cor_bits_do_not_depend_on_threads() {
    use susie_core::rmath::blas::with_thread_budget;
    let (n, p) = (300, 80);
    let x: Vec<f64> = (0..n * p)
        .map(|k| ((k * 7919 % 1009) as f64 * 0.37).sin())
        .collect();
    let mut xc = x.clone();
    xc[3 * n..4 * n].fill(2.5);
    for (label, data) in [("varying", &x), ("constant column", &xc)] {
        let m = MatRef::new(n, p, data).unwrap();
        let on = |threads| {
            with_thread_budget(threads, || {
                let r = safe_cor::<P>(m, &mut Messages::new()).unwrap();
                r.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            })
        };
        assert_eq!(on(4), on(1), "{label}");
    }
}
