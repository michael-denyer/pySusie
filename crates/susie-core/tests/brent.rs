//! `Brent_fmin` through `optimize` and `optim(method = "Brent")`: every evaluation point, the
//! result, the extra evaluation at the minimum and every warning, against the x86_64 Linux
//! oracle.
#![cfg(all(oracle_profile, not(kani)))]

use susie_core::rmath::brent::{Optimum, optim_brent, optimize};
use susie_core::rmath::profile::{FusedSite, Host as P, NanPropagation, OracleProfile};
use susie_test_harness::common::{
    Case, KernelNode, Report, corpus_cases, fixture_cases, message_strings,
};

/// The R objective families of `oracle/kernels/gen_kernels.R`, with the same operations.
fn objective(family: &str, p: &[f64]) -> Box<dyn Fn(f64) -> f64> {
    let p = p.to_vec();
    match family {
        "quartic" => Box::new(move |x| {
            let (d, e) = (x - p[0], x - p[3]);
            d * d * p[1] + e * e * e * e * p[2] * 1e-3
        }),
        "flat" => Box::new(move |_| p[0]),
        "linear" => Box::new(move |x| p[0] * x),
        "nan_above" => Box::new(move |x| {
            if x > p[0] {
                f64::NAN
            } else {
                (x - p[1]) * (x - p[1])
            }
        }),
        "na_above" => Box::new(move |x| {
            if x > p[0] {
                susie_core::rmath::NA_REAL
            } else {
                (x - p[1]) * (x - p[1])
            }
        }),
        "inf_above" => Box::new(move |x| {
            if x > p[0] {
                f64::INFINITY
            } else {
                (x - p[1]) * (x - p[1])
            }
        }),
        "neginf_below" => Box::new(move |x| {
            if x < p[0] {
                f64::NEG_INFINITY
            } else {
                (x - p[1]) * (x - p[1])
            }
        }),
        "softplus" => Box::new(move |x| (x - p[0]).exp().ln_1p() * p[1] - p[2] * x),
        "step" => Box::new(move |x| if x < p[0] { 1.0 } else { 0.0 }),
        other => panic!("unknown family {other}"),
    }
}

/// Runs one call and returns every evaluation point with the result, as the R generator does.
fn run<Q: OracleProfile>(
    family: &str,
    p: &[f64],
    optim: bool,
    lower: f64,
    upper: f64,
    tol: f64,
    maximum: bool,
) -> (Vec<f64>, Optimum) {
    let f = objective(family, p);
    let mut xs = Vec::new();
    let g = |x: f64| {
        xs.push(x);
        f(x)
    };
    let res = if optim {
        optim_brent::<Q>(g, lower, upper, tol)
    } else {
        optimize::<Q>(g, lower, upper, tol, maximum)
    };
    (xs, res.expect("valid arguments"))
}

/// Checks the packed 400-quartic case and returns how many evaluation sequences matched.
fn check_quartics<Q: OracleProfile>(c: &Case, r: &mut Report) -> (usize, usize) {
    let params = c.inputs.req("params");
    let (k, cols) = (params.dims()[0], params.dims()[1]);
    assert_eq!(cols, 5);
    let pm = params.f64s();
    let o = &c.output;
    let (ns, xs) = (o.req("n").i32s(), o.req("xs").f64s());
    let (argmin, objective) = (o.req("argmin").f64s(), o.req("objective").f64s());
    let (mut off, mut exact) = (0usize, 0usize);
    for i in 0..k {
        let row: Vec<f64> = (0..5).map(|j| pm[i + j * k]).collect();
        let (got_xs, res) = run::<Q>("quartic", &row[..4], true, -30.0, 15.0, row[4], false);
        let n = ns[i] as usize;
        let want_xs = &xs[off..off + n];
        off += n;
        let same = got_xs.len() == n
            && got_xs
                .iter()
                .zip(want_xs)
                .all(|(g, w)| g.to_bits() == w.to_bits())
            && res.argmin.to_bits() == argmin[i].to_bits()
            && res.objective.to_bits() == objective[i].to_bits();
        exact += same as usize;
        r.f64s(&format!("{} row {i}", c.case_id), "xs", &got_xs, want_xs);
        r.f64s(
            &format!("{} row {i}", c.case_id),
            "argmin",
            &[res.argmin],
            &argmin[i..=i],
        );
        r.f64s(
            &format!("{} row {i}", c.case_id),
            "objective",
            &[res.objective],
            &objective[i..=i],
        );
    }
    (exact, k)
}

fn check(cases: &[Case], what: &str) {
    let mut r = Report::default();
    for c in cases {
        if c.case_id == "brent-quartic" {
            let (exact, k) = check_quartics::<P>(c, &mut r);
            println!(
                "{}: {exact} of {k} evaluation sequences bit-identical",
                c.case_id
            );
            continue;
        }
        let i = &c.inputs;
        let family = i.req("family").strs()[0].clone().unwrap();
        let optim = i.req("method").strs()[0].as_deref() == Some("optim");
        let (got_xs, res) = run::<P>(
            &family,
            i.req("params").f64s(),
            optim,
            i.req("lower").f64(),
            i.req("upper").f64(),
            i.req("tol").f64(),
            i.req("maximum").i32s()[0] == 1,
        );
        let o = &c.output;
        r.f64s(&c.case_id, "xs", &got_xs, o.req("xs").f64s());
        r.f64s(&c.case_id, "argmin", &[res.argmin], o.req("argmin").f64s());
        r.f64s(
            &c.case_id,
            "objective",
            &[res.objective],
            o.req("objective").f64s(),
        );
        let got: Vec<String> = res
            .warnings
            .iter()
            .map(|w| format!("warning: {w}"))
            .collect();
        let want = message_strings(&c.messages);
        r.strings(&c.case_id, "messages", &got, &want);
    }
    r.finish(what);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn brent_matches_oracle_fixtures() {
    check(&fixture_cases("brent"), "Brent, committed fixtures");
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn brent_matches_oracle_corpus() {
    check(&corpus_cases("brent"), "Brent, generated corpus");
}

/// The four arm64 fused sites in Brent's optimizer.
struct ArmFused;
impl OracleProfile for ArmFused {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[
        FusedSite::BrentInit,
        FusedSite::BrentTol1,
        FusedSite::BrentStop,
        FusedSite::BrentParabola,
    ];
    const NAN_PROPAGATION: NanPropagation = NanPropagation::FirstOperand;
}

/// Control: with the arm64 fused sites enabled, 0 of 400 sequences match the Linux x86_64 oracle.
#[test]
fn brent_fixtures_separate_unfused_from_fused() {
    let cases = fixture_cases("brent");
    let c = cases
        .iter()
        .find(|c| c.case_id == "brent-quartic")
        .expect("packed quartic case");
    let mut r = Report::default();
    let (exact, k) = check_quartics::<ArmFused>(c, &mut r);
    println!("arm64 fused sites: {exact} of {k} evaluation sequences bit-identical");
    assert!(exact < k, "fused and unfused Brent agree on every quartic");
}
