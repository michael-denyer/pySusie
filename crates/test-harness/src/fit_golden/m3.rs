//! Runs the milestone 3 calls that return no `susie` object: R's gamma functions, `qnorm`, the
//! random variates with the generator's state after them, the getters of PR9b and the ones that
//! read slot weights, each on a fit the case makes first, and the two slot prior constructors.

use parity::{Node, R_NA_INT, Value};
use susie_core::data::messages::{Error, Message};
use susie_core::data::{SlotPrior, SlotSchedule};
use susie_core::fit::{FitContext, SusieFit};
use susie_core::post::Messages as PostMessages;
use susie_core::post::PostError;
use susie_core::post::attainable::{CorrMatrix, CsCorrelation, cs_attainable, get_cs_correlation};
use susie_core::post::cs::{CsCorr, CsOptions, susie_get_cs};
use susie_core::post::getters::{posterior_mean, posterior_sd};
use susie_core::post::outcome::RArg;
use susie_core::post::pip::susie_get_pip;
use susie_core::post::predict::{PredictType, coef, predict};
use susie_core::post::purity::safe_cov2cor;
use susie_core::post::samples::posterior_samples;
use susie_core::rmath::cor::{median, rank_average, spearman};
use susie_core::rmath::cov2cor::{NON_POSITIVE_DIAGONAL, cov2cor};
use susie_core::rmath::gamma::{beta, digamma, gammafn, lbeta, lgammafn};
use susie_core::rmath::lapack;
use susie_core::rmath::lapack::svd;
use susie_core::rmath::lapack::{DEFAULT_TOL, solve};
use susie_core::rmath::lapack::{RANK_DEFICIENT, chol_pivot};
use susie_core::rmath::logsumexp::log_sum_exp;
use susie_core::rmath::mat::Mat;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::OracleProfile;
use susie_core::rmath::qnorm::qnorm5;
use susie_core::rmath::random::{rbinom, rmultinom, rnorm};
use susie_core::rmath::reduce;
use susie_core::rmath::rng::MersenneTwister;

use super::{Run, fit_with, i32n, i32s, infer_fit_entry, match_args, matrix_node};
use crate::post_common::render_sets;
use crate::support::ctor_golden::{
    Inputs, error_node, f64n, f64s, list, matrix_with, node_r_arg, null, opt_numbers,
    slot_prior_node, strings, vector, with_attrs, x_matrix,
};

/// The R function a `gamma-kernels` case calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GammaFn {
    Gamma,
    Lgamma,
    Digamma,
    Beta,
    Lbeta,
}

/// A milestone 3 call that returns no fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Gamma(GammaFn),
    /// `qnorm(p, mean, sd, lower.tail, log.p)`, vectorized over `p`.
    Qnorm,
    /// The oracle's `rnorm_draws(n, mean, sd)`: `rnorm` and the generator's state after it.
    RnormDraws,
    /// `rbinom_draws(n, size, prob)`.
    RbinomDraws,
    /// `rmultinom_draws(n, size, prob)`.
    RmultinomDraws,
    /// `posterior_samples_case(num_samples, ...)`: a fit, then `susie_get_posterior_samples`.
    PosteriorSamples,
    /// `cs_attainable_case(coverage, ethres, dedup, ...)`.
    CsAttainable,
    /// `cs_correlation_case(max, Xcorr, neither, ...)`.
    CsCorrelation,
    /// `get_cs_case(cs_extension_corr, Xcorr, coverage, min_abs_corr, ...)`.
    GetCs,
    /// `coef_case(...)`: a fit, then `coef`.
    Coef,
    /// `predict_case(newx, type, ...)`.
    Predict,
    /// `posterior_mean_case(getter_prior_tol, ...)`.
    PosteriorMean,
    /// `posterior_sd_case(getter_prior_tol, ...)`.
    PosteriorSd,
    /// `pip_case(prune_by_cs, getter_prior_tol, ...)`.
    Pip,
    /// The oracle's `spearman_case(x, y)`: the statistics of one `R_mismatch` trace row.
    Spearman,
    /// `svd(x, nu, nv)`.
    Svd,
    /// `chol(x, pivot = TRUE, tol)`, or `chol(x)` without `pivot`.
    CholPivot,
    /// `chol2inv(x)`.
    Chol2inv,
    /// `backsolve(r, x, upper.tri, transpose)`.
    Backsolve,
    /// `cov2cor(V)`.
    Cov2cor,
    /// `susieR:::safe_cov2cor(V)`.
    SafeCov2cor,
    /// `solve(a, b, tol)`.
    Solve,
    /// `matrixStats::logSumExp(lx)`.
    LogSumExp,
    /// `slot_prior_betabinom(a_beta, b_beta, c_hat_init, skip_threshold_multiplier)`.
    SlotPriorBetabinom,
    /// `slot_prior_poisson(C, nu, update_schedule, c_hat_init, skip_threshold_multiplier)`.
    SlotPriorPoisson,
}

impl Call {
    pub fn of_name(name: &str) -> Option<Call> {
        Some(match name {
            "gamma" => Call::Gamma(GammaFn::Gamma),
            "lgamma" => Call::Gamma(GammaFn::Lgamma),
            "digamma" => Call::Gamma(GammaFn::Digamma),
            "beta" => Call::Gamma(GammaFn::Beta),
            "lbeta" => Call::Gamma(GammaFn::Lbeta),
            "qnorm" => Call::Qnorm,
            "rnorm_draws" => Call::RnormDraws,
            "rbinom_draws" => Call::RbinomDraws,
            "rmultinom_draws" => Call::RmultinomDraws,
            "posterior_samples_case" => Call::PosteriorSamples,
            "cs_attainable_case" => Call::CsAttainable,
            "cs_correlation_case" => Call::CsCorrelation,
            "get_cs_case" => Call::GetCs,
            "coef_case" => Call::Coef,
            "predict_case" => Call::Predict,
            "posterior_mean_case" => Call::PosteriorMean,
            "posterior_sd_case" => Call::PosteriorSd,
            "pip_case" => Call::Pip,
            "spearman_case" => Call::Spearman,
            "svd" => Call::Svd,
            "chol" => Call::CholPivot,
            "chol2inv" => Call::Chol2inv,
            "backsolve" => Call::Backsolve,
            "cov2cor" => Call::Cov2cor,
            "susieR:::safe_cov2cor" => Call::SafeCov2cor,
            "solve" => Call::Solve,
            "matrixStats::logSumExp" => Call::LogSumExp,
            "slot_prior_betabinom" => Call::SlotPriorBetabinom,
            "slot_prior_poisson" => Call::SlotPriorPoisson,
            _ => return None,
        })
    }
}

/// A double matrix argument; a vector is one column.
fn matrix_arg(x: &Node) -> MatRef<'_> {
    let Value::F64 { shape, data } = &x.value else {
        panic!("not doubles")
    };
    MatRef::new(shape[0], shape.get(1).copied().unwrap_or(1), data).expect("a matrix")
}

/// A matrix result, or R's stop.
fn matrix_or_stop(result: Result<Mat, String>) -> Node {
    result.map_or_else(|m| error_node(&Error::Stop(m)), |r| matrix_node(&r, None))
}

/// `list(value = value, seed_after = .Random.seed[-1])`, the oracle's `with_seed_after`.
fn with_seed_after(value: Node, rng: &MersenneTwister) -> Node {
    list(vec![("value", value), ("seed_after", i32s(rng.state()))])
}

/// A count argument such as `n = 5000` or `size = 1`.
fn count(inp: &mut Inputs<'_>, name: &str) -> usize {
    let v = inp.f64(name).unwrap_or_else(|| panic!("{name}"));
    assert!(v >= 0.0 && v.fract() == 0.0, "{name} = {v} is not a count");
    v as usize
}

/// A vector argument, or `default` when the call leaves it out.
fn vector_or(inp: &mut Inputs<'_>, name: &str, default: f64) -> Vec<f64> {
    inp.take(name)
        .map_or_else(|| vec![default], |n| vector(n).data.to_vec())
}

/// Runs a milestone 3 call that returns no fit, seeding R's stream as the oracle does
/// immediately before the call.
pub fn run<P: OracleProfile>(call: Call, inputs: &Node, seed: Option<i64>) -> Run {
    let mut inp = Inputs::new(inputs);
    let mut rng = MersenneTwister::set_seed(seed.expect("the case has a seed") as i32);
    let output = match call {
        Call::PosteriorSamples
        | Call::CsAttainable
        | Call::CsCorrelation
        | Call::GetCs
        | Call::Coef
        | Call::Predict
        | Call::PosteriorMean
        | Call::PosteriorSd
        | Call::Pip => {
            return run_getter::<P>(call, inputs, inp, rng);
        }
        Call::SlotPriorBetabinom | Call::SlotPriorPoisson => {
            let built = slot_prior(call, &mut inp);
            built.map_or_else(|e| error_node(&e), |prior| slot_prior_node(&prior))
        }
        Call::Gamma(f) => f64s(&gamma_values::<P>(f, &mut inp)),
        Call::Svd => {
            let x = inp.take("x").expect("x");
            let Value::F64 { shape, data } = &x.value else {
                panic!("x is not doubles")
            };
            let x = MatRef::new(shape[0], shape[1], data).expect("a matrix");
            // nu = min(n, p) and nv = min(n, p) by default.
            let np = x.nrow().min(x.ncol());
            let nu = inp.f64("nu").map_or(np, |v| v as usize);
            let nv = inp.f64("nv").map_or(np, |v| v as usize);
            match svd(x, nu, nv) {
                Ok(s) => {
                    let mut fields = vec![("d", f64s(&s.d))];
                    fields.extend(s.u.map(|u| ("u", matrix_node(&u, None))));
                    fields.extend(s.v.map(|v| ("v", matrix_node(&v, None))));
                    list(fields)
                }
                Err(message) => error_node(&Error::Stop(message)),
            }
        }
        Call::CholPivot => {
            let x = inp.take("x").expect("x");
            let Value::F64 { shape, data } = &x.value else {
                panic!("x is not doubles")
            };
            let x = MatRef::new(shape[0], shape[1], data).expect("a matrix");
            if inp.lgl("pivot") != Some(true) {
                inp.done();
                return Run::ok(matrix_or_stop(lapack::chol(x)));
            }
            let tol = inp.f64("tol").unwrap_or(-1.0);
            inp.done();
            return match chol_pivot(x, tol) {
                Ok(c) => {
                    let messages = if c.warned {
                        vec![Message {
                            class: susie_core::data::Class::Warning,
                            text: RANK_DEFICIENT.to_string(),
                        }]
                    } else {
                        Vec::new()
                    };
                    let node = with_attrs(
                        matrix_node(&c.r, None),
                        vec![("pivot", i32s(c.pivot)), ("rank", i32n(c.rank as i32))],
                    );
                    Run {
                        messages,
                        ..Run::ok(node)
                    }
                }
                Err(message) => Run::ok(error_node(&Error::Stop(message))),
            };
        }
        Call::Solve => {
            let a = inp.take("a").expect("a");
            let Value::F64 { shape, data } = &a.value else {
                panic!("a is not doubles")
            };
            let a =
                MatRef::new(shape[0], shape.get(1).copied().unwrap_or(1), data).expect("a matrix");
            let b = inp.take("b").expect("b");
            let Value::F64 {
                shape: b_shape,
                data: b_data,
            } = &b.value
            else {
                panic!("b is not doubles")
            };
            let (rows, cols) = (b_shape[0], b_shape.get(1).copied().unwrap_or(1));
            let b_is_matrix = b_shape.len() == 2;
            let bm = MatRef::new(rows, cols, b_data).expect("b's shape");
            let tol = inp.f64("tol").unwrap_or(DEFAULT_TOL);
            match solve(a, bm, tol) {
                Ok(x) if b_is_matrix => matrix_node(&x, None),
                Ok(x) => f64s(x.data()),
                Err(message) => error_node(&Error::Stop(message)),
            }
        }
        Call::Chol2inv => {
            let x = inp.take("x").expect("x");
            matrix_or_stop(lapack::chol2inv(matrix_arg(x)))
        }
        Call::Backsolve => {
            let r = inp.take("r").expect("r");
            let x = inp.take("x").expect("x");
            let upper = inp.lgl("upper.tri").unwrap_or(true);
            let transpose = inp.lgl("transpose").unwrap_or(false);
            let Value::F64 { shape, data } = &x.value else {
                panic!("x is not doubles")
            };
            let (nrx, ncx) = (shape[0], shape.get(1).copied().unwrap_or(1));
            match lapack::backsolve_cols::<P>(matrix_arg(r), data, nrx, ncx, upper, transpose) {
                // backsolve() drops the dimensions of a vector x.
                Ok(z) if shape.len() == 2 => matrix_node(
                    &Mat::from_vec(z.len() / ncx.max(1), ncx, z).expect("k by ncx"),
                    None,
                ),
                Ok(z) => f64s(&z),
                Err(message) => error_node(&Error::Stop(message)),
            }
        }
        Call::Cov2cor | Call::SafeCov2cor => {
            let v = matrix_arg(inp.take("V").expect("V"));
            inp.done();
            let warning = |text: &str| Message {
                class: susie_core::data::Class::Warning,
                text: text.to_string(),
            };
            if call == Call::SafeCov2cor {
                let mut msgs = PostMessages::new();
                let r = safe_cov2cor(v, &mut msgs);
                return Run {
                    messages: msgs.iter().map(|m| warning(&m.text)).collect(),
                    ..Run::ok(matrix_node(&r, None))
                };
            }
            return match cov2cor(v) {
                Ok((r, warned)) => Run {
                    messages: if warned {
                        vec![warning(NON_POSITIVE_DIAGONAL)]
                    } else {
                        Vec::new()
                    },
                    ..Run::ok(matrix_node(&r, None))
                },
                Err(message) => Run::ok(error_node(&Error::Stop(message.to_string()))),
            };
        }
        Call::LogSumExp => {
            let x = vector(inp.take("lx").expect("lx"));
            f64n(log_sum_exp(&x.data))
        }
        Call::Spearman => {
            let x = vector(inp.take("x").expect("x"));
            let y = vector(inp.take("y").expect("y"));
            let stats = |v: &[f64]| {
                list(vec![
                    ("mean", f64n(reduce::mean::<P>(v, false))),
                    ("median", f64n(median::<P>(v))),
                    (
                        "max",
                        f64n(v.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                    ),
                    ("sd", f64n(reduce::sd::<P>(v, false))),
                    ("rank", f64s(&rank_average(v))),
                ])
            };
            list(vec![
                ("cor", f64n(spearman::<P>(&x.data, &y.data))),
                ("x", stats(&x.data)),
                ("y", stats(&y.data)),
            ])
        }
        Call::Qnorm => {
            let p = vector(inp.take("p").expect("p"));
            let mean = inp.f64("mean").unwrap_or(0.0);
            let sd = inp.f64("sd").unwrap_or(1.0);
            let lower_tail = inp.lgl("lower.tail").unwrap_or(true);
            let log_p = inp.lgl("log.p").unwrap_or(false);
            let q: Vec<f64> = p
                .data
                .iter()
                .map(|&p| qnorm5::<P>(p, mean, sd, lower_tail, log_p))
                .collect();
            f64s(&q)
        }
        Call::RnormDraws => {
            // random2: draw i takes mean[i %% length(mean)] and sd[i %% length(sd)].
            let n = count(&mut inp, "n");
            let mean = vector_or(&mut inp, "mean", 0.0);
            let sd = vector_or(&mut inp, "sd", 1.0);
            let draws: Vec<f64> = (0..n)
                .map(|i| rnorm::<P>(&mut rng, mean[i % mean.len()], sd[i % sd.len()]))
                .collect();
            with_seed_after(f64s(&draws), &rng)
        }
        Call::RbinomDraws => {
            let n = count(&mut inp, "n");
            let size = vector_or(&mut inp, "size", f64::NAN);
            let prob = vector_or(&mut inp, "prob", f64::NAN);
            let draws: Vec<i32> = (0..n)
                .map(|i| {
                    let x = rbinom(&mut rng, size[i % size.len()], prob[i % prob.len()]);
                    x.expect("fewer than INT_MAX trials") as i32
                })
                .collect();
            with_seed_after(i32s(draws), &rng)
        }
        Call::RmultinomDraws => {
            // A k by n integer matrix, one draw per column.
            let n = count(&mut inp, "n");
            let size = count(&mut inp, "size") as i32;
            let prob = vector(inp.take("prob").expect("prob"));
            let mut counts = Vec::with_capacity(n * prob.data.len());
            for _ in 0..n {
                counts.extend(rmultinom::<P>(&mut rng, size, &prob.data).expect("valid prob"));
            }
            let matrix = Node::new(Value::I32 {
                shape: vec![prob.data.len(), n],
                data: counts,
            });
            with_seed_after(matrix, &rng)
        }
    };
    inp.done();
    Run::ok(output)
}

/// A `slot_prior_betabinom()` or `slot_prior_poisson()` call. `match.arg()` on the schedule
/// comes before the checks of `C` and `nu`, as in R.
fn slot_prior(call: Call, inp: &mut Inputs<'_>) -> Result<SlotPrior, Error> {
    let c_hat_init = inp.take("c_hat_init").and_then(opt_numbers);
    let skip = inp.f64("skip_threshold_multiplier").unwrap_or(0.0);
    if call == Call::SlotPriorBetabinom {
        return SlotPrior::betabinom(inp.f64("a_beta"), inp.f64("b_beta"), c_hat_init, skip);
    }
    let schedule = inp.str("update_schedule");
    let c = inp.f64("C").expect("the case gives C");
    let nu = inp.f64("nu");
    let schedule = match schedule {
        Some(s) => SlotSchedule::from_r_str(&s)?,
        None => SlotSchedule::Sequential,
    };
    SlotPrior::poisson(c, nu, schedule, c_hat_init, skip)
}

/// A `gamma(x)`, `lgamma(x)`, `digamma(x)`, `beta(a, b)` or `lbeta(a, b)` call.
fn gamma_values<P: OracleProfile>(f: GammaFn, inp: &mut Inputs<'_>) -> Vec<f64> {
    match f {
        GammaFn::Gamma | GammaFn::Lgamma | GammaFn::Digamma => {
            let x = vector(inp.take("x").expect("x"));
            let one: fn(f64) -> f64 = match f {
                GammaFn::Gamma => gammafn::<P>,
                GammaFn::Lgamma => lgammafn::<P>,
                _ => digamma::<P>,
            };
            x.data.iter().map(|&x| one(x)).collect()
        }
        GammaFn::Beta | GammaFn::Lbeta => {
            let a = vector(inp.take("a").expect("a"));
            let b = vector(inp.take("b").expect("b"));
            assert_eq!(a.data.len(), b.data.len(), "a and b are not recycled");
            let two: fn(f64, f64) -> f64 = if f == GammaFn::Beta {
                beta::<P>
            } else {
                lbeta::<P>
            };
            a.data
                .iter()
                .zip(b.data.iter())
                .map(|(&a, &b)| two(a, b))
                .collect()
        }
    }
}

/// An `nrow` by `ncol` matrix of doubles.
fn f64_matrix(nrow: usize, ncol: usize, data: &[f64]) -> Node {
    Node::f64_matrix(nrow, ncol, data.to_vec())
}

/// Runs a getter case: the helper's own arguments, the fit from the rest, then the getter, all
/// on one random stream.
fn run_getter<P: OracleProfile>(
    call: Call,
    inputs: &Node,
    mut inp: Inputs<'_>,
    mut rng: MersenneTwister,
) -> Run {
    // The helper's own arguments, which do not reach the fit.
    let num_samples = (call == Call::PosteriorSamples).then(|| count(&mut inp, "num_samples"));
    let xcorr = match call {
        Call::CsCorrelation | Call::GetCs => inp.take("Xcorr"),
        _ => None,
    };
    let coverage = match call {
        Call::CsAttainable | Call::GetCs => inp.f64("coverage").unwrap_or(0.95),
        _ => 0.95,
    };
    let ethres = (call == Call::CsAttainable)
        .then(|| inp.f64("ethres"))
        .flatten();
    let dedup = (call == Call::CsAttainable)
        .then(|| inp.lgl("dedup"))
        .flatten()
        .unwrap_or(true);
    let max = (call == Call::CsCorrelation)
        .then(|| inp.lgl("max"))
        .flatten()
        .unwrap_or(false);
    let neither = (call == Call::CsCorrelation)
        .then(|| inp.lgl("neither"))
        .flatten()
        .unwrap_or(false);
    let (min_abs_corr, cs_extension_corr) = if call == Call::GetCs {
        (
            inp.f64("min_abs_corr").unwrap_or(0.5),
            inp.f64("cs_extension_corr"),
        )
    } else {
        (0.5, None)
    };
    let x = inp.peek("X");
    let newx = (call == Call::Predict).then(|| inp.take("newx")).flatten();
    let predict_type =
        (call == Call::Predict).then(|| inp.take("type").map_or(RArg::Null, node_r_arg));
    let prior_tol = match call {
        Call::PosteriorMean | Call::PosteriorSd | Call::Pip => inp.f64("getter_prior_tol"),
        _ => None,
    }
    .unwrap_or(1e-9);
    let prune_by_cs = (call == Call::Pip)
        .then(|| inp.lgl("prune_by_cs"))
        .flatten()
        .unwrap_or(false);

    let mut messages: Vec<Message> = Vec::new();
    let entry = infer_fit_entry(&inp);
    let fit: Result<SusieFit, Error> = match_args(inputs).and_then(|()| {
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut messages,
            trace: None,
            passes: None,
        };
        fit_with::<P>(entry, inp, &mut ctx)
    });
    let fit = match fit {
        Ok(fit) => fit,
        Err(e) => return Run::from_error(&e, messages),
    };

    let view = fit.view();
    let mut raised = Vec::new();
    let x_view = x.map(x_matrix);
    let xcorr_view = xcorr.map(|n| matrix_with(n, &["dimnames"]));
    let corr = match (&xcorr_view, &x_view) {
        _ if neither => None,
        (Some(r), _) => Some(CsCorr::Xcorr(r.view())),
        (None, Some(x)) => Some(CsCorr::X(x.view())),
        (None, None) => None,
    };
    let result: Result<Node, PostError> = match call {
        Call::PosteriorSamples => {
            let n = num_samples.expect("num_samples");
            posterior_samples::<P>(&view, n, &mut rng, &mut raised).map(|s| {
                let p = s.b.nrow();
                let value = list(vec![
                    ("b", f64_matrix(p, n, s.b.data())),
                    ("gamma", f64_matrix(p, n, s.gamma.data())),
                ]);
                with_seed_after(value, &rng)
            })
        }
        Call::CsAttainable => {
            let opts = CsOptions {
                dedup,
                ..CsOptions::default()
            };
            cs_attainable::<P>(&view, coverage, ethres, &opts, &mut rng, &mut raised)
                .map(|sets| render_sets(&sets))
        }
        Call::CsCorrelation => {
            let corr = match (&xcorr_view, &x_view) {
                _ if neither => None,
                (Some(r), _) => Some(CorrMatrix::Xcorr(r.view())),
                (None, Some(x)) => Some(CorrMatrix::X(x.view())),
                (None, None) => None,
            };
            get_cs_correlation::<P>(&view, corr, max, &mut raised).map(|c| match c {
                CsCorrelation::Na => Node::new(Value::Lgl {
                    shape: vec![1],
                    data: vec![R_NA_INT],
                }),
                CsCorrelation::Max(v) => f64n(v),
                CsCorrelation::Matrix { corr, effects } => {
                    let names: Vec<String> =
                        effects.iter().map(|l| format!("L{}", l + 1)).collect();
                    let dimnames = Node::new(Value::List(parity::List {
                        names: None,
                        items: vec![strings(&names), strings(&names)],
                    }));
                    with_attrs(
                        f64_matrix(corr.nrow(), corr.ncol(), corr.data()),
                        vec![("dimnames", dimnames)],
                    )
                }
            })
        }
        Call::GetCs => {
            let opts = CsOptions {
                coverage,
                min_abs_corr: Some(min_abs_corr),
                cs_extension_corr,
                ..CsOptions::default()
            };
            susie_get_cs::<P>(
                view.alpha,
                view.v,
                view.null_index,
                corr,
                &opts,
                &mut rng,
                &mut raised,
            )
            .map(|sets| render_sets(&sets))
        }
        Call::Coef => Ok(f64s(&coef::<P>(&view, &mut raised))),
        Call::Predict => {
            let type_ = predict_type.as_ref().expect("a predict call's type");
            PredictType::matched(type_, newx.is_some()).and_then(|kind| match kind {
                PredictType::Coefficients => Ok(f64s(&coef::<P>(&view, &mut raised))),
                PredictType::Response => {
                    let newx = newx.map(x_matrix);
                    predict::<P>(&view, newx.as_ref().map(|m| m.view()), &mut raised)
                        .map(|values| values.map_or_else(null, |v| f64s(&v)))
                }
            })
        }
        Call::PosteriorMean => posterior_mean::<P>(&view, prior_tol, &mut raised).map(|b| f64s(&b)),
        Call::PosteriorSd => posterior_sd::<P>(&view, prior_tol, &mut raised).map(|s| f64s(&s)),
        Call::Pip => susie_get_pip::<P>(
            view.alpha,
            view.v,
            view.null_index,
            view.sets,
            prune_by_cs,
            prior_tol,
            view.slot_weights,
        )
        .map(|pip| f64s(&pip)),
        other => unreachable!("{other:?} is not a getter"),
    };
    messages.extend(raised);
    match result {
        Ok(output) => Run::from_result(Ok(output), messages),
        Err(e @ (PostError::OneVariable | PostError::Shape(_))) => {
            Run::from_error(&Error::Invalid(e.to_string()), messages)
        }
        Err(PostError::SubscriptOutOfBounds) => {
            // R raises this one with a class of its own.
            let class = Node::strs(["subscriptOutOfBoundsError", "error", "condition"]);
            let text = PostError::SubscriptOutOfBounds.to_string();
            let node = list(vec![("message", strings(&[text]))]);
            Run::from_result(Ok(with_attrs(node, vec![("class", class)])), messages)
        }
        Err(e) => Run::from_error(&Error::Stop(e.to_string()), messages),
    }
}
