//! The getters that read a fit's effects: `coef`, `predict`, `susie_get_pip`, `susie_get_cs`,
//! `susie_get_posterior_mean`, `susie_get_posterior_sd`, `susie_get_lfsr`,
//! `susie_get_objective`, `summary`, `susie_get_posterior_samples`, `susie_get_cs_attainable`
//! and `get_cs_correlation`.
//!
//! Each getter receives Python's `SusieFit` directly and extracts its attributes through
//! [`crate::fit_io`] with 0-based indices throughout. Each returns a dictionary with `status`,
//! `error`, `messages`, and its value under `value` (or `sets` / `vars`+`cs` / `b`+`gamma` /
//! `kind`).

use numpy::{PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::{Error, Message, RScalar};
use susie_core::fit::finalize::post_error;
use susie_core::post::FitView;
use susie_core::post::attainable::{
    CsCorrelation, cs_attainable as core_attainable, get_cs_correlation,
};
use susie_core::post::cs::{CredibleSets, CsOptions, susie_get_cs};
use susie_core::post::getters::{
    lfsr as core_lfsr, objective_from_elbo, posterior_mean as core_mean, posterior_sd as core_sd,
};
use susie_core::post::pip::susie_get_pip;
use susie_core::post::predict::{PredictType, coef as core_coef, predict_with_operand};
use susie_core::post::samples::{PosteriorSamples, posterior_samples as core_samples};
use susie_core::post::summary::summary as core_summary;
use susie_core::rmath::blas::with_thread_budget;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::rng::MersenneTwister;

use crate::bridge::{outcome, rng_from};
use crate::fit_io::{
    extract_credible_sets, extract_fitted, extract_null_index, extract_opt_vec_f64,
    extract_prior_variance, require_susie_fit,
};
use crate::input::{MatArg, check_aligned, corr_arg, n_purity_arg, newx_operand, rarg};
use crate::output;

/// The fields extracted directly from a Python `SusieFit`.
struct ExtractedFit<'py> {
    alpha: MatArg<'py>,
    mu: MatArg<'py>,
    mu2: MatArg<'py>,
    v: Option<Vec<f64>>,
    null_index: Option<usize>,
    scale: Option<Vec<f64>>,
    intercept: Option<f64>,
    fitted: Option<PyReadonlyArray1<'py, f64>>,
    slot_weights: Option<Vec<f64>>,
    theta: Option<Vec<f64>>,
    sets: Option<CredibleSets>,
    pip: Vec<f64>,
    lbf: Vec<f64>,
}

impl<'py> ExtractedFit<'py> {
    fn from_py(fit: &Bound<'py, PyAny>, read_fitted: bool) -> PyResult<Self> {
        require_susie_fit(fit)?;
        let intercept_obj = fit.getattr("intercept")?;
        let intercept = if intercept_obj.is_none() {
            None
        } else {
            Some(intercept_obj.extract::<f64>()?)
        };
        Ok(Self {
            alpha: MatArg::extract_direct("alpha", &fit.getattr("alpha")?, None)?,
            mu: MatArg::extract_direct("mu", &fit.getattr("mu")?, None)?,
            mu2: MatArg::extract_direct("mu2", &fit.getattr("mu2")?, None)?,
            v: extract_prior_variance(&fit.getattr("V")?)?,
            null_index: extract_null_index(&fit.getattr("null_index")?)?,
            scale: extract_opt_vec_f64(&fit.getattr("X_column_scale_factors")?)?,
            intercept,
            fitted: if read_fitted {
                extract_fitted(&fit.getattr("fitted")?)?
            } else {
                None
            },
            slot_weights: extract_opt_vec_f64(&fit.getattr("slot_weights")?)?,
            theta: extract_opt_vec_f64(&fit.getattr("theta")?)?,
            sets: extract_credible_sets(&fit.getattr("sets")?)?,
            pip: extract_opt_vec_f64(&fit.getattr("pip")?)?.unwrap_or_default(),
            lbf: extract_opt_vec_f64(&fit.getattr("lbf")?)?.unwrap_or_default(),
        })
    }
}

/// Options dictionary for `susie_get_cs`.
#[derive(FromPyObject)]
pub struct CsArgs<'py> {
    #[pyo3(item)]
    coverage: f64,
    #[pyo3(item)]
    min_abs_corr: Option<Bound<'py, PyAny>>,
    #[pyo3(item)]
    dedup: bool,
    #[pyo3(item)]
    squared: bool,
    #[pyo3(item)]
    check_symmetric: bool,
    #[pyo3(item)]
    n_purity: Bound<'py, PyAny>,
    #[pyo3(item)]
    median_abs_corr: Option<Bound<'py, PyAny>>,
    #[pyo3(item)]
    cs_extension_corr: Option<Bound<'py, PyAny>>,
}

/// Runs `getter` on the fit's view, off the interpreter lock, and stores its result with `fill`.
fn with_fit<'py, T: Send>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    newx: Option<&Bound<'py, PyAny>>,
    read_fitted: bool,
    getter: impl FnOnce(&FitView<'_>, Option<MatRef<'_>>, &mut Vec<Message>) -> Result<T, Error> + Send,
    fill: impl FnOnce(&Bound<'py, PyDict>, T) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let extracted = ExtractedFit::from_py(fit, read_fitted)?;
    let newx = newx.map(|x| MatArg::extract("newx", x)).transpose()?;
    let (alpha, mu, mu2, newx) = (
        extracted.alpha.view(),
        extracted.mu.view(),
        extracted.mu2.view(),
        newx.as_ref().map(MatArg::view),
    );
    let ExtractedFit {
        v,
        null_index,
        scale,
        intercept,
        fitted,
        slot_weights,
        theta,
        sets,
        pip,
        lbf,
        ..
    } = extracted;
    let fitted = fitted.as_ref().map(|a| a.as_slice()).transpose()?;
    outcome(
        py,
        move |log: &mut Vec<Message>| {
            let (alpha, _) = alpha.matrix(false)?;
            let (mu, _) = mu.matrix(false)?;
            let (mu2, _) = mu2.matrix(false)?;
            let newx = newx.map(|x| x.matrix(false)).transpose()?;
            let fit = FitView {
                v: v.as_deref(),
                null_index,
                x_column_scale_factors: scale.as_deref(),
                intercept,
                fitted,
                sets: sets.as_ref(),
                slot_weights: slot_weights.as_deref(),
                theta: theta.as_deref(),
                pip: &pip,
                lbf: &lbf,
                ..FitView::from_effects(alpha.view(), mu.view(), mu2.view()).map_err(post_error)?
            };
            fit.validate().map_err(post_error)?;
            getter(&fit, newx.as_ref().map(|(m, _)| m.view()), log)
        },
        fill,
    )
}

fn values<'py>(py: Python<'py>) -> impl FnOnce(&Bound<'py, PyDict>, Vec<f64>) -> PyResult<()> {
    move |d, v| d.set_item("value", output::array(py, v)?)
}

/// `coef(fit)`: the intercept, then each variable's effect.
#[pyfunction]
pub fn coef<'py>(py: Python<'py>, fit: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        |f, _, log| with_host!(P => Ok(core_coef::<P>(f, log))),
        values(py),
    )
}

/// The opening of `predict()` for a susie or an mr.ash fit: `match.arg(type)`, then the stop on
/// a `newx` given with `type = "coefficients"`. Its value is the matched type. It reads no
/// `newx`, so the caller converts `newx` after it, where R reads it.
#[pyfunction]
pub fn predict_type<'py>(
    py: Python<'py>,
    kind: &Bound<'py, PyAny>,
    newx_given: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let kind = rarg(kind)?;
    outcome(
        py,
        move |_| PredictType::matched(&kind, newx_given).map_err(post_error),
        |d, kind| {
            d.set_item(
                "value",
                match kind {
                    PredictType::Response => "response",
                    PredictType::Coefficients => "coefficients",
                },
            )
        },
    )
}

/// `predict(fit, newx)` after [`predict_type`] gave `"response"`.
#[pyfunction]
#[pyo3(signature = (fit, newx, newx_is_vector=false))]
pub fn predict<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    newx: Option<&Bound<'py, PyAny>>,
    newx_is_vector: bool,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        newx,
        newx.is_none(),
        move |f, newx, log| {
            // `fit$fitted` takes no arithmetic, so `predict` without `newx` runs on any platform.
            let Some(newx) = newx else {
                return Ok(f.fitted.map(<[f64]>::to_vec));
            };
            let op = newx_operand(newx, newx_is_vector);
            with_host!(P => predict_with_operand::<P>(f, Some(op), log).map_err(post_error))
        },
        move |d, v: Option<Vec<f64>>| match v {
            None => d.set_item("value", py.None()),
            Some(v) => d.set_item("value", output::array(py, v)?),
        },
    )
}

/// `susie_get_posterior_mean(fit, prior_tol)`.
#[pyfunction]
pub fn posterior_mean<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    prior_tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| with_host!(P => core_mean::<P>(f, prior_tol, log).map_err(post_error)),
        values(py),
    )
}

/// `susie_get_posterior_sd(fit, prior_tol)`.
#[pyfunction]
pub fn posterior_sd<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    prior_tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| with_host!(P => core_sd::<P>(f, prior_tol, log).map_err(post_error)),
        values(py),
    )
}

/// `susie_get_pip(fit, prune_by_cs, prior_tol)`.
#[pyfunction]
pub fn pip<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    prune_by_cs: bool,
    prior_tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, _| {
            with_host!(P => susie_get_pip::<P>(
                f.alpha,
                f.v,
                f.null_index,
                f.sets,
                prune_by_cs,
                prior_tol,
                f.slot_weights,
            )
            .map_err(post_error))
        },
        values(py),
    )
}

/// A threshold of `susie_get_cs`, which stops on a value that is not one number as on one that is
/// not finite, so that value is NaN.
fn threshold(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<f64>> {
    value
        .map(|v| Ok(RScalar::scalar(&rarg(&v)?).or_nan()))
        .transpose()
}

/// `susie_get_cs(fit, X, Xcorr, ...)` after `set.seed(seed)`, or from `state`, a generator state
/// a fit returned. `corr` is `("X" or "Xcorr", (array, row names, column names, storage))`, or
/// None for neither. Returns the sets as a fit does, under `sets`.
#[pyfunction]
#[pyo3(signature = (fit, corr, args, seed, state))]
pub fn cs<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    corr: Option<(String, Bound<'py, PyAny>)>,
    args: CsArgs<'py>,
    seed: i32,
    state: Option<Vec<i32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let corr = corr_arg(corr)?;
    let corr = corr.as_ref().map(|(kind, m)| (*kind, m.view()));
    let opts = CsOptions {
        coverage: args.coverage,
        min_abs_corr: threshold(args.min_abs_corr)?,
        median_abs_corr: threshold(args.median_abs_corr)?,
        dedup: args.dedup,
        squared: args.squared,
        check_symmetric: args.check_symmetric,
        n_purity: n_purity_arg(&args.n_purity)?,
        cs_extension_corr: threshold(args.cs_extension_corr)?,
    };
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| {
            let corr = corr
                .map(|(kind, m)| m.matrix(false).map(|(m, _)| (kind, m)))
                .transpose()?;
            let corr = corr.as_ref().map(|(kind, m)| kind.corr(m));
            // Outside a fit no thread budget is set, so purity's correlations would take every
            // core; one thread keeps concurrent getter calls from oversubscribing.
            with_thread_budget(1, || {
                with_host!(P => {
                    let mut rng = rng_from(seed, state.as_deref())?;
                    susie_get_cs::<P>(f.alpha, f.v, f.null_index, corr, &opts, &mut rng, log)
                        .map_err(post_error)
                })
            })
        },
        move |d, sets: CredibleSets| d.set_item("sets", output::credible_sets(py, sets)?),
    )
}

/// `susie_get_lfsr(fit)`: one local false sign rate per effect.
#[pyfunction]
pub fn lfsr<'py>(py: Python<'py>, fit: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        |f, _, log| with_host!(P => Ok(core_lfsr::<P>(f, log))),
        values(py),
    )
}

/// `susie_get_objective(fit, last_only, warning_tol)`.
#[pyfunction]
pub fn objective<'py>(
    py: Python<'py>,
    elbo: PyReadonlyArray1<'py, f64>,
    last_only: bool,
    warning_tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    check_aligned("elbo", elbo.is_aligned())?;
    // Own the short history while outcome releases the GIL, including for user-supplied arrays.
    let history = elbo.as_slice()?.to_vec();
    outcome(
        py,
        move |log| with_host!(_P => objective_from_elbo(&history, last_only, warning_tol, log).map_err(post_error)),
        values(py),
    )
}

/// `summary(fit)`: `vars`, one row per variable as `(variable, variable_prob, cs)` with `cs`
/// the effect of the variable's credible set or None, and `cs`, one row per set as
/// `(effect, log10bf, avg_r2, min_r2, variables)`, or None without sets. Indices count from 0.
#[pyfunction]
pub fn summary<'py>(py: Python<'py>, fit: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        |f, _, _| with_host!(_P => core_summary(f).map_err(post_error)),
        move |d, s| {
            let vars: Vec<(usize, f64, Option<usize>)> = s
                .vars
                .iter()
                .map(|v| (v.variable, v.variable_prob, v.cs))
                .collect();
            d.set_item("vars", vars)?;
            let cs = s.cs.map(|rows| {
                rows.into_iter()
                    .map(|r| (r.effect, r.log10bf, r.avg_r2, r.min_r2, r.variables))
                    .collect::<Vec<_>>()
            });
            d.set_item("cs", cs)
        },
    )
}

/// `susie_get_posterior_samples(fit, num_samples)` after `set.seed(seed)`, or from `state`, a
/// generator state a fit or an earlier call returned as `seed_after`. Returns `b` and `gamma`,
/// each p by `num_samples`, and `seed_after`.
#[pyfunction]
#[pyo3(signature = (fit, num_samples, seed, state))]
pub fn posterior_samples<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    num_samples: usize,
    seed: i32,
    state: Option<Vec<i32>>,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| {
            with_host!(P => {
                let mut rng = rng_from(seed, state.as_deref())?;
                core_samples::<P>(f, num_samples, &mut rng, log)
                    .map(|s| (s, rng.state()))
                    .map_err(post_error)
            })
        },
        move |d, (samples, state): (PosteriorSamples, Vec<i32>)| {
            d.set_item("b", output::matrix(py, samples.b)?)?;
            d.set_item("gamma", output::matrix(py, samples.gamma)?)?;
            d.set_item("seed_after", state)
        },
    )
}

/// `susie_get_cs_attainable(fit, coverage, ethres, dedup = dedup)`. Returns the sets as a fit
/// does, under `sets`.
#[pyfunction]
#[pyo3(signature = (fit, coverage, ethres, dedup))]
pub fn cs_attainable<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    coverage: f64,
    ethres: Option<f64>,
    dedup: bool,
) -> PyResult<Bound<'py, PyDict>> {
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| {
            let opts = CsOptions {
                dedup,
                ..CsOptions::default()
            };
            with_host!(P => {
                // Without X or Xcorr no credible set is sampled for purity, so no draw is made.
                let mut rng = MersenneTwister::set_seed(1);
                core_attainable::<P>(f, coverage, ethres, &opts, &mut rng, log).map_err(post_error)
            })
        },
        move |d, sets: CredibleSets| d.set_item("sets", output::credible_sets(py, sets)?),
    )
}

/// `get_cs_correlation(fit, X, Xcorr, max)`. `corr` is `("X" or "Xcorr", (array, row names,
/// column names, storage))`, or None for neither. Returns `kind` (`"na"`, `"max"`, `"matrix"`)
/// and `value` for the last two.
#[pyfunction]
#[pyo3(signature = (fit, corr, max))]
pub fn cs_correlation<'py>(
    py: Python<'py>,
    fit: &Bound<'py, PyAny>,
    corr: Option<(String, Bound<'py, PyAny>)>,
    max: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let corr = corr_arg(corr)?;
    let corr = corr.as_ref().map(|(kind, m)| (*kind, m.view()));
    with_fit(
        py,
        fit,
        None,
        false,
        move |f, _, log| {
            let corr = corr
                .map(|(kind, m)| m.matrix(false).map(|(m, _)| (kind, m)))
                .transpose()?;
            let corr = corr.as_ref().map(|(kind, m)| kind.corr_matrix(m));
            // One thread, as in `cs`.
            with_thread_budget(
                1,
                || with_host!(P => get_cs_correlation::<P>(f, corr, max, log).map_err(post_error)),
            )
        },
        move |d, value: CsCorrelation| match value {
            CsCorrelation::Na => d.set_item("kind", "na"),
            CsCorrelation::Max(v) => {
                d.set_item("kind", "max")?;
                d.set_item("value", v)
            }
            CsCorrelation::Matrix { corr, .. } => {
                d.set_item("kind", "matrix")?;
                d.set_item("value", output::matrix(py, corr)?)
            }
        },
    )
}
