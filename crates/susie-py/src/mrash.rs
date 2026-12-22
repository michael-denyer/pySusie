//! `mr.ash`, `mr.ash.rss` and their helpers: `predict` and `get.full.posterior` on a fit, and
//! `univar.order`, `absolute.order` and `path.order`.
//!
//! Each returns a dictionary with the call's `status`, `error` and `messages`, as the
//! diagnostics do, and its value under keys of its own. Indices count from 0 on both sides.
//!
//! `update.order = "random"` draws from Armadillo's generator, which R holds once per process
//! and `set.seed` never reaches. The extension holds one too, shared by every thread, so the
//! orders a fresh Python process draws are those a fresh R process draws, call for call.

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::{Error, Message};
use susie_core::mrash::rss::RssOutput;
use susie_core::mrash::{
    self, FullPosterior, MrAshFit, MrAshOptions, MrAshRssOptions, OrderUsed, PosteriorParts,
    UpdateOrder, check_arguments,
};
use susie_core::rmath::arma::rng::ArmaRng;

use crate::bridge::outcome;
use crate::input::{MatArg, newx_operand};
use crate::output;

/// Armadillo's generator, as R's main thread holds it.
static ARMA_RNG: Mutex<Option<ArmaRng>> = Mutex::new(None);

/// Runs `f` on the process's Armadillo generator, starting it on first use.
///
/// Call it only inside `py.detach`. A random-order fit holds the lock for its whole run, and a
/// caller that waits for it with the GIL stops every Python thread until the fit ends.
fn with_arma_rng<T>(f: impl FnOnce(&mut ArmaRng) -> T) -> T {
    let mut guard = ARMA_RNG
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    f(guard.get_or_insert_with(ArmaRng::new))
}

/// The update order: `None`, `"random"`, or R's 1-based column numbers.
fn update_order(order: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Result<Vec<f64>, ()>>> {
    let Some(order) = order.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if let Ok(text) = order.extract::<String>() {
        return if text == "random" {
            Ok(Some(Err(())))
        } else {
            Err(PyValueError::new_err(format!(
                "update_order must be None, \"random\" or column numbers, got {text:?}"
            )))
        };
    }
    Ok(Some(Ok(order.extract::<Vec<f64>>()?)))
}

/// Options dictionary for `mr.ash`.
#[derive(FromPyObject)]
pub struct MrAshArgs<'py> {
    #[pyo3(item)]
    sa2: Option<Vec<f64>>,
    #[pyo3(item)]
    z_given: bool,
    #[pyo3(item)]
    method_q: String,
    #[pyo3(item)]
    method_g: String,
    #[pyo3(item)]
    max_iter: f64,
    #[pyo3(item)]
    min_iter: f64,
    #[pyo3(item)]
    beta_init: Option<Vec<f64>>,
    #[pyo3(item)]
    update_pi: bool,
    #[pyo3(item)]
    pi: Option<Vec<f64>>,
    #[pyo3(item)]
    update_sigma2: bool,
    #[pyo3(item)]
    sigma2: Option<f64>,
    #[pyo3(item)]
    update_order: Option<Bound<'py, PyAny>>,
    #[pyo3(item)]
    standardize: bool,
    #[pyo3(item)]
    intercept: bool,
    #[pyo3(item)]
    convtol: f64,
    #[pyo3(item)]
    epstol: f64,
}

/// `mr.ash(X, y, ...)`. `x` is `(array, row names, column names, storage)`. Returns the fit's
/// fields, with `X` as the fit keeps it, and `update_order` from 0, as `(period, times)`.
#[pyfunction]
#[pyo3(signature = (x, y, args))]
pub fn mr_ash<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: Vec<f64>,
    args: MrAshArgs<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", x)?;
    let order = self::update_order(args.update_order.as_ref())?;
    let view = x.view();
    let MrAshArgs {
        sa2,
        z_given,
        method_q,
        method_g,
        max_iter,
        min_iter,
        beta_init,
        update_pi,
        pi,
        update_sigma2,
        sigma2,
        standardize,
        intercept,
        convtol,
        epstol,
        ..
    } = args;
    outcome(
        py,
        move |log: &mut Vec<Message>| {
            let method_q = check_arguments(sa2.as_deref(), z_given, &method_q, &method_g)?;
            let (x, _) = view.matrix(false)?;
            let run_with = |update_order: UpdateOrder<'_>, log: &mut Vec<Message>| {
                let mut opts = MrAshOptions {
                    sa2: sa2.as_deref(),
                    method_q,
                    max_iter,
                    min_iter,
                    beta_init: beta_init.as_deref(),
                    update_pi,
                    pi: pi.as_deref(),
                    update_sigma2,
                    sigma2,
                    update_order,
                    standardize,
                    intercept,
                    convtol,
                    epstol,
                };
                with_host!(P => mrash::mr_ash::<P>(x.view(), &y, &mut opts, log))
            };
            match &order {
                Some(Err(())) => with_arma_rng(|rng| run_with(UpdateOrder::Random(rng), log)),
                None => run_with(UpdateOrder::Sequential, log),
                Some(Ok(listed)) => run_with(UpdateOrder::Listed(listed), log),
            }
        },
        |d, fit: MrAshFit| fill_fit(py, d, fit),
    )
}

fn fill_fit<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, fit: MrAshFit) -> PyResult<()> {
    d.set_item("beta", output::array(py, fit.beta)?)?;
    d.set_item("sigma2", fit.sigma2)?;
    d.set_item("pi", output::array(py, fit.pi)?)?;
    d.set_item("iter", fit.iter)?;
    d.set_item("varobj", output::array(py, fit.varobj)?)?;
    d.set_item("intercept", fit.intercept)?;
    let data = fit.data;
    d.set_item("X", output::matrix(py, data.x)?)?;
    d.set_item("scaled_center", data.center)?;
    d.set_item("scaled_scale", data.scale)?;
    d.set_item("y", output::array(py, data.y)?)?;
    d.set_item("has_z", data.has_z)?;
    d.set_item("ZtZiZX", output::array(py, data.ztzi_zx)?)?;
    d.set_item("ZtZiZy", data.ztzi_zy)?;
    d.set_item("w", output::array(py, data.w)?)?;
    d.set_item("sa2", output::array(py, data.sa2)?)?;
    let (period, times) = match fit.update_order {
        OrderUsed::Sequential { p, max_iter } => ((0..p as i32).collect(), max_iter),
        OrderUsed::Repeated { period, times } => (period, times),
        OrderUsed::Listed(order) => (order, 1),
    };
    d.set_item("update_order", (period, times))?;
    d.set_item("terminated", fit.terminated)
}

/// `predict(fit, newx)`: `intercept + newx %*% beta`, with a vector `newx` as R multiplies one.
#[pyfunction]
#[pyo3(signature = (beta, intercept, newx, newx_is_vector=false))]
pub fn mr_ash_predict<'py>(
    py: Python<'py>,
    beta: Vec<f64>,
    intercept: f64,
    newx: &Bound<'py, PyAny>,
    newx_is_vector: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let newx = MatArg::extract("newx", newx)?;
    let view = newx.view();
    outcome(
        py,
        move |_| {
            let (newx, _) = view.matrix(false)?;
            let op = newx_operand(newx.view(), newx_is_vector);
            with_host!(P => Ok(mrash::predict::<P>(intercept, &beta, Some(op))?.expect("newx is given")))
        },
        |d, values: Vec<f64>| d.set_item("value", output::array(py, values)?),
    )
}

/// Fit fields for `get.full.posterior(fit)`.
#[derive(FromPyObject)]
pub struct FullPosteriorArgs<'py> {
    #[pyo3(item)]
    x: Bound<'py, PyAny>,
    #[pyo3(item)]
    y: Vec<f64>,
    #[pyo3(item)]
    w: Vec<f64>,
    #[pyo3(item)]
    sa2: Vec<f64>,
    #[pyo3(item)]
    beta: Vec<f64>,
    #[pyo3(item)]
    sigma2: f64,
    #[pyo3(item)]
    pi: Vec<f64>,
}

/// `get.full.posterior(fit)` from the fields it reads: the fit's `X` and `y`, `w`, `sa2`,
/// `beta`, `sigma2` and `pi`.
#[pyfunction]
pub fn mr_ash_full_posterior<'py>(
    py: Python<'py>,
    args: FullPosteriorArgs<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", &args.x)?;
    let view = x.view();
    let FullPosteriorArgs {
        y,
        w,
        sa2,
        beta,
        sigma2,
        pi,
        ..
    } = args;
    outcome(
        py,
        move |log| {
            let (x, _) = view.matrix(false)?;
            let parts = PosteriorParts {
                x: x.view(),
                y: &y,
                w: &w,
                sa2: &sa2,
                beta: &beta,
                sigma2,
                pi: &pi,
            };
            with_host!(P => mrash::get_full_posterior_with_messages::<P>(&parts, log))
        },
        |d, post: FullPosterior| {
            d.set_item("phi", output::matrix(py, post.phi)?)?;
            d.set_item("m", output::matrix(py, post.m)?)?;
            d.set_item("s2", output::matrix(py, post.s2)?)
        },
    )
}

/// `univar.order(X, y)`, from 0.
#[pyfunction]
pub fn univar_order<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", x)?;
    let view = x.view();
    outcome(
        py,
        move |_| {
            let (x, _) = view.matrix(false)?;
            if y.len() != x.nrow() {
                return Err(Error::Stop("non-conformable arguments".to_string()));
            }
            with_host!(P => mrash::univar_order::<P>(x.view(), &y))
        },
        |d, order: Vec<usize>| d.set_item("value", order),
    )
}

/// `absolute.order(beta)`, from 0.
#[pyfunction]
pub fn absolute_order(beta: Vec<f64>) -> Vec<usize> {
    mrash::absolute_order(&beta)
}

/// `path.order(fit)` from `coef(fit)`, from 0.
#[pyfunction]
pub fn path_order<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let coefficients = MatArg::extract("coefficients", coefficients)?;
    let view = coefficients.view();
    outcome(
        py,
        move |_| {
            let (m, _) = view.matrix(false)?;
            mrash::path_order(m.view())
        },
        |d, order: Vec<usize>| d.set_item("value", order),
    )
}

/// Options dictionary for `mr.ash.rss`.
#[derive(FromPyObject)]
pub struct MrAshRssArgs {
    #[pyo3(item)]
    bhat: Vec<f64>,
    #[pyo3(item)]
    shat: Vec<f64>,
    #[pyo3(item)]
    var_y: Option<f64>,
    #[pyo3(item)]
    n: f64,
    #[pyo3(item)]
    s0: Vec<f64>,
    #[pyo3(item)]
    w0: Vec<f64>,
    #[pyo3(item)]
    sigma2_e: Option<f64>,
    #[pyo3(item)]
    mu1_init: Vec<f64>,
    #[pyo3(item)]
    tol: f64,
    #[pyo3(item)]
    max_iter: f64,
    #[pyo3(item)]
    z: Vec<f64>,
    #[pyo3(item)]
    update_w0: bool,
    #[pyo3(item)]
    update_sigma: bool,
    #[pyo3(item)]
    compute_elbo: bool,
    #[pyo3(item)]
    standardize: bool,
}

/// `mr.ash.rss(bhat, shat, R, var_y, n, s0, w0, ...)`. `r` is `(array, row names, column
/// names, storage)`; `shat`, `mu1_init` and `z` are empty when not given.
#[pyfunction]
#[pyo3(signature = (r, args))]
pub fn mr_ash_rss<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
    args: MrAshRssArgs,
) -> PyResult<Bound<'py, PyDict>> {
    let r = MatArg::extract("R", r)?;
    let view = r.view();
    let MrAshRssArgs {
        bhat,
        shat,
        var_y,
        n,
        s0,
        w0,
        sigma2_e,
        mu1_init,
        tol,
        max_iter,
        z,
        update_w0,
        update_sigma,
        compute_elbo,
        standardize,
    } = args;
    outcome(
        py,
        move |_| {
            let (r, _) = view.matrix(false)?;
            let opts = MrAshRssOptions {
                sigma2_e,
                mu1_init: (!mu1_init.is_empty()).then_some(mu1_init.as_slice()),
                tol,
                max_iter,
                z: (!z.is_empty()).then_some(z.as_slice()),
                update_w0,
                update_sigma,
                compute_elbo,
                standardize,
            };
            with_host!(P => mrash::mr_ash_rss::<P>(&bhat, &shat, r.view(), var_y, n, &s0, &w0, &opts))
        },
        |d, out: RssOutput| {
            d.set_item("mu1", output::array(py, out.mu1)?)?;
            d.set_item("sigma2_1", output::array(py, out.sigma2_1)?)?;
            d.set_item("w1", output::matrix(py, out.w1)?)?;
            d.set_item("sigma2_e", out.sigma2_e)?;
            d.set_item("w0", output::array(py, out.w0)?)?;
            d.set_item("ELBO", out.elbo)?;
            d.set_item("iter", out.iter)?;
            d.set_item("varobj", output::array(py, out.varobj)?)?;
            d.set_item("hit_max_iter", out.hit_max_iter)
        },
    )
}

/// Starts the process's Armadillo generator afresh, as a new R process would hold it.
#[cfg(feature = "parity-harness")]
#[pyfunction]
pub fn _arma_reset(py: Python<'_>) {
    py.detach(|| with_arma_rng(|rng| *rng = ArmaRng::new()));
}

/// susieR's internal `random_order(p, numiter)` on the process's generator, from 0. An order
/// longer than `usize` can count is refused before any draw.
#[cfg(feature = "parity-harness")]
#[pyfunction]
pub fn _arma_random_order(py: Python<'_>, p: usize, numiter: usize) -> PyResult<Vec<usize>> {
    if p.checked_mul(numiter).is_none() {
        return Err(PyValueError::new_err("p * numiter is too large"));
    }
    Ok(py.detach(|| with_arma_rng(|rng| rng.random_order(p, numiter))))
}
