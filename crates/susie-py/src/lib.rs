//! The `pysusie._core` extension module: `susie`, `susie_ss`, `susie_rss`, `susie_ser`,
//! `susie_auto`, `susie_trendfilter`, `susie_init_coef`, and the univariate/sufficient-statistics
//! helpers over `susie-core`.
//!
//! Each fit reads its arguments while it holds the interpreter lock, releases the lock for the
//! constructor and the IBSS loop, and returns a dictionary whose `status` says how the call ended.
//! R errors and options that land in a later PR come back as a status with the messages raised
//! before them, so the Python layer can emit those messages and then raise. A panic comes back
//! as a status too, without messages, and never unwinds into the interpreter.
//!
//! A borrowed array is read without the lock, so the caller must not write to it from another
//! thread during the fit; `pysusie` documents that.

#[macro_use]
mod bridge;
mod diag;
mod fit_io;
mod getters;
mod ibss;
mod input;
mod mrash;
mod options;
mod outcome;
mod output;
#[cfg(feature = "parity-harness")]
mod paritycheck;
mod stats;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::{
    Error, Matrix, ReferenceMatrix, Response, RssControl, RssInput, XMatrix,
    individual_data_constructor, sufficient_stats_constructor, summary_stats_constructor,
};
use susie_core::fit::phases::PreparedData;
use susie_core::fit::{self, SerDataInput, susie_init_coef_numeric};
#[cfg(feature = "parity-harness")]
use susie_core::rmath::blas::{max_threads, with_thread_budget};
use susie_core::rss_lambda::PanelArg;

use crate::bridge::{Control, Handled, Run, execute, outcome_sync};
use crate::input::{MatArg, MatView, XArg, XView, optional_vector, summary_stat, vector};
use crate::options::{Fail, Opts};

/// Reads one matrix argument in column-major order and records how it reached the core.
fn read_matrix<'a>(
    handled: &mut Handled,
    name: &'static str,
    view: MatView<'a>,
    symmetric: bool,
) -> Result<Matrix<'a>, Error> {
    let (matrix, how) = view.matrix(symmetric)?;
    handled.push((name, how));
    Ok(matrix)
}

/// Reads a reference that reaches the constructor's shape checks before its type check.
fn read_reference<'a>(
    handled: &mut Handled,
    name: &'static str,
    view: MatView<'a>,
    symmetric: bool,
) -> Result<ReferenceMatrix<'a>, Error> {
    let (matrix, how) = view.reference(symmetric)?;
    handled.push((name, how));
    Ok(matrix)
}

/// Reads `X`, dense or sparse, and records how it reached the core.
fn read_x<'a>(handled: &mut Handled, view: XView<'a>) -> Result<XMatrix<'a>, Error> {
    let (x, how) = view.matrix()?;
    handled.push(("X", how));
    Ok(x)
}

/// [`read_matrix`] on each panel of a list.
fn read_matrices<'a>(
    handled: &mut Handled,
    name: &'static str,
    list: Option<Vec<MatView<'a>>>,
    symmetric: bool,
) -> Result<Option<Vec<Matrix<'a>>>, Error> {
    list.map(|l| {
        l.into_iter()
            .map(|m| read_matrix(handled, name, m, symmetric))
            .collect()
    })
    .transpose()
}

/// The dictionary of a call that stopped while its options were read.
fn refused<'py>(py: Python<'py>, fail: Fail) -> PyResult<Bound<'py, PyDict>> {
    match fail {
        Fail::Py(e) => Err(e),
        Fail::R(e) => output::run_dict(
            py,
            Run {
                result: Err(e),
                messages: Vec::new(),
                trace: Vec::new(),
                handled: Vec::new(),
                seed_after: Vec::new(),
                capture_raw: false,
            },
        ),
    }
}

fn extract_mat<'py>(data: &Opts<'_, 'py>, name: &'static str) -> PyResult<Option<MatArg<'py>>> {
    data.get(name)?
        .map(|v| MatArg::extract(name, &v))
        .transpose()
}

/// `susie(X, y, ...)`. `x` is a tagged dense/sparse payload as [`XArg`] reads it. `y` is
/// `(array, names)`, or a matrix 4-tuple with `y_is_column` for a one-column matrix.
#[pyfunction]
#[pyo3(signature = (x, y, y_is_column, options, control, prepare=false))]
fn susie<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    y_is_column: bool,
    options: &Bound<'py, PyDict>,
    control: Control,
    prepare: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = XArg::extract("X", x)?;
    let (y_vector, y_column) = if y_is_column {
        (None, Some(MatArg::extract("y", y)?))
    } else {
        (Some(vector("y", y)?), None)
    };
    let opts = match options::individual(options) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    let (x, y_column) = (x.view(), y_column.as_ref().map(MatArg::view));
    let inputs = move |handled: &mut Handled| -> Result<_, Error> {
        let x = read_x(handled, x)?;
        let y = match (y_vector, y_column) {
            (Some(v), _) => Response::Vector(v),
            (None, Some(m)) => Response::Column(m.matrix(false)?.0),
            (None, None) => unreachable!("y is a vector or a column"),
        };
        Ok((x, y))
    };
    if prepare {
        ibss::preparation(py, control, move |log| {
            let (x, y) = inputs(&mut Vec::new())?;
            with_host!(P => individual_data_constructor::<P>(x.into_owned(), y.into_owned(), &opts, log)
                .map(PreparedData::Individual))
        })
    } else {
        execute(py, &control, move |ctx, handled| {
            let (x, y) = inputs(handled)?;
            with_host!(P => fit::susie::<P>(x, y, &opts, ctx))
        })
    }
}

/// `susie_ss(XtX, Xty, yty, n, ...)`. `xtx` is `(array, row names, column names, storage)` and
/// `xty` is `(array, names)`.
#[pyfunction]
#[pyo3(signature = (xtx, xty, yty, n, options, control, prepare=false))]
#[allow(clippy::too_many_arguments)]
fn susie_ss<'py>(
    py: Python<'py>,
    xtx: &Bound<'py, PyAny>,
    xty: &Bound<'py, PyAny>,
    yty: f64,
    n: &Bound<'py, PyAny>,
    options: &Bound<'py, PyDict>,
    control: Control,
    prepare: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xtx = MatArg::extract("XtX", xtx)?;
    let xty = vector("Xty", xty)?;
    let n = options::sample_size(n)?;
    let opts = match options::ss(options) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    let xtx = xtx.view();
    if prepare {
        return ibss::preparation(py, control, move |log| {
            let xtx = xtx.matrix(true)?.0.into_owned();
            with_host!(P => sufficient_stats_constructor::<P>(xtx, xty.into_owned(), yty, n, &opts, log)
                .map(PreparedData::Sufficient))
        });
    }
    execute(py, &control, move |ctx, handled| {
        let xtx = read_matrix(handled, "XtX", xtx, true)?;
        with_host!(P => fit::susie_ss::<P>(xtx, xty, yty, n, &opts, ctx))
    })
}

/// `susie_rss(z, R, n, ...)`. `data` holds `z`, `bhat`, `shat` as `((array, names), storage)`,
/// `R` and `X` as matrix 4-tuples, and `n` and `var_y`; each may be `None`.
#[pyfunction]
#[pyo3(signature = (data, options, rss_control, control, prepare=false))]
fn susie_rss<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyDict>,
    options: &Bound<'py, PyDict>,
    rss_control: &Bound<'py, PyDict>,
    control: Control,
    prepare: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let data = Opts(data);
    let (r, x) = (extract_mat(&data, "R")?, extract_mat(&data, "X")?);
    let matrices = |name: &'static str| -> PyResult<Option<Vec<MatArg<'py>>>> {
        data.get(name)?
            .map(|v| {
                v.try_iter()?
                    .map(|item| MatArg::extract(name, &item?))
                    .collect()
            })
            .transpose()
    };
    let (r_list, x_list) = (matrices("R_list")?, matrices("X_list")?);
    let z = summary_stat("z", data.get("z")?)?;
    let bhat = summary_stat("bhat", data.get("bhat")?)?;
    let shat = summary_stat("shat", data.get("shat")?)?;
    let n = data
        .get("n")?
        .map(|v| options::sample_size(&v))
        .transpose()?;
    let var_y = data.opt_f64("var_y")?;
    let r_eigen = diag::read_eigen(data.get("R_eigen")?.as_ref())?;
    let opts = match options::rss(options, rss_control) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    let (r, x) = (r.as_ref().map(MatArg::view), x.as_ref().map(MatArg::view));
    let r_list = r_list
        .as_ref()
        .map(|l| l.iter().map(MatArg::view).collect::<Vec<_>>());
    let x_list = x_list
        .as_ref()
        .map(|l| l.iter().map(MatArg::view).collect::<Vec<_>>());
    let inputs = move |handled: &mut Handled| -> Result<_, Error> {
        let r = r
            .map(|r| read_reference(handled, "R", r, true))
            .transpose()?;
        let x = x.map(|x| read_matrix(handled, "X", x, false)).transpose()?;
        let r_list = read_matrices(handled, "R", r_list, true)?;
        let x_list = read_matrices(handled, "X", x_list, false)?;
        Ok(RssInput {
            z,
            bhat,
            shat,
            r,
            x,
            r_list,
            x_list,
            n,
            var_y,
            r_eigen: r_eigen.map(std::borrow::Cow::Owned),
        })
    };
    if prepare {
        ibss::preparation(py, control, move |log| {
            let input = inputs(&mut Vec::new())?;
            with_host!(P => summary_stats_constructor::<P>(input, &opts, log).map(|built| {
                PreparedData::Rss(susie_core::data::Constructed {
                    data: built.data.into_owned(),
                    params: built.params,
                })
            }))
        })
    } else {
        execute(py, &control, move |ctx, handled| {
            let input = inputs(handled)?;
            with_host!(P => fit::susie_rss::<P>(input, &opts, ctx))
        })
    }
}

/// The first statement of `susie_rss_lambda()`, `if (missing(lambda)) stop(...)`, where `None`
/// is R's missing `lambda`. R stops there before it reads any other argument, so the Python layer
/// calls this before it converts one.
#[pyfunction]
fn require_lambda<'py>(
    py: Python<'py>,
    lambda_: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let given = lambda_.is_some();
    outcome_sync(
        py,
        |_| {
            if given {
                Ok(())
            } else {
                Err(susie_core::rss_lambda::missing_lambda())
            }
        },
        |_, ()| Ok(()),
    )
}

/// `susie_rss_lambda(z, R, n, X = X, lambda = lambda, ...)`. `data` holds `z` as
/// `(array, names)`, `R` and `X` as matrix 4-tuples, `n`, and `R_eigen` as `(values, vectors)`
/// when Python already has the decomposition of `R`; each may be `None`. `R_list` or `X_list` is
/// true when the caller passed a list of panels, on which susieR stops.
#[pyfunction]
#[pyo3(signature = (data, options, control, prepare=false))]
fn susie_rss_lambda<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyDict>,
    options: &Bound<'py, PyDict>,
    control: Control,
    prepare: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let data = Opts(data);
    let (r, x) = (extract_mat(&data, "R")?, extract_mat(&data, "X")?);
    let z = optional_vector("z", data.get("z")?)?;
    // The constructor reads n only when `is.numeric(n)`, and a logical, which the arithmetic would
    // read as 0 or 1, is not above 1 either way.
    let n = data
        .get("n")?
        .map(|v| options::sample_size(&v))
        .transpose()?
        .and_then(|n| n.arithmetic());
    let r_eigen = diag::read_eigen(data.get("R_eigen")?.as_ref())?;
    let opts = match options::rss_lambda(options) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    let listed = |name: &str| -> PyResult<bool> {
        Ok(data
            .get(name)?
            .map(|v| v.is_truthy())
            .transpose()?
            .unwrap_or(false))
    };
    let (r_list, x_list) = (listed("R_list")?, listed("X_list")?);
    let (r, x) = (r.as_ref().map(MatArg::view), x.as_ref().map(MatArg::view));
    let panels = move |handled: &mut Handled| -> Result<_, Error> {
        let r = if r_list {
            Some(PanelArg::List)
        } else {
            r.map(|r| read_reference(handled, "R", r, true))
                .transpose()?
                .map(PanelArg::from)
        };
        let x = if x_list {
            Some(PanelArg::List)
        } else {
            x.map(|x| read_reference(handled, "X", x, false))
                .transpose()?
                .map(PanelArg::from)
        };
        Ok((r, x))
    };
    if prepare {
        return ibss::preparation(py, control, move |log| {
            let (r, x) = panels(&mut Vec::new())?;
            with_host!(P => susie_core::rss_lambda::rss_lambda_constructor::<P>(
                z, r, r_eigen.as_ref(), x, n, &opts, log
            ).map(|built| PreparedData::Lambda(susie_core::data::Constructed {
                data: built.data.into_owned(),
                params: built.params,
            })))
        });
    }
    execute(py, &control, move |ctx, handled| {
        let (r, x) = panels(handled)?;
        with_host!(P => susie_core::rss_lambda::susie_rss_lambda::<P>(
            z,
            r,
            r_eigen.as_ref(),
            x,
            n,
            &opts,
            ctx,
        ))
    })
}

/// `susie_ser(z, bhat, shat, n, var_y, ...)`. `data` holds `z`, `bhat`, `shat` as
/// `((array, names), storage)`, and `n` and `var_y`; each may be `None`.
#[pyfunction]
#[pyo3(signature = (data, options, control))]
fn susie_ser<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyDict>,
    options: &Bound<'py, PyDict>,
    control: Control,
) -> PyResult<Bound<'py, PyDict>> {
    // match.arg(estimate_prior_method) runs before prepare_ser_summary() in R.
    let opts = match options::ser(options) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    let data = Opts(data);
    let z = summary_stat("z", data.get("z")?)?;
    let bhat = summary_stat("bhat", data.get("bhat")?)?;
    let shat = summary_stat("shat", data.get("shat")?)?;
    let n = data.opt_scalar("n")?;
    let var_y = data.opt_scalar("var_y")?;
    execute(py, &control, move |ctx, _| {
        let input = SerDataInput {
            z,
            bhat,
            shat,
            n,
            var_y,
        };
        with_host!(P => fit::susie_ser::<P>(input, &opts, ctx))
    })
}

/// `susie_auto(X, y, ...)`. `x` is a tagged dense/sparse payload, `y` is `(array, names)`,
/// `auto` holds `susie_auto()`'s own arguments and `options` what it passes on to `susie()`.
#[pyfunction]
#[pyo3(signature = (x, y, auto, options, control))]
fn susie_auto<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    auto: &Bound<'py, PyDict>,
    options: &Bound<'py, PyDict>,
    control: Control,
) -> PyResult<Bound<'py, PyDict>> {
    let x = XArg::extract("X", x)?;
    let y = vector("y", y)?;
    let read =
        options::individual(options).and_then(|passed| Ok((options::auto(&Opts(auto))?, passed)));
    let (auto, passed) = match read {
        Ok(read) => read,
        Err(fail) => return refused(py, fail),
    };
    let x = x.view();
    execute(py, &control, move |ctx, handled| {
        let x = read_x(handled, x)?;
        with_host!(P => fit::susie_auto::<P>(&x, &y, &auto, &passed, ctx))
    })
}

/// `susie_trendfilter(y, order, standardize, use_mad, ...)`. `y` is `(array, names)` and
/// `options` holds `standardize` and what R passes on to `susie()`.
#[pyfunction]
#[pyo3(signature = (y, order, use_mad, options, control, prepare=false))]
fn susie_trendfilter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    order: u32,
    use_mad: bool,
    options: &Bound<'py, PyDict>,
    control: Control,
    prepare: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let y = vector("y", y)?;
    let opts = match options::individual(options) {
        Ok(opts) => opts,
        Err(fail) => return refused(py, fail),
    };
    if prepare {
        ibss::preparation(py, control, move |log| {
            with_host!(P => fit::trendfilter::prepare::<P>(&y, order, use_mad, &opts, log)
                .map(PreparedData::Trend))
        })
    } else {
        execute(
            py,
            &control,
            move |ctx, _| with_host!(P => fit::susie_trendfilter::<P>(&y, order, use_mad, &opts, ctx)),
        )
    }
}

/// `susie_init_coef(coef_index, coef_value, p)`, with R's 1-based `coef_index`.
#[pyfunction]
fn susie_init_coef<'py>(
    py: Python<'py>,
    coef_index: Vec<Option<usize>>,
    coef_value: Vec<f64>,
    p: f64,
) -> PyResult<Bound<'py, PyDict>> {
    outcome_sync(
        py,
        |messages| susie_init_coef_numeric(&coef_index, &coef_value, p, messages),
        |d, init| {
            d.set_item("alpha", output::matrix(py, init.alpha)?)?;
            d.set_item("mu", output::matrix(py, init.mu)?)?;
            d.set_item("mu2", output::matrix(py, init.mu2)?)
        },
    )
}

/// `slot_prior_betabinom()` or `slot_prior_poisson()` on the arguments in `spec`: the fields of
/// the object R's constructor returns, or its error.
#[pyfunction]
fn slot_prior<'py>(py: Python<'py>, spec: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    match options::slot_prior(spec) {
        Ok(prior) => output::slot_prior_dict(py, Ok(prior)),
        Err(Fail::R(e)) => output::slot_prior_dict(py, Err(e)),
        Err(Fail::Py(e)) => Err(e),
    }
}

/// `susie_rss_control()` on the arguments in `control`, under R's names: `ok`, or its error.
/// `susie_rss()` forces its `control` argument before anything else, so the Python layer runs
/// these checks when `susie_rss_control()` is called.
#[pyfunction]
fn rss_control<'py>(py: Python<'py>, control: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let mut src = options::Source::new(control);
    let result = match RssControl::default().read(&mut src) {
        Ok(()) => Ok(src.finish()?),
        Err(Fail::R(e)) => Err(e),
        Err(Fail::Py(e)) => return Err(e),
    };
    output::result_status(py, &result)
}

/// Panics inside a fit's guard, for the test that no panic reaches the interpreter.
#[cfg(feature = "parity-harness")]
#[pyfunction]
fn _panic_probe<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let control = Control {
        seed: 1,
        n_threads: Some(2),
        capture: bridge::Capture::Off,
    };
    execute(py, &control, |_, _| panic!("probe panic"))
}

/// The thread budget a fit started from this thread would see: `n_threads` inside a budget, or
/// the machine's parallelism.
#[cfg(feature = "parity-harness")]
#[pyfunction]
#[pyo3(signature = (n_threads = None))]
fn _max_threads(n_threads: Option<usize>) -> usize {
    match n_threads {
        Some(n) => with_thread_budget(n, max_threads),
        None => max_threads(),
    }
}

#[pyfunction]
fn _block_ascent_change(previous: f64, current: f64) -> (f64, f64) {
    fit::block_ascent_change(previous, current)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<outcome::OutcomeHandle>()?;
    m.add_class::<ibss::PreparedHandle>()?;
    m.add_class::<ibss::IbssModel>()?;
    m.add_class::<ibss::SerStatistics>()?;
    m.add_function(wrap_pyfunction!(ibss::_prior_hook, m)?)?;
    m.add_function(wrap_pyfunction!(ibss::ibss_initialize, m)?)?;
    m.add_function(wrap_pyfunction!(ibss::ibss_finalize, m)?)?;
    m.add_function(wrap_pyfunction!(ibss::get_objective, m)?)?;
    m.add_function(wrap_pyfunction!(ibss::susie_workhorse, m)?)?;
    m.add_function(wrap_pyfunction!(outcome::_unpickle_outcome_handle, m)?)?;
    m.add_function(wrap_pyfunction!(susie, m)?)?;
    m.add_function(wrap_pyfunction!(susie_ss, m)?)?;
    m.add_function(wrap_pyfunction!(susie_rss, m)?)?;
    m.add_function(wrap_pyfunction!(susie_rss_lambda, m)?)?;
    m.add_function(wrap_pyfunction!(susie_ser, m)?)?;
    m.add_function(wrap_pyfunction!(require_lambda, m)?)?;
    m.add_function(wrap_pyfunction!(stats::univariate_regression, m)?)?;
    m.add_function(wrap_pyfunction!(stats::calc_z, m)?)?;
    m.add_function(wrap_pyfunction!(stats::compute_marginal_bhat_shat, m)?)?;
    m.add_function(wrap_pyfunction!(stats::compute_suff_stat, m)?)?;
    m.add_function(wrap_pyfunction!(stats::is_symmetric_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(_block_ascent_change, m)?)?;
    m.add_function(wrap_pyfunction!(diag::eigen_symmetric, m)?)?;
    m.add_function(wrap_pyfunction!(diag::estimate_s_rss, m)?)?;
    m.add_function(wrap_pyfunction!(diag::kriging_rss, m)?)?;
    m.add_function(wrap_pyfunction!(getters::posterior_samples, m)?)?;
    m.add_function(wrap_pyfunction!(getters::cs_attainable, m)?)?;
    m.add_function(wrap_pyfunction!(getters::cs_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(getters::coef, m)?)?;
    m.add_function(wrap_pyfunction!(getters::predict, m)?)?;
    m.add_function(wrap_pyfunction!(getters::predict_type, m)?)?;
    m.add_function(wrap_pyfunction!(getters::posterior_mean, m)?)?;
    m.add_function(wrap_pyfunction!(getters::posterior_sd, m)?)?;
    m.add_function(wrap_pyfunction!(getters::pip, m)?)?;
    m.add_function(wrap_pyfunction!(getters::cs, m)?)?;
    m.add_function(wrap_pyfunction!(getters::lfsr, m)?)?;
    m.add_function(wrap_pyfunction!(getters::objective, m)?)?;
    m.add_function(wrap_pyfunction!(getters::summary, m)?)?;
    m.add_function(wrap_pyfunction!(outcome::outcome_configuration, m)?)?;
    m.add_function(wrap_pyfunction!(susie_auto, m)?)?;
    m.add_function(wrap_pyfunction!(susie_trendfilter, m)?)?;
    m.add_function(wrap_pyfunction!(susie_init_coef, m)?)?;
    m.add_function(wrap_pyfunction!(slot_prior, m)?)?;
    m.add_function(wrap_pyfunction!(rss_control, m)?)?;
    m.add_function(wrap_pyfunction!(options::option_names, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::mr_ash, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::mr_ash_predict, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::mr_ash_full_posterior, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::univar_order, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::absolute_order, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::path_order, m)?)?;
    m.add_function(wrap_pyfunction!(mrash::mr_ash_rss, m)?)?;
    #[cfg(feature = "parity-harness")]
    {
        m.add_function(wrap_pyfunction!(_panic_probe, m)?)?;
        m.add_function(wrap_pyfunction!(_max_threads, m)?)?;
        m.add_function(wrap_pyfunction!(output::r_kinds, m)?)?;
        m.add_function(wrap_pyfunction!(options::_default_options_differ, m)?)?;
        m.add_function(wrap_pyfunction!(paritycheck::parity_compare, m)?)?;
        m.add_function(wrap_pyfunction!(mrash::_arma_reset, m)?)?;
        m.add_function(wrap_pyfunction!(mrash::_arma_random_order, m)?)?;
    }
    m.add("NA_REAL", susie_core::rmath::NA_REAL)?;
    m.add("TIER_A_PLATFORM", cfg!(oracle_profile))?;
    // The refusal of mr.ash, mr.ash.rss and SuSiE-ash on this platform's oracle, which Python
    // raises before it converts any input; None where they have a stable reference.
    #[cfg(oracle_profile)]
    let armadillo =
        susie_core::mrash::refuse_unstable_armadillo::<susie_core::rmath::profile::Host>()
            .err()
            .map(|e| e.to_string());
    #[cfg(not(oracle_profile))]
    let armadillo: Option<String> = None;
    m.add("ARMADILLO_REFUSAL", armadillo)?;
    Ok(())
}
