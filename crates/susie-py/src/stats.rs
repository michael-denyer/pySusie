//! The bindings for susieR's univariate and sufficient-statistics helpers:
//! `univariate_regression`, `calc_z`, `compute_marginal_bhat_shat` and `compute_suff_stat`.
//!
//! Each returns a dictionary with `status`, `error` and `messages` alongside its result fields,
//! matching `diag.rs`.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::Error;
use susie_core::data::ss::is_symmetric;
use susie_core::data::xmatrix::XMatrix;
use susie_core::rmath::mat::Mat;
use susie_core::stats::suff_stat::{compute_sparse_suff_stat, compute_suff_stat as core_suff_stat};
use susie_core::stats::univariate::{
    Method, Outcome, UnivariateOptions, calc_z as core_calc_z, calc_z_matrix as core_calc_z_matrix,
    compute_marginal_bhat_shat as core_marginal, univariate_regression as core_univariate,
};

use crate::bridge::outcome;
use crate::input::{MatArg, OutcomeArg, XArg, optional_vector};
use crate::output;

enum CalcZOutput {
    Vector(Vec<f64>),
    Matrix(Mat),
}

#[pyfunction]
pub fn is_symmetric_matrix<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = XArg::extract("x", x)?;
    let view = x.view();
    outcome(
        py,
        move |_| match view.matrix()?.0 {
            XMatrix::Dense(x) => is_symmetric(&x).ok_or(Error::Unsupported(
                "a wide numeric matrix where susieR would read beyond the input",
            )),
            XMatrix::Sparse(x) => Ok(x.csc.is_symmetric()),
        },
        |dict, result| dict.set_item("value", result),
    )
}

/// Options dictionary for `univariate_regression`.
#[derive(FromPyObject)]
pub struct UnivariateArgs {
    #[pyo3(item)]
    center: bool,
    #[pyo3(item)]
    scale: bool,
    #[pyo3(item)]
    return_residuals: bool,
    #[pyo3(item)]
    method: String,
}

/// `univariate_regression(X, y, Z, center, scale, return_residuals, method)`.
#[pyfunction]
#[pyo3(signature = (x, y, y_is_matrix, z, args))]
pub fn univariate_regression<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    y_is_matrix: bool,
    z: Option<&Bound<'py, PyAny>>,
    args: UnivariateArgs,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", x)?;
    let y = OutcomeArg::extract("y", y, y_is_matrix)?;
    let z = z.map(|z| MatArg::extract("Z", z)).transpose()?;
    let (x, y, z) = (x.view(), y.view(), z.as_ref().map(MatArg::view));
    let UnivariateArgs {
        center,
        scale,
        return_residuals,
        method,
    } = args;
    outcome(
        py,
        move |log| {
            let method = Method::from_r_str(&method)?;
            let (xm, _) = x.matrix(false)?;
            let y_held = y.into_held()?;
            let y_nrow = y_held.matrix_nrow();
            let z_owned = z.map(|m| m.matrix(false)).transpose()?;
            let opts = UnivariateOptions {
                z: z_owned.as_ref().map(|(m, _)| m.view()),
                center,
                scale,
                return_residuals,
                method,
            };
            let out =
                with_host!(P => core_univariate::<P>(xm.view(), y_held.as_outcome(), &opts, log))?;
            Ok((out, y_nrow))
        },
        |d, (out, y_nrow)| {
            d.set_item("betahat", output::array(py, out.betahat)?)?;
            d.set_item("sebetahat", output::array(py, out.sebetahat)?)?;
            match out.residuals {
                Some(r) if y_nrow == Some(r.len()) => {
                    let column = Mat::from_vec(r.len(), 1, r).expect("n by 1");
                    d.set_item("residuals", output::matrix(py, column)?)?;
                }
                Some(r) => d.set_item("residuals", output::array(py, r)?)?,
                None => d.set_item("residuals", py.None())?,
            }
            Ok(())
        },
    )
}

/// `calc_z(X, Y, center, scale)`.
#[pyfunction]
#[pyo3(signature = (x, y, y_is_matrix, center, scale))]
pub fn calc_z<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    y_is_matrix: bool,
    center: bool,
    scale: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", x)?;
    let y = OutcomeArg::extract("Y", y, y_is_matrix)?;
    let (x, y) = (x.view(), y.view());
    outcome(
        py,
        move |log| {
            let (xm, _) = x.matrix(false)?;
            let y_held = y.into_held()?;
            match y_held.as_outcome() {
                Outcome::Matrix(ym) => {
                    with_host!(P => core_calc_z_matrix::<P>(xm.view(), ym, center, scale, log))
                        .map(CalcZOutput::Matrix)
                }
                Outcome::Vector(yv) => {
                    with_host!(P => core_calc_z::<P>(xm.view(), yv, center, scale, log))
                        .map(CalcZOutput::Vector)
                }
            }
        },
        |d, out| match out {
            CalcZOutput::Vector(v) => d.set_item("value", output::array(py, v)?),
            CalcZOutput::Matrix(m) => d.set_item("value", output::matrix(py, m)?),
        },
    )
}

/// `compute_marginal_bhat_shat(X, Y, predictor_weights, sigma2)`.
#[pyfunction]
#[pyo3(signature = (x, y, y_is_matrix, predictor_weights, sigma2))]
pub fn compute_marginal_bhat_shat<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    y_is_matrix: bool,
    predictor_weights: Option<Bound<'py, PyAny>>,
    sigma2: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = MatArg::extract("X", x)?;
    let y = OutcomeArg::extract("Y", y, y_is_matrix)?;
    let pw = optional_vector("predictor_weights", predictor_weights)?;
    let (x, y) = (x.view(), y.view());
    outcome(
        py,
        move |log| {
            let (xm, _) = x.matrix(false)?;
            let y_held = y.into_held()?;
            let pw_slice = pw.as_ref().map(|v| &v.data[..]);
            with_host!(P => core_marginal::<P>(xm.view(), y_held.as_outcome(), pw_slice, sigma2, log))
        },
        |d, out| {
            d.set_item("Bhat", output::matrix(py, out.bhat)?)?;
            d.set_item("Shat", output::matrix(py, out.shat)?)
        },
    )
}

/// `compute_suff_stat(X, y, standardize)`.
#[pyfunction]
#[pyo3(signature = (x, y, y_is_matrix, standardize))]
pub fn compute_suff_stat<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    y_is_matrix: bool,
    standardize: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = XArg::extract("X", x)?;
    let y = OutcomeArg::extract("y", y, y_is_matrix)?;
    let (x, y) = (x.view(), y.view());
    outcome(
        py,
        move |log| {
            let (xm, _) = x.matrix()?;
            let y_held = y.into_held()?;
            let y = y_held.as_outcome();
            with_host!(P => match xm {
                XMatrix::Dense(x) => core_suff_stat::<P>(x.view(), y, standardize),
                XMatrix::Sparse(x) => compute_sparse_suff_stat::<P>(&x.csc, y, standardize, log),
            })
        },
        |d, out| {
            d.set_item("XtX", output::matrix(py, out.xtx)?)?;
            d.set_item("Xty", output::array(py, out.xty)?)?;
            d.set_item("yty", out.yty)?;
            d.set_item("n", out.n)?;
            d.set_item("y_mean", out.y_mean)?;
            d.set_item("X_colmeans", output::array(py, out.x_colmeans)?)
        },
    )
}
