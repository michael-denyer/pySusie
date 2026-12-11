//! The bindings that return no fit: `eigen(R, symmetric = TRUE)`, `estimate_s_rss` and the
//! `conditional_dist` table of `kriging_rss`.
//!
//! Each returns a dictionary with the call's `status`, `error` and `messages`, as the fits do,
//! and its value under a key of its own. A decomposition travels as `(values, vectors)`, the
//! vectors a Fortran-ordered matrix, so Python can keep one and hand it back.

use numpy::{PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::Error;
use susie_core::diag::Ld;
use susie_core::diag::estimate_s::estimate_s_rss_from_r;
use susie_core::diag::kriging::kriging_rss as core_kriging;
use susie_core::rmath::lapack::Eigen;
use susie_core::rmath::mat::Mat;
use susie_core::rmath::rng::MersenneTwister;

use crate::bridge::outcome;
use crate::input::{MatArg, check_aligned, vector};
use crate::output;

/// A decomposition given as `(values, vectors)`, where `vectors` is the matrix 4-tuple
/// `(array, row names, column names, storage)`, or `None`.
pub fn read_eigen(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Eigen>> {
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let (values, vectors): (PyReadonlyArray1<'_, f64>, Bound<'_, PyAny>) = value
        .extract()
        .map_err(|_| PyTypeError::new_err("eigen must be (values, vectors)"))?;
    check_aligned("eigen values", values.is_aligned())?;
    let values = values.as_array().to_vec();
    let arg = MatArg::extract("eigen vectors", &vectors)?;
    let (m, _) = arg
        .view()
        .matrix(false)
        .map_err(|e| PyTypeError::new_err(e.to_string()))?;
    if m.nrow() != values.len() || m.ncol() != values.len() {
        return Err(PyTypeError::new_err(
            "eigen vectors must be square with one column per eigenvalue",
        ));
    }
    let vectors = Mat::from_vec(m.nrow(), m.ncol(), m.data().to_vec()).expect("its own shape");
    Ok(Some(Eigen { values, vectors }))
}

/// `eigen(R, symmetric = TRUE)`. `r` is `(array, row names, column names, storage)`.
#[pyfunction]
pub fn eigen_symmetric<'py>(
    py: Python<'py>,
    r: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let r = MatArg::extract("R", r)?;
    let view = r.view();
    outcome(
        py,
        move |_| {
            let (m, _) = view.matrix(false)?;
            susie_core::rmath::lapack::eigen_symmetric(m.view()).map_err(Error::Stop)
        },
        |d, eigen: Eigen| {
            d.set_item("values", output::array(py, eigen.values)?)?;
            d.set_item("vectors", output::matrix(py, eigen.vectors)?)
        },
    )
}

/// `estimate_s_rss(z, R, n, r_tol, method)`. `z` is `(array, names)` and `r` is
/// `(array, row names, column names, storage)`.
#[pyfunction]
#[pyo3(signature = (z, r, eigen, n, r_tol, method))]
pub fn estimate_s_rss<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    r: &Bound<'py, PyAny>,
    eigen: Option<&Bound<'py, PyAny>>,
    n: Option<f64>,
    r_tol: f64,
    method: String,
) -> PyResult<Bound<'py, PyDict>> {
    let (z, r, eigen) = (
        vector("z", z)?,
        MatArg::extract("R", r)?,
        read_eigen(eigen)?,
    );
    let view = r.view();
    outcome(
        py,
        move |log| {
            let (m, _) = view.matrix(false)?;
            let ld = Ld {
                r: m.view(),
                eigen: eigen.as_ref(),
            };
            with_host!(P => estimate_s_rss_from_r::<P>(&z.data, ld, n, r_tol, &method, log))
        },
        |d, s: f64| d.set_item("value", s),
    )
}

/// `kriging_rss(z, R, n, r_tol, s)$conditional_dist` after `set.seed(seed)`, as a dictionary of
/// columns.
#[pyfunction]
#[pyo3(signature = (z, r, eigen, n, r_tol, s, seed))]
#[allow(clippy::too_many_arguments)]
pub fn kriging_rss<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    r: &Bound<'py, PyAny>,
    eigen: Option<&Bound<'py, PyAny>>,
    n: Option<f64>,
    r_tol: f64,
    s: Option<f64>,
    seed: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let (z, r, eigen) = (
        vector("z", z)?,
        MatArg::extract("R", r)?,
        read_eigen(eigen)?,
    );
    let view = r.view();
    let names = z.names.clone();
    outcome(
        py,
        move |log| {
            let (m, _) = view.matrix(false)?;
            let ld = Ld {
                r: m.view(),
                eigen: eigen.as_ref(),
            };
            let mut rng = MersenneTwister::set_seed(seed);
            with_host!(P => core_kriging::<P>(&z.data, ld, n, r_tol, s, &mut rng, log))
        },
        |d, table| {
            let columns = pydict!(py, {
                "z" => output::array(py, table.z)?,
                "condmean" => output::array(py, table.condmean)?,
                "condvar" => output::array(py, table.condvar)?,
                "z_std_diff" => output::array(py, table.z_std_diff)?,
                "logLR" => output::array(py, table.log_lr)?,
            })?;
            d.set_item("conditional_dist", columns)?;
            d.set_item("names", names)
        },
    )
}
