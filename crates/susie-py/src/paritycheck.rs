//! In-process shortcut for comparing Python parity cases in development wheels.

use std::path::PathBuf;

use parity::{CompareOptions, compare_python_case};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction(signature = (golden_dir, actual_dir, ignore_message_prefixes, kriging_loglr = false))]
pub fn parity_compare(
    py: Python<'_>,
    golden_dir: PathBuf,
    actual_dir: PathBuf,
    ignore_message_prefixes: Vec<String>,
    kriging_loglr: bool,
) -> PyResult<String> {
    let options = CompareOptions {
        ignore_message_prefixes,
        kriging_loglr,
        ..CompareOptions::default()
    };
    py.detach(move || {
        compare_python_case(&golden_dir, &actual_dir, &options).map(|report| report.to_string())
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}
