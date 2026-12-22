//! Reads the dictionaries `pysusie._codec` builds from Python's `SusieFit`, `SusieInit`,
//! `CredibleSets` and carried `ser_model` into `susie-core` types, and Python's `SlotPrior`.
//!
//! Python turns every array into one this module borrows, so nothing here calls back into the
//! package. Numbers, names and indices arrive as the caller gave them and are checked here.

use std::borrow::Cow;

use numpy::{PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyBaseException, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyMapping;
use susie_core::data::params::ModelInit;
use susie_core::data::warm_start::{InitRecord, SerModel};
use susie_core::data::{Given, RNum, SlotFamily, SlotPrior, SlotSchedule, Vector};
use susie_core::post::CredibleSets;
use susie_core::post::cs::CredibleSet;
use susie_core::rmath::mat::Mat;

use crate::input::{MatArg, check_aligned, rarg, storage_of};
use crate::options::Fail;

/// Reads a 0-based `null_index` attribute (`int | None`), rejecting negative values.
pub fn extract_null_index(obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if obj.is_none() {
        return Ok(None);
    }
    let index: isize = obj.extract()?;
    if index < 0 {
        return Err(PyValueError::new_err(format!(
            "an index must not be negative, got {index}"
        )));
    }
    Ok(Some(index as usize))
}

/// Borrows a vector of `pysusie._codec`: contiguous, aligned float64, or `None`.
pub fn doubles<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    if obj.is_none() {
        return Ok(None);
    }
    let array: PyReadonlyArray1<'py, f64> = obj.extract()?;
    check_aligned(name, array.is_aligned())?;
    Ok(Some(array))
}

/// The values of a vector [`doubles`] borrowed.
pub fn slice<'a>(array: &'a Option<PyReadonlyArray1<'_, f64>>) -> PyResult<Option<&'a [f64]>> {
    Ok(array.as_ref().map(|a| a.as_slice()).transpose()?)
}

/// [`doubles`] for a vector that must be there, copied.
fn owned_doubles(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array: PyReadonlyArray1<'_, f64> = obj.extract()?;
    check_aligned(name, array.is_aligned())?;
    Ok(array.as_slice()?.to_vec())
}

/// Reads a 1-D vector of `usize` indices from a NumPy integer array or Python sequence.
pub fn extract_vec_usize(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if obj.is_exact_instance_of::<PyUntypedArray>()
        && let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i64>>()
        && a.is_aligned()
        && let Ok(slice) = a.as_slice()
    {
        return slice
            .iter()
            .map(|&v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err(format!("index must not be negative: {v}")))
            })
            .collect();
    }
    obj.extract()
}

/// Reads the `SetsFields` of a `CredibleSets`.
pub fn extract_credible_sets(fields: &Bound<'_, PyAny>) -> PyResult<Option<CredibleSets>> {
    if fields.is_none() {
        return Ok(None);
    }
    let purity_columns: Vec<String> = fields.get_item("purity_columns")?.extract()?;
    let squared = purity_columns.first().is_some_and(|c| c == "min.sq.corr");
    let requested_coverage: f64 = fields.get_item("requested_coverage")?.extract()?;
    let cs = fields.get_item("cs")?;
    if cs.is_none() {
        return Ok(Some(CredibleSets {
            sets: Vec::new(),
            requested_coverage,
            squared,
        }));
    }
    let variables: Vec<_> = cs
        .try_iter()?
        .map(|vars| extract_vec_usize(&vars?))
        .collect::<PyResult<_>>()?;
    let count = variables.len();
    let cs_index = extract_vec_usize(&fields.get_item("cs_index")?)?;
    if cs_index.len() != count {
        return Err(PyValueError::new_err(
            "cs_index must have one entry per credible set",
        ));
    }
    let coverage = doubles("coverage", &fields.get_item("coverage")?)?;
    let coverage = slice(&coverage)?.unwrap_or_default();
    if coverage.len() != count {
        return Err(PyValueError::new_err(
            "coverage must have one entry per credible set",
        ));
    }
    let purity = fields.get_item("purity")?;
    let purity_rows: Option<Vec<[f64; 3]>> = if purity.is_none() {
        None
    } else {
        let purity = MatArg::extract("purity", &purity)?;
        let (purity, _) = purity
            .view()
            .matrix(false)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if (purity.nrow(), purity.ncol()) != (count, 3) {
            return Err(PyValueError::new_err(
                "purity must have three columns and one row per credible set",
            ));
        }
        Some(
            (0..count)
                .map(|k| [purity.get(k, 0), purity.get(k, 1), purity.get(k, 2)])
                .collect(),
        )
    };

    let sets = variables
        .into_iter()
        .zip(cs_index)
        .zip(coverage.iter().copied())
        .enumerate()
        .map(|(k, ((variables, effect), coverage))| CredibleSet {
            effect,
            variables,
            coverage,
            purity: purity_rows.as_ref().map(|rows| rows[k]),
        })
        .collect();
    Ok(Some(CredibleSets {
        sets,
        requested_coverage,
        squared,
    }))
}

/// Reads an already-validated Python `SlotPrior` dataclass directly into `susie_core::SlotPrior`
/// without re-importing NumPy or re-validating its family shapes. Only the two R-deferred fields
/// (`c_hat_init` and `skip_threshold_multiplier`) are parsed through `rarg`.
pub fn extract_slot_prior(obj: &Bound<'_, PyAny>) -> Result<SlotPrior, Fail> {
    let family_name: String = obj.getattr("family")?.extract()?;
    let family = match family_name.as_str() {
        "betabinom" => SlotFamily::BetaBinom {
            a_beta: obj.getattr("a_beta")?.extract()?,
            b_beta: obj.getattr("b_beta")?.extract()?,
            ab_was_default: obj.getattr("ab_was_default")?.extract()?,
        },
        "poisson" => {
            let schedule_str: String = obj.getattr("update_schedule")?.extract()?;
            let update_schedule = SlotSchedule::from_r_str(&schedule_str)?;
            SlotFamily::Poisson {
                c: obj.getattr("C")?.extract()?,
                nu: obj.getattr("nu")?.extract()?,
                nu_was_default: obj.getattr("nu_was_default")?.extract()?,
                update_schedule,
            }
        }
        other => {
            return Err(PyTypeError::new_err(format!("no slot prior family named {other}")).into());
        }
    };
    let c_hat_init = rarg(&obj.getattr("c_hat_init")?)?;
    let skip = rarg(&obj.getattr("skip_threshold_multiplier")?)?;
    Ok(SlotPrior {
        family,
        c_hat_init: SlotPrior::c_hat_init_of(&c_hat_init),
        skip_threshold_multiplier: SlotPrior::skip_multiplier_of(&skip),
    })
}

/// Reads a start's `V` or `sigma2`: `None`, or its values with the storage mode R would give it.
fn extract_given(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Option<Given<Vec<f64>>>> {
    if obj.is_none() {
        return Ok(None);
    }
    let (values, storage): (Bound<'_, PyAny>, String) = obj.extract()?;
    Ok(Some(Given {
        value: owned_doubles(name, &values)?,
        storage: storage_of(name, Some(&storage))?,
    }))
}

/// Reads the `SerModelFields` of a fit's `R_finite_diagnostics["ser_model"]`.
fn extract_carried_ser_model(fields: &Bound<'_, PyAny>) -> PyResult<SerModel> {
    let row = |name: &str| owned_doubles(name, &fields.get_item(name)?);
    let named = |name: &str| -> PyResult<Vector<'static>> {
        let (values, names): (Bound<'_, PyAny>, Option<Vec<String>>) =
            fields.get_item(name)?.extract()?;
        Ok(Vector {
            data: Cow::Owned(owned_doubles(name, &values)?),
            names,
        })
    };
    let null_index = extract_null_index(&fields.get_item("null_index")?)?;
    let null_index_is_integer: bool = fields.get_item("null_index_is_integer")?.extract()?;
    let r_null = match null_index {
        None => 0.0,
        Some(n) => (n + 1) as f64,
    };
    Ok(SerModel {
        variable_names: fields.get_item("variable_names")?.extract()?,
        alpha: row("alpha")?,
        mu: row("mu")?,
        mu2: row("mu2")?,
        lbf: fields.get_item("lbf")?.extract()?,
        lbf_variable: row("lbf_variable")?,
        v: fields.get_item("V")?.extract()?,
        kl: fields.get_item("KL")?.extract()?,
        sigma2: fields.get_item("sigma2")?.extract()?,
        pi: named("pi")?,
        null_index: if null_index_is_integer {
            RNum::Int(r_null as i32)
        } else {
            RNum::Dbl(r_null)
        },
        z: named("z")?,
        sets: extract_credible_sets(&fields.get_item("sets")?)?,
    })
}

fn extract_carried_mismatch_init(obj: &Bound<'_, PyAny>) -> PyResult<InitRecord> {
    let map = obj
        .cast::<PyMapping>()
        .map_err(|_| PyTypeError::new_err("R_mismatch_init must be a dictionary"))?;
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        if !map.contains(key)? {
            return Err(PyKeyError::new_err(format!("{key} is missing")));
        }
        map.get_item(key)
    };
    Ok(InitRecord {
        ld_coherence: get("ld_coherence")?.extract()?,
        lambda_bias: get("lambda_bias")?.extract()?,
        q_art: get("Q_art")?.extract()?,
        artifact_flag: get("artifact_flag")?.extract()?,
    })
}

/// Reads the `StartFields` of `model_init` or `s_init`, or raises the error Python met while it
/// built them.
pub fn extract_model_init(name: &str, fields: &Bound<'_, PyAny>) -> Result<ModelInit, Fail> {
    if fields.is_instance_of::<PyBaseException>() {
        return Err(PyErr::from_value(fields.clone()).into());
    }
    let matrix = |field: &str| -> Result<Mat, Fail> {
        let arg = MatArg::extract(&format!("{name}.{field}"), &fields.get_item(field)?)?;
        let (m, _) = arg.view().matrix(false)?;
        Ok(Mat::from_vec(m.nrow(), m.ncol(), m.data().to_vec()).expect("the matrix's own shape"))
    };
    let given = |field: &str| extract_given(&format!("{name}.{field}"), &fields.get_item(field)?);
    let pi = fields.get_item("pi")?;
    let ser_model = fields.get_item("ser_model")?;
    let mismatch_init = fields.get_item("R_mismatch_init")?;
    Ok(ModelInit {
        v: given("V")?,
        sigma2: given("sigma2")?,
        pi: (!pi.is_none())
            .then(|| owned_doubles(&format!("{name}.pi"), &pi))
            .transpose()?,
        ser_model: (!ser_model.is_none())
            .then(|| extract_carried_ser_model(&ser_model))
            .transpose()?,
        mismatch_init: (!mismatch_init.is_none())
            .then(|| extract_carried_mismatch_init(&mismatch_init))
            .transpose()?,
        alpha: matrix("alpha")?,
        mu: matrix("mu")?,
        mu2: matrix("mu2")?,
    })
}
