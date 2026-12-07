//! Direct PyO3 extraction of Python's `SusieFit`, `SusieInit`, `CredibleSets`, `SerModel`, and
//! `SlotPrior` objects into `susie-core` types.
//!
//! Keeps the Python ↔ Rust representation seam in one module: real fits returned by the core take
//! zero-copy / slice fast paths over their aligned NumPy buffers, while hand-built or exotic
//! inputs (lists, masked arrays, integer arrays, `Named`) fall back to `susie_rs._marshal`.

use std::borrow::Cow;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyMapping};
use susie_core::data::params::ModelInit;
use susie_core::data::warm_start::{InitRecord, SerModel};
use susie_core::data::{Given, RNum, SlotFamily, SlotPrior, SlotSchedule, Storage, Vector};
use susie_core::post::CredibleSets;
use susie_core::post::cs::CredibleSet;
use susie_core::rmath::mat::Mat;

use crate::input::{MatArg, check_aligned, rarg, storage_of};
use crate::options::Fail;

/// Whether `obj` is an instance of `susie_rs._types.SusieFit`.
pub fn is_susie_fit(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let cls = obj.py().import("susie_rs._types")?.getattr("SusieFit")?;
    obj.is_instance(&cls)
}

/// Rejects anything that is not a `SusieFit` with the package's `TypeError`.
pub fn require_susie_fit(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if is_susie_fit(obj)? {
        Ok(())
    } else {
        let name = obj.get_type().qualname()?;
        Err(PyTypeError::new_err(format!(
            "fit must be a SusieFit, got {name}"
        )))
    }
}

/// Whether `obj` is an instance of `susie_rs._types.CredibleSets`.
fn is_credible_sets(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let cls = obj
        .py()
        .import("susie_rs._types")?
        .getattr("CredibleSets")?;
    obj.is_instance(&cls)
}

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

/// Reads an optional 1-D vector of floats from a NumPy array or Python sequence.
pub fn extract_opt_vec_f64(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>()
        && a.is_aligned()
        && let Ok(slice) = a.as_slice()
    {
        return Ok(Some(slice.to_vec()));
    }
    let np = obj.py().import("numpy")?;
    let dtype = np.getattr("float64")?;
    let arr = np.call_method1("asarray", (obj, dtype))?;
    let flat = arr.call_method0("ravel")?;
    Ok(Some(flat.call_method0("tolist")?.extract()?))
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

/// Reads `fit.V` as R's `is.numeric()` sees it: numeric values as `Some(Vec<f64>)`, and `None`,
/// logical, character, or complex values as `None`.
pub fn extract_prior_variance(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>()
        && a.is_aligned()
        && let Ok(slice) = a.as_slice()
    {
        return Ok(Some(slice.to_vec()));
    }
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "i" | "u" | "f") {
        return Ok(None);
    }
    let float64 = np.getattr("float64")?;
    let flat = arr
        .call_method1("astype", (float64,))?
        .call_method0("ravel")?;
    Ok(Some(flat.call_method0("tolist")?.extract()?))
}

/// Borrows a plain aligned, contiguous float64 vector. Array subclasses may carry a mask.
fn plain_f64_vector<'py>(obj: &Bound<'py, PyAny>) -> Option<PyReadonlyArray1<'py, f64>> {
    if !obj.is_exact_instance_of::<PyUntypedArray>() {
        return None;
    }
    let a: PyReadonlyArray1<'py, f64> = obj.extract().ok()?;
    (a.is_aligned() && a.is_contiguous()).then_some(a)
}

/// Reads `fit.fitted` for `predict(fit)` without `newx`, copying or filling masks as necessary.
pub fn extract_fitted<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    (!obj.is_none())
        .then(|| numeric_vector("fitted", obj))
        .transpose()
}

fn numeric_vector<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    if let Some(a) = plain_f64_vector(obj) {
        return Ok(a);
    }
    let marshal = obj.py().import("susie_rs._marshal")?;
    let (arr, _names): (Bound<'py, PyAny>, Option<Vec<String>>) =
        marshal.call_method1("_vector", (name, obj))?.extract()?;
    let a: PyReadonlyArray1<'py, f64> = arr.extract()?;
    check_aligned(name, a.is_aligned())?;
    Ok(a)
}

fn credible_set_values<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.py()
        .import("susie_rs._marshal")?
        .call_method1("_credible_set_values", (obj,))
}

/// Reads a Python `CredibleSets` object directly into `susie_core::post::CredibleSets`.
pub fn extract_credible_sets(obj: &Bound<'_, PyAny>) -> PyResult<Option<CredibleSets>> {
    if obj.is_none() {
        return Ok(None);
    }
    let purity_columns: Vec<String> = obj.getattr("purity_columns")?.extract()?;
    let squared = purity_columns.first().is_some_and(|c| c == "min.sq.corr");
    let requested_coverage: f64 = obj.getattr("requested_coverage")?.extract()?;
    let cs_obj = obj.getattr("cs")?;
    if cs_obj.is_none() {
        return Ok(Some(CredibleSets {
            sets: Vec::new(),
            requested_coverage,
            squared,
        }));
    }
    let variables: Vec<_> = cs_obj
        .try_iter()?
        .map(|vars| extract_vec_usize(&vars?))
        .collect::<PyResult<_>>()?;
    let count = variables.len();
    let cs_index = extract_vec_usize(&obj.getattr("cs_index")?)?;
    if cs_index.len() != count {
        return Err(PyValueError::new_err(
            "cs_index must have one entry per credible set",
        ));
    }
    let coverage_obj = obj.getattr("coverage")?;
    let coverage_array = (!coverage_obj.is_none())
        .then(|| {
            if let Some(a) = plain_f64_vector(&coverage_obj) {
                return Ok(a);
            }
            numeric_vector("coverage", &credible_set_values(&coverage_obj)?)
        })
        .transpose()?;
    let coverage = coverage_array
        .as_ref()
        .map(|a| a.as_slice())
        .transpose()?
        .unwrap_or(&[]);
    if coverage.len() != count {
        return Err(PyValueError::new_err(
            "coverage must have one entry per credible set",
        ));
    }
    let purity_obj = obj.getattr("purity")?;
    let purity_rows: Option<Vec<[f64; 3]>> = if purity_obj.is_none() {
        None
    } else {
        let purity_obj = credible_set_values(&purity_obj)?;
        let purity = MatArg::extract_direct("purity", &purity_obj, None)?;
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

/// Reads an attribute that may be missing or `None`.
fn getattr_opt<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match obj.getattr(name) {
        Ok(v) => Ok((!v.is_none()).then_some(v)),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Reads a `model_init` field (`V` or `sigma2`) with the storage mode R would assign it.
fn extract_given_f64s(
    name: &str,
    obj: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<Given<Vec<f64>>>> {
    let Some(value) = obj else {
        return Ok(None);
    };
    if let Some(a) = plain_f64_vector(&value)
        && let Ok(slice) = a.as_slice()
    {
        return Ok(Some(Given {
            value: slice.to_vec(),
            storage: Storage::Double,
        }));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(Given {
            value: vec![value.extract::<f64>()?],
            storage: Storage::Double,
        }));
    }
    let py = value.py();
    let marshal = py.import("susie_rs._marshal")?;
    let unwrapped = marshal.call_method1("_unwrap", (&value,))?.get_item(0)?;
    let storage_str: String = marshal.call_method1("_storage", (&unwrapped,))?.extract()?;
    let storage = storage_of(name, Some(&storage_str))?;
    let values_obj = if storage_str == "other" {
        let np = py.import("numpy")?;
        let arr = np.call_method1("atleast_1d", (&unwrapped,))?;
        let shape = np.call_method1("shape", (&arr,))?;
        np.call_method1("full", (shape, f64::NAN))?
    } else {
        unwrapped
    };
    let floats: Vec<f64> = marshal
        .call_method1("_floats", (name, &values_obj))?
        .extract()?;
    Ok(Some(Given {
        value: floats,
        storage,
    }))
}

fn extract_optional_floats(
    name: &str,
    obj: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(value) = obj else {
        return Ok(None);
    };
    if let Some(a) = plain_f64_vector(&value)
        && let Ok(slice) = a.as_slice()
    {
        return Ok(Some(slice.to_vec()));
    }
    let marshal = value.py().import("susie_rs._marshal")?;
    marshal.call_method1("_floats", (name, &value))?.extract()
}

/// Keys expected on `R_finite_diagnostics["ser_model"]` produced by `susie_rs`.
const SER_MODEL_KEYS: &[&str] = &[
    "alpha",
    "mu",
    "mu2",
    "lbf",
    "lbf_variable",
    "V",
    "KL",
    "sigma2",
    "pi",
    "names",
    "null_index",
    "null_index_is_integer",
    "z",
    "sets",
    "variable_names",
];

fn extract_row_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f64>>()
        && a.is_aligned()
    {
        let view = a.as_array();
        if let Some(slice) = view.reversed_axes().to_slice() {
            return Ok(slice.to_vec());
        }
        let mut out = Vec::with_capacity(view.len());
        for j in 0..view.ncols() {
            for i in 0..view.nrows() {
                out.push(view[[i, j]]);
            }
        }
        return Ok(out);
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>()
        && a.is_aligned()
        && let Ok(slice) = a.as_slice()
    {
        return Ok(slice.to_vec());
    }
    let np = obj.py().import("numpy")?;
    let float64 = np.getattr("float64")?;
    let arr = np.call_method1("asarray", (obj, float64))?;
    let kwargs = PyDict::new(obj.py());
    kwargs.set_item("order", "F")?;
    let flat = arr.call_method("ravel", (), Some(&kwargs))?;
    flat.call_method0("tolist")?.extract()
}

fn extract_carried_ser_model(obj: &Bound<'_, PyAny>) -> PyResult<SerModel> {
    let invalid = || {
        PyTypeError::new_err(
            "R_finite_diagnostics['ser_model'] must be the ser_model of a fit susie_rs returned",
        )
    };
    let Ok(map) = obj.cast::<PyMapping>() else {
        return Err(invalid());
    };
    for &key in SER_MODEL_KEYS {
        if !map.contains(key)? {
            return Err(invalid());
        }
    }
    let sets_obj = map.get_item("sets")?;
    if !sets_obj.is_none() && !is_credible_sets(&sets_obj)? {
        return Err(invalid());
    }

    let names_obj = map.get_item("names")?;
    let names_map = names_obj.cast::<PyMapping>().map_err(|_| invalid())?;
    let vec_names = |field: &str| -> PyResult<Option<Vec<String>>> {
        if !names_map.contains(field)? {
            return Ok(None);
        }
        let v = names_map.get_item(field)?;
        if v.is_none() {
            Ok(None)
        } else {
            Ok(Some(v.extract()?))
        }
    };

    let null_index = extract_null_index(&map.get_item("null_index")?)?;
    let null_index_is_integer: bool = map.get_item("null_index_is_integer")?.extract()?;
    let r_null = match null_index {
        None => 0.0,
        Some(n) => (n + 1) as f64,
    };
    let variable_names_obj = map.get_item("variable_names")?;
    let variable_names: Option<Vec<String>> = if variable_names_obj.is_none() {
        None
    } else {
        Some(variable_names_obj.extract()?)
    };

    Ok(SerModel {
        alpha: extract_row_f64(&map.get_item("alpha")?)?,
        mu: extract_row_f64(&map.get_item("mu")?)?,
        mu2: extract_row_f64(&map.get_item("mu2")?)?,
        lbf: map.get_item("lbf")?.extract()?,
        lbf_variable: extract_row_f64(&map.get_item("lbf_variable")?)?,
        v: map.get_item("V")?.extract()?,
        kl: map.get_item("KL")?.extract()?,
        sigma2: map.get_item("sigma2")?.extract()?,
        pi: Vector {
            data: Cow::Owned(extract_row_f64(&map.get_item("pi")?)?),
            names: vec_names("pi")?,
        },
        null_index: if null_index_is_integer {
            RNum::Int(r_null as i32)
        } else {
            RNum::Dbl(r_null)
        },
        z: Vector {
            data: Cow::Owned(extract_row_f64(&map.get_item("z")?)?),
            names: vec_names("z")?,
        },
        sets: extract_credible_sets(&sets_obj)?,
        variable_names,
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

/// Extracts `model_init` / `s_init` directly from a `SusieFit`, `SusieInit`, or compatible object.
pub fn extract_model_init(name: &str, obj: &Bound<'_, PyAny>) -> Result<ModelInit, Fail> {
    let (Some(alpha), Some(mu), Some(mu2)) = (
        getattr_opt(obj, "alpha")?,
        getattr_opt(obj, "mu")?,
        getattr_opt(obj, "mu2")?,
    ) else {
        let ty = obj.get_type().qualname()?;
        return Err(PyTypeError::new_err(format!(
            "{name} must be a SusieFit, a SusieInit or the result of susie_init_coef(), got {ty}"
        ))
        .into());
    };
    let read_mat = |field: &str, val: &Bound<'_, PyAny>| -> Result<Mat, Fail> {
        let full = format!("{name}.{field}");
        let arg = MatArg::extract_direct(&full, val, None)?;
        let (m, _) = arg.view().matrix(false)?;
        Ok(Mat::from_vec(m.nrow(), m.ncol(), m.data().to_vec()).expect("the matrix's own shape"))
    };
    let v = extract_given_f64s(&format!("{name}.V"), getattr_opt(obj, "V")?)?;
    let sigma2 = extract_given_f64s(&format!("{name}.sigma2"), getattr_opt(obj, "sigma2")?)?;
    let pi = extract_optional_floats(&format!("{name}.pi"), getattr_opt(obj, "pi")?)?;

    let (mut ser_model, mut mismatch_init) = (None, None);
    if let Some(diag_obj) = getattr_opt(obj, "R_finite_diagnostics")?
        && let Ok(diag) = diag_obj.cast::<PyMapping>()
    {
        if diag.contains("ser_model")? {
            let ser_obj = diag.get_item("ser_model")?;
            if !ser_obj.is_none() {
                ser_model = Some(extract_carried_ser_model(&ser_obj)?);
            }
        }
        if diag.contains("R_mismatch_init")? {
            let init_obj = diag.get_item("R_mismatch_init")?;
            if !init_obj.is_none() {
                mismatch_init = Some(extract_carried_mismatch_init(&init_obj)?);
            }
        }
    }

    Ok(ModelInit {
        alpha: read_mat("alpha", &alpha)?,
        mu: read_mat("mu", &mu)?,
        mu2: read_mat("mu2", &mu2)?,
        v,
        sigma2,
        pi,
        ser_model,
        mismatch_init,
    })
}
