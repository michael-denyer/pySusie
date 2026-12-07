//! Builds the Python objects and dictionaries a fit returns. Matrices become read-only
//! Fortran-ordered NumPy arrays over the buffers the core filled, without a copy. Every index
//! leaves here 0-based (with `None` for no null column or missing index); nothing here computes.

use numpy::npyffi::NPY_ORDER;
use numpy::{Element, PyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use susie_core::data::{Class, Error, RNum, SlotFamily, SlotPrior, Vector};
use susie_core::fit::mismatch::{BfAttenuation, MismatchFit, Region, SerModel};
use susie_core::fit::slot::{SlotFit, SlotPosterior};
use susie_core::fit::track::Track;
use susie_core::fit::{
    FittedField, MixtureFit, NigFit, PanelFit, SerTrace, SusieFit, UnmappableFit,
};
use susie_core::post::CredibleSets;
use susie_core::rmath::mat::Mat;

use crate::bridge::Run;

fn freeze<'py, T: Element, D: numpy::ndarray::Dimension>(
    arr: Bound<'py, PyArray<T, D>>,
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    arr.getattr("flags")?.setattr("writeable", false)?;
    Ok(arr)
}

fn from_r_i32(number: i32) -> Option<usize> {
    usize::try_from(number).ok()?.checked_sub(1)
}

fn from_r_opt_i32(number: Option<i32>) -> Option<usize> {
    number.and_then(from_r_i32)
}

fn from_r_f64(number: f64) -> Option<usize> {
    if !number.is_finite() {
        return None;
    }
    (number as usize).checked_sub(1)
}

pub fn array<'py>(py: Python<'py>, data: Vec<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    freeze(PyArray1::from_vec(py, data))
}

fn i64_array<'py>(py: Python<'py>, data: Vec<i64>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    freeze(PyArray1::from_vec(py, data))
}

pub fn matrix<'py>(py: Python<'py>, m: Mat) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = [m.nrow(), m.ncol()];
    let arr = PyArray1::from_vec(py, m.into_vec())
        .reshape_with_order(shape, NPY_ORDER::NPY_FORTRANORDER)?;
    freeze(arr)
}

fn row_matrix<'py>(py: Python<'py>, data: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let len = data.len();
    let arr =
        PyArray1::from_vec(py, data).reshape_with_order([1, len], NPY_ORDER::NPY_FORTRANORDER)?;
    freeze(arr)
}

/// A frozen 1-D float array paired with optional R element names.
type NamedArray<'py> = (Bound<'py, PyArray1<f64>>, Option<Vec<String>>);

/// A vector and its `names`.
fn named<'py>(py: Python<'py>, v: Vector<'static>) -> PyResult<NamedArray<'py>> {
    Ok((array(py, v.data.into_owned())?, v.names))
}

/// Builds Python's `susie_rs._types.CredibleSets` directly with read-only NumPy arrays.
pub fn credible_sets<'py>(py: Python<'py>, sets: CredibleSets) -> PyResult<Bound<'py, PyAny>> {
    let cls = py.import("susie_rs._types")?.getattr("CredibleSets")?;
    let kind = if sets.squared { "sq" } else { "abs" };
    let columns = (
        format!("min.{kind}.corr"),
        format!("mean.{kind}.corr"),
        format!("median.{kind}.corr"),
    );
    if sets.sets.is_empty() {
        return cls.call1((
            py.None(),
            py.None(),
            py.None(),
            py.None(),
            sets.requested_coverage,
            columns,
        ));
    }
    let k = sets.sets.len();
    let has_purity = sets.sets[0].purity.is_some();
    let mut cs_arrays = Vec::with_capacity(k);
    let mut cs_index = Vec::with_capacity(k);
    let mut coverage = Vec::with_capacity(k);
    for set in &sets.sets {
        let vars: Vec<i64> = set.variables.iter().map(|&v| v as i64).collect();
        cs_arrays.push(i64_array(py, vars)?);
        cs_index.push(set.effect as i64);
        coverage.push(set.coverage);
    }
    let cs_tuple = PyTuple::new(py, cs_arrays)?;
    let purity = if has_purity {
        let mut col_major = Vec::with_capacity(k * 3);
        for c in 0..3 {
            for set in &sets.sets {
                col_major.push(set.purity.expect("every set carries purity")[c]);
            }
        }
        let m = Mat::from_vec(k, 3, col_major).expect("k by 3 purity matrix");
        Some(matrix(py, m)?)
    } else {
        None
    };
    cls.call1((
        cs_tuple,
        purity,
        i64_array(py, cs_index)?,
        array(py, coverage)?,
        sets.requested_coverage,
        columns,
    ))
}

/// One data frame of `fit$trace`, as a dictionary of columns in R's order.
macro_rules! columns {
    ($py:expr, $rows:expr, { $($name:literal => $field:expr),+ $(,)? }) => {{
        let d = PyDict::new($py);
        $( d.set_item($name, $rows.iter().map($field).collect::<Vec<_>>())?; )+
        d
    }};
}

fn track_dict<'py>(py: Python<'py>, t: Track) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "alpha",
        columns!(py, t.alpha, {
            "iteration" => |r| r.iteration,
            "effect" => |r| from_r_i32(r.effect),
            "variable" => |r| from_r_i32(r.variable),
            "variable_name" => |r| r.variable_name.clone(),
            "alpha" => |r| r.alpha,
        }),
    )?;
    // A fit with a slot prior tracks each effect's slot weight in one more column.
    let slot_weights: Option<Vec<f64>> = t.effect.iter().map(|r| r.slot_weight).collect();
    // A SuSiE-inf fit tracks tau2 on the first effect's row, NA on the others.
    let tau2: Option<Vec<f64>> = t.effect.iter().map(|r| r.tau2).collect();
    let effect = columns!(py, t.effect, {
            "iteration" => |r| r.iteration,
            "effect" => |r| from_r_i32(r.effect),
            "V" => |r| r.v,
            "sigma2" => |r| r.sigma2,
            "lambda_bias" => |r| r.lambda_bias,
            "effect_lbf" => |r| r.effect_lbf,
            "top_variable" => |r| from_r_i32(r.top_variable),
            "top_variable_name" => |r| r.top_variable_name.clone(),
            "top_alpha" => |r| r.top_alpha,
            "top_lbf" => |r| r.top_lbf,
            "max_lbf_variable" => |r| r.max_lbf_variable,
            "kept_effect" => |r| r.kept_effect,
            "n_alpha_above_background" => |r| r.n_alpha_above_background,
            "alpha_mass_above_background" => |r| r.alpha_mass_above_background,
    });
    if let Some(weights) = slot_weights.filter(|w| !w.is_empty()) {
        effect.set_item("slot_weight", weights)?;
    }
    if let Some(tau2) = tau2.filter(|t| !t.is_empty()) {
        effect.set_item("tau2", tau2)?;
    }
    d.set_item("effect", effect)?;
    d.set_item(
        "iteration",
        columns!(py, t.iteration, {
            "iteration" => |r| r.iteration,
            "sigma2" => |r| r.sigma2,
            "lambda_bias" => |r| r.lambda_bias,
            "max_alpha" => |r| r.max_alpha,
            "n_effects_kept" => |r| r.n_effects_kept,
            "n_effects_alpha_gt_half" => |r| r.n_effects_alpha_gt_half,
            "max_pip" => |r| r.max_pip,
            "n_pip_gt_0.1" => |r| r.n_pip_gt_0_1,
            "n_alpha_entries" => |r| r.n_alpha_entries,
        }),
    )?;
    let diagnosis = match t.diagnosis {
        None => None,
        Some(g) => {
            let iteration = match g.iteration {
                None => None,
                Some(rows) => Some(columns!(py, rows, {
                    "iteration" => |r| r.iteration,
                    "lambda_bias" => |r| r.lambda_bias,
                    "B_effective" => |r| r.b_effective,
                    "B" => |r| r.b,
                    "sigma2" => |r| r.sigma2,
                    "mean_r2" => |r| r.mean_r2,
                    "median_r2" => |r| r.median_r2,
                    "max_r2" => |r| r.max_r2,
                    "mean_s" => |r| r.mean_s,
                    "median_s" => |r| r.median_s,
                    "max_s" => |r| r.max_s,
                    "cor_r2_s" => |r| r.cor_r2_s,
                    "Q_art" => |r| r.q_art,
                    "artifact_flag" => |r| r.artifact_flag,
                    "low_eigen_count" => |r| r.low_eigen_count,
                })),
            };
            let last = pydict!(py, {
                "lambda_bias" => g.last.lambda_bias,
                "B_effective" => g.last.b_effective,
                "B" => g.last.b,
                "Q_art" => g.last.q_art,
                "artifact_flag" => g.last.artifact_flag,
                "R_sensitivity_flag" => g.last.r_sensitivity_flag,
                "R_reliability_flag" => g.last.r_reliability_flag,
                "low_eigen_count" => g.last.low_eigen_count,
            })?;
            Some(pydict!(py, {
                "iteration" => iteration,
                "final" => last,
            })?)
        }
    };
    d.set_item("diagnosis", diagnosis)?;
    let cs_sensitivity = t.cs_sensitivity.map(|rows| -> PyResult<_> {
        Ok(columns!(py, rows, {
            "cs" => |r| r.cs.clone(),
            "effect" => |r| from_r_i32(r.effect),
            "cs_size" => |r| r.cs_size,
            "cs_max_bf_attenuation" => |r| r.cs_max_bf_attenuation,
            "cs_weighted_bf_attenuation" => |r| r.cs_weighted_bf_attenuation,
            "cs_sensitivity_label" => |r| r.cs_sensitivity_label.clone(),
            "is_sensitive" => |r| r.is_sensitive,
            "threshold" => |r| r.threshold,
            "top_sensitive_variable" => |r| from_r_opt_i32(r.top_sensitive_variable),
            "top_sensitive_variable_name" => |r| r.top_sensitive_variable_name.clone(),
            "top_sensitive_variable_attenuation" => |r| r.top_sensitive_variable_attenuation,
        }))
    });
    d.set_item("cs_sensitivity", cs_sensitivity.transpose()?)?;
    let meta = pydict!(py, {
        "p" => t.meta.p,
        "L" => t.meta.l,
        "niter" => t.meta.niter,
        "min_max_alpha" => t.meta.min_max_alpha,
        "min_alpha" => t.meta.min_alpha,
        "variable_names" => t.meta.variable_names,
    })?;
    d.set_item("meta", meta)?;
    Ok(d)
}

/// What a slot prior adds to a fit: the slot weights, their sum, and the family's parameters.
fn slot_dict<'py>(py: Python<'py>, slot: SlotFit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("slot_weights", array(py, slot.weights)?)?;
    d.set_item("C_hat", slot.c_hat_total)?;
    match slot.posterior {
        SlotPosterior::BetaBinom { a_beta, b_beta } => {
            d.set_item("a_beta", a_beta)?;
            d.set_item("b_beta", b_beta)?;
        }
        SlotPosterior::Poisson { a_g, b_g } => {
            d.set_item("a_g", a_g)?;
            d.set_item("b_g", b_g)?;
        }
    }
    Ok(d)
}

/// A slot prior's fields as R's object holds them, or the constructor's error.
pub fn slot_prior_dict<'py>(
    py: Python<'py>,
    result: Result<SlotPrior, Error>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = result_status(py, &result)?;
    if let Ok(prior) = result {
        match prior.family {
            SlotFamily::BetaBinom {
                a_beta,
                b_beta,
                ab_was_default,
            } => {
                d.set_item("a_beta", a_beta)?;
                d.set_item("b_beta", b_beta)?;
                d.set_item("ab_was_default", ab_was_default)?;
            }
            SlotFamily::Poisson {
                c,
                nu,
                nu_was_default,
                update_schedule,
            } => {
                d.set_item("C", c)?;
                d.set_item("nu", nu)?;
                d.set_item("nu_was_default", nu_was_default)?;
                d.set_item("update_schedule", update_schedule.r_str())?;
            }
        }
    }
    Ok(d)
}

/// Every kind a fit's `r_fields` can name, so the Python parity writer can show it encodes each.
#[cfg(feature = "parity-harness")]
#[pyfunction]
pub fn r_kinds() -> Vec<&'static str> {
    use susie_core::fit::Kind;
    Kind::ALL.map(Kind::name).to_vec()
}

fn fit_dict<'py>(
    py: Python<'py>,
    fit: SusieFit,
    capture_raw: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    // Parity-only field layout: skip on production fits so we never allocate r_fields.
    if capture_raw {
        let r_fields: Vec<(&str, &str)> = fit
            .r_fields()
            .iter()
            .map(|f| (f.name, f.value.kind().name()))
            .collect();
        d.set_item("r_fields", r_fields)?;
    }
    // Every field by name, so a field the core adds fails to compile until it is mapped here.
    let SusieFit {
        alpha,
        mu,
        mu2,
        v,
        kl,
        lbf,
        lbf_variable,
        sigma2,
        pi,
        null_index,
        fitted_field,
        converged,
        lbf_grid,
        slot,
        convergence_reason,
        elbo,
        niter,
        x_column_scale_factors,
        intercept,
        fitted,
        sets,
        pip,
        z,
        z_is_column,
        variable_names,
        trace,
        mismatch,
        nig,
        unmappable,
        mixture,
        panels,
        ser,
    } = fit;
    d.set_item("alpha", matrix(py, alpha)?)?;
    d.set_item("mu", matrix(py, mu)?)?;
    d.set_item("mu2", matrix(py, mu2)?)?;
    d.set_item("V", array(py, v)?)?;
    d.set_item("KL", array(py, kl)?)?;
    d.set_item("lbf", array(py, lbf)?)?;
    d.set_item("lbf_variable", matrix(py, lbf_variable)?)?;
    d.set_item("sigma2", sigma2)?;
    d.set_item("pi", named(py, pi)?)?;
    let (rv, yy_residual) = match nig {
        Some(NigFit { rv, yy_residual }) => (Some(rv), yy_residual),
        None => (None, None),
    };
    d.set_item("rv", rv.map(|rv| array(py, rv)).transpose()?)?;
    d.set_item("yy_residual", yy_residual)?;
    // SuSiE-inf: tau2 and theta, and on individual data omega_var and XtOmegay. SuSiE-ash: tau2,
    // theta and ash_pi.
    for key in ["omega_var", "XtOmegay", "tau2", "theta", "ash_pi"] {
        d.set_item(key, py.None())?;
    }
    match unmappable {
        UnmappableFit::Inf(inf) => {
            d.set_item(
                "omega_var",
                inf.omega_var.map(|v| array(py, v)).transpose()?,
            )?;
            d.set_item(
                "XtOmegay",
                inf.xt_omega_y.map(|v| array(py, v)).transpose()?,
            )?;
            d.set_item("tau2", inf.tau2)?;
            d.set_item("theta", array(py, inf.theta)?)?;
        }
        UnmappableFit::Ash(ash) => {
            d.set_item("tau2", ash.tau2)?;
            d.set_item("theta", array(py, ash.theta)?)?;
            d.set_item("ash_pi", array(py, ash.pi)?)?;
        }
        UnmappableFit::None => {}
    }
    // 0-based null column index (`None` without a null column).
    d.set_item("null_index", from_r_f64(null_index.value()))?;
    match fitted_field {
        FittedField::Xr(v) => d.set_item("Xr", array(py, v)?)?,
        FittedField::XtXr(v) => d.set_item("XtXr", array(py, v)?)?,
        FittedField::None => {}
    }
    d.set_item("converged", converged)?;
    let lbf_grid = lbf_grid
        .map(|grids| {
            grids
                .into_iter()
                .map(|g| matrix(py, g))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    d.set_item("lbf_grid", lbf_grid)?;
    d.set_item("slot", slot.map(|s| slot_dict(py, s)).transpose()?)?;
    d.set_item("convergence_reason", convergence_reason)?;
    d.set_item("elbo", array(py, elbo)?)?;
    d.set_item("niter", niter)?;
    d.set_item(
        "X_column_scale_factors",
        x_column_scale_factors.map(|v| named(py, v)).transpose()?,
    )?;
    d.set_item("intercept", intercept)?;
    d.set_item("fitted", fitted.map(|v| named(py, v)).transpose()?)?;
    d.set_item("sets", sets.map(|s| credible_sets(py, s)).transpose()?)?;
    d.set_item("pip", named(py, pip)?)?;
    // R returns a p by 1 matrix when `y` was a one-column matrix.
    match z {
        Some(z) if z_is_column => {
            let column = Mat::from_vec(z.len(), 1, z.data.into_owned()).expect("p by 1");
            d.set_item("z", (matrix(py, column)?, Option::<Vec<String>>::None))?;
        }
        z => d.set_item("z", z.map(|z| named(py, z)).transpose()?)?,
    }
    d.set_item("variable_names", variable_names)?;
    d.set_item("trace", trace.map(|t| track_dict(py, t)).transpose()?)?;
    d.set_item(
        "mismatch",
        mismatch.map(|m| mismatch_dict(py, m)).transpose()?,
    )?;
    d.set_item("mixture", mixture.map(|m| mixture_dict(py, m)).transpose()?)?;
    d.set_item(
        "panels",
        panels
            .map(|p| panels_dict(py, p, capture_raw))
            .transpose()?,
    )?;
    d.set_item("null_weight", ser.as_ref().and_then(|s| s.null_weight))?;
    d.set_item(
        "pve_adjustment",
        ser.and_then(|s| s.pve_adjustment)
            .map(|v| named(py, v))
            .transpose()?,
    )?;
    Ok(d)
}

/// What the data of a list of one panel leaves on the model. The weight fields belong to the
/// joint fit of two panels or more, which no Python call returns.
fn mixture_dict<'py>(py: Python<'py>, m: MixtureFit) -> PyResult<Bound<'py, PyDict>> {
    pydict!(py, {
        "Z" => matrix(py, m.z)?,
        "zbar" => array(py, m.zbar)?,
        "diag_postb2" => array(py, m.diag_postb2)?,
    })
}

/// The weights and single-panel fits a fit to a list of panels ends with.
fn panels_dict<'py>(
    py: Python<'py>,
    p: PanelFit,
    capture_raw: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let fits = p
        .single_panel_fits
        .into_iter()
        .map(|f| f.map(|f| fit_dict(py, f, capture_raw)).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    pydict!(py, {
        "omega_weights" => p.omega_weights.map(|w| array(py, w)).transpose()?,
        "single_panel_fits" => fits,
    })
}

fn region_dict<'py>(py: Python<'py>, r: &Region) -> PyResult<Bound<'py, PyDict>> {
    pydict!(py, {
        "R_mismatch_method" => r.method.r_str(),
        "Q_art" => r.q_art,
        "artifact_evaluable" => r.artifact_evaluable,
        "artifact_flag" => r.artifact_flag,
        "low_eigen_count" => r.low_eigen_count,
        "low_eigen_fraction" => r.low_eigen_fraction,
        "eig_delta" => r.eig_delta,
        "mode_label" => r.mode_label(),
    })
}

fn ser_model_dict<'py>(py: Python<'py>, s: SerModel) -> PyResult<Bound<'py, PyDict>> {
    let (pi, pi_names) = named(py, s.pi)?;
    let (z, z_names) = named(py, s.z)?;
    let names = PyDict::new(py);
    if let Some(labels) = pi_names {
        names.set_item("pi", PyTuple::new(py, labels)?)?;
    }
    if let Some(labels) = z_names {
        names.set_item("z", PyTuple::new(py, labels)?)?;
    }
    let variable_names = s
        .variable_names
        .map(|vn| PyTuple::new(py, vn))
        .transpose()?;
    // as.vector(ser$alpha[1, ]): the null column stays, as R's list has no null_weight.
    let pip = array(py, s.alpha.clone())?;
    pydict!(py, {
        "alpha" => row_matrix(py, s.alpha)?,
        "mu" => row_matrix(py, s.mu)?,
        "mu2" => row_matrix(py, s.mu2)?,
        "lbf" => s.lbf,
        "lbf_variable" => row_matrix(py, s.lbf_variable)?,
        "V" => s.v,
        "KL" => s.kl,
        "sigma2" => s.sigma2,
        "pi" => pi,
        "null_index" => from_r_f64(s.null_index.value()),
        "niter" => 1,
        "converged" => py.None(),
        "pip" => pip,
        "z" => z,
        "sets" => s.sets.map(|s| credible_sets(py, s)).transpose()?,
        "variable_names" => variable_names,
        "names" => names,
        "null_index_is_integer" => matches!(s.null_index, RNum::Int(_)),
    })
}

fn attenuation_dict<'py>(py: Python<'py>, b: BfAttenuation) -> PyResult<Bound<'py, PyDict>> {
    let variant_component: Vec<Option<usize>> = b
        .variant_component
        .into_iter()
        .map(from_r_opt_i32)
        .collect();
    let cs_top_variable: Vec<Option<usize>> =
        b.cs_top_variable.into_iter().map(from_r_opt_i32).collect();
    pydict!(py, {
        "variant_max" => array(py, b.variant_max)?,
        "variant_component" => variant_component,
        "variant_label" => b.variant_label,
        "cs_max" => array(py, b.cs_max)?,
        "cs_weighted" => array(py, b.cs_weighted)?,
        "cs_label" => b.cs_label,
        "cs_top_variable" => cs_top_variable,
        "cs_top_attenuation" => array(py, b.cs_top_attenuation)?,
        "threshold" => b.threshold,
        "flag" => b.flag,
    })
}

/// What `R_finite` and `R_mismatch` add to a fit, with R's 1-based effect and variable numbers.
fn mismatch_dict<'py>(py: Python<'py>, m: MismatchFit) -> PyResult<Bound<'py, PyDict>> {
    let init_carried = m.init.as_ref().is_some_and(|i| i.carried);
    let init = match &m.init {
        None => None,
        Some(i) => {
            let i = &i.record;
            Some(pydict!(py, {
                "ld_coherence" => i.ld_coherence,
                "lambda_bias" => i.lambda_bias,
                "Q_art" => i.q_art,
                "artifact_flag" => i.artifact_flag,
            })?)
        }
    };
    let trace = match m.trace {
        None => None,
        Some(rows) => {
            let list = PyList::empty(py);
            for r in rows {
                list.append(pydict!(py, {
                    "sweep" => r.sweep,
                    "phase" => if r.init_ser { "init_ser" } else { "sweep" },
                    "lambda_bias" => r.lambda_bias,
                    "B_corrected" => r.b_corrected,
                    "sigma2" => r.sigma2,
                    "n_effects" => r.n_effects,
                    "n_nonzero_lbf" => r.n_nonzero_lbf,
                    "mean_r2" => r.mean_r2,
                    "median_r2" => r.median_r2,
                    "max_r2" => r.max_r2,
                    "mean_s" => r.mean_s,
                    "median_s" => r.median_s,
                    "max_s" => r.max_s,
                    "cor_r2_s" => r.cor_r2_s,
                    "Q_art" => r.q_art,
                    "artifact_flag" => r.artifact_flag,
                    "low_eigen_count" => r.low_eigen_count,
                })?)?;
            }
            Some(list)
        }
    };
    pydict!(py, {
        "R_mismatch" => m.mode.r_str(),
        "R_finite_B" => m.b.value(),
        "B_is_integer" => matches!(m.b, RNum::Int(_)),
        "lambda_bias" => m.lambda.map(|l| l.lambda_bias),
        "B_corrected" => m.lambda.map(|l| l.b_corrected),
        "region" => m.region.as_ref().map(|r| region_dict(py, r)).transpose()?,
        "init" => init,
        "init_carried" => init_carried,
        "trace" => trace,
        "p" => m.base.p,
        "R_frob_sq_debiased" => m.base.r_frob_sq_debiased,
        "effective_rank" => m.base.effective_rank,
        "r_over_B" => m.base.r_over_b,
        "Rhat_diag_deviation" => (array(py, m.base.rhat_diag_deviation)?, m.base_names),
        "per_variable_penalty" => m.per_variable_penalty.map(|v| array(py, v)).transpose()?,
        "ser_model" => m.ser_model.map(|s| ser_model_dict(py, s)).transpose()?,
        "bf_attenuation" => m.bf_attenuation.map(|b| attenuation_dict(py, b)).transpose()?,
        "set_names" => m.set_names,
        "R_reliability_flag" => m.r_reliability_flag,
        "SER_fallback" => m.ser_fallback,
    })
}

/// The state after one `single_effect_update()`, as `(iter, l, alpha, mu, mu2, V, lbf, KL,
/// sigma2)` with R's 1-based `iter` and `l`.
fn ser_trace<'py>(py: Python<'py>, trace: Vec<SerTrace>) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for t in trace {
        list.append((
            t.iter,
            t.l,
            array(py, t.alpha)?,
            array(py, t.mu)?,
            array(py, t.mu2)?,
            t.v,
            t.lbf,
            t.kl,
            t.sigma2,
        ))?;
    }
    Ok(list)
}

/// A dictionary that holds only how the call ended.
pub fn status_dict<'py>(
    py: Python<'py>,
    status: &str,
    error: &str,
) -> PyResult<Bound<'py, PyDict>> {
    pydict!(py, {
        "status" => status,
        "error" => error,
        "messages" => PyList::empty(py),
    })
}

/// The messages of a call, in the order R raises them, as `(class, text)`.
pub fn message_list(messages: Vec<susie_core::data::Message>) -> Vec<(&'static str, String)> {
    messages
        .into_iter()
        .map(|m| {
            let class = match m.class {
                Class::Message => "message",
                Class::Warning => "warning",
            };
            (class, m.text)
        })
        .collect()
}

/// The status dictionary of a result: `ok`, or the kind of its error with the error's text.
pub(crate) fn result_status<'py, T>(
    py: Python<'py>,
    result: &Result<T, Error>,
) -> PyResult<Bound<'py, PyDict>> {
    match result {
        Ok(_) => status_dict(py, "ok", ""),
        Err(e @ Error::Stop(_)) => status_dict(py, "stop", &e.to_string()),
        Err(e @ Error::Invalid(_)) => status_dict(py, "invalid", &e.to_string()),
        Err(e @ Error::Unsupported(_)) => status_dict(py, "unsupported", &e.to_string()),
    }
}

/// The dictionary of a call that ran: its status, the messages in the order R raises them as
/// `(class, text)`, how each matrix argument was read and, for a fit, its fields.
pub fn run_dict<'py>(py: Python<'py>, run: Run) -> PyResult<Bound<'py, PyDict>> {
    let d = result_status(py, &run.result)?;
    d.set_item("messages", message_list(run.messages))?;
    let handled = PyDict::new(py);
    for (name, how) in run.handled {
        handled.set_item(name, how.as_str())?;
    }
    d.set_item("handled", handled)?;
    if let Ok(fit) = run.result {
        d.set_item("fit", fit_dict(py, fit, run.capture_raw)?)?;
        if run.capture_raw {
            d.set_item("ser_trace", ser_trace(py, run.trace)?)?;
            d.set_item("seed_after", run.seed_after)?;
        }
    }
    Ok(d)
}

#[cfg(test)]
mod index_tests {
    use super::{from_r_f64, from_r_i32};

    #[test]
    fn r_indices_must_reach_the_first_column() {
        for missing in [0.0, -0.0, 0.5, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(from_r_f64(missing), None);
        }
        for missing in [0, -1, i32::MIN] {
            assert_eq!(from_r_i32(missing), None);
        }
        assert_eq!(from_r_f64(1.0), Some(0));
        assert_eq!(from_r_i32(2), Some(1));
    }
}
