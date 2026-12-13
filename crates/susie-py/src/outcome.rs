//! `susie_post_outcome_configuration`, its summary and the text its print writes.
//!
//! Python passes the fields of each fit the analysis reads. Each call returns a dictionary with
//! the call's `status`, `error` and `messages`, as the diagnostics do, and its value under
//! `value`. Indices count from 0 on both sides.

use std::sync::Arc;

use numpy::IntoPyArray;
use numpy::ndarray::{Array2, ShapeBuilder};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use susie_core::data::Message;
use susie_core::post::outcome::summary::{Color, OutcomeSummary, SummaryArgs};
use susie_core::post::outcome::{
    ColocRow, Element, Method, OutcomeArgs, OutcomeConfiguration, OutcomeTables, RArg, SusiexTuple,
    TraitFit, susie_post_outcome_configuration,
};

use crate::bridge::outcome;
use crate::fit_io::{extract_vec_usize, is_susie_fit};
use crate::input::{MatArg, MatView, rarg};
use crate::output;

fn arg(args: &Bound<'_, PyDict>, name: &str, default: RArg) -> PyResult<RArg> {
    match args.get_item(name)? {
        Some(v) => rarg(&v),
        None => Ok(default),
    }
}

/// Opaque Rust handle over [`OutcomeConfiguration`], carried by Python's `OutcomeConfiguration`
/// so `summary()` runs directly on the core value without re-serializing or cloning tables.
#[pyclass(frozen, module = "pysusie._core")]
pub struct OutcomeHandle {
    inner: Arc<OutcomeConfiguration>,
}

/// A coloc row for constructing or pickling an [`OutcomeHandle`].
type ColocRowArg = (usize, usize, usize, usize, String, String, [f64; 5]);
/// A SuSiEx tuple for pickling an [`OutcomeHandle`].
type SusiexTupleArg = (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>);

#[pymethods]
impl OutcomeHandle {
    pub fn configuration<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        configuration_dict(py, Arc::clone(&self.inner))
    }

    pub fn __copy__(&self) -> OutcomeHandle {
        OutcomeHandle {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> OutcomeHandle {
        OutcomeHandle {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let restore = py
            .import("pysusie._core")?
            .getattr("_unpickle_outcome_handle")?;
        let x = &*self.inner;
        let payload = match &x.tables {
            OutcomeTables::Susiex(tuples) => {
                let items: Vec<SusiexTupleArg> = tuples
                    .iter()
                    .map(|t| {
                        (
                            t.cs_indices.clone(),
                            t.logbf_trait.clone(),
                            t.config_prob.clone(),
                            t.marginal_prob.clone(),
                            t.active.clone(),
                        )
                    })
                    .collect();
                items.into_pyobject(py)?.into_any()
            }
            OutcomeTables::Coloc(rows) => {
                let items: Vec<ColocRowArg> = rows
                    .iter()
                    .map(|r| {
                        (
                            r.trait1,
                            r.trait2,
                            r.l1,
                            r.l2,
                            r.hit1.clone(),
                            r.hit2.clone(),
                            r.pp,
                        )
                    })
                    .collect();
                items.into_pyobject(py)?.into_any()
            }
        };
        let state = (
            x.trait_names.clone(),
            x.prob_thresh,
            x.single_effect_lfsr_cutoff,
            x.method.r_str(),
            payload,
        );
        (restore, (state,)).into_pyobject(py)
    }

    /// `summary(object, ...)` and both renderings of its print, without and with colour.
    pub fn summary<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = SummaryArgs::default();
        let args = SummaryArgs {
            prob_thresh: arg(args, "prob_thresh", d.prob_thresh)?,
            ambiguous_lower: arg(args, "ambiguous_lower", d.ambiguous_lower)?,
            signal_only: arg(args, "signal_only", d.signal_only)?,
            color: arg(args, "color", d.color)?,
        };
        let x = Arc::clone(&self.inner);
        outcome(
            py,
            move |_: &mut Vec<Message>| susie_core::post::outcome::summary::summary(&x, &args),
            |d, s: OutcomeSummary| d.set_item("value", summary_dict(py, &s)?),
        )
    }
}

/// Restores a pickled [`OutcomeHandle`].
#[pyfunction]
pub fn _unpickle_outcome_handle(
    state: (Vec<String>, f64, f64, String, Bound<'_, PyAny>),
) -> PyResult<OutcomeHandle> {
    let (trait_names, prob_thresh, single_effect_lfsr_cutoff, method, payload) = state;
    let (method, tables) = match method.as_str() {
        "susiex" => {
            let tuples: Vec<SusiexTupleArg> = payload.extract()?;
            let tuples = tuples
                .into_iter()
                .map(
                    |(cs_indices, logbf_trait, config_prob, marginal_prob, active)| SusiexTuple {
                        cs_indices,
                        logbf_trait,
                        config_prob,
                        marginal_prob,
                        active,
                    },
                )
                .collect();
            (Method::Susiex, OutcomeTables::Susiex(tuples))
        }
        "coloc_pairwise" => {
            let rows: Vec<ColocRowArg> = payload.extract()?;
            let rows = rows
                .into_iter()
                .map(|(trait1, trait2, l1, l2, hit1, hit2, pp)| ColocRow {
                    trait1,
                    trait2,
                    l1,
                    l2,
                    hit1,
                    hit2,
                    pp,
                })
                .collect();
            (Method::ColocPairwise, OutcomeTables::Coloc(rows))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown outcome method {other:?}"
            )));
        }
    };
    Ok(OutcomeHandle {
        inner: Arc::new(OutcomeConfiguration {
            trait_names,
            tables,
            prob_thresh,
            single_effect_lfsr_cutoff,
            method,
        }),
    })
}

/// The fields of one fit the analysis reads, borrowed from Python's arrays.
struct FitArgs<'py> {
    alpha: Option<MatArg<'py>>,
    lbf: Option<MatArg<'py>>,
    cs: Option<Vec<usize>>,
}

type InputItem<'py> = (Option<String>, Bound<'py, PyAny>);

/// The views of one fit's `alpha` and `lbf_variable`, with its credible sets' effects.
type FitViews<'a> = (Option<MatView<'a>>, Option<MatView<'a>>, Option<Vec<usize>>);

/// `susie_post_outcome_configuration(input, ...)`. `input` holds `(name, fit)` per element,
/// where `fit` is a `SusieFit` (or any other Python object, which the core treats as a non-fit).
/// `args` holds the remaining arguments by R's names.
#[pyfunction]
#[pyo3(signature = (input, args))]
pub fn outcome_configuration<'py>(
    py: Python<'py>,
    input: Vec<InputItem<'py>>,
    args: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = OutcomeArgs::default();
    let args = OutcomeArgs {
        by: arg(args, "by", d.by)?,
        outcome_names: arg(args, "outcome_names", d.outcome_names)?,
        method: arg(args, "method", d.method)?,
        prob_thresh: arg(args, "prob_thresh", d.prob_thresh)?,
        single_effect_lfsr_cutoff: arg(
            args,
            "single_effect_lfsr_cutoff",
            d.single_effect_lfsr_cutoff,
        )?,
        cs_only: arg(args, "cs_only", d.cs_only)?,
        p1: arg(args, "p1", d.p1)?,
        p2: arg(args, "p2", d.p2)?,
        p12: arg(args, "p12", d.p12)?,
    };
    let mut names = Vec::with_capacity(input.len());
    let mut fits: Vec<Option<FitArgs<'py>>> = Vec::with_capacity(input.len());
    for (name, obj) in input {
        names.push(name);
        if !is_susie_fit(&obj)? {
            fits.push(None);
            continue;
        }
        let var_names_obj = obj.getattr("variable_names")?;
        let var_names: Option<Vec<String>> = if var_names_obj.is_none() {
            None
        } else {
            Some(var_names_obj.extract()?)
        };
        let alpha_obj = obj.getattr("alpha")?;
        let alpha = if alpha_obj.is_none() {
            None
        } else {
            Some(MatArg::extract_direct(
                "alpha",
                &alpha_obj,
                var_names.clone(),
            )?)
        };
        let lbf_obj = obj.getattr("lbf_variable")?;
        let lbf = if lbf_obj.is_none() {
            None
        } else {
            Some(MatArg::extract_direct("lbf_variable", &lbf_obj, var_names)?)
        };
        let sets_obj = obj.getattr("sets")?;
        let cs = if sets_obj.is_none() {
            None
        } else {
            let cs_index_obj = sets_obj.getattr("cs_index")?;
            if cs_index_obj.is_none() {
                None
            } else {
                Some(extract_vec_usize(&cs_index_obj)?)
            }
        };
        fits.push(Some(FitArgs { alpha, lbf, cs }));
    }
    let views: Vec<Option<FitViews<'_>>> = fits
        .iter()
        .map(|f| {
            f.as_ref().map(|f| {
                (
                    f.alpha.as_ref().map(MatArg::view),
                    f.lbf.as_ref().map(MatArg::view),
                    f.cs.clone(),
                )
            })
        })
        .collect();
    outcome(
        py,
        move |log: &mut Vec<Message>| {
            let mut held = Vec::with_capacity(views.len());
            for view in views {
                held.push(match view {
                    None => None,
                    Some((alpha, lbf, cs)) => Some((
                        alpha.map(|a| a.matrix(false).map(|m| m.0)).transpose()?,
                        lbf.map(|l| l.matrix(false).map(|m| m.0)).transpose()?,
                        cs,
                    )),
                });
            }
            let elements: Vec<(Option<String>, Element<'_>)> = names
                .into_iter()
                .zip(&held)
                .map(|(name, fit)| {
                    let element = match fit {
                        None => Element::NotAFit,
                        Some((alpha, lbf, cs)) => Element::Fit(TraitFit {
                            alpha: alpha.as_ref().map(|m| m.view()),
                            lbf_variable: lbf.as_ref().map(|m| m.view()),
                            alpha_names: alpha
                                .as_ref()
                                .and_then(|m| m.colnames())
                                .map(Vec::as_slice),
                            lbf_names: lbf.as_ref().and_then(|m| m.colnames()).map(Vec::as_slice),
                            cs: cs.as_deref(),
                        }),
                    };
                    (name, element)
                })
                .collect();
            with_host!(P => susie_post_outcome_configuration::<P>(&elements, &args, log))
        },
        |d, result: Option<OutcomeConfiguration>| match result {
            None => d.set_item("value", py.None()),
            Some(x) => d.set_item("value", configuration_dict(py, Arc::new(x))?),
        },
    )
}

fn tuple_dict<'py>(py: Python<'py>, t: &SusiexTuple) -> PyResult<Bound<'py, PyDict>> {
    pydict!(py, {
        "cs_indices" => t.cs_indices.clone(),
        "logBF_trait" => output::array(py, t.logbf_trait.clone())?,
        "config_prob" => output::array(py, t.config_prob.clone())?,
        "marginal_prob" => output::array(py, t.marginal_prob.clone())?,
        "active" => t.active.clone(),
    })
}

fn coloc_dict<'py>(py: Python<'py>, rows: &[Option<&ColocRow>]) -> PyResult<Bound<'py, PyDict>> {
    let pp: Vec<f64> = (0..5)
        .flat_map(|h| {
            rows.iter()
                .map(move |r| r.map_or(susie_core::rmath::NA_REAL, |r| r.pp[h]))
        })
        .collect();
    let pp = Array2::from_shape_vec((rows.len(), 5).f(), pp)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    pydict!(py, {
        "trait1" => rows.iter().map(|r| r.map(|r| r.trait1)).collect::<Vec<_>>(),
        "trait2" => rows.iter().map(|r| r.map(|r| r.trait2)).collect::<Vec<_>>(),
        "l1" => rows.iter().map(|r| r.map(|r| r.l1)).collect::<Vec<_>>(),
        "l2" => rows.iter().map(|r| r.map(|r| r.l2)).collect::<Vec<_>>(),
        "hit1" => rows.iter().map(|r| r.map(|r| r.hit1.as_str())).collect::<Vec<_>>(),
        "hit2" => rows.iter().map(|r| r.map(|r| r.hit2.as_str())).collect::<Vec<_>>(),
        "pp" => pp.into_pyarray(py),
    })
}

fn configuration_dict<'py>(
    py: Python<'py>,
    inner: Arc<OutcomeConfiguration>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = &*inner;
    let d = pydict!(py, {
        "trait_names" => x.trait_names.clone(),
        "method" => x.method.r_str(),
        "prob_thresh" => x.prob_thresh,
        "single_effect_lfsr_cutoff" => x.single_effect_lfsr_cutoff,
    })?;
    match &x.tables {
        OutcomeTables::Susiex(tuples) => {
            let list = PyList::empty(py);
            for t in tuples {
                list.append(tuple_dict(py, t)?)?;
            }
            d.set_item("susiex", list)?;
        }
        OutcomeTables::Coloc(rows) => d.set_item(
            "coloc_pairwise",
            coloc_dict(py, &rows.iter().map(Some).collect::<Vec<_>>())?,
        )?,
    }
    d.set_item("handle", Py::new(py, OutcomeHandle { inner })?)?;
    Ok(d)
}

fn summary_dict<'py>(py: Python<'py>, s: &OutcomeSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let (susiex_table, susiex_n_total, susiex_n_kept) = s.susiex_parts();
    let (coloc_rows, coloc_n_total, coloc_n_kept) = s.coloc_parts();
    match susiex_table {
        None => d.set_item("susiex", py.None())?,
        Some(t) => {
            let probs: Vec<Vec<f64>> = (0..t.columns.len())
                .map(|k| t.rows.iter().map(|r| r.probs[k]).collect())
                .collect();
            let table = pydict!(py, {
                "columns" => t.columns.clone(),
                "tuple" => t.rows.iter().map(|r| r.tuple.clone()).collect::<Vec<_>>(),
                "probs" => probs,
                "top_pattern" => t.rows.iter().map(|r| r.top_pattern.clone()).collect::<Vec<_>>(),
                "top_prob" => t.rows.iter().map(|r| r.top_prob).collect::<Vec<_>>(),
            })?;
            d.set_item("susiex", table)?;
        }
    }
    match coloc_rows {
        None => d.set_item("coloc_pairwise", py.None())?,
        Some(v) => {
            let rows: Vec<_> = v.iter().map(|r| r.row.as_ref()).collect();
            let table = coloc_dict(py, &rows)?;
            table.set_item("verdict", v.iter().map(|r| r.verdict).collect::<Vec<_>>())?;
            table.set_item("top_pp", v.iter().map(|r| r.top_pp).collect::<Vec<_>>())?;
            d.set_item("coloc_pairwise", table)?;
        }
    }
    d.set_item("susiex_n_total", susiex_n_total)?;
    d.set_item("susiex_n_kept", susiex_n_kept)?;
    d.set_item("coloc_n_total", coloc_n_total)?;
    d.set_item("coloc_n_kept", coloc_n_kept)?;
    d.set_item("prob_thresh", s.prob_thresh)?;
    d.set_item("ambiguous_lower", s.ambiguous_lower)?;
    d.set_item("signal_only", s.signal_only)?;
    match s.color {
        Color::Auto => d.set_item("color", "auto")?,
        Color::On => d.set_item("color", true)?,
        Color::Off => d.set_item("color", false)?,
    }
    d.set_item("text", s.print(false))?;
    d.set_item("text_color", s.print(true))?;
    Ok(d)
}
