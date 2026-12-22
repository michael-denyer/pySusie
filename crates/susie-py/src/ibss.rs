//! Owned prepared inputs and IBSS working state for the low-level Python API.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::Error;
use susie_core::fit::FitContext;
use susie_core::fit::hooks::{HookCall, HookPhase, HookReply, PriorHooks, default_hook};
use susie_core::fit::phases::{IbssState, PreparedData, PreparedFit};
use susie_core::fit::ser::SerStats;
use susie_core::rmath::blas::with_thread_budget;
use susie_core::rmath::mat::Mat;
use susie_core::rmath::rng::MersenneTwister;

use crate::bridge::{Control, execute, outcome};
use crate::output;

#[pyclass(frozen, module = "pysusie._core")]
pub struct PreparedHandle {
    prepared: Arc<PreparedFit>,
}

#[pymethods]
impl PreparedHandle {
    #[getter]
    fn kind(&self) -> &'static str {
        self.prepared.kind()
    }

    #[getter]
    #[pyo3(name = "L")]
    fn l(&self) -> f64 {
        self.prepared.params().l
    }
}

#[pyclass(frozen, module = "pysusie._core")]
pub struct IbssModel {
    prepared: Arc<PreparedFit>,
    state: IbssState,
    /// Set when `replace` changed alpha or mu, which leaves `state.model.fitted` stale. A prior
    /// hook's replacement never reads the fitted values, so they are computed on first use.
    refitted: Option<OnceLock<Vec<f64>>>,
}

impl IbssModel {
    fn new(prepared: Arc<PreparedFit>, state: IbssState) -> Self {
        Self {
            prepared,
            state,
            refitted: None,
        }
    }

    fn fitted_values(&self) -> &[f64] {
        match &self.refitted {
            #[cfg(oracle_profile)]
            Some(cell) => cell.get_or_init(|| {
                self.prepared
                    .fitted::<susie_core::rmath::profile::Host>(&self.state.model)
            }),
            _ => &self.state.model.fitted,
        }
    }

    fn current_state(&self) -> Cow<'_, IbssState> {
        if self.refitted.is_none() {
            return Cow::Borrowed(&self.state);
        }
        let mut state = self.state.clone();
        state.model.fitted = self.fitted_values().to_vec();
        Cow::Owned(state)
    }
}

#[pymethods]
impl IbssModel {
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        output::matrix(py, self.state.model.alpha.clone())
    }

    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        output::matrix(py, self.state.model.mu.clone())
    }

    #[getter]
    fn mu2<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        output::matrix(py, self.state.model.mu2.clone())
    }

    #[getter]
    #[pyo3(name = "V")]
    fn v<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.state.model.v.clone())
    }

    #[getter]
    #[pyo3(name = "KL")]
    fn kl<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.state.model.kl.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.state.model.sigma2
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.fitted_values().to_vec())
    }

    #[getter]
    fn pi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.state.model.pi.data.to_vec())
    }

    /// Return a copy with replacements for the model fields that a scalar prior hook can change.
    #[pyo3(signature = (*, alpha=None, mu=None, mu2=None, V=None, KL=None, pi=None))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn replace(
        &self,
        alpha: Option<PyReadonlyArray2<'_, f64>>,
        mu: Option<PyReadonlyArray2<'_, f64>>,
        mu2: Option<PyReadonlyArray2<'_, f64>>,
        V: Option<Vec<f64>>,
        KL: Option<Vec<f64>>,
        pi: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let mut state = self.state.clone();
        let model = &mut state.model;
        let alpha_changed = replace_matrix(&mut model.alpha, alpha, "alpha")?;
        let mu_changed = replace_matrix(&mut model.mu, mu, "mu")?;
        replace_matrix(&mut model.mu2, mu2, "mu2")?;
        replace_vector(&mut model.v, V, "V")?;
        replace_vector(&mut model.kl, KL, "KL")?;
        if let Some(pi) = pi {
            if pi.len() != model.pi.len() {
                return Err(PyValueError::new_err("pi must keep its original length"));
            }
            model.pi.data = pi.into();
        }
        let refitted = if alpha_changed || mu_changed {
            Some(OnceLock::new())
        } else {
            self.refitted.clone()
        };
        Ok(Self {
            prepared: Arc::clone(&self.prepared),
            state,
            refitted,
        })
    }
}

fn replace_matrix(
    current: &mut Mat,
    replacement: Option<PyReadonlyArray2<'_, f64>>,
    name: &str,
) -> PyResult<bool> {
    let mut changed = false;
    if let Some(replacement) = replacement {
        let matrix = replacement.as_array();
        if matrix.dim() != (current.nrow(), current.ncol()) {
            return Err(PyValueError::new_err(format!(
                "{name} must keep its original shape"
            )));
        }
        for (output, input) in current.data_mut().iter_mut().zip(matrix.t().iter()) {
            changed |= output.to_bits() != input.to_bits();
            *output = *input;
        }
    }
    Ok(changed)
}

fn replace_vector(
    current: &mut Vec<f64>,
    replacement: Option<Vec<f64>>,
    name: &str,
) -> PyResult<()> {
    if let Some(replacement) = replacement {
        if replacement.len() != current.len() {
            return Err(PyValueError::new_err(format!(
                "{name} must keep its original length"
            )));
        }
        *current = replacement;
    }
    Ok(())
}

#[pyclass(frozen, module = "pysusie._core")]
pub struct SerStatistics(SerStats);

#[pymethods]
impl SerStatistics {
    #[new]
    #[pyo3(signature = (betahat, shat2, moments_betahat=None))]
    fn new(
        betahat: Vec<f64>,
        shat2: Vec<f64>,
        moments_betahat: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let moments_betahat = moments_betahat.unwrap_or_else(|| betahat.clone());
        if shat2.len() != betahat.len() || moments_betahat.len() != betahat.len() {
            return Err(PyValueError::new_err(
                "SER statistics must have equal lengths",
            ));
        }
        Ok(Self(SerStats {
            betahat,
            shat2,
            moments_betahat,
        }))
    }

    #[getter]
    fn betahat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.0.betahat.clone())
    }

    #[getter]
    fn shat2<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.0.shat2.clone())
    }

    #[getter]
    fn moments_betahat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        output::array(py, self.0.moments_betahat.clone())
    }
}

pub(crate) fn preparation<'py, F>(
    py: Python<'py>,
    control: Control,
    prepare: F,
) -> PyResult<Bound<'py, PyDict>>
where
    F: FnOnce(&mut Vec<susie_core::data::Message>) -> Result<PreparedData, Error> + Send,
{
    outcome(
        py,
        move |log| {
            let prepare_fit = || {
                let data = prepare(log)?;
                with_host!(P => PreparedFit::new::<P>(data, log))
            };
            match control.n_threads {
                Some(n) => with_thread_budget(n, prepare_fit),
                None => prepare_fit(),
            }
        },
        |d, prepared| {
            d.set_item(
                "prepared",
                PreparedHandle {
                    prepared: Arc::new(prepared),
                },
            )
        },
    )
}

fn matching(prepared: &PreparedHandle, model: &IbssModel) -> PyResult<Arc<PreparedFit>> {
    if !Arc::ptr_eq(&prepared.prepared, &model.prepared) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "model does not belong to these prepared data and parameters",
        ));
    }
    Ok(Arc::clone(&prepared.prepared))
}

#[pyfunction]
pub fn ibss_initialize<'py>(
    py: Python<'py>,
    prepared: &PreparedHandle,
    control: Control,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = Arc::clone(&prepared.prepared);
    outcome(
        py,
        move |log| {
            let mut rng = MersenneTwister::set_seed(control.seed);
            let mut ctx = FitContext {
                rng: &mut rng,
                log,
                trace: None,
                passes: None,
            };
            let mut initialize = || with_host!(P => prepared.initialize::<P>(&mut ctx));
            let state = match control.n_threads {
                Some(n) => with_thread_budget(n, initialize),
                None => initialize(),
            }?;
            Ok(IbssModel::new(prepared, state))
        },
        |d, state| d.set_item("model", state),
    )
}

#[pyfunction]
pub fn get_objective<'py>(
    py: Python<'py>,
    prepared: &PreparedHandle,
    model: &IbssModel,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = matching(prepared, model)?;
    outcome(
        py,
        move |log| with_host!(P => prepared.objective::<P>(&model.current_state(), log)),
        |d, result| d.set_item("objective", result),
    )
}

#[pyfunction]
pub fn ibss_finalize<'py>(
    py: Python<'py>,
    prepared: &PreparedHandle,
    model: &IbssModel,
    niter: Option<usize>,
    control: Control,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = matching(prepared, model)?;
    execute(
        py,
        &control,
        move |ctx, _| with_host!(P => prepared.finalize::<P>(model.current_state().into_owned(), niter, ctx)),
    )
}

#[pyfunction]
#[pyo3(signature = (prepared, control, pre=None, post=None))]
pub fn susie_workhorse<'py>(
    py: Python<'py>,
    prepared: &PreparedHandle,
    control: Control,
    pre: Option<Py<PyAny>>,
    post: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = Arc::clone(&prepared.prepared);
    if pre.is_none() && post.is_none() {
        return execute(
            py,
            &control,
            move |ctx, _| with_host!(P => prepared.workhorse::<P>(ctx)),
        );
    }
    let mut failure = None;
    let mut hooks = PythonHooks {
        pre,
        post,
        prepared: Arc::clone(&prepared),
        failure: &mut failure,
    };
    let result = execute(
        py,
        &control,
        move |ctx, _| with_host!(P => prepared.workhorse_with_hooks::<P>(&mut hooks, ctx)),
    );
    match failure {
        Some(err) => Err(err),
        None => result,
    }
}

struct PythonHooks<'a> {
    pre: Option<Py<PyAny>>,
    post: Option<Py<PyAny>>,
    prepared: Arc<PreparedFit>,
    failure: &'a mut Option<PyErr>,
}

impl PriorHooks for PythonHooks<'_> {
    fn call(&mut self, call: HookCall<'_>) -> Result<Option<HookReply>, Error> {
        let callback = match call.phase {
            HookPhase::Pre => &self.pre,
            HookPhase::Post => &self.post,
        };
        let Some(callback) = callback else {
            return Ok(None);
        };
        let reply = Python::attach(|py| {
            let original = Bound::new(
                py,
                IbssModel::new(
                    Arc::clone(&self.prepared),
                    IbssState::from_hook_model(call.model.clone()),
                ),
            )?;
            let stats = SerStatistics(call.stats.clone());
            let result = callback
                .bind(py)
                .call1((&original, stats, call.effect, call.variance))?;
            let Some((variance, model)) =
                result.extract::<Option<(f64, Bound<'_, IbssModel>)>>()?
            else {
                return Ok(None);
            };
            let replacement = if original.is(&model) {
                None
            } else {
                let model = model.borrow();
                if !Arc::ptr_eq(&model.prepared, &self.prepared) {
                    return Err(PyValueError::new_err(
                        "prior hook returned a model from another fit",
                    ));
                }
                Some(Box::new(model.state.model.clone()))
            };
            Ok(Some(HookReply {
                variance,
                model: replacement,
            }))
        });
        reply.map_err(|error| {
            *self.failure = Some(error);
            Error::Invalid("prior hook failed".into())
        })
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn _prior_hook<'py>(
    py: Python<'py>,
    prepared: &PreparedHandle,
    model: &IbssModel,
    stats: &SerStatistics,
    effect: usize,
    variance: f64,
    post: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = matching(prepared, model)?;
    let call = HookCall {
        phase: if post {
            HookPhase::Post
        } else {
            HookPhase::Pre
        },
        model: &model.state.model,
        stats: &stats.0,
        effect,
        variance,
    };
    outcome(
        py,
        move |log| with_host!(P => default_hook::<P>(prepared.params(), call, log)),
        |d, result| d.set_item("variance", result),
    )
}
