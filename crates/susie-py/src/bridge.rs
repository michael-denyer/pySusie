//! Shared FFI bridge primitives: host-profile dispatch, GIL detachment, panic catching, RNG
//! seeding, and PyDict construction.

use std::panic::{AssertUnwindSafe, catch_unwind};

use pyo3::prelude::*;
use pyo3::types::PyDict;
use susie_core::data::{Error, Message};
use susie_core::fit::{FitContext, SerTrace, SusieFit};
use susie_core::rmath::blas::with_thread_budget;
use susie_core::rmath::rng::MersenneTwister;

use crate::input::Handling;
use crate::output;

/// The error every oracle-profile-dependent call returns on a platform without an oracle profile.
#[cfg(not(oracle_profile))]
pub(crate) const PLATFORM_UNSUPPORTED: Error =
    Error::Unsupported("a platform other than x86_64 Linux and macOS arm64");

/// Runs `$body` with type alias `$P` bound to `susie_core::rmath::profile::Host` on oracle
/// platforms, and returns `Err(PLATFORM_UNSUPPORTED)` on other platforms while still type-checking
/// `$body` against `Binary64`.
#[cfg(oracle_profile)]
macro_rules! with_host {
    ($P:ident => $body:expr) => {{
        type $P = susie_core::rmath::profile::Host;
        $body
    }};
}

#[cfg(not(oracle_profile))]
macro_rules! with_host {
    ($P:ident => $body:expr) => {{
        if false {
            type $P = susie_core::rmath::profile::Binary64;
            $body
        } else {
            Err($crate::bridge::PLATFORM_UNSUPPORTED)
        }
    }};
}

/// Builds a `PyDict` from key-value pairs, returning `PyResult<Bound<'py, PyDict>>`.
macro_rules! pydict {
    ($py:expr, { $($key:literal => $val:expr),* $(,)? }) => {{
        let d = ::pyo3::types::PyDict::new($py);
        $( d.set_item($key, $val)?; )*
        Ok::<::pyo3::Bound<'_, ::pyo3::types::PyDict>, ::pyo3::PyErr>(d)
    }};
}

/// How each matrix argument reached the core, by argument name.
pub(crate) type Handled = Vec<(&'static str, Handling)>;

/// What one fit call came to, in Rust values, before the interpreter lock is taken again.
pub(crate) struct Run {
    pub result: Result<SusieFit, Error>,
    pub messages: Vec<Message>,
    pub trace: Vec<SerTrace>,
    pub handled: Handled,
    /// The state of R's random stream after the call, as `.Random.seed[-1]`. Empty when the
    /// call stopped before it had a stream or when `capture_raw` is false.
    pub seed_after: Vec<i32>,
    /// Whether parity-only metadata (`r_fields`, `ser_trace`, `seed_after`) was requested.
    pub capture_raw: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Capture {
    Off,
    Layout,
    Trace,
}

/// What the Python-facing fits share beyond their data: the seed of R's random stream, the
/// thread budget and whether to record parity metadata (`ser_trace`, `r_fields`, `seed_after`).
/// Extracted from the `(seed, n_threads, ser_trace)` 3-tuple produced by Python's `_control()`.
#[derive(Clone, Copy)]
pub(crate) struct Control {
    pub seed: i32,
    pub n_threads: Option<usize>,
    pub capture: Capture,
}

impl<'a, 'py> FromPyObject<'a, 'py> for Control {
    type Error = PyErr;

    fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let (seed, n_threads, ser_trace): (i32, Option<usize>, Option<bool>) = ob.extract()?;
        Ok(Control {
            seed,
            n_threads,
            capture: match ser_trace {
                None => Capture::Off,
                Some(false) => Capture::Layout,
                Some(true) => Capture::Trace,
            },
        })
    }
}

/// The message of a caught panic.
pub(crate) fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "the fit panicked".to_owned())
}

/// Builds R's Mersenne Twister from a 625-integer `state` if given, otherwise from `seed`.
pub(crate) fn rng_from(seed: i32, state: Option<&[i32]>) -> Result<MersenneTwister, Error> {
    match state {
        None => Ok(MersenneTwister::set_seed(seed)),
        Some(state) => MersenneTwister::from_state(state).ok_or_else(|| {
            Error::Invalid("state is not a generator state of 625 integers".to_string())
        }),
    }
}

/// Runs `job` without the interpreter lock, under the call's thread budget, and catches a panic.
pub(crate) fn execute<'py, J>(
    py: Python<'py>,
    control: &Control,
    job: J,
) -> PyResult<Bound<'py, PyDict>>
where
    J: FnOnce(&mut FitContext<'_>, &mut Handled) -> Result<SusieFit, Error> + Send,
{
    let Control {
        seed,
        n_threads,
        capture,
    } = *control;
    let capture_raw = capture != Capture::Off;
    let outcome = py.detach(move || {
        let mut messages = Vec::new();
        let mut trace = Vec::new();
        let mut handled = Vec::new();
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let mut rng = MersenneTwister::set_seed(seed);
            let mut ctx = FitContext {
                rng: &mut rng,
                log: &mut messages,
                trace: (capture == Capture::Trace).then_some(&mut trace),
                passes: None,
            };
            let result = match n_threads {
                Some(n) => with_thread_budget(n, || job(&mut ctx, &mut handled)),
                None => job(&mut ctx, &mut handled),
            };
            let seed_after = if capture_raw { rng.state() } else { Vec::new() };
            (result, seed_after)
        }));
        caught
            .map(|(result, seed_after)| Run {
                result,
                messages,
                trace,
                handled,
                seed_after,
                capture_raw,
            })
            .map_err(|payload| panic_text(payload.as_ref()))
    });
    match outcome {
        Ok(run) => output::run_dict(py, run),
        Err(text) => output::status_dict(py, "panic", &text),
    }
}

/// Runs `job` without the interpreter lock and catches a panic. `fill` writes the value into
/// the outcome dictionary.
pub(crate) fn outcome<'py, T, J, F>(
    py: Python<'py>,
    job: J,
    fill: F,
) -> PyResult<Bound<'py, PyDict>>
where
    T: Send,
    J: FnOnce(&mut Vec<Message>) -> Result<T, Error> + Send,
    F: FnOnce(&Bound<'py, PyDict>, T) -> PyResult<()>,
{
    let caught = py.detach(move || {
        let mut messages = Vec::new();
        catch_unwind(AssertUnwindSafe(|| job(&mut messages)))
            .map(|result| (result, messages))
            .map_err(|payload| panic_text(payload.as_ref()))
    });
    finish_outcome(py, caught, fill)
}

/// Runs a lightweight `job` synchronously (without detaching the GIL) while still catching
/// panics and formatting the outcome dictionary identically to [`outcome`].
pub(crate) fn outcome_sync<'py, T, J, F>(
    py: Python<'py>,
    job: J,
    fill: F,
) -> PyResult<Bound<'py, PyDict>>
where
    J: FnOnce(&mut Vec<Message>) -> Result<T, Error>,
    F: FnOnce(&Bound<'py, PyDict>, T) -> PyResult<()>,
{
    let mut messages = Vec::new();
    let caught = catch_unwind(AssertUnwindSafe(|| job(&mut messages)))
        .map(|result| (result, messages))
        .map_err(|payload| panic_text(payload.as_ref()));
    finish_outcome(py, caught, fill)
}

fn finish_outcome<'py, T, F>(
    py: Python<'py>,
    caught: Result<(Result<T, Error>, Vec<Message>), String>,
    fill: F,
) -> PyResult<Bound<'py, PyDict>>
where
    F: FnOnce(&Bound<'py, PyDict>, T) -> PyResult<()>,
{
    match caught {
        Err(text) => output::status_dict(py, "panic", &text),
        Ok((result, messages)) => {
            let status = output::result_status(py, &result)?;
            status.set_item("messages", output::message_list(messages))?;
            if let Ok(value) = result {
                fill(&status, value)?;
            }
            Ok(status)
        }
    }
}
