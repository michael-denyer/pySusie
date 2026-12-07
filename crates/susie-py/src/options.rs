//! Reads the option dictionaries of `susie`, `susie_ss`, `susie_rss`, `susie_rss_lambda` and
//! `susie_ser` into the core's option types, through the core's readers
//! (`susie_core::data::options`). The Python layer passes every option under its R name; a reader
//! matches the string options in the order R runs `match.arg()`, so a rejected string gives R's
//! error.

use std::collections::HashMap;
#[cfg(feature = "parity-harness")]
use std::fmt::Debug;

#[cfg(feature = "parity-harness")]
use pyo3::exceptions::PyValueError;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyString};
use susie_core::data::options::{OptionSource, entry_names};
use susie_core::data::params::{
    IndividualOptions, Lambda, ModelInit, RssLambdaOptions, RssOptions, SerOptions, SsOptions,
};
use susie_core::data::slot_prior::SlotParameter;
use susie_core::data::{Error, RArg, RNum, RScalar, SampleSize, SlotPrior, SlotSchedule, Vector};
use susie_core::fit::AutoOptions;

use crate::fit_io::{extract_model_init, extract_slot_prior};
use crate::input::{optional_vector, rarg};

/// Why a call stopped before the fit: a Python error in an argument, or an R error.
pub enum Fail {
    Py(PyErr),
    R(Error),
}

impl From<PyErr> for Fail {
    fn from(e: PyErr) -> Fail {
        Fail::Py(e)
    }
}

impl From<Error> for Fail {
    fn from(e: Error) -> Fail {
        Fail::R(e)
    }
}

/// An option dictionary keyed by R's argument names.
pub struct Opts<'a, 'py>(pub &'a Bound<'py, PyDict>);

impl<'py> Opts<'_, 'py> {
    /// The value under `name`, or `None` when it is Python's `None`.
    pub fn get(&self, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let value = self
            .0
            .get_item(name)?
            .ok_or_else(|| PyKeyError::new_err(format!("option {name} is missing")))?;
        Ok((!value.is_none()).then_some(value))
    }

    fn required(&self, name: &str, what: &str) -> PyResult<Bound<'py, PyAny>> {
        self.get(name)?.ok_or_else(|| {
            PyTypeError::new_err(format!("{} must be {what}, not None", python_name(name)))
        })
    }

    pub fn opt_f64(&self, name: &str) -> PyResult<Option<f64>> {
        self.get(name)?
            .map(|v| {
                v.extract::<f64>()
                    .map_err(|_| PyTypeError::new_err(format!("{name} must be a number")))
            })
            .transpose()
    }

    pub fn f64(&self, name: &str) -> PyResult<f64> {
        self.required(name, "a number")?
            .extract::<f64>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must be a number")))
    }

    pub fn opt_scalar(&self, name: &str) -> PyResult<Option<RScalar>> {
        self.get(name)?
            .map(|v| Ok(RScalar::scalar(&rarg(&v)?)))
            .transpose()
    }

    /// The value under `name` as R's type checks see it.
    fn arg(&self, name: &str) -> PyResult<RArg> {
        self.get(name)?.map_or(Ok(RArg::Null), |v| rarg(&v))
    }

    pub fn bool(&self, name: &str) -> PyResult<bool> {
        self.required(name, "True or False")?
            .extract::<bool>()
            .map_err(|_| {
                PyTypeError::new_err(format!("{} must be True or False", python_name(name)))
            })
    }

    pub fn str(&self, name: &str) -> PyResult<String> {
        self.required(name, "a string")?
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must be a string")))
    }

    pub fn opt_f64s(&self, name: &str) -> PyResult<Option<Vec<f64>>> {
        self.get(name)?
            .map(|v| {
                v.extract::<Vec<f64>>()
                    .map_err(|_| PyTypeError::new_err(format!("{name} must be a list of numbers")))
            })
            .transpose()
    }
}

/// How a Python caller spells an option the dictionary keeps under R's name, for its errors.
fn python_name(name: &str) -> &str {
    match name {
        "na.rm" => "na_rm",
        "lambda" => "lambda_",
        other => other,
    }
}

/// A sample size as R holds it: a logical stays a logical, and an integer stays an integer.
pub fn sample_size(value: &Bound<'_, PyAny>) -> PyResult<SampleSize> {
    if value.is_instance_of::<PyBool>() {
        return Ok(SampleSize::Lgl(value.extract()?));
    }
    if value.is_instance_of::<PyInt>()
        && let Ok(v) = value.extract::<i32>()
    {
        return Ok(SampleSize::Num(RNum::Int(v)));
    }
    Ok(SampleSize::of(&rarg(value)?))
}

/// An option dictionary the core's readers take. Every option a reader asks for must be in it,
/// and [`Source::finish`] fails on one no reader asked for, so the Python layer and the core
/// cannot disagree on a name without an error.
pub struct Source<'a, 'py> {
    o: Opts<'a, 'py>,
    taken: Vec<String>,
}

impl<'a, 'py> Source<'a, 'py> {
    pub fn new(dict: &'a Bound<'py, PyDict>) -> Source<'a, 'py> {
        Source {
            o: Opts(dict),
            taken: Vec::new(),
        }
    }

    fn take(&mut self, name: &str) -> &Opts<'a, 'py> {
        self.taken.push(name.to_owned());
        &self.o
    }

    /// Fails on an option the reader did not read.
    pub fn finish(self) -> PyResult<()> {
        for key in self.o.0.keys() {
            let key: String = key.extract()?;
            if !self.taken.contains(&key) {
                return Err(PyKeyError::new_err(format!(
                    "option {key} is not one the fit reads"
                )));
            }
        }
        Ok(())
    }
}

impl OptionSource for Source<'_, '_> {
    type Fail = Fail;

    fn r_arg(&mut self, name: &str) -> Result<Option<RArg>, Fail> {
        Ok(Some(self.take(name).arg(name)?))
    }

    fn number(&mut self, name: &str) -> Result<Option<f64>, Fail> {
        Ok(Some(self.take(name).f64(name)?))
    }

    fn nullable_number(&mut self, name: &str) -> Result<Option<Option<f64>>, Fail> {
        Ok(Some(self.take(name).opt_f64(name)?))
    }

    fn flag(&mut self, name: &str) -> Result<Option<bool>, Fail> {
        Ok(Some(self.take(name).bool(name)?))
    }

    fn string(&mut self, name: &str) -> Result<Option<String>, Fail> {
        Ok(Some(self.take(name).str(name)?))
    }

    fn identical(&mut self, name: &str, value: &str) -> Result<Option<bool>, Fail> {
        let given = self.take(name).get(name)?;
        // A value rarg cannot read is not that string.
        let arg = given.as_ref().and_then(|v| rarg(v).ok());
        Ok(Some(
            arg == Some(RArg::Character(vec![Some(value.to_owned())])),
        ))
    }

    fn nullable_numbers(&mut self, name: &str) -> Result<Option<Option<Vec<f64>>>, Fail> {
        Ok(Some(self.take(name).opt_f64s(name)?))
    }

    fn nullable_named(&mut self, name: &str) -> Result<Option<Option<Vector<'static>>>, Fail> {
        let value = self.take(name).get(name)?;
        Ok(Some(optional_vector(name, value)?))
    }

    fn lambda(&mut self, name: &str) -> Result<Option<Option<Lambda>>, Fail> {
        let o = self.take(name);
        Ok(Some(match o.get(name)? {
            None => None,
            Some(v) if v.is_instance_of::<PyString>() => {
                let s: String = v.extract()?;
                if s == "estimate" {
                    Some(Lambda::Estimate)
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "{} must be a number or \"estimate\"",
                        python_name(name)
                    ))
                    .into());
                }
            }
            Some(_) => Some(Lambda::Value(o.f64(name)?)),
        }))
    }

    fn model_init(&mut self, name: &str) -> Result<Option<Option<ModelInit>>, Fail> {
        Ok(Some(
            self.take(name)
                .get(name)?
                .map(|obj| extract_model_init(name, &obj))
                .transpose()?,
        ))
    }

    fn slot_prior(&mut self, name: &str) -> Result<Option<Option<SlotPrior>>, Fail> {
        Ok(Some(
            self.take(name)
                .get(name)?
                .map(|prior| extract_slot_prior(&prior))
                .transpose()?,
        ))
    }

    fn skip(&mut self, name: &str) {
        self.taken.push(name.to_owned());
    }
}

/// Reads `options` into `opts` with `read`, which must read every option the dictionary holds.
fn read_all<T>(
    options: &Bound<'_, PyDict>,
    mut opts: T,
    read: impl FnOnce(&mut T, &mut Source<'_, '_>) -> Result<(), Fail>,
) -> Result<T, Fail> {
    let mut src = Source::new(options);
    read(&mut opts, &mut src)?;
    src.finish()?;
    Ok(opts)
}

/// A slot prior from the dictionary Python keeps for one: `family`, then the arguments of
/// `slot_prior_betabinom()` or `slot_prior_poisson()` under R's names, where `None` is R's
/// `NULL`. `match.arg()` on the schedule comes before the checks of `C` and `nu`, as in R.
pub fn slot_prior(spec: &Bound<'_, PyAny>) -> Result<SlotPrior, Fail> {
    let dict = spec
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("slot_prior must be a dictionary of arguments"))?;
    let o = Opts(dict);
    let c_hat_init = o.arg("c_hat_init")?;
    let skip = o.arg("skip_threshold_multiplier")?;
    let numpy = spec.py().import("numpy")?;
    let read = |name: &str| -> Result<SlotParameter, Fail> {
        let Some(value) = o.get(name)? else {
            return Ok(SlotParameter::Null);
        };
        let array = numpy.call_method1("asarray", (&value,))?;
        let kind = array
            .getattr("dtype")?
            .getattr("kind")?
            .extract::<String>()?;
        if !matches!(kind.as_str(), "i" | "u" | "f") {
            return Ok(SlotParameter::NonNumeric);
        }
        if array.getattr("size")?.extract::<usize>()? != 1 {
            return Ok(SlotParameter::NumericNonScalar);
        }
        let masked = numpy.getattr("ma")?.call_method1("is_masked", (value,))?;
        let number = if masked.is_truthy()? {
            f64::NAN
        } else {
            array.call_method0("item")?.extract::<f64>()?
        };
        Ok(SlotParameter::Number(number))
    };
    Ok(match o.str("family")?.as_str() {
        "betabinom" => SlotPrior::betabinom_from_r(read, &c_hat_init, &skip)?,
        "poisson" => {
            let schedule = SlotSchedule::from_r_str(&o.str("update_schedule")?)?;
            SlotPrior::poisson_from_r(read, schedule, &c_hat_init, &skip)?
        }
        other => {
            let text = format!("no slot prior family named {other}");
            return Err(PyTypeError::new_err(text).into());
        }
    })
}

/// `susie_auto()`'s own arguments.
pub fn auto(o: &Opts<'_, '_>) -> Result<AutoOptions, Fail> {
    let count = |name: &str| -> PyResult<usize> {
        o.required(name, "a non-negative integer")?
            .extract::<usize>()
            .map_err(|_| PyTypeError::new_err(format!("{name} must be a non-negative integer")))
    };
    Ok(AutoOptions {
        l_init: count("L_init")?,
        l_max: o.f64("L_max")?,
        init_tol: o.opt_scalar("init_tol")?,
        standardize: o.bool("standardize")?,
        intercept: o.bool("intercept")?,
        max_iter: o.f64("max_iter")?,
        tol: o.opt_scalar("tol")?,
    })
}

pub fn individual(options: &Bound<'_, PyDict>) -> Result<IndividualOptions, Fail> {
    read_all(options, IndividualOptions::default(), |o, s| o.read(s))
}

pub fn ss(options: &Bound<'_, PyDict>) -> Result<SsOptions, Fail> {
    read_all(options, SsOptions::default(), |o, s| o.read(s))
}

/// `susie_rss_lambda()`'s options. `lambda` is `None` when the call leaves it out, a number,
/// or the string `"estimate"`.
pub fn rss_lambda(options: &Bound<'_, PyDict>) -> Result<RssLambdaOptions, Fail> {
    read_all(options, RssLambdaOptions::default(), |o, s| o.read(s))
}

pub fn ser(options: &Bound<'_, PyDict>) -> Result<SerOptions, Fail> {
    read_all(options, SerOptions::default(), |o, s| o.read(s))
}

pub fn rss(options: &Bound<'_, PyDict>, control: &Bound<'_, PyDict>) -> Result<RssOptions, Fail> {
    let (mut src, mut ctl) = (Source::new(options), Source::new(control));
    let mut opts = RssOptions::default();
    opts.read(&mut src, &mut ctl)?;
    src.finish()?;
    ctl.finish()?;
    Ok(opts)
}

/// The options each fit's dictionary carries, under R's names: `{entry: [name, ...]}` for
/// `susie`, `susie_ss`, `susie_rss`, `susie_rss_control`, `susie_rss_lambda` and `susie_ser`. The
/// Python layer builds its dictionaries from these, so the names come from the core's readers.
#[pyfunction]
pub fn option_names() -> HashMap<&'static str, Vec<String>> {
    entry_names().into_iter().collect()
}

/// How the options in `options` (and `control`, for `susie_rss`) differ from the core's
/// defaults for `entry`, or `None`. Tests read each signature's defaults through this, which
/// keeps the defaults the golden lanes fall back on equal to the ones Python users get.
#[cfg(feature = "parity-harness")]
#[pyfunction]
#[pyo3(signature = (entry, options, control=None))]
pub fn _default_options_differ(
    entry: &str,
    options: &Bound<'_, PyDict>,
    control: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<String>> {
    fn differ<T: PartialEq + Debug>(read: Result<T, Fail>, default: T) -> PyResult<Option<String>> {
        let read = match read {
            Ok(read) => read,
            Err(Fail::Py(e)) => return Err(e),
            Err(Fail::R(e)) => return Err(PyValueError::new_err(e.to_string())),
        };
        Ok((read != default).then(|| format!("{read:#?}\nis not the default\n{default:#?}")))
    }
    match (entry, control) {
        ("susie", _) => differ(individual(options), IndividualOptions::default()),
        ("susie_ss", _) => differ(ss(options), SsOptions::default()),
        ("susie_rss", Some(control)) => differ(rss(options, control), RssOptions::default()),
        ("susie_rss_lambda", _) => differ(rss_lambda(options), RssLambdaOptions::default()),
        ("susie_ser", _) => differ(ser(options), SerOptions::default()),
        _ => Err(PyValueError::new_err(format!(
            "no option defaults for {entry}"
        ))),
    }
}
