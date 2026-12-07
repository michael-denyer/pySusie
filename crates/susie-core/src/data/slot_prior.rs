//! The slot activity priors, `slot_prior_betabinom()` and `slot_prior_poisson()`, and the hints
//! `validate_and_override_params` raises for their defaults.
//!
//! Derived from: susieR 4134b03 `R/slot_prior.R` (`slot_prior_betabinom`, `slot_prior_poisson`)
//! and `R/susie_utils.R` (the slot-prior block of `validate_and_override_params`).
//!
//! The arguments are typed here, so of the constructors' `stopifnot()` conditions only the
//! positivity ones can fail. `ibss_initialize`'s stop on a prior made by neither constructor has
//! no Rust form. The fields are public, and a prior written as a literal skips the checks.
//! The constructors store `c_hat_init` and `skip_threshold_multiplier` without reading them, and
//! [`SlotPrior::c_hat_init_of`] and [`SlotPrior::skip_multiplier_of`] read a caller's values as
//! the fit does (`R/iterative_bayesian_stepwise_selection.R`).

use super::messages::{Error, r_double_str, stop};
use super::robj::{RArg, RChoice};
use crate::rmath::NA_REAL;
use crate::rmath::fround::fround;

/// `update_schedule` of `slot_prior_poisson()`: when the shape of the Gamma posterior is updated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotSchedule {
    /// After every slot.
    Sequential,
    /// Once per iteration.
    Batch,
}

impl RChoice for SlotSchedule {
    const ALL: &'static [Self] = &[SlotSchedule::Sequential, SlotSchedule::Batch];
    const CHOICES: &'static [&'static str] = &["sequential", "batch"];
}

impl SlotSchedule {
    pub fn r_str(self) -> &'static str {
        match self {
            SlotSchedule::Sequential => "sequential",
            SlotSchedule::Batch => "batch",
        }
    }

    /// `match.arg(update_schedule)`, the first thing `slot_prior_poisson()` does.
    pub fn from_r_str(arg: &str) -> Result<SlotSchedule, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

/// The family of a slot prior with its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotFamily {
    /// A Beta(`a_beta`, `b_beta`) prior on the inclusion probability, integrated out.
    BetaBinom {
        a_beta: f64,
        b_beta: f64,
        /// Whether the call gave neither shape, which makes the fit raise a hint.
        ab_was_default: bool,
    },
    /// A Gamma prior with mean `c` and overdispersion `nu` on the number of active slots.
    Poisson {
        c: f64,
        nu: f64,
        /// Whether the call gave no `nu`, which makes the fit raise a hint.
        nu_was_default: bool,
        update_schedule: SlotSchedule,
    },
}

/// An object of class `slot_prior`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotPrior {
    pub family: SlotFamily,
    /// The slot activity probabilities a fit starts from. A fit reads them only when their
    /// number equals its number of effects.
    pub c_hat_init: Option<Vec<f64>>,
    /// A slot whose activity is below this fraction of the activity of a slot without signal
    /// is not updated. 0 skips none.
    pub skip_threshold_multiplier: f64,
}

/// `stopifnot(x > 0)`, which also stops on an NA.
fn positive(x: f64, name: &str) -> Result<f64, Error> {
    if x > 0.0 {
        Ok(x)
    } else {
        Err(stop(format!("{name} > 0 is not TRUE")))
    }
}

/// A slot-prior parameter before R checks its type, element count and value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotParameter {
    Null,
    NonNumeric,
    NumericNonScalar,
    Number(f64),
}

impl SlotParameter {
    fn positive(self, name: &str) -> Result<f64, Error> {
        match self {
            Self::Null | Self::NonNumeric => Err(stop(format!("is.numeric({name}) is not TRUE"))),
            Self::NumericNonScalar => Err(stop(format!("length({name}) == 1 is not TRUE"))),
            Self::Number(value) => positive(value, name),
        }
    }

    fn optional_positive(self, name: &str) -> Result<Option<f64>, Error> {
        match self {
            Self::Null => Ok(None),
            other => other.positive(name).map(Some),
        }
    }
}

/// A logical as R's arithmetic reads it.
fn logical(b: Option<bool>) -> f64 {
    b.map_or(NA_REAL, |b| f64::from(u8::from(b)))
}

impl SlotPrior {
    /// `c_hat_init` as `ibss_initialize` reads it, with `None` for R's `NULL`. The fit uses it
    /// only when its length is the number of effects, and there R fails on anything but numbers
    /// and logicals, such as strings, complex numbers or a list. So each such value becomes an
    /// NA, which the fit refuses, and the length stays R's. A logical is 0 or 1.
    pub fn c_hat_init_of(arg: &RArg) -> Option<Vec<f64>> {
        match arg {
            RArg::Null => None,
            RArg::Numeric(v) => Some(v.clone()),
            RArg::Logical(v) => Some(v.iter().map(|&b| logical(b)).collect()),
            RArg::Character(v) => Some(vec![NA_REAL; v.len()]),
            RArg::Other(len) => Some(vec![NA_REAL; *len]),
        }
    }

    /// `skip_threshold_multiplier` as `ibss_fit` reads it. Its `skip_threshold_multiplier > 0`
    /// fails on anything but one number or logical, and the product after it on a string that
    /// sorts after "0". Such a value becomes an NA, which the fit refuses. A string that sorts at
    /// or before "0" turns the skip off, as 0 does. R sorts strings in its collation, so only a
    /// string of printable ASCII is sorted here, by its bytes, which is R's order under
    /// `LC_ALL=C`. Both oracles run in an ICU locale. `oracle/probes/slot-refusals.R` leads a
    /// string with each of the 16 printable characters below "0", and ICU sorts each such string
    /// before "0" too. ICU also sorts strings led by punctuation such as "@" before "0", and
    /// those are refused here.
    pub fn skip_multiplier_of(arg: &RArg) -> f64 {
        match arg {
            RArg::Numeric(v) if v.len() == 1 => v[0],
            RArg::Logical(v) if v.len() == 1 => logical(v[0]),
            RArg::Character(v) if v.len() == 1 => match v[0].as_deref() {
                Some(s) if s.bytes().all(|b| (b' '..=b'~').contains(&b)) && s <= "0" => 0.0,
                _ => NA_REAL,
            },
            _ => NA_REAL,
        }
    }

    /// `slot_prior_betabinom(a_beta, b_beta, c_hat_init, skip_threshold_multiplier)`, where
    /// `None` is R's `NULL`: `a_beta` defaults to 1 and `b_beta` to 2.
    pub fn betabinom(
        a_beta: Option<f64>,
        b_beta: Option<f64>,
        c_hat_init: Option<Vec<f64>>,
        skip_threshold_multiplier: f64,
    ) -> Result<SlotPrior, Error> {
        let ab_was_default = a_beta.is_none() && b_beta.is_none();
        let a_beta = positive(a_beta.unwrap_or(1.0), "a_beta")?;
        let b_beta = positive(b_beta.unwrap_or(2.0), "b_beta")?;
        Ok(SlotPrior {
            family: SlotFamily::BetaBinom {
                a_beta,
                b_beta,
                ab_was_default,
            },
            c_hat_init,
            skip_threshold_multiplier,
        })
    }

    /// `slot_prior_poisson(C, nu, update_schedule, c_hat_init, skip_threshold_multiplier)`,
    /// where a `nu` of `None` is R's `NULL` and stands for 8.
    pub fn poisson(
        c: f64,
        nu: Option<f64>,
        update_schedule: SlotSchedule,
        c_hat_init: Option<Vec<f64>>,
        skip_threshold_multiplier: f64,
    ) -> Result<SlotPrior, Error> {
        let c = positive(c, "C")?;
        let nu_was_default = nu.is_none();
        let nu = positive(nu.unwrap_or(8.0), "nu")?;
        Ok(SlotPrior {
            family: SlotFamily::Poisson {
                c,
                nu,
                nu_was_default,
                update_schedule,
            },
            c_hat_init,
            skip_threshold_multiplier,
        })
    }

    /// `slot_prior_betabinom(a_beta, b_beta, c_hat_init, skip_threshold_multiplier)` from raw R
    /// arguments, validating `a_beta` in full and then `b_beta` in R's exact order.
    pub fn betabinom_from_r<E: From<Error>>(
        mut read: impl FnMut(&str) -> Result<SlotParameter, E>,
        c_hat_init: &RArg,
        skip_threshold_multiplier: &RArg,
    ) -> Result<SlotPrior, E> {
        let a_beta = read("a_beta")?.optional_positive("a_beta")?;
        let b_beta = read("b_beta")?.optional_positive("b_beta")?;
        Ok(SlotPrior {
            family: SlotFamily::BetaBinom {
                a_beta: a_beta.unwrap_or(1.0),
                b_beta: b_beta.unwrap_or(2.0),
                ab_was_default: a_beta.is_none() && b_beta.is_none(),
            },
            c_hat_init: Self::c_hat_init_of(c_hat_init),
            skip_threshold_multiplier: Self::skip_multiplier_of(skip_threshold_multiplier),
        })
    }

    /// `slot_prior_poisson(C, nu, update_schedule, c_hat_init, skip_threshold_multiplier)` from
    /// raw R arguments, validating `C` in full and then `nu` after `match.arg(update_schedule)`.
    pub fn poisson_from_r<E: From<Error>>(
        mut read: impl FnMut(&str) -> Result<SlotParameter, E>,
        update_schedule: SlotSchedule,
        c_hat_init: &RArg,
        skip_threshold_multiplier: &RArg,
    ) -> Result<SlotPrior, E> {
        let c = read("C")?.positive("C")?;
        let nu = read("nu")?.optional_positive("nu")?;
        Ok(SlotPrior {
            family: SlotFamily::Poisson {
                c,
                nu: nu.unwrap_or(8.0),
                nu_was_default: nu.is_none(),
                update_schedule,
            },
            c_hat_init: Self::c_hat_init_of(c_hat_init),
            skip_threshold_multiplier: Self::skip_multiplier_of(skip_threshold_multiplier),
        })
    }

    /// The hint `validate_and_override_params` raises for a prior left at its defaults, for a
    /// fit of `l` effects. The Beta-Binomial text says "For SuSiE-ash" whether or not the fit
    /// is one.
    pub(crate) fn default_hint(&self, l: f64) -> Option<String> {
        match self.family {
            SlotFamily::BetaBinom {
                a_beta,
                b_beta,
                ab_was_default: true,
            } => {
                let n_active = fround(a_beta / (a_beta + b_beta) * l, 0.0);
                Some(format!(
                    "For SuSiE-ash, slot_prior was not specified; using default Beta(a={}, \
                     b={}), roughly expecting ~{} of {} slots to be active. Set slot_prior = \
                     slot_prior_betabinom(a, b) to override; for an uninformative prior use \
                     slot_prior_betabinom(1, 1).",
                    r_double_str(a_beta),
                    r_double_str(b_beta),
                    r_double_str(n_active),
                    r_double_str(l),
                ))
            }
            SlotFamily::Poisson {
                c,
                nu,
                nu_was_default: true,
                ..
            } => {
                let sd_mu = c / nu.sqrt();
                let low = c - 2.0 * sd_mu;
                // max(0, low), which is NA when `low` is.
                let low = if low.is_nan() || low > 0.0 { low } else { 0.0 };
                Some(format!(
                    "Overdispersion parameter nu not specified, using default nu = {}. With C \
                     = {} this implies sd(mu) = {}, so the number of active effects ranges \
                     roughly from {} to {} around the prior mean. Set nu explicitly to change \
                     this behavior.",
                    r_double_str(nu),
                    r_double_str(c),
                    r_double_str(fround(sd_mu, 2.0)),
                    r_double_str(fround(low, 1.0)),
                    r_double_str(fround(c + 2.0 * sd_mu, 1.0)),
                ))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_prior_constructors_take_r_defaults_and_stop_as_stopifnot() {
        let bb = SlotPrior::betabinom(None, None, None, 0.0).unwrap();
        assert_eq!(
            bb.family,
            SlotFamily::BetaBinom {
                a_beta: 1.0,
                b_beta: 2.0,
                ab_was_default: true
            }
        );
        // One shape given is not the default, and raises no hint.
        let one = SlotPrior::betabinom(Some(2.0), None, None, 0.0).unwrap();
        assert_eq!(one.default_hint(5.0), None);
        let failed = |name: &str| Err(stop(format!("{name} > 0 is not TRUE")));
        assert_eq!(
            SlotPrior::betabinom(Some(0.0), Some(-1.0), None, 0.0),
            failed("a_beta")
        );
        assert_eq!(
            SlotPrior::betabinom(Some(f64::NAN), None, None, 0.0),
            failed("a_beta")
        );
        assert_eq!(
            SlotPrior::betabinom(None, Some(0.0), None, 0.0),
            failed("b_beta")
        );
        let seq = SlotSchedule::Sequential;
        assert_eq!(
            SlotPrior::poisson(0.0, Some(0.0), seq, None, 0.0),
            failed("C")
        );
        assert_eq!(
            SlotPrior::poisson(1.0, Some(f64::NAN), seq, None, 0.0),
            failed("nu")
        );
        assert_eq!(SlotSchedule::from_r_str("b"), Ok(SlotSchedule::Batch));
        assert!(SlotSchedule::from_r_str("bogus").is_err());
    }

    #[test]
    fn slot_prior_default_hints_print_as_r_does() {
        let bb = SlotPrior::betabinom(None, None, None, 0.0).unwrap();
        let hint = bb.default_hint(1.0).unwrap();
        assert!(
            hint.contains("Beta(a=1, b=2), roughly expecting ~0 of 1 slots"),
            "{hint}"
        );
        let po = SlotPrior::poisson(2.675, None, SlotSchedule::Batch, None, 0.0).unwrap();
        let hint = po.default_hint(5.0).unwrap();
        assert!(
            hint.contains("nu = 8. With C = 2.675 this implies sd(mu) = 0.95,")
                && hint.contains("roughly from 0.8 to 4.6 around"),
            "{hint}"
        );
        let given = SlotPrior::poisson(2.0, Some(8.0), SlotSchedule::Batch, None, 0.0).unwrap();
        assert_eq!(given.default_hint(5.0), None);
    }

    #[test]
    fn slot_prior_reads_c_hat_init_and_the_skip_multiplier_as_the_fit_does() {
        let init = SlotPrior::c_hat_init_of;
        assert_eq!(init(&RArg::Null), None);
        let flags = RArg::Logical(vec![Some(true), Some(false)]);
        assert_eq!(init(&flags), Some(vec![1.0, 0.0]));
        for odd in [
            RArg::Character(vec![Some("0.5".into()), None]),
            RArg::Other(2),
        ] {
            let read = init(&odd).unwrap();
            assert!(
                read.len() == 2 && read.iter().all(|c| c.is_nan()),
                "{odd:?}: {read:?}"
            );
        }

        let skip = |arg: RArg| SlotPrior::skip_multiplier_of(&arg);
        assert_eq!(skip(RArg::number(0.25)), 0.25);
        assert_eq!(skip(RArg::flag(true)), 1.0);
        for refused in [
            RArg::Null,
            RArg::Numeric(vec![0.5, 0.5]),
            RArg::Logical(vec![None]),
        ] {
            assert!(skip(refused.clone()).is_nan(), "{refused:?}");
        }
        // Each string's `x > 0` on both oracles, from `oracle/probes/slot-refusals.R`, is FALSE
        // for the first list and TRUE for the second.
        for off in ["", "0", "-1", "-0", " 5", "+1", ".5", "!", "/", "-"] {
            assert_eq!(skip(RArg::string(off)), 0.0, "{off:?}");
        }
        for after in ["00", "0.0", "0.5", "0 ", "x", "A", "\u{e9}", "\u{1}5"] {
            assert!(skip(RArg::string(after)).is_nan(), "{after:?}");
        }
        // The oracles sort these before "0" and fit, and the port refuses them.
        for refused in ["@", ":", "[", "~", "\t5", "\u{1}"] {
            assert!(skip(RArg::string(refused)).is_nan(), "{refused:?}");
        }
    }
}
