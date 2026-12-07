//! The slot activity model of a fit with a `slot_prior`: each effect's probability of being
//! active, its update after that effect's regression, the skip threshold, and the terms the
//! model adds to the objective.
//!
//! Derived from: susieR 4134b03 `R/iterative_bayesian_stepwise_selection.R` (the slot blocks of
//! `ibss_initialize.default`, `ibss_fit` and `ibss_finalize`, and `update_c_hat`) and
//! `R/slot_prior.R` (`slot_prior_elbo`).
//!
//! A slot weight is a probability. susieR checks neither the weights a prior starts from nor
//! its skip multiplier, and stops by accident on a missing value in an `if` when one of them is
//! NA, or returns a fit with a negative weight. The port refuses those priors, and the
//! ones with an infinite shape, under which susieR stops the same way or returns an objective of
//! NaN. `oracle/probes/slot-refusals.R` shows each on the oracle.

use crate::data::messages::unsupported;
use crate::data::{Error, Message, SlotFamily, SlotPrior, SlotSchedule};
use crate::rmath::gamma::{digamma, lbeta, lgammafn};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `model$c_hat_state` without the weights: the family with what it updates.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    BetaBinom {
        a_beta: f64,
        b_beta: f64,
    },
    Poisson {
        c: f64,
        nu: f64,
        /// The shape of the Gamma posterior on the number of active slots.
        a_g: f64,
        /// Its rate, which no update changes.
        b_g: f64,
        update_schedule: SlotSchedule,
    },
}

/// `model$slot_weights` and `model$c_hat_state`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotState {
    /// `model$slot_weights`: each effect's probability of being active.
    pub weights: Vec<f64>,
    family: Family,
    skip_threshold_multiplier: f64,
    /// A slot whose weight is below it is not updated. 0 during the first iteration.
    skip_threshold: f64,
}

/// What a family leaves on the fit for the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotPosterior {
    /// `a_beta` and `b_beta`, the prior's own shapes.
    BetaBinom { a_beta: f64, b_beta: f64 },
    /// `a_g` and `b_g`, the Gamma posterior on the number of active slots.
    Poisson { a_g: f64, b_g: f64 },
}

/// The fields a slot prior adds to a fit.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotFit {
    /// `slot_weights`, which R returns again as `c_hat`.
    pub weights: Vec<f64>,
    /// `C_hat`, their sum: the expected number of active effects.
    pub c_hat_total: f64,
    pub posterior: SlotPosterior,
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(x)` with R's warning when it makes a NaN from a number.
fn log_warned(x: f64, log: &mut Vec<Message>) -> f64 {
    let value = x.ln();
    if value.is_nan() && !x.is_nan() {
        log.push(Message::r_warning("NaNs produced"));
    }
    value
}

impl SlotState {
    /// The slot block of `ibss_initialize.default` for a model of `l` effects: the weights
    /// start from `c_hat_init` when it has one value per effect, else from the prior mean.
    pub(crate) fn initialize<P: OracleProfile>(
        prior: &SlotPrior,
        l: usize,
    ) -> Result<SlotState, Error> {
        let given = prior.c_hat_init.as_ref().filter(|init| init.len() == l);
        // A weight above 1 is replaced in the first iteration. A negative one is below every
        // threshold, so no update ever replaces it. NA also stands for a string, a complex number or
        // a list element, on which R fails here.
        if given.is_some_and(|init| init.iter().any(|c| c.is_nan() || *c < 0.0)) {
            return Err(unsupported(
                "a slot prior whose c_hat_init has a value that is NA, negative or not a number",
            ));
        }
        // susieR reads the multiplier at the end of the first iteration, after the weights.
        let multiplier = prior.skip_threshold_multiplier;
        if multiplier.is_nan() {
            return Err(unsupported(
                "a slot prior whose skip_threshold_multiplier is NA or not one number",
            ));
        }
        let count = l as f64;
        let start = |prior_mean: f64| vec![prior_mean.min(1.0 - 1e-10); l];
        let (weights, family) = match prior.family {
            SlotFamily::BetaBinom { a_beta, b_beta, .. } => {
                if !a_beta.is_finite() || !b_beta.is_finite() {
                    return Err(unsupported(
                        "slot_prior_betabinom with a_beta or b_beta that is not finite",
                    ));
                }
                let weights = match given {
                    Some(init) => init.clone(),
                    None => start(a_beta / (a_beta + b_beta)),
                };
                (weights, Family::BetaBinom { a_beta, b_beta })
            }
            SlotFamily::Poisson {
                c,
                nu,
                update_schedule,
                ..
            } => {
                // An infinite C runs on to susieR's own stop on an infinite objective.
                if !nu.is_finite() {
                    return Err(unsupported("slot_prior_poisson with nu that is not finite"));
                }
                let (weights, a_g) = match given {
                    Some(init) => (init.clone(), nu + reduce::sum::<P>(init, false)),
                    None => (start(c / count), nu + c),
                };
                let family = Family::Poisson {
                    c,
                    nu,
                    a_g,
                    b_g: nu / c.max(1e-6) + 1.0,
                    update_schedule,
                };
                (weights, family)
            }
        };
        Ok(SlotState {
            weights,
            family,
            skip_threshold_multiplier: multiplier,
            skip_threshold: 0.0,
        })
    }

    /// Whether `ibss_fit` leaves effect `l` as it is in this iteration.
    pub(crate) fn skips(&self, l: usize) -> Result<bool, Error> {
        if self.skip_threshold.is_nan() {
            // The baseline took the log of a negative number, and R's `if` stops on the NA.
            return Err(unsupported(
                "a slot prior whose skip threshold is not a number, which b_beta below 1 gives \
                 once every slot is active",
            ));
        }
        Ok(self.weights[l] < self.skip_threshold)
    }

    /// `sum(model$slot_weights)`.
    fn total<P: OracleProfile>(&self) -> f64 {
        reduce::sum::<P>(&self.weights, false)
    }

    /// `update_c_hat(data, model, l)` after effect `l`'s regression, whose log Bayes factor is
    /// `lbf`. Returns the change in the effect's weight when the fitted values must follow it.
    pub(crate) fn update_c_hat<P: OracleProfile>(
        &mut self,
        l: usize,
        lbf: f64,
    ) -> Result<Option<f64>, Error> {
        let old = self.weights[l];
        let count = self.weights.len() as f64;
        let lbf = if lbf.is_finite() { lbf } else { 0.0 };
        let log_odds = match self.family {
            Family::BetaBinom { a_beta, b_beta } => {
                let mut others = self.weights.clone();
                others.remove(l);
                let k_others = reduce::sum::<P>(&others, false);
                (a_beta + k_others).ln() - (b_beta + count - 1.0 - k_others).ln() + lbf
            }
            Family::Poisson { a_g, b_g, .. } => digamma::<P>(a_g) - b_g.ln() - count.ln() + lbf,
        };
        let new = sigmoid(log_odds.clamp(-20.0, 20.0));
        if new.is_nan() {
            // R's `if (abs(new_c - old_c) > 1e-15)` stops on the NA.
            return Err(unsupported(
                "a slot prior under which a slot weight is not a number",
            ));
        }
        self.weights[l] = new;
        if let Family::Poisson {
            nu,
            update_schedule: SlotSchedule::Sequential,
            ..
        } = self.family
        {
            self.set_shape(nu + self.total::<P>());
        }
        let delta = new - old;
        Ok((delta.abs() > 1e-15).then_some(delta))
    }

    fn set_shape(&mut self, shape: f64) {
        if let Family::Poisson { a_g, .. } = &mut self.family {
            *a_g = shape;
        }
    }

    /// The end of `ibss_fit`'s loop over the effects: the batch update of the Gamma shape, then
    /// the skip threshold from the weight a slot without signal would have.
    pub(crate) fn end_of_sweep<P: OracleProfile>(&mut self, log: &mut Vec<Message>) {
        if let Family::Poisson {
            nu,
            update_schedule: SlotSchedule::Batch,
            ..
        } = self.family
        {
            self.set_shape(nu + self.total::<P>());
        }
        if self.skip_threshold_multiplier > 0.0 {
            let count = self.weights.len() as f64;
            let baseline_logodds = match self.family {
                Family::BetaBinom { a_beta, b_beta } => {
                    let k_total = self.total::<P>();
                    let approx = log_warned(a_beta + k_total, log)
                        - log_warned(b_beta + count - 1.0 - k_total, log);
                    let k_others = k_total - sigmoid(approx);
                    log_warned(a_beta + k_others, log)
                        - log_warned(b_beta + count - 1.0 - k_others, log)
                }
                Family::Poisson { a_g, b_g, .. } => digamma::<P>(a_g) - b_g.ln() - count.ln(),
            };
            self.skip_threshold = self.skip_threshold_multiplier * sigmoid(baseline_logodds);
        }
    }

    /// `slot_prior_elbo(model)`: the prior and entropy terms of the slot activities.
    pub(crate) fn elbo<P: OracleProfile>(&self) -> f64 {
        let count = self.weights.len() as f64;
        let eps = f64::EPSILON;
        let terms: Vec<f64> = self
            .weights
            .iter()
            .map(|&c| {
                let ch = c.min(1.0 - eps).max(eps);
                ch * ch.ln() + (1.0 - ch) * (1.0 - ch).ln()
            })
            .collect();
        let bern_entropy = -reduce::sum::<P>(&terms, false);
        match self.family {
            Family::BetaBinom { a_beta, b_beta } => {
                let k = self.total::<P>();
                let log_prior =
                    lbeta::<P>(a_beta + k, b_beta + count - k) - lbeta::<P>(a_beta, b_beta);
                log_prior + bern_entropy
            }
            Family::Poisson {
                c, nu, a_g, b_g, ..
            } => {
                let eq_log_mu = digamma::<P>(a_g) - b_g.ln();
                let eq_mu = a_g / b_g;
                let lhat = self.total::<P>();
                let rate = nu / c.max(1e-10);
                let gamma_prior =
                    (nu - 1.0) * eq_log_mu - rate * eq_mu + nu * rate.ln() - lgammafn::<P>(nu);
                let gamma_entropy =
                    a_g - b_g.ln() + lgammafn::<P>(a_g) + (1.0 - a_g) * digamma::<P>(a_g);
                let slot_prior = lhat * (eq_log_mu - count.ln());
                gamma_prior + gamma_entropy + slot_prior + bern_entropy
            }
        }
    }

    /// What `ibss_finalize` copies to the fit.
    pub(crate) fn into_fit<P: OracleProfile>(self) -> SlotFit {
        let c_hat_total = self.total::<P>();
        SlotFit {
            weights: self.weights,
            c_hat_total,
            posterior: match self.family {
                Family::BetaBinom { a_beta, b_beta } => SlotPosterior::BetaBinom { a_beta, b_beta },
                Family::Poisson { a_g, b_g, .. } => SlotPosterior::Poisson { a_g, b_g },
            },
        }
    }
}

#[cfg(all(test, oracle_profile))]
mod tests {
    use super::*;
    use crate::rmath::profile::Host as P;

    fn state(prior: &SlotPrior, l: usize) -> SlotState {
        SlotState::initialize::<P>(prior, l).unwrap()
    }

    /// `update_c_hat` clamps the log odds at 20 in both signs, so a weight never reaches 0 or
    /// 1, and an NA or infinite log Bayes factor counts as 0.
    #[test]
    fn slot_update_c_hat_clamps_the_log_odds_at_20() {
        let bb = SlotPrior::betabinom(None, None, None, 0.0).unwrap();
        let po = SlotPrior::poisson(2.0, None, SlotSchedule::Sequential, None, 0.0).unwrap();
        for prior in [&bb, &po] {
            let mut s = state(prior, 4);
            s.update_c_hat::<P>(0, 1e6).unwrap();
            assert_eq!(s.weights[0], 1.0 / (1.0 + (-20.0f64).exp()));
            assert!(s.weights[0] < 1.0);
            s.update_c_hat::<P>(1, -1e6).unwrap();
            assert_eq!(s.weights[1], 1.0 / (1.0 + 20.0f64.exp()));
            assert!(s.weights[1] > 0.0);
            // Just inside the clamp the weight still moves with the log odds.
            let mut inside = state(prior, 4);
            inside.update_c_hat::<P>(0, 15.0).unwrap();
            assert!(inside.weights[0] < s.weights[0]);
            // An infinite or missing log Bayes factor is the prior's own log odds.
            let (mut a, mut b, mut c) = (state(prior, 4), state(prior, 4), state(prior, 4));
            a.update_c_hat::<P>(2, 0.0).unwrap();
            b.update_c_hat::<P>(2, f64::INFINITY).unwrap();
            c.update_c_hat::<P>(2, crate::rmath::NA_REAL).unwrap();
            assert_eq!(a.weights, b.weights);
            assert_eq!(a.weights, c.weights);
        }
    }

    #[test]
    fn slot_initialize_starts_from_the_prior_mean_or_a_full_length_init() {
        let bb = SlotPrior::betabinom(None, None, Some(vec![0.9, 0.1]), 0.0).unwrap();
        assert_eq!(state(&bb, 2).weights, [0.9, 0.1]);
        assert_eq!(state(&bb, 3).weights, [1.0 / 3.0; 3]);
        // A prior mean of 1 is capped below 1, and C above L likewise.
        let po = SlotPrior::poisson(20.0, None, SlotSchedule::Batch, None, 0.0).unwrap();
        assert_eq!(state(&po, 5).weights, [1.0 - 1e-10; 5]);
        let refused = |prior: &SlotPrior, l: usize| {
            matches!(
                SlotState::initialize::<P>(prior, l),
                Err(Error::Unsupported(_))
            )
        };
        let negative = SlotPrior::betabinom(None, None, Some(vec![2.0, -1.0]), 0.0).unwrap();
        assert!(refused(&negative, 2));
        // Of another length it is not read, as in R.
        assert!(!refused(&negative, 3));
        // Above 1 it is replaced in the first iteration, as in R.
        let above = SlotPrior::betabinom(None, None, Some(vec![1.5, 0.2]), 0.0).unwrap();
        assert_eq!(state(&above, 2).weights, [1.5, 0.2]);
        let missing = SlotPrior::betabinom(None, None, Some(vec![f64::NAN]), 0.0).unwrap();
        assert!(refused(&missing, 1));
        assert!(refused(
            &SlotPrior::betabinom(None, None, None, f64::NAN).unwrap(),
            2
        ));
        let infinite = SlotPrior::betabinom(Some(f64::INFINITY), None, None, 0.0).unwrap();
        assert!(refused(&infinite, 2));
    }

    /// The Gamma shape follows the weights after each slot under the sequential schedule and
    /// once per iteration under the batch one.
    #[test]
    fn slot_schedules_update_the_gamma_shape() {
        let shape = |s: &SlotState| match s.family {
            Family::Poisson { a_g, .. } => a_g,
            Family::BetaBinom { .. } => unreachable!(),
        };
        let mut log = Vec::new();
        let seq = SlotPrior::poisson(2.0, Some(4.0), SlotSchedule::Sequential, None, 0.0).unwrap();
        let mut s = state(&seq, 4);
        assert_eq!(shape(&s), 6.0);
        s.update_c_hat::<P>(0, 3.0).unwrap();
        assert_eq!(shape(&s), 4.0 + s.total::<P>());
        let batch = SlotPrior::poisson(2.0, Some(4.0), SlotSchedule::Batch, None, 0.0).unwrap();
        let mut b = state(&batch, 4);
        b.update_c_hat::<P>(0, 3.0).unwrap();
        assert_eq!(shape(&b), 6.0);
        b.end_of_sweep::<P>(&mut log);
        assert_eq!(shape(&b), 4.0 + b.total::<P>());
        assert!(log.is_empty());
    }

    /// With every slot active and `b_beta` below 1 the baseline is the log of a negative
    /// number: R warns, and its next `if` on the threshold stops on the NA.
    #[test]
    fn slot_skip_threshold_of_a_negative_log_warns_and_is_refused() {
        let prior = SlotPrior::betabinom(Some(1.0), Some(0.3), Some(vec![1.0, 1.0]), 0.5).unwrap();
        let mut s = state(&prior, 2);
        assert_eq!(s.skips(0), Ok(false));
        let mut log = Vec::new();
        s.end_of_sweep::<P>(&mut log);
        assert_eq!(log, [Message::r_warning("NaNs produced")]);
        assert!(matches!(s.skips(0), Err(Error::Unsupported(_))));
    }
}
