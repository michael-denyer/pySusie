//! The greedy-L outer loop: fit with `L_greedy` effects, then grow `L` by `L_greedy` per round,
//! each round started from the last, until an effect is empty or `L` reaches its maximum.
//!
//! Derived from: susieR 4134b03 `R/susie_workhorse.R:21-62`, outside the `verbose` table.

use super::finalize::SusieFit;
use super::ibss::FitContext;
use super::workhorse::{FitData, UnmappableSetup, workhorse_with};
use crate::data::Error;
use crate::data::params::{ModelInit, Params};
use crate::rmath::profile::OracleProfile;

/// What a round decides from its fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    /// `L` is at `params$L`.
    LMaxReached,
    /// Some effect's log Bayes factor is below `greedy_lbf_cutoff`, so `L` is large enough.
    Saturated,
    Grow,
}

/// The decision of one round: `lbf` is the round's `fit$lbf`.
pub(crate) fn action(current_l: f64, l_max: f64, lbf: &[f64], cutoff: f64) -> Action {
    // min(fit$lbf, na.rm = TRUE), which is Inf when every entry is missing.
    let mut min_lbf = f64::INFINITY;
    for &v in lbf {
        if v < min_lbf {
            min_lbf = v;
        }
    }
    if current_l >= l_max {
        Action::LMaxReached
    } else if min_lbf < cutoff {
        Action::Saturated
    } else {
        Action::Grow
    }
}

/// The greedy branch of `susie_workhorse`. Round one keeps the caller's `model_init`; every
/// later round starts from the fit before it. Each round is a full `susie_workhorse` without
/// `L_greedy`, so refinement runs inside every round when it is on.
pub(crate) fn greedy_rounds<P: OracleProfile, D: FitData>(
    data: &D,
    unmappable: &UnmappableSetup<'_>,
    params: &Params,
    step: i32,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let l_max = params.l;
    let step = f64::from(step);
    let mut current_l = step.min(l_max);
    let mut round = Params {
        l_greedy: None,
        ..params.clone()
    };
    loop {
        round.l = current_l;
        let fit = workhorse_with::<P, D>(data, unmappable, &round, ctx)?;
        if action(current_l, l_max, &fit.lbf, params.greedy_lbf_cutoff) != Action::Grow {
            return Ok(fit);
        }
        round.model_init = Some(ModelInit::from_fit(&fit));
        let next_l = (current_l + step).min(l_max);
        if next_l <= current_l || (l_max.is_infinite() && current_l >= data.p().value()) {
            return Err(crate::data::messages::unsupported(
                "greedy L with no further increase in the number of fitted effects",
            ));
        }
        current_l = next_l;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_action_follows_the_r_order_of_checks() {
        // L at its maximum wins over an empty effect.
        assert_eq!(action(4.0, 4.0, &[0.0, 5.0], 0.1), Action::LMaxReached);
        assert_eq!(action(2.0, 4.0, &[0.05, 5.0], 0.1), Action::Saturated);
        assert_eq!(action(2.0, 4.0, &[0.1, 5.0], 0.1), Action::Grow);
        // A missing log Bayes factor is skipped, and all missing means grow.
        assert_eq!(action(2.0, 4.0, &[f64::NAN, 5.0], 0.1), Action::Grow);
        assert_eq!(action(2.0, 4.0, &[f64::NAN], 0.1), Action::Grow);
    }
}
