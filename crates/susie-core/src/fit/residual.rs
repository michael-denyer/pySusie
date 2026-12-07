//! The residual variance update between IBSS iterations.
//!
//! Derived from: susieR 4134b03 `R/model_methods.R` (`update_model_variance.default`),
//! `R/generic_methods.R` (`update_variance_components.default`) and `R/susie_utils.R`
//! (`est_residual_variance`), outside SuSiE-inf and SuSiE-ash.

use crate::data::Error;
use crate::data::messages::{na_condition, stop};
use crate::data::params::Params;
use crate::rmath::ops::{r_max, r_min};

/// Clamps an estimated residual variance to `[residual_variance_lowerbound,
/// residual_variance_upperbound]` using R's `max`/`min` rules.
pub(crate) fn clamp_sigma2(estimate: f64, params: &Params) -> f64 {
    let floored = match params.residual_variance_lowerbound {
        Some(lower) => r_max(&[estimate, lower]),
        None => estimate,
    };
    r_min(&[floored, params.residual_variance_upperbound])
}

/// `update_model_variance.default`: the new `sigma2` from `get_ER2(data, model)`, which is the
/// value the objective just used because the model has not changed since. Returns `sigma2`
/// unchanged when the residual variance is fixed.
pub(crate) fn update_model_variance(
    params: &Params,
    n: f64,
    er2: f64,
    sigma2: f64,
) -> Result<f64, Error> {
    if !params.estimate_residual_variance {
        return Ok(sigma2);
    }
    let estimate = if let Some(prior) = params.nig {
        // The posterior mean of IG((alpha0 + n) / 2, (beta0 + ER2) / 2). R tests nothing here,
        // so a NaN goes on to the bounds and into the model.
        (prior.beta0 + er2) / (prior.alpha0 + n - 2.0)
    } else {
        let estimate = (1.0 / n) * er2;
        if estimate.is_nan() {
            return Err(na_condition());
        }
        if estimate < 0.0 {
            return Err(stop(
                "est_residual_variance() failed: the estimated value is negative",
            ));
        }
        estimate
    };
    Ok(clamp_sigma2(estimate, params))
}
