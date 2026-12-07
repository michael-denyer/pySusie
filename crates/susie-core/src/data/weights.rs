//! Prior weights and the null weight, shared by the three constructors.
//!
//! Derived from: susieR 2.0.0 R/susie_constructors.R:21 (`normalize_null_weight`) and :51
//! (`normalize_prior_weights`).

use super::messages::{self, Error, na_condition, stop};
use super::robj::Vector;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The result of `normalize_null_weight`: `null_weight` is `None` for R's `NULL` (a weight of 0),
/// and `prior_weights` has the null column's weight appended, with an empty name, when one is
/// added.
pub(crate) struct NullWeight {
    pub null_weight: Option<f64>,
    pub prior_weights: Option<Vector<'static>>,
}

impl NullWeight {
    pub fn add_null(&self) -> bool {
        self.null_weight.is_some()
    }
}

/// True when `normalize_null_weight` would add a null column, or would stop on the weight. A
/// constructor uses it to size its one working copy before the weight is validated.
pub(crate) fn may_add_null(null_weight: f64) -> bool {
    null_weight != 0.0
}

/// `normalize_null_weight(null_weight, prior_weights, p)`.
pub(crate) fn normalize_null_weight(
    null_weight: f64,
    prior_weights: Option<Vector<'static>>,
    p: usize,
) -> Result<NullWeight, Error> {
    if null_weight.is_nan() {
        return Err(stop(messages::NULL_WEIGHT_NUMERIC));
    }
    if null_weight == 0.0 {
        return Ok(NullWeight {
            null_weight: None,
            prior_weights,
        });
    }
    if !(0.0..1.0).contains(&null_weight) {
        return Err(stop(messages::NULL_WEIGHT_RANGE));
    }
    let keep = 1.0 - null_weight;
    let pw = match prior_weights {
        None => Vector::new(vec![keep / p as f64; p]),
        Some(pw) => pw.map(|w| w * keep),
    };
    Ok(NullWeight {
        null_weight: Some(null_weight),
        prior_weights: Some(pw.push(null_weight)),
    })
}

/// `normalize_prior_weights(prior_weights, p)`: uniform when absent, then divided by their sum.
/// `p` is R's `p`, an integer or, after the null column, a double.
pub(crate) fn normalize_prior_weights<P: OracleProfile>(
    prior_weights: Option<Vector<'static>>,
    p: usize,
) -> Result<Vector<'static>, Error> {
    let pw = prior_weights.unwrap_or_else(|| Vector::new(vec![1.0 / p as f64; p]));
    if pw.len() != p {
        return Err(stop(messages::PRIOR_WEIGHTS_LENGTH));
    }
    // `all(pw == 0)`: FALSE once an entry is nonzero, NA when the rest are NaN.
    let all_zero = if pw.data.iter().any(|&w| !w.is_nan() && w != 0.0) {
        Some(false)
    } else if pw.data.iter().any(|w| w.is_nan()) {
        None
    } else {
        Some(true)
    };
    if all_zero.ok_or_else(na_condition)? {
        return Err(stop(messages::PRIOR_WEIGHTS_ZERO));
    }
    let total = reduce::sum::<P>(&pw.data, false);
    Ok(pw.map(|w| w / total))
}
