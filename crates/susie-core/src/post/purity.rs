//! Purity of a credible set: the minimum, mean and median absolute correlation among its
//! variables.
//!
//! Derived from: susieR 2.0.0 `R/susie_utils.R:137` (`safe_cov2cor`), `:158` (`safe_cor`),
//! `:2601` (`resolve_n_purity`) and `:2621` (`get_purity`).

use super::corr::PreparedCorr;
use super::cs::CsCorr;
use super::{Messages, PostError};
use crate::data::Message;
use crate::data::params::NPurity;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::{self, SafeCorNa};
use crate::rmath::profile::OracleProfile;
use crate::rmath::rng::MersenneTwister;

pub(super) use crate::rmath::ops::inverse_or_zero;

/// `resolve_n_purity(n_purity, n_samples, n_vars)`, which is at least 1 and at most `n_vars`. A
/// positive number caps the set at its floor, and zero or a negative number keeps every variable.
pub fn resolve_n_purity(
    n_purity: NPurity,
    n_samples: usize,
    n_vars: usize,
) -> Result<usize, PostError> {
    let vars = n_vars as f64;
    let cap = match n_purity {
        NPurity::Auto => {
            let memory_budget = 512.0 * (1024.0 * 1024.0);
            let n = n_samples.max(1) as f64;
            let cap = vars
                .min(500f64.max((2e10 / n).sqrt()))
                .min(memory_budget / (16.0 * n))
                .min((memory_budget / 32.0).sqrt());
            1f64.max(cap.floor())
        }
        NPurity::Value(x) if x.is_nan() => return Err(PostError::NPurity),
        NPurity::Value(x) if x > 0.0 => 1f64.max(vars.min(x.floor())),
        NPurity::Value(_) => vars,
    };
    Ok(cap as usize)
}

/// `get_purity(pos, X, Xcorr, squared, n)`: the minimum, mean and median of the absolute
/// correlations (squared when `squared`) between the variables in `pos`. A set larger than
/// `n_purity` is first subsampled with `sample(pos, n)`, which draws from `rng`.
///
/// With a one-row X, R's correlation block is 1 by 1 and its upper triangle empty; susieR then
/// calls `Rfast::med` on the empty vector, which segfaults the oracle. This returns the warning
/// and the error that susieR's NaN check would raise after it.
pub fn get_purity<P: OracleProfile>(
    pos: &[usize],
    corr: CsCorr<'_>,
    squared: bool,
    n_purity: NPurity,
    rng: &mut MersenneTwister,
    msgs: &mut Messages,
) -> Result<[f64; 3], PostError> {
    let prepared = PreparedCorr::prepare(corr, false, msgs)?;
    prepared.purity::<P>(pos, squared, n_purity, rng, msgs)
}

/// `safe_cor(X)`: `Rfast::cora(X)`, unless some column's centered sum of squares is exactly 0.
/// Then the columns are centered and scaled by hand, a constant column scaled by 0, and
/// `crossprod(X_scaled) / n` gets a unit diagonal.
pub fn safe_cor<P: OracleProfile>(x: MatRef<'_>, msgs: &mut Messages) -> Result<Mat, PostError> {
    let (r, warned) = ops::safe_cor::<P>(x).map_err(|SafeCorNa| PostError::MissingValue)?;
    if warned {
        msgs.push(Message::r_warning("NaNs produced"));
    }
    Ok(r)
}

/// `safe_cov2cor(V)`: `V[j, i] * d_inv[j] * d_inv[i]` at (i, j), where `d_inv` is `1 / sqrt(diag(V))`
/// with zeros kept at 0, and a unit diagonal.
pub fn safe_cov2cor(v: MatRef<'_>, msgs: &mut Messages) -> Mat {
    let (r, warned) = ops::safe_cov2cor(v);
    if warned {
        msgs.push(Message::r_warning("NaNs produced"));
    }
    r
}
