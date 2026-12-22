//! The per-effect prior variance update of the Gaussian scalar-prior SER.
//!
//! Derived from: susieR 4134b03 `R/single_effect_regression.R` (`optimize_scalar_prior_variance`,
//! `optimize_prior_variance.default`, `pre_loglik_prior_hook.default`,
//! `post_loglik_prior_hook.default`) and `R/generic_methods.R`
//! (`em_update_prior_variance.default`).

use std::fmt;

use super::SQRT_DBL_EPSILON;
use crate::data::params::PriorMethod;
use crate::rmath::brent::optim_brent;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// Brent's bounds on log V, `optim_bounds` in `compute_ser_statistics` for every data type
/// outside SuSiE-inf.
const LOG_V_BOUNDS: (f64, f64) = (-30.0, 15.0);

/// The prior variance the SER fits with, and any warnings Brent raised while finding it.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorUpdate {
    pub v: f64,
    pub warnings: Vec<&'static str>,
}

/// The update `pre_loglik_prior_hook` makes before the SER's likelihood, given `lbf_model(V)`,
/// the SER's model-level log Bayes factor at prior variance `V`.
///
/// `Optim` maximizes over log V on [-30, 15] with `optim(method = "Brent")` and keeps `v_init`
/// when the optimum is worse than `log(v_init)` (`R/single_effect_regression.R:263`). `Optim` and
/// `Simple` then set V to 0 when the null model is at least as good, after adding
/// `check_null_threshold` (`:292`). `Em` and `None` leave `v_init` unchanged here; `Em` updates
/// after the posterior moments, through [`em_update`]. R ignores `optim_init` for the Brent method,
/// so it is not an input.
///
/// Either comparison stops R when one side is NaN, which this returns as [`MissingValue`].
pub fn pre_loglik_update<P: OracleProfile>(
    method: PriorMethod,
    v_init: f64,
    check_null_threshold: f64,
    mut lbf_model: impl FnMut(f64) -> f64,
) -> Result<PriorUpdate, MissingValue> {
    let (v, warnings) = match method {
        PriorMethod::Em | PriorMethod::None => {
            return Ok(PriorUpdate {
                v: v_init,
                warnings: Vec::new(),
            });
        }
        PriorMethod::Simple => (v_init, Vec::new()),
        PriorMethod::Optim => {
            let (log_v, warnings) = search_prior_variance::<P>(
                |log_v| -lbf_model(log_v.exp()),
                LOG_V_BOUNDS,
                v_init.ln(),
            )?;
            (log_v.map_or(v_init, f64::exp), warnings)
        }
    };
    apply_null_check(v, check_null_threshold, warnings, lbf_model)
}

/// `optim(method = "Brent")` over `bounds`, shared by Gaussian SER and SuSiE-inf: the optimum, or
/// `None` when `neg_loglik` is smaller at `init`, and the warnings Brent raised. Stops on NaN.
pub(crate) fn search_prior_variance<P: OracleProfile>(
    mut neg_loglik: impl FnMut(f64) -> f64,
    bounds: (f64, f64),
    init: f64,
) -> Result<(Option<f64>, Vec<&'static str>), MissingValue> {
    // optim's default reltol is sqrt(.Machine$double.eps).
    let opt = optim_brent::<P>(&mut neg_loglik, bounds.0, bounds.1, SQRT_DBL_EPSILON)
        .expect("the bounds and reltol are finite constants");
    let (opt_value, init_value) = (neg_loglik(opt.argmin), neg_loglik(init));
    match r_if(opt_value, init_value, |a, b| a > b) {
        Some(true) => Ok((None, opt.warnings)),
        Some(false) => Ok((Some(opt.argmin), opt.warnings)),
        None => Err(MissingValue {
            warnings: opt.warnings,
        }),
    }
}

/// `check_null_threshold` comparison shared by Gaussian SER and SuSiE-inf: sets `V = 0` when
/// `lbf_model(0) + check_null_threshold >= lbf_model(v)`, stopping on NaN.
pub(crate) fn apply_null_check(
    v: f64,
    check_null_threshold: f64,
    warnings: Vec<&'static str>,
    mut lbf_model: impl FnMut(f64) -> f64,
) -> Result<PriorUpdate, MissingValue> {
    match r_if(
        lbf_model(0.0) + check_null_threshold,
        lbf_model(v),
        |a, b| a >= b,
    ) {
        Some(null_wins) => Ok(PriorUpdate {
            v: if null_wins { 0.0 } else { v },
            warnings,
        }),
        None => Err(MissingValue { warnings }),
    }
}

/// R's `if (cmp(a, b))`: `None` where R stops, because a comparison with NaN is NA.
fn r_if(a: f64, b: f64, cmp: impl Fn(f64, f64) -> bool) -> Option<bool> {
    (!a.is_nan() && !b.is_nan()).then(|| cmp(a, b))
}

/// R's error when a comparison in the prior variance update meets a NaN log Bayes factor, with the
/// warnings Brent raised before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingValue {
    pub warnings: Vec<&'static str>,
}

impl fmt::Display for MissingValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("missing value where TRUE/FALSE needed")
    }
}

impl std::error::Error for MissingValue {}

/// The EM update of `post_loglik_prior_hook`: `sum(alpha * mu2)`, the posterior second moment of
/// the effect, from the posterior computed at the old V. No null check follows it.
pub fn em_update<P: OracleProfile>(alpha: &[f64], mu2: &[f64]) -> f64 {
    let terms: Vec<f64> = alpha.iter().zip(mu2).map(|(a, m)| a * m).collect();
    reduce::sum::<P>(&terms, false)
}
