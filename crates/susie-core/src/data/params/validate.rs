//! `validate_and_override_params`: scalar/vector checks, unmappable/slot overrides, and NIG
//! prior overrides, in susieR's exact evaluation order.
//!
//! Derived from: susieR 2.0.0 R/susie_utils.R:622-854 (`validate_and_override_params`).

use super::super::messages::{self, Error, Message, na_condition, stop, unsupported};
use super::super::robj::RScalar;
use super::super::slot_prior::SlotPrior;
use super::enums::{Convergence, PriorMethod, ResidualMethod, Unmappable};
use super::options::CommonOptions;
use super::{NigPrior, Params, ParamsInput, PriorSpec};

/// The options that open `validate_and_override_params`, as that function leaves them.
pub(super) struct Checked {
    pub prior_tol: f64,
    pub tol: f64,
    pub cs_extension_corr: Option<f64>,
    pub l_greedy: Option<i32>,
    pub greedy_lbf_cutoff: f64,
    pub residual_variance_upperbound: f64,
    pub scaled_prior_variance: Vec<f64>,
}

impl Checked {
    /// The opening checks of `validate_and_override_params`, in R's order, on the options and
    /// the constructor's `L`, `residual_variance_upperbound` and `scaled_prior_variance`. Each
    /// `is.numeric()` test refuses a value that is not a double, and `L_greedy` is capped at `L`.
    pub(super) fn of(
        c: &CommonOptions,
        v: &ParamsInput,
        log: &mut Vec<Message>,
    ) -> Result<Checked, Error> {
        let prior_tol = *c.prior_tol.numeric(messages::PRIOR_TOL_NOT_NUMERIC)?;
        if r_if(lt(prior_tol, 0.0))? {
            return Err(stop(messages::PRIOR_TOL_NEGATIVE));
        }

        let use_nig = c.estimate_residual_method == ResidualMethod::Nig;
        if c.tol.is_none() && use_nig {
            log.push(Message::hint(messages::NIG_TOL));
        }
        let tol = match &c.tol {
            Some(tol) => *tol.numeric(messages::TOL_INVALID)?,
            None if use_nig => 1e-6,
            None => 1e-4,
        };
        if !tol.is_finite() || tol < 0.0 {
            return Err(stop(messages::TOL_INVALID));
        }

        let cs_extension_corr = c
            .cs_extension_corr
            .as_ref()
            .map(|t| t.numeric(messages::CS_EXTENSION_CORR_INVALID).copied())
            .transpose()?;
        if cs_extension_corr.is_some_and(|t| !t.is_finite() || !(0.0..=1.0).contains(&t)) {
            return Err(stop(messages::CS_EXTENSION_CORR_INVALID));
        }

        let mut l_greedy = None;
        if let Some(step) = &c.l_greedy {
            let step = *step.numeric(messages::L_GREEDY_INVALID)?;
            // `step != as.integer(step)` is NA, and `if` fails, above the integer range.
            if !step.is_finite() || step < 1.0 {
                return Err(stop(messages::L_GREEDY_INVALID));
            }
            if step >= 2_147_483_648.0 {
                return Err(na_condition());
            }
            if step != step.trunc() {
                return Err(stop(messages::L_GREEDY_INVALID));
            }
            let mut step = step as i32;
            if r_if(lt(v.l, f64::from(step)))? {
                log.push(Message::hint(messages::L_GREEDY_ABOVE_L));
                step = v.l as i32;
            }
            l_greedy = Some(step);
        }

        let greedy_lbf_cutoff = *c
            .greedy_lbf_cutoff
            .numeric(messages::GREEDY_CUTOFF_INVALID)?;
        if !greedy_lbf_cutoff.is_finite() {
            return Err(stop(messages::GREEDY_CUTOFF_INVALID));
        }

        let residual_variance_upperbound = *v
            .residual_variance_upperbound
            .numeric(messages::UPPERBOUND_NOT_NUMERIC)?;
        // `if (upperbound <= 0)`.
        if r_if(lt(0.0, residual_variance_upperbound).map(|positive| !positive))? {
            return Err(stop(messages::UPPERBOUND_NOT_POSITIVE));
        }

        // `!is.numeric(spv) || any(spv < 0)`: `any()` is TRUE when one entry is negative, and NA
        // when none is but one is NaN.
        let spv = v.scaled_prior_variance.numeric(messages::SPV_NEGATIVE)?;
        let any_negative = if spv.iter().any(|&v| v < 0.0) {
            Some(true)
        } else if spv.iter().any(|v| v.is_nan()) {
            None
        } else {
            Some(false)
        };
        if r_if(any_negative)? {
            return Err(stop(messages::SPV_NEGATIVE));
        }
        let spv_len = spv.len() as f64;
        if spv_len != 1.0 && r_if((!v.l.is_nan()).then_some(spv_len != v.l))? {
            return Err(stop(messages::SPV_LENGTH));
        }

        Ok(Checked {
            prior_tol,
            tol,
            cs_extension_corr,
            l_greedy,
            greedy_lbf_cutoff,
            residual_variance_upperbound,
            scaled_prior_variance: spv.clone(),
        })
    }
}

/// R's `if (cond)`: an error when the condition is `NA`, as a comparison with `NaN` is.
fn r_if(cond: Option<bool>) -> Result<bool, Error> {
    cond.ok_or_else(na_condition)
}

/// R's `a < b`, `NA` when either side is `NaN`.
fn lt(a: f64, b: f64) -> Option<bool> {
    (!a.is_nan() && !b.is_nan()).then_some(a < b)
}

/// `validate_and_override_params` after [`Checked::of`]: unmappable/slot overrides, then NIG.
pub(super) fn validate_and_override_params(
    params: &mut Params,
    c: &CommonOptions,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    apply_unmappable_and_slot_overrides(params, log)?;
    if !params.estimate_prior_variance
        && let PriorSpec::Scalar { method, .. } = &mut params.prior
    {
        *method = PriorMethod::None;
    }
    if params.estimate_residual_method == ResidualMethod::Nig {
        apply_nig_overrides(params, c, log)?;
    }
    Ok(())
}

/// SuSiE-ash default slot prior, slot/unmappable convergence hints, and inf-specific stops.
fn apply_unmappable_and_slot_overrides(
    params: &mut Params,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    // SuSiE-ash takes a Beta-Binomial slot prior at its defaults when the call gives none.
    if params.unmappable_effects == Unmappable::Ash && params.slot_prior.is_none() {
        params.slot_prior = Some(SlotPrior::betabinom(None, None, None, 0.0)?);
    }
    let inf = params.unmappable_effects == Unmappable::Inf;
    let unmappable = params.unmappable_effects != Unmappable::None;
    if let Some(hint) = params
        .slot_prior
        .as_ref()
        .and_then(|p| p.default_hint(params.l))
    {
        log.push(Message::hint(hint));
    }
    if (unmappable || params.slot_prior.is_some()) && params.convergence.method != Convergence::Pip
    {
        log.push(Message::hint(if unmappable {
            messages::INF_FORCES_PIP
        } else {
            messages::SLOT_FORCES_PIP
        }));
        params.convergence.method = Convergence::Pip;
    }
    if inf && !params.estimate_residual_variance {
        log.push(Message::hint(messages::INF_ESTIMATES_RESIDUAL_VARIANCE));
        params.estimate_residual_variance = true;
    }
    if unmappable && params.refine {
        return Err(stop(messages::INF_REFINE));
    }
    if inf && params.estimate_residual_method == ResidualMethod::Mle {
        return Err(stop(messages::INF_MLE));
    }
    Ok(())
}

/// NIG inverse-gamma hyperparameter validation and convergence/prior-method overrides.
fn apply_nig_overrides(
    params: &mut Params,
    c: &CommonOptions,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    let n = params.n.value();
    if !n.is_finite() || n < 1.0 {
        return Err(stop(messages::nig_needs_n(&params.n.r_str())));
    }
    let default = RScalar::Dbl(1.0 / n.sqrt());
    let alpha0 = c.alpha0.clone().unwrap_or_else(|| default.clone());
    let beta0 = c.beta0.clone().unwrap_or(default);
    let proper = |x: f64| x.is_finite() && x > 0.0;
    match (&alpha0, &beta0) {
        (RScalar::Dbl(a), RScalar::Dbl(b)) if proper(*a) && proper(*b) => {
            params.nig = Some(NigPrior {
                alpha0: *a,
                beta0: *b,
            });
        }
        _ => {
            return Err(stop(messages::nig_prior_improper(
                &alpha0.pasted(),
                &beta0.pasted(),
            )));
        }
    }
    // susieR runs the Gaussian mixture SER under the NIG objective. The fit is inconsistent, and
    // with one effect its ELBO is all NA. The refusal comes after the NIG method's own stops.
    if matches!(params.prior, PriorSpec::FixedMixture { .. }) {
        return Err(unsupported(
            "prior_variance_grid with estimate_residual_method = \"NIG\"",
        ));
    }
    if !params.estimate_residual_variance {
        log.push(Message::hint(messages::NIG_ESTIMATES_RESIDUAL_VARIANCE));
        params.estimate_residual_variance = true;
    }
    // `params$L > 1`, an error when L is NA.
    if r_if(lt(1.0, params.l))? && params.convergence.method != Convergence::Pip {
        log.push(Message::hint(messages::NIG_FORCES_PIP));
        params.convergence.method = Convergence::Pip;
    }
    if params.estimate_prior_variance
        && let PriorSpec::Scalar { method, .. } = &mut params.prior
        && *method != PriorMethod::Em
    {
        log.push(Message::hint(messages::NIG_FORCES_EM));
        *method = PriorMethod::Em;
    }
    Ok(())
}
