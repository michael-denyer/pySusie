//! The convergence check that follows each IBSS iteration.
//!
//! Derived from: susieR 4134b03 `R/model_methods.R` (`check_convergence.default`) and
//! `R/susie_utils.R` (`check_alpha_pip_cycle_convergence`), without `verbose` output. The loop
//! applies the `lambda_bias` guard of the `R_mismatch` path.

use super::ibss::Model;
use super::ser::r_max;
use crate::data::messages::na_condition;
use crate::data::params::{Convergence, ConvergenceConfig};
use crate::data::{Error, Message};
use crate::post::pip::susie_get_pip;
use crate::rmath::cfmt::format_exp;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;

/// `check_alpha_pip_cycle_convergence`'s default for `params$pip_stall_window`, which `susie()`
/// never sets.
const CYCLE_WINDOW: usize = 5;

/// `model$runtime`: what one iteration's check leaves for the next.
pub(crate) struct Runtime {
    pub prev_elbo: f64,
    pub prev_alpha: Mat,
    /// `alpha_history` and `pip_history`, which exist once the alpha and PIP check has run.
    history: Option<Vec<(Mat, Vec<f64>)>>,
}

impl Runtime {
    pub(crate) fn new(alpha: &Mat) -> Runtime {
        Runtime {
            prev_elbo: f64::NEG_INFINITY,
            prev_alpha: alpha.clone(),
            history: None,
        }
    }
}

/// `format(x, digits = 3, scientific = TRUE)` for a positive finite number: up to three
/// significant digits, without trailing zeros, and an exponent of at least two digits.
fn format_sci3(x: f64) -> String {
    let s = format_exp(x, 2);
    let (mantissa, exponent) = s.split_once('e').expect("exponent present");
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    format!("{mantissa}e{exponent}")
}

/// R's `if (a < b)`, which stops when either side is NaN.
fn r_lt(a: f64, b: f64) -> Result<bool, Error> {
    if a.is_nan() || b.is_nan() {
        Err(na_condition())
    } else {
        Ok(a < b)
    }
}

/// `check_convergence.default(data, params, model, elbo, iter)`, with `elbo[iter + 1]` as
/// `elbo_now`. Sets `model.converged` and, on the alpha and PIP path, `model.convergence_reason`.
/// Returns whether it replaced `model.alpha` by its average over a cycle.
pub(crate) fn check_convergence<P: OracleProfile>(
    cfg: ConvergenceConfig,
    model: &mut Model,
    runtime: &mut Runtime,
    elbo_now: f64,
    iter: usize,
    log: &mut Vec<Message>,
) -> Result<bool, Error> {
    if iter == 1 {
        model.converged = false;
        return Ok(false);
    }
    let elbo_diff = elbo_now - runtime.prev_elbo;
    let elbo_failed = elbo_diff.is_nan() || elbo_diff.is_infinite();
    let by_pip = cfg.method == Convergence::Pip;
    if by_pip || elbo_failed {
        if !by_pip {
            log.push(Message::warning(format!(
                "Iteration {iter} produced an NA/infinite ELBO value. Using pip-based \
                 convergence this iteration."
            )));
        }
        return alpha_pip_cycle::<P>(cfg, model, runtime, log);
    }
    if elbo_diff < -cfg.tol {
        log.push(Message::warning(format!(
            "ELBO decreased by {} at iteration {iter}",
            format_exp(-elbo_diff, 2)
        )));
    }
    model.converged = elbo_diff >= 0.0 && elbo_diff < cfg.tol;
    Ok(false)
}

/// The coordinate guard of `check_convergence.default`: when `lambda_bias_diff > tol` on a check
/// that converged, clear `model.converged` so one more iteration runs.
pub(crate) fn apply_lambda_guard(
    cfg: ConvergenceConfig,
    model: &mut Model,
    diff: Option<f64>,
) -> Result<(), Error> {
    if let Some(diff) = diff
        && model.converged
    {
        if diff.is_nan() {
            return Err(na_condition());
        }
        if diff > cfg.tol {
            model.converged = false;
            if cfg.method == Convergence::Pip {
                model.convergence_reason =
                    Some(format!("lambda_infl_changed({})", format_sci3(diff)));
            }
        }
    }
    Ok(())
}

/// `max(max(abs(alpha - alpha_old)), max(abs(pip - pip_old)))`.
fn state_diff(
    alpha: &Mat,
    pip: &[f64],
    alpha_old: &Mat,
    pip_old: &[f64],
    log: &mut Vec<Message>,
) -> f64 {
    let mut max_abs_diff = |x: &[f64], y: &[f64]| {
        let diffs: Vec<_> = x.iter().zip(y).map(|(a, b)| (a - b).abs()).collect();
        if diffs.is_empty() {
            log.push(Message::r_warning(
                "no non-missing arguments to max; returning -Inf",
            ));
            f64::NEG_INFINITY
        } else {
            r_max(&diffs)
        }
    };
    r_max(&[
        max_abs_diff(alpha.data(), alpha_old.data()),
        max_abs_diff(pip, pip_old),
    ])
}

/// `check_alpha_pip_cycle_convergence`: converged when alpha and the PIPs moved less than `tol`
/// since the last iteration, or since an iteration up to five back, in which case alpha becomes
/// the average over that cycle. Returns whether it did.
fn alpha_pip_cycle<P: OracleProfile>(
    cfg: ConvergenceConfig,
    model: &mut Model,
    runtime: &mut Runtime,
    log: &mut Vec<Message>,
) -> Result<bool, Error> {
    let tol = cfg.tol;
    let null_index = model.null_column();
    let v = model.v.clone();
    // The PIPs of an earlier alpha are taken with the model's current slot weights, as R's
    // `tmp <- model; tmp$alpha <- alpha` does.
    let slot_weights = model.slot.as_ref().map(|slot| slot.weights.clone());
    let pip_of = |alpha: &Mat| {
        susie_get_pip::<P>(
            alpha.as_ref(),
            Some(&v),
            null_index,
            None,
            false,
            cfg.prior_tol,
            slot_weights.as_deref(),
        )
        .expect("the model has one V per effect")
    };

    let mut current_pip = pip_of(&model.alpha);
    let history = runtime.history.get_or_insert_with(|| {
        let pip = pip_of(&runtime.prev_alpha);
        vec![(runtime.prev_alpha.clone(), pip)]
    });

    let max_lag = CYCLE_WINDOW.min(history.len());
    let (last_alpha, last_pip) = history.last().expect("the history is never empty");
    let last_diff = state_diff(&model.alpha, &current_pip, last_alpha, last_pip, log);
    let mut reason = None;
    let mut averaged = false;
    if r_lt(last_diff, tol)? {
        reason = Some("alpha_pip_fixed_point".to_string());
    } else {
        for lag in 2..=max_lag {
            let (old_alpha, old_pip) = &history[history.len() - lag];
            let lag_diff = state_diff(&model.alpha, &current_pip, old_alpha, old_pip, log);
            if r_lt(lag_diff, tol)? {
                reason = Some(format!("alpha_pip_cycle_{lag}"));
                // Reduce(`+`, c(tail(alpha_history, lag - 1), list(current_alpha))) / lag
                let tail = &history[history.len() - (lag - 1)..];
                let mut sum = tail[0].0.clone();
                for later in tail[1..]
                    .iter()
                    .map(|(a, _)| a)
                    .chain(std::iter::once(&model.alpha))
                {
                    for (s, x) in sum.data_mut().iter_mut().zip(later.data()) {
                        *s += x;
                    }
                }
                for s in sum.data_mut() {
                    *s /= lag as f64;
                }
                model.alpha = sum;
                averaged = true;
                current_pip = pip_of(&model.alpha);
                break;
            }
        }
    }
    model.converged = reason.is_some();
    model.convergence_reason = reason;
    history.push((model.alpha.clone(), current_pip));
    if history.len() > CYCLE_WINDOW {
        let drop = history.len() - CYCLE_WINDOW;
        history.drain(..drop);
    }
    Ok(averaged)
}

#[cfg(test)]
mod tests;
