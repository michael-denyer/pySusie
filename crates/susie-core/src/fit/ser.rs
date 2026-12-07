//! The Gaussian single-effect regression for one effect, over plain slices. `mixture` holds the
//! regression under a fixed mixture prior.
//!
//! Derived from: susieR 4134b03 `R/single_effect_regression.R` (`single_effect_regression`,
//! `gaussian_ser_lbf`, `apply_ser_lbf`, `gaussian_ser_moments`,
//! `gaussian_ser_posterior_e_loglik`), `R/susie_utils.R` (`lbf_stabilization`,
//! `compute_posterior_weights`), `R/individual_data_methods.R` and `R/sufficient_stats_methods.R`
//! (`compute_ser_statistics`, `loglik`, `calculate_posterior_moments`, `SER_posterior_e_loglik.ss`),
//! `R/generic_methods.R` (`compute_kl.default`), and R 4.5.2 `src/main/summary.c` (`rmax`).

use super::SQRT_DBL_EPSILON;
use super::prior::{self, MissingValue, PriorMethod, PriorUpdate};
use crate::rmath::mat::Mat;
use crate::rmath::ops::lbf_one;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// What `compute_residuals` leaves on the model for effect l, which is everything the SER reads
/// from the data.
#[derive(Clone, Copy, Debug)]
pub struct SerInput<'a> {
    /// `model$residuals`: `X'r` on the individual path, `X'y - X'X b_{-l}` on the ss path.
    pub residuals: &'a [f64],
    /// `model$predictor_weights`, the constructor's `attr(X, "d")`, or for sufficient statistics
    /// `attr(XtX, "d")` (`attr(X, "d")` when the data object has no `XtX`).
    pub predictor_weights: &'a [f64],
    /// `model$residual_variance`, which `compute_residuals` sets to `sigma2`.
    pub residual_variance: f64,
    /// `log(model$pi + sqrt(.Machine$double.eps))`, from [`log_prior_weights`].
    pub log_prior_weights: &'a [f64],
    /// `model$shat2_inflation`, which `compute_residuals` leaves under `R_finite` or
    /// `R_mismatch`. It multiplies `shat2`, and it is the NIG formulas' `tau`.
    pub inflation: Option<&'a [f64]>,
}

/// What `single_effect_regression` stores for effect l, before `compute_kl`.
#[derive(Clone, Debug, PartialEq)]
pub struct SerOutput {
    /// `model$alpha[l, ]`.
    pub alpha: Vec<f64>,
    /// `model$mu[l, ]`.
    pub mu: Vec<f64>,
    /// `model$mu2[l, ]`.
    pub mu2: Vec<f64>,
    /// `model$lbf_variable[l, ]`.
    pub lbf_variable: Vec<f64>,
    /// `model$lbf[l]`.
    pub lbf_model: f64,
    /// `model$V[l]`. Under EM, alpha, mu, mu2 and both log Bayes factors come from the old V.
    pub v: f64,
    /// Warnings `optim` raised for a non-finite objective, in order.
    pub warnings: Vec<&'static str>,
    /// `model$lbf_grid[[l]]`, p by K: each variable's log Bayes factor at each prior variance
    /// of a fixed mixture prior. `None` on the scalar-prior path.
    pub lbf_grid: Option<Mat>,
}

/// `log(prior_weights + sqrt(.Machine$double.eps))`, which `lbf_stabilization` recomputes on every
/// call. It depends only on `model$pi`, so a fit computes it once.
pub fn log_prior_weights(prior_weights: &[f64]) -> Vec<f64> {
    prior_weights
        .iter()
        .map(|&w| (w + SQRT_DBL_EPSILON).ln())
        .collect()
}

/// `compute_ser_statistics`, and the betahat `calculate_posterior_moments` forms. The field docs
/// give what [`SerStats::of`] computes. `susie_rss_lambda` builds its own, with one betahat for
/// both.
#[derive(Clone, Debug, PartialEq)]
pub struct SerStats {
    /// `(1 / predictor_weights) * residuals`, which the log Bayes factors use.
    pub betahat: Vec<f64>,
    /// `residuals / predictor_weights`, which the posterior moments use. It can differ from
    /// `betahat` in the last bit. The mixture SER does not read it, because R's
    /// `calculate_posterior_moments_mixture_common` takes its moments from `ser_stats$betahat`.
    pub moments_betahat: Vec<f64>,
    /// `residual_variance / predictor_weights`, times the inflation when there is one.
    pub shat2: Vec<f64>,
}

impl SerStats {
    pub fn of(input: &SerInput<'_>) -> SerStats {
        let pw = input.predictor_weights;
        let shat2 = pw.iter().map(|&w| input.residual_variance / w);
        SerStats {
            betahat: pw
                .iter()
                .zip(input.residuals)
                .map(|(&w, &r)| (1.0 / w) * r)
                .collect(),
            moments_betahat: input
                .residuals
                .iter()
                .zip(pw)
                .map(|(&r, &w)| r / w)
                .collect(),
            shat2: match input.inflation {
                Some(inflation) => {
                    debug_assert_eq!(inflation.len(), pw.len(), "one inflation per variable");
                    shat2.zip(inflation).map(|(s, i)| s * i).collect()
                }
                None => shat2.collect(),
            },
        }
    }
}

pub use crate::rmath::ops::gaussian_ser_lbf;
pub(crate) use crate::rmath::ops::r_max;

/// One element of `lbf_stabilization`'s log posterior odds.
fn lpo_one(lbf: f64, log_prior_weight: f64, shat2: f64) -> f64 {
    if shat2.is_infinite() {
        log_prior_weight
    } else {
        lbf + log_prior_weight
    }
}

/// What `lbf_stabilization` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Stabilized {
    pub lbf: Vec<f64>,
    /// Log posterior odds.
    pub lpo: Vec<f64>,
}

/// `lbf_stabilization(lbf, prior_weights, shat2)`, taking the log prior weights from
/// [`log_prior_weights`]. Where `shat2` is infinite the variable carries no information: its log
/// Bayes factor becomes 0 and its log posterior odds the log prior weight.
pub fn lbf_stabilization(
    mut lbf: Vec<f64>,
    log_prior_weights: &[f64],
    shat2: &[f64],
) -> Stabilized {
    let lpo = lbf
        .iter()
        .zip(log_prior_weights)
        .zip(shat2)
        .map(|((&b, &lw), &s2)| lpo_one(b, lw, s2))
        .collect();
    for (b, &s2) in lbf.iter_mut().zip(shat2) {
        if s2.is_infinite() {
            *b = 0.0;
        }
    }
    Stabilized { lbf, lpo }
}

/// Overwrites `lpo` with `exp(lpo - max(lpo))` and returns that vector's R `sum` and the max.
fn exp_shift<P: OracleProfile>(lpo: &mut [f64]) -> (f64, f64) {
    let m = r_max(lpo);
    for x in lpo.iter_mut() {
        *x = (*x - m).exp();
    }
    (reduce::sum::<P>(lpo, false), m)
}

/// What `compute_posterior_weights` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct PosteriorWeights {
    pub alpha: Vec<f64>,
    pub lbf_model: f64,
}

/// `compute_posterior_weights(lpo)`: the posterior inclusion weights, normalized after shifting by
/// the largest log odds, and the model-level log Bayes factor. Reuses `lpo`'s storage for alpha.
pub fn compute_posterior_weights<P: OracleProfile>(mut lpo: Vec<f64>) -> PosteriorWeights {
    let (sum, max) = exp_shift::<P>(&mut lpo);
    for x in lpo.iter_mut() {
        *x /= sum;
    }
    PosteriorWeights {
        alpha: lpo,
        lbf_model: sum.ln() + max,
    }
}

/// The model-level log Bayes factor at prior variance `v`, as `loglik(..., V, ser_stats)` returns
/// it when `l` is NULL, using `scratch` (one entry per variable) in place of allocating.
pub(crate) fn lbf_model_at<P: OracleProfile>(
    stats: &SerStats,
    log_prior_weights: &[f64],
    v: f64,
    scratch: &mut [f64],
) -> f64 {
    for (((x, &b), &s2), &lw) in scratch
        .iter_mut()
        .zip(&stats.betahat)
        .zip(&stats.shat2)
        .zip(log_prior_weights)
    {
        *x = lpo_one(lbf_one(b, s2, v), lw, s2);
    }
    let (sum, max) = exp_shift::<P>(scratch);
    sum.ln() + max
}

/// What `gaussian_ser_moments` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Moments {
    pub post_mean: Vec<f64>,
    pub post_mean2: Vec<f64>,
}

/// `gaussian_ser_moments(betahat, shat2, V)`: the conjugate normal posterior mean and second
/// moment of each variable's effect, both 0 where `betahat` or `shat2` is not finite.
pub fn gaussian_ser_moments(betahat: &[f64], shat2: &[f64], v: f64) -> Moments {
    let (post_mean, post_mean2) = betahat
        .iter()
        .zip(shat2)
        .map(|(&b, &s2)| {
            if !b.is_finite() || !s2.is_finite() {
                return (0.0, 0.0);
            }
            let post_var = v * s2 / (v + s2);
            let post_mean = post_var / s2 * b;
            (post_mean, post_var + post_mean * post_mean)
        })
        .unzip();
    Moments {
        post_mean,
        post_mean2,
    }
}

/// `single_effect_regression(data, params, model, l)` on the Gaussian scalar-prior path, for
/// individual data or sufficient statistics once `compute_residuals` has run: the prior variance
/// update, `loglik`,
/// `calculate_posterior_moments` and, under EM, the update after them. `v_init` is `model$V[l]`.
/// Fails where R stops on a NaN log Bayes factor in the prior variance update.
pub fn single_effect_regression<P: OracleProfile>(
    input: &SerInput<'_>,
    v_init: f64,
    method: PriorMethod,
    check_null_threshold: f64,
) -> Result<SerOutput, MissingValue> {
    ser_from_statistics::<P>(
        &SerStats::of(input),
        input.log_prior_weights,
        v_init,
        method,
        check_null_threshold,
    )
}

/// The same regression from statistics a data type computed itself. `stats.betahat` and
/// `stats.shat2` are its `compute_ser_statistics`, and `stats.moments_betahat` is the `betahat`
/// its `calculate_posterior_moments` forms.
pub(crate) fn ser_from_statistics<P: OracleProfile>(
    stats: &SerStats,
    log_prior_weights: &[f64],
    v_init: f64,
    method: PriorMethod,
    check_null_threshold: f64,
) -> Result<SerOutput, MissingValue> {
    let PriorUpdate { v, warnings } = pre_prior::<P>(
        stats,
        log_prior_weights,
        v_init,
        method,
        check_null_threshold,
    )?;
    Ok(ser_at_v::<P>(stats, log_prior_weights, v, method, warnings))
}

pub(crate) fn pre_prior<P: OracleProfile>(
    stats: &SerStats,
    log_prior_weights: &[f64],
    v_init: f64,
    method: PriorMethod,
    check_null_threshold: f64,
) -> Result<PriorUpdate, MissingValue> {
    let mut scratch = vec![0.0; stats.betahat.len()];
    prior::pre_loglik_update::<P>(method, v_init, check_null_threshold, |v| {
        lbf_model_at::<P>(stats, log_prior_weights, v, &mut scratch)
    })
}

/// Dispatches to the fixed-mixture SER when `mixture` is set, else to the scalar-prior SER.
pub(crate) fn ser_from_stats_or_mixture<P: OracleProfile>(
    stats: &SerStats,
    log_prior_weights: &[f64],
    v_init: f64,
    method: PriorMethod,
    check_null_threshold: f64,
    mixture: Option<&super::mixture::Mixture<'_>>,
) -> Result<SerOutput, MissingValue> {
    if let Some(mixture) = mixture {
        Ok(super::mixture::single_effect_regression::<P>(
            mixture,
            stats,
            log_prior_weights,
        ))
    } else {
        ser_from_statistics::<P>(
            stats,
            log_prior_weights,
            v_init,
            method,
            check_null_threshold,
        )
    }
}

/// The rest of `single_effect_regression` once the prior variance update has chosen `v`, which is
/// `loglik` at `v`, `calculate_posterior_moments` and, under EM, the update after them.
/// `warnings` are the ones the prior variance update raised.
pub(crate) fn ser_at_v<P: OracleProfile>(
    stats: &SerStats,
    log_prior_weights: &[f64],
    v: f64,
    method: PriorMethod,
    warnings: Vec<&'static str>,
) -> SerOutput {
    let lbf = gaussian_ser_lbf(&stats.betahat, &stats.shat2, v);
    let Stabilized { lbf, lpo } = lbf_stabilization(lbf, log_prior_weights, &stats.shat2);
    let PosteriorWeights { alpha, lbf_model } = compute_posterior_weights::<P>(lpo);

    let Moments {
        post_mean: mu,
        post_mean2: mu2,
    } = gaussian_ser_moments(&stats.moments_betahat, &stats.shat2, v);

    let v = if method == PriorMethod::Em {
        prior::em_update::<P>(&alpha, &mu2)
    } else {
        v
    };
    SerOutput {
        alpha,
        mu,
        mu2,
        lbf_variable: lbf,
        lbf_model,
        v,
        warnings,
        lbf_grid: None,
    }
}

/// `gaussian_ser_posterior_e_loglik(alpha, mu, mu2, betahat, shat2)`: the SER's expected
/// log-likelihood on the betahat scale, summed over the variables with finite `shat2`.
pub fn gaussian_ser_posterior_e_loglik<P: OracleProfile>(
    alpha: &[f64],
    mu: &[f64],
    mu2: &[f64],
    betahat: &[f64],
    shat2: &[f64],
) -> f64 {
    let terms: Vec<f64> = (0..alpha.len())
        .filter(|&j| shat2[j].is_finite())
        .map(|j| {
            let eb = alpha[j] * mu[j];
            let eb2 = alpha[j] * mu2[j];
            (-2.0 * eb * betahat[j] + eb2) / shat2[j]
        })
        .collect();
    -0.5 * reduce::sum::<P>(&terms, false)
}

/// `compute_kl` on the ss path (and so `susie_rss` with `lambda = 0`): `compute_kl.default` with
/// `SER_posterior_e_loglik.ss`, outside SuSiE-inf and NIG. The individual path's KL needs `X` and
/// the raw residuals, so it is not computed here.
pub fn gaussian_ser_kl<P: OracleProfile>(input: &SerInput<'_>, out: &SerOutput) -> f64 {
    let pw = input.predictor_weights;
    let betahat: Vec<f64> = input
        .residuals
        .iter()
        .zip(pw)
        .map(|(&r, &w)| r / w)
        .collect();
    let shat2: Vec<f64> = pw.iter().map(|&w| input.residual_variance / w).collect();
    -out.lbf_model
        + gaussian_ser_posterior_e_loglik::<P>(&out.alpha, &out.mu, &out.mu2, &betahat, &shat2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ser_stats_keeps_both_roundings_of_betahat() {
        let (r, w) = (49.0, 49.0);
        assert_ne!(
            (1.0 / w) * r,
            r / w,
            "the pair must tell the roundings apart"
        );
        let stats = SerStats::of(&SerInput {
            residuals: &[r],
            predictor_weights: &[w],
            residual_variance: 1.0,
            log_prior_weights: &[0.0],
            inflation: None,
        });
        assert_eq!(stats.betahat, [1.0 - f64::EPSILON / 2.0]);
        assert_eq!(stats.moments_betahat, [1.0]);
    }
}
