//! The Normal-Inverse-Gamma residual method, `estimate_residual_method = "NIG"`: the
//! single-effect regression that integrates the residual variance out, its KL divergence, and the
//! objective of a fit that uses it.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`get_nig_sufficient_stats`, `nig_kl_inputs`,
//! `compute_lbf_NIG`, `compute_posterior_moments_NIG`, `update_prior_variance_NIG_EM`,
//! `compute_kl_NIG`, `inv_gamma_factor`, `compute_null_loglik_NIG`, `compute_marginal_loglik`),
//! `R/generic_methods.R` (`nig_eloglik`, `em_update_prior_variance.default`) and the `use_NIG`
//! branches of `loglik`, `calculate_posterior_moments` and `compute_kl` in
//! `R/individual_data_methods.R` and `R/sufficient_stats_methods.R`. `tau` is the inflation of
//! `R_finite` and `R_mismatch`, one value per variable, and 1 without it; each expression
//! multiplies or divides by it where R does.

use std::f64::consts::PI;

use super::ibss::row;
use super::ser::{
    PosteriorWeights, SerInput, SerOutput, Stabilized, compute_posterior_weights,
    lbf_stabilization, r_max,
};
use crate::data::params::{Params, PriorMethod};
use crate::rmath::gamma::{beta, digamma, gammafn, lgammafn};
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The params a NIG fit reads on every effect update.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nig {
    alpha0: f64,
    beta0: f64,
    /// `data$n`.
    n: f64,
    /// `params$L == 1`, the only case with a KL divergence.
    one_effect: bool,
    /// Whether the prior variance is updated, which under NIG is always by EM.
    em: bool,
}

/// What a NIG fit keeps on the model besides the fields every fit has.
#[derive(Clone, Debug, PartialEq)]
pub struct NigState {
    /// `model$rv`: each effect's posterior mean of the residual variance.
    pub rv: Vec<f64>,
    /// `model$marginal_loglik`, which `cleanup_model` removes.
    pub marginal_loglik: Vec<f64>,
    /// `model$yy_residual` of the last effect update, for sufficient statistics.
    pub yy_residual: Option<f64>,
}

impl Nig {
    /// The method's params, or `None` for a fit that does not use it.
    pub(crate) fn of(params: &Params, n: f64) -> Option<Nig> {
        let prior = params.nig?;
        Some(Nig {
            alpha0: prior.alpha0,
            beta0: prior.beta0,
            n,
            one_effect: params.l == 1.0,
            em: params.prior.method() == Some(PriorMethod::Em),
        })
    }
}

/// One effect's update under NIG.
pub(crate) struct NigSer {
    pub out: SerOutput,
    /// `model$KL[l]`.
    pub kl: f64,
    /// `model$rv[l]`.
    pub rv: f64,
    /// `model$marginal_loglik[l]`.
    pub marginal_loglik: f64,
}

/// `get_nig_sufficient_stats(data, model)$sxy`: the correlation of each variable with the
/// residual, clamped to [-1, 1].
fn sxy(input: &SerInput<'_>, yy: f64) -> Vec<f64> {
    input
        .residuals
        .iter()
        .zip(input.predictor_weights)
        .map(|(&xy, &xx)| {
            let s = xy / (xx * yy).sqrt();
            // pmin(pmax(s, -1), 1), which leaves a NaN as it is.
            if s.is_nan() { s } else { s.clamp(-1.0, 1.0) }
        })
        .collect()
}

/// `s0 / (s0 + tau / xx)`.
fn shrinkage(s0: f64, xx: f64, tau: f64) -> f64 {
    s0 / (s0 + tau / xx)
}

/// `get_nig_sufficient_stats(data, model)$tau` for variable `j`: `model$shat2_inflation`, or 1.
fn tau_at(tau: Option<&[f64]>, j: usize) -> f64 {
    tau.map_or(1.0, |t| t[j])
}

/// `single_effect_regression(data, params, model, l)` with `params$use_NIG`, `compute_kl`
/// included. `yy` is the residual sum of squares without effect l, `v_init` is `model$V[l]` and
/// `pi` the prior weights. The input's inflation is `tau`.
pub(crate) fn single_effect_regression<P: OracleProfile>(
    nig: &Nig,
    input: &SerInput<'_>,
    yy: f64,
    v_init: f64,
    pi: &[f64],
) -> NigSer {
    let tau = input.inflation;
    let (a0, b0, n) = (nig.alpha0, nig.beta0, nig.n);
    let xx = input.predictor_weights;
    let sxy = sxy(input, yy);
    let s0 = v_init;
    let a1 = a0 + n;
    let r0: Vec<f64> = xx
        .iter()
        .enumerate()
        .map(|(j, &w)| shrinkage(s0, w, tau_at(tau, j)))
        .collect();
    // b1 = b0 + rss, with rss = yy * (1 - r0 * sxy^2).
    let b1: Vec<f64> = r0
        .iter()
        .zip(&sxy)
        .map(|(&r, &s)| b0 + yy * (1.0 - r * (s * s)))
        .collect();

    // loglik: compute_lbf_NIG, then apply_ser_lbf.
    let lbf: Vec<f64> = (0..xx.len())
        .map(|j| -((1.0 + s0 * xx[j] / tau_at(tau, j)).ln() + a1 * (b1[j] / (b0 + yy)).ln()) / 2.0)
        .collect();
    // compute_ser_statistics.ss: shat2, times the inflation.
    let shat2: Vec<f64> = xx
        .iter()
        .enumerate()
        .map(|(j, &w)| match tau {
            Some(t) => input.residual_variance / w * t[j],
            None => input.residual_variance / w,
        })
        .collect();
    let Stabilized { lbf, lpo } = lbf_stabilization(lbf, input.log_prior_weights, &shat2);
    let PosteriorWeights { alpha, lbf_model } = compute_posterior_weights::<P>(lpo);
    let marginal_loglik = lbf_model + null_loglik::<P>(n, yy, a0, b0);

    // calculate_posterior_moments: compute_posterior_moments_NIG, or zeros at V <= 0.
    let post_mean: Vec<f64> = input
        .residuals
        .iter()
        .zip(xx)
        .zip(&r0)
        .map(|((&xy, &w), &r)| r * (xy / w))
        .collect();
    let (mu, mu2, rv) = if s0 <= 0.0 {
        (vec![0.0; xx.len()], vec![0.0; xx.len()], 1.0)
    } else {
        let mu2 = (0..xx.len())
            .map(|j| {
                let post_var = b1[j] / (a1 - 2.0) * r0[j] * tau_at(tau, j) / xx[j];
                post_var + post_mean[j] * post_mean[j]
            })
            .collect();
        let terms: Vec<f64> = alpha
            .iter()
            .zip(&b1)
            .map(|(&a, &b)| a * ((b / 2.0) / (a1 / 2.0 - 1.0)))
            .collect();
        (post_mean.clone(), mu2, reduce::sum::<P>(&terms, false))
    };

    let kl = if nig.one_effect {
        kl::<P>(nig, &alpha, &mu, pi, s0, xx, yy, &sxy, tau)
    } else {
        0.0
    };

    // post_loglik_prior_hook: update_prior_variance_NIG_EM, which has no null check.
    let v = if nig.em {
        let u = gammafn::<P>(0.5) / beta::<P>(a1 / 2.0, 0.5);
        let spread = 1.0 / beta::<P>(a1 / 2.0, 1.0) - u * u;
        let terms: Vec<f64> = (0..xx.len())
            .map(|j| {
                let post_var = r0[j] * tau_at(tau, j) / xx[j];
                let mb = post_mean[j] * (2.0 / b1[j]).sqrt() * u;
                let vb = post_var + post_mean[j] * post_mean[j] * 2.0 / b1[j] * spread;
                alpha[j] * (vb + mb * mb)
            })
            .collect();
        reduce::sum::<P>(&terms, false)
    } else {
        v_init
    };

    NigSer {
        out: SerOutput {
            alpha,
            mu,
            mu2,
            lbf_variable: lbf,
            lbf_model,
            v,
            warnings: Vec::new(),
            lbf_grid: None,
        },
        kl,
        rv,
        marginal_loglik,
    }
}

/// `compute_null_loglik_NIG(n, yy, a0, b0)`.
fn null_loglik<P: OracleProfile>(n: f64, yy: f64, a0: f64, b0: f64) -> f64 {
    // inv_gamma_factor(a, b), the log normalizing factor of IG(a, b).
    let factor = |a: f64, b: f64| a * b.ln() - lgammafn::<P>(a);
    -n * (2.0 * PI).ln() / 2.0 + factor(a0 / 2.0, b0 / 2.0)
        - factor((a0 + n) / 2.0, (b0 + yy) / 2.0)
}

/// `compute_kl_NIG` on `nig_kl_inputs`, for a fit with one effect. `v` is the prior variance the
/// SER ran at.
#[allow(clippy::too_many_arguments)]
fn kl<P: OracleProfile>(
    nig: &Nig,
    alpha: &[f64],
    post_mean: &[f64],
    pi: &[f64],
    v: f64,
    xx: &[f64],
    yy: f64,
    sxy: &[f64],
    tau: Option<&[f64]>,
) -> f64 {
    let eps = f64::EPSILON;
    // pmax(x, eps) on one value.
    let floor = |x: f64| r_max(&[x, eps]);
    let r0: Vec<f64> = xx
        .iter()
        .enumerate()
        .map(|(j, &w)| shrinkage(v, w, tau_at(tau, j)))
        .collect();
    let fit_terms: Vec<f64> = (0..xx.len())
        .map(|j| alpha[j] * r0[j] * (sxy[j] * sxy[j]))
        .collect();
    let rss_avg = yy * (1.0 - reduce::sum::<P>(&fit_terms, false));
    let (a0, b0) = (nig.alpha0 / 2.0, nig.beta0 / 2.0);
    let a_post = (nig.alpha0 + nig.n) / 2.0;
    let b_post = (nig.beta0 + rss_avg) / 2.0;

    let gamma_terms: Vec<f64> = alpha
        .iter()
        .zip(pi)
        .map(|(&a, &w)| a * (floor(a).ln() - floor(w).ln()))
        .collect();
    let kl_gamma = reduce::sum::<P>(&gamma_terms, false);

    let e_inv_sigma2 = a_post / b_post;
    let beta_terms: Vec<f64> = (0..xx.len())
        .map(|j| {
            let s_j_sq = r0[j] * tau_at(tau, j) / xx[j];
            alpha[j]
                * (v.ln() - floor(s_j_sq).ln()
                    + s_j_sq / v
                    + post_mean[j] * post_mean[j] * e_inv_sigma2 / v
                    - 1.0)
        })
        .collect();
    let kl_beta = 0.5 * reduce::sum::<P>(&beta_terms, false);

    let kl_sigma2 = lgammafn::<P>(a0) - lgammafn::<P>(a_post)
        + a0 * (b_post / b0).ln()
        + (a_post - a0) * digamma::<P>(a_post)
        - a_post
        + (a_post * b0) / b_post;

    kl_gamma + kl_beta + kl_sigma2
}

/// `get_objective.default` under NIG: the marginal log-likelihood of the one effect, or
/// `nig_eloglik` for more, which subtracts no KL term. `er2` is `get_ER2(data, model)` and `tau`
/// is `model$shat2_inflation`, which the last effect update left.
pub(crate) fn objective<P: OracleProfile>(
    nig: &Nig,
    state: &NigState,
    alpha: &Mat,
    v: &[f64],
    predictor_weights: &[f64],
    er2: f64,
    tau: Option<&[f64]>,
) -> f64 {
    if alpha.nrow() == 1 {
        return state.marginal_loglik[0];
    }
    let n = nig.n;
    let a_post = (nig.alpha0 + n) / 2.0;
    let b_post = (nig.beta0 + er2) / 2.0;
    let mut b = 0.0;
    for (l, &v_l) in v.iter().enumerate() {
        let terms: Vec<f64> = row(alpha, l)
            .iter()
            .zip(predictor_weights)
            .enumerate()
            .map(|(j, (&a, &w))| {
                let t = tau_at(tau, j);
                a * shrinkage(v_l, w, t) * t
            })
            .collect();
        b += reduce::sum::<P>(&terms, false);
    }
    let a = er2 - (b_post / (a_post - 1.0)) * b;
    -n / 2.0 * (2.0 * PI).ln()
        - n / 2.0 * (b_post.ln() - digamma::<P>(a_post))
        - 0.5 * (a * a_post / b_post + b)
}
