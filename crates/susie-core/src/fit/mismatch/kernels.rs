//! The reference-mismatch kernels of `susie_rss`: the variance component `lambda_bias` of
//! `R_mismatch`, the per-variable inflation of the SER's standard errors, and the `Q_art` and
//! Bayes-factor attenuation diagnostics.
//!
//! Derived from: susieR 4134b03 `R/rss_mismatch.R` (`estimate_lambda_bias`, `compute_shat2_inflation`,
//! `compute_marginal_z_log_odds`, `estimate_eb_mix_vsig`, `compute_mixture_gate`,
//! `compute_ser_ld_coherence`, `compute_Q_art`, `record_R_bf_attenuation`,
//! `summarize_R_bf_attenuation`), and R 4.5.2 src/nmath/plogis.c (`plogis`) and
//! src/library/stats/R/quantile.R (`quantile.default`, type 7).
//!
//! These are functions of plain slices. `fit::mismatch` holds the state they update during a
//! fit. The multi-panel mixture is not ported.

use crate::data::messages::{Error, na_condition, stop};
use crate::data::params::{MismatchEstimator, RMismatch};
use crate::rmath::brent::optimize;
use crate::rmath::dnorm::dnorm4;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, crossprod, matprod};
use crate::rmath::ops::{
    gaussian_ser_lbf, low_eigen_projection_fraction, r_max, r_min, sum_product,
};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::{NA_REAL, is_na};

/// `max(x, na.rm = TRUE)` over values that are never all missing here.
fn max_na_rm(x: &[f64]) -> f64 {
    let kept: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    r_max(&kept)
}

/// `estimate_lambda_bias(r, s, sigma2, R_finite_B, method, R_mismatch_method)` for a method
/// other than `"none"`: the variance component beyond the finite-reference term, by maximum
/// likelihood or by a posterior mode under a half-Cauchy prior, zeroed below a tenth of its
/// boundary standard error.
pub fn estimate_lambda_bias<P: OracleProfile>(
    r: &[f64],
    s: &[f64],
    sigma2: f64,
    b: f64,
    estimator: MismatchEstimator,
) -> Result<f64, Error> {
    let keep: Vec<usize> = (0..r.len())
        .filter(|&j| r[j].is_finite() && s[j].is_finite() && s[j] > f64::EPSILON)
        .collect();
    if keep.is_empty() || !sigma2.is_finite() || sigma2 <= f64::EPSILON {
        return Ok(0.0);
    }
    let r2: Vec<f64> = keep.iter().map(|&j| r[j] * r[j]).collect();
    let s: Vec<f64> = keep.iter().map(|&j| s[j]).collect();
    let base: Vec<f64> = s.iter().map(|&s| sigma2 + s / b).collect();
    let pos: Vec<f64> = (0..s.len())
        .map(|j| (r2[j] - base[j]) / s[j])
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let ratios: Vec<f64> = (0..s.len())
        .map(|j| {
            let q = s[j] / base[j];
            q * q
        })
        .collect();
    let fisher_info0 = 0.5 * reduce::sum::<P>(&ratios, false);
    if fisher_info0.is_nan() {
        return Err(na_condition());
    }
    let se_boundary = if fisher_info0 > 0.0 {
        (1.0 / fisher_info0).sqrt()
    } else {
        f64::INFINITY
    };
    // 0.5 * sum(log(tau) + r2 / tau) at tau = base + lambda_bias * s.
    let half_deviance = |lambda_bias: f64| {
        let terms: Vec<f64> = (0..s.len())
            .map(|j| {
                let tau = base[j] + lambda_bias * s[j];
                tau.ln() + r2[j] / tau
            })
            .collect();
        0.5 * reduce::sum::<P>(&terms, false)
    };
    let mut candidates = vec![1.0, 100.0 / b];
    let lambda_hat = match estimator {
        MismatchEstimator::Mle => {
            candidates.extend(pos.iter().map(|v| 10.0 * v));
            let mut upper = max_na_rm(&candidates);
            loop {
                if !(upper.is_finite() && upper < f64::MAX / 10.0) {
                    break;
                }
                let (at_upper, at_half) = (half_deviance(upper), half_deviance(upper / 2.0));
                if at_upper.is_nan() || at_half.is_nan() {
                    return Err(na_condition());
                }
                if at_upper >= at_half {
                    break;
                }
                upper *= 10.0;
            }
            let opt = optimize::<P>(half_deviance, 0.0, upper, 1e-8, false)
                .map_err(|e| stop(e.to_string()))?;
            let at_zero = half_deviance(0.0);
            if at_zero.is_nan() || opt.objective.is_nan() {
                return Err(na_condition());
            }
            if at_zero <= opt.objective {
                return Ok(0.0);
            }
            opt.argmin
        }
        MismatchEstimator::Map => {
            let prior_scale = r_max(&[1.0 / b, 1.0 / 10000.0]).sqrt();
            candidates.push(100.0 * (prior_scale * prior_scale));
            candidates.extend(pos.iter().map(|v| 10.0 * v));
            let upper_u = max_na_rm(&candidates).sqrt();
            let objective = |u: f64| {
                let scaled = u / prior_scale;
                half_deviance(u * u) + (scaled * scaled).ln_1p()
            };
            let opt = optimize::<P>(objective, 0.0, upper_u, 1e-8, false)
                .map_err(|e| stop(e.to_string()))?;
            opt.argmin * opt.argmin
        }
    };
    if lambda_hat.is_nan() {
        return Err(na_condition());
    }
    Ok(if lambda_hat < 0.1 * se_boundary {
        0.0
    } else {
        lambda_hat
    })
}

/// `plogis(x)`.
fn plogis(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    1.0 / (1.0 + (-x).exp())
}

/// `as.numeric(quantile(x, prob))`, type 7, for values without NaN.
fn quantile7(x: &[f64], prob: f64) -> f64 {
    let n = x.len();
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = 1.0 + (n as f64 - 1.0).max(0.0) * prob;
    let (lo, hi) = (index.floor(), index.ceil());
    let low = sorted[lo as usize - 1];
    let high = sorted[hi as usize - 1];
    if index > lo && high != low {
        let h = index - lo;
        (1.0 - h) * low + h * high
    } else {
        low
    }
}

/// `estimate_eb_mix_vsig(r_z, tau_det2, pi_signal)`: the variance of the wide signal component
/// of the two-component mixture, by maximum likelihood on its log.
fn estimate_eb_mix_vsig<P: OracleProfile>(r_z: &[f64], tau_det2: &[f64], pi_signal: f64) -> f64 {
    let pi_signal = if pi_signal.is_finite() {
        // min(max(pi_signal, 0), 1).
        r_min(&[r_max(&[pi_signal, 0.0]), 1.0])
    } else {
        0.5
    };
    let squares = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| x * x).collect() };
    if pi_signal <= 0.0 {
        let mut all = vec![1.0];
        all.extend_from_slice(tau_det2);
        all.extend(squares(r_z));
        return max_na_rm(&all);
    }
    let ok: Vec<usize> = (0..r_z.len())
        .filter(|&j| r_z[j].is_finite() && tau_det2[j].is_finite() && tau_det2[j] > 0.0)
        .collect();
    let rz: Vec<f64> = ok.iter().map(|&j| r_z[j]).collect();
    let tau0: Vec<f64> = ok.iter().map(|&j| tau_det2[j]).collect();
    let rz2 = squares(&rz);
    if rz.len() < 2 {
        let mut all = vec![1.0];
        all.extend_from_slice(&tau0);
        all.extend_from_slice(&rz2);
        return max_na_rm(&all);
    }
    let q99 = quantile7(&rz2, 0.99);
    let (max_tau0, max_rz2) = (r_max(&tau0), r_max(&rz2));
    let scale_v = max_na_rm(&[1.0, q99, max_tau0, max_rz2]);
    let min_tau0 = r_min(&tau0);
    let lower_v = r_max(&[f64::EPSILON, min_tau0 * 0.01]);
    let upper_v = max_na_rm(&[1.0, 10.0 * scale_v, 100.0 * max_rz2, 100.0 * max_tau0]);
    if !lower_v.is_finite() || !upper_v.is_finite() || lower_v >= upper_v {
        return scale_v;
    }
    let sd0: Vec<f64> = tau0.iter().map(|v| v.sqrt()).collect();
    let log0_weight = (-pi_signal).ln_1p();
    let log1_weight = pi_signal.ln();
    let nll = |log_v: f64| {
        let sd1 = log_v.exp().sqrt();
        let terms: Vec<f64> = (0..rz.len())
            .map(|j| {
                let log0 = log0_weight + dnorm4::<P>(rz[j], 0.0, sd0[j], true);
                let log1 = log1_weight + dnorm4::<P>(rz[j], 0.0, sd1, true);
                let m = r_max(&[log0, log1]);
                m + ((log0 - m).exp() + (log1 - m).exp()).ln()
            })
            .collect();
        -reduce::sum::<P>(&terms, false)
    };
    // try(optimize(...), silent = TRUE): any error, and a non-finite optimum, falls back.
    match optimize::<P>(nll, lower_v.ln(), upper_v.ln(), 1e-6, false) {
        Ok(opt) if opt.argmin.is_finite() => opt.argmin.exp(),
        _ => scale_v,
    }
}

/// What `compute_shat2_inflation` reads for one effect update.
pub struct InflationInput<'a> {
    /// `XtXr_without_l`.
    pub fitted_without_l: &'a [f64],
    /// `b_minus_l`, the posterior mean of the other effects.
    pub b_minus_l: &'a [f64],
    /// The SER's residuals, `Xty - XtXr_without_l`.
    pub residuals: &'a [f64],
    pub sigma2: f64,
    /// `data$n - 1`.
    pub nm1: f64,
    pub b: f64,
    /// `model$lambda_bias`, 0 before it is first estimated.
    pub lambda_bias: f64,
    pub mode: RMismatch,
    /// `data$z_marginal`, read by `eb_mix` when it has one entry per variable.
    pub z_marginal: &'a [f64],
    /// `data$eb_mix_z_ref`.
    pub z_ref: f64,
}

/// `compute_shat2_inflation(data, model, XtXr_without_l, b_minus_l, r)$infl`: the factor
/// `tau_j^2 / sigma2` on each variable's `shat2`, or `None` where R returns `NULL`.
pub fn shat2_inflation<P: OracleProfile>(input: &InflationInput<'_>) -> Option<Vec<f64>> {
    let i = input;
    if i.sigma2 <= f64::EPSILON || i.sigma2.is_nan() {
        return None;
    }
    let v_g = r_max(&[sum_product::<P>(i.b_minus_l, i.fitted_without_l), 0.0]);
    let eta2: Vec<f64> = i.fitted_without_l.iter().map(|x| x * x / i.nm1).collect();
    let s: Vec<f64> = eta2.iter().map(|e| e + v_g).collect();
    let infl = if i.mode == RMismatch::EbMix && i.lambda_bias > 0.0 {
        let w = mixture_gate::<P>(i, &eta2);
        (0..s.len())
            .map(|j| 1.0 + (1.0 / i.b + w[j] * i.lambda_bias) * s[j] / i.sigma2)
            .collect()
    } else {
        s.iter()
            .map(|s| 1.0 + (1.0 / i.b + i.lambda_bias) * s / i.sigma2)
            .collect()
    };
    Some(infl)
}

/// `compute_mixture_gate`: each variable's posterior probability that its residual reflects
/// reference mismatch and not signal.
fn mixture_gate<P: OracleProfile>(i: &InflationInput<'_>, eta2: &[f64]) -> Vec<f64> {
    let p = eta2.len();
    if !i.nm1.is_finite() || i.nm1 <= 0.0 {
        return vec![1.0; p];
    }
    let root = i.nm1.sqrt();
    let r_z: Vec<f64> = i.residuals.iter().map(|r| r / root).collect();
    let tau_det2: Vec<f64> = eta2
        .iter()
        .map(|e| r_max(&[i.sigma2 + (1.0 / i.b + i.lambda_bias) * e, f64::EPSILON]))
        .collect();
    // compute_marginal_z_log_odds: one value for the region, from its largest squared z-score.
    let log_prior_odds = if i.z_marginal.len() == p {
        let z2: Vec<f64> = i
            .z_marginal
            .iter()
            .map(|z| {
                let v = z * z;
                if v.is_finite() { v } else { 0.0 }
            })
            .collect();
        0.5 * (r_max(&z2) - i.z_ref * i.z_ref)
    } else {
        0.0
    };
    let pi_signal = plogis(-log_prior_odds);
    let sd_signal = estimate_eb_mix_vsig::<P>(&r_z, &tau_det2, pi_signal).sqrt();
    (0..p)
        .map(|j| {
            let llr = dnorm4::<P>(r_z[j], 0.0, tau_det2[j].sqrt(), true)
                - dnorm4::<P>(r_z[j], 0.0, sd_signal, true);
            let w = plogis(log_prior_odds + llr);
            if w.is_finite() { w } else { 1.0 }
        })
        .collect()
}

/// `record_R_bf_attenuation`'s row for one effect: how much each variable's log Bayes factor
/// drops through the inflation, or `None` when no finite inflation exceeds 1.
pub fn bf_attenuation(
    betahat: &[f64],
    shat2: &[f64],
    inflation: &[f64],
    lbf_adjusted: &[f64],
    v: f64,
) -> Option<Vec<f64>> {
    if inflation.len() != shat2.len() || !inflation.iter().any(|x| x.is_finite() && *x > 1.0) {
        return None;
    }
    let nominal: Vec<f64> = shat2.iter().zip(inflation).map(|(s, i)| s / i).collect();
    let lbf_nominal = gaussian_ser_lbf(betahat, &nominal, v);
    Some(
        lbf_nominal
            .iter()
            .zip(lbf_adjusted)
            .map(|(n, a)| {
                // pmax(delta, 0), then NA where the result is not finite.
                let delta = n - a;
                let kept = if delta.is_nan() || delta > 0.0 {
                    delta
                } else {
                    0.0
                };
                if kept.is_finite() { kept } else { NA_REAL }
            })
            .collect(),
    )
}

/// The label `summarize_R_bf_attenuation` gives one attenuation.
pub fn attenuation_label(x: f64) -> Option<&'static str> {
    if !x.is_finite() {
        None
    } else if x < 3f64.ln() {
        Some("stable")
    } else if x < 20f64.ln() {
        Some("mildly_sensitive")
    } else if x < 150f64.ln() {
        Some("sensitive")
    } else {
        Some("highly_sensitive")
    }
}

/// The `bf_attenuation` list of `R_finite_diagnostics`.
#[derive(Clone, Debug, PartialEq)]
pub struct BfAttenuation {
    /// NA for a variable no effect recorded.
    pub variant_max: Vec<f64>,
    /// The 1-based effect of `variant_max`, `None` where it is NA.
    pub variant_component: Vec<Option<i32>>,
    pub variant_label: Vec<Option<&'static str>>,
    /// One entry per credible set, as are the four fields after it.
    pub cs_max: Vec<f64>,
    pub cs_weighted: Vec<f64>,
    pub cs_label: Vec<Option<&'static str>>,
    /// The 1-based variable with the largest attenuation in the set.
    pub cs_top_variable: Vec<Option<i32>>,
    pub cs_top_attenuation: Vec<f64>,
    pub threshold: f64,
    /// `R_sensitivity_flag`: some set's attenuation is at least the threshold.
    pub flag: bool,
}

/// `summarize_R_bf_attenuation(model, threshold)`: `d` is `model$R_bf_attenuation`, L by p with
/// NA where nothing was recorded, and each set is `(effect, variables)`, both 0-based.
pub fn summarize_bf_attenuation<P: OracleProfile>(
    d: &Mat,
    alpha: &Mat,
    sets: &[(usize, Vec<usize>)],
    threshold: f64,
) -> BfAttenuation {
    let (l, p) = (d.nrow(), d.ncol());
    let m = d.as_ref();
    let mut variant_max = Vec::with_capacity(p);
    let mut variant_component = Vec::with_capacity(p);
    for j in 0..p {
        let column: Vec<f64> = (0..l).map(|k| m.get(k, j)).collect();
        if column.iter().all(|v| v.is_nan()) {
            variant_max.push(NA_REAL);
            variant_component.push(None);
            continue;
        }
        let kept: Vec<f64> = column.iter().copied().filter(|v| !v.is_nan()).collect();
        variant_max.push(r_max(&kept));
        // which.max(replace(x, is.na(x), -Inf)): the first largest value.
        let mut best = 0;
        let value = |k: usize| {
            if column[k].is_nan() {
                f64::NEG_INFINITY
            } else {
                column[k]
            }
        };
        for k in 1..l {
            if value(k) > value(best) {
                best = k;
            }
        }
        variant_component.push(Some(best as i32 + 1));
    }
    let variant_label = variant_max.iter().map(|&x| attenuation_label(x)).collect();

    let n_sets = sets.len();
    let mut cs_max = vec![NA_REAL; n_sets];
    let mut cs_weighted = vec![NA_REAL; n_sets];
    let mut cs_top_variable = vec![None; n_sets];
    let mut cs_top_attenuation = vec![NA_REAL; n_sets];
    for (i, (effect, variables)) in sets.iter().enumerate() {
        if *effect >= l || variables.is_empty() {
            continue;
        }
        let values: Vec<f64> = variables.iter().map(|&j| m.get(*effect, j)).collect();
        let kept: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
        if !kept.is_empty() {
            cs_max[i] = r_max(&kept);
        }
        // sum(alpha[l, vars] * vals, na.rm = TRUE).
        let weighted: Vec<f64> = variables
            .iter()
            .zip(&values)
            .map(|(&j, v)| alpha.as_ref().get(*effect, j) * v)
            .collect();
        cs_weighted[i] = reduce::sum::<P>(&weighted, true);
        if values.iter().any(|v| v.is_finite()) {
            let value = |k: usize| {
                if values[k].is_finite() {
                    values[k]
                } else {
                    f64::NEG_INFINITY
                }
            };
            let mut best = 0;
            for k in 1..values.len() {
                if value(k) > value(best) {
                    best = k;
                }
            }
            cs_top_variable[i] = Some(variables[best] as i32 + 1);
            cs_top_attenuation[i] = values[best];
        }
    }
    let cs_label = cs_max.iter().map(|&x| attenuation_label(x)).collect();
    let flag = cs_max.iter().any(|x| x.is_finite() && *x >= threshold);
    BfAttenuation {
        variant_max,
        variant_component,
        variant_label,
        cs_max,
        cs_weighted,
        cs_label,
        cs_top_variable,
        cs_top_attenuation,
        threshold,
        flag,
    }
}

/// What `compute_Q_art` returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QArt {
    pub q_art: f64,
    pub evaluable: bool,
    pub low_eigen_count: usize,
    pub eig_delta: f64,
}

/// `compute_Q_art(eigen_R, r_fit, eig_delta_rel, eig_delta_abs)`: the share of the fitted
/// residual in the directions where `R` is nearly singular. `values` are the eigenvalues as
/// `eigen()` returned them, largest first.
pub fn q_art<P: OracleProfile>(
    values: &[f64],
    vectors: MatRef<'_>,
    r_fit: &[f64],
    eig_delta_rel: f64,
    eig_delta_abs: f64,
) -> QArt {
    let eig_delta = r_max(&[eig_delta_abs, eig_delta_rel * r_max(values)]);
    let proj = low_eigen_projection_fraction::<P>(values, vectors, r_fit, eig_delta, 1e-12);
    QArt {
        q_art: if proj.evaluable { proj.fraction } else { 0.0 },
        evaluable: proj.evaluable,
        low_eigen_count: proj.low_eigen_count,
        eig_delta,
    }
}

/// `compute_ser_ld_coherence(data, model, alpha)`: the squared LD among the variables the first
/// effect concentrates on, weighted by their posterior weights. `block` returns the rows and
/// columns of the correlation matrix for the kept variables.
pub fn ser_ld_coherence<P: OracleProfile>(
    alpha: &[f64],
    prior: &[f64],
    block: impl FnOnce(&[usize]) -> Mat,
) -> f64 {
    let alpha: Vec<f64> = alpha
        .iter()
        .map(|&a| if !a.is_finite() || a < 0.0 { 0.0 } else { a })
        .collect();
    if reduce::sum::<P>(&alpha, false) <= 0.0 {
        return 1.0;
    }
    let p = alpha.len();
    let prior_sum = reduce::sum::<P>(prior, false);
    let uniform = prior.len() != p || prior.iter().any(|v| !v.is_finite()) || prior_sum <= 0.0;
    let prior: Vec<f64> = if uniform {
        let w = vec![1.0 / p as f64; p];
        let total = reduce::sum::<P>(&w, false);
        w.iter().map(|v| v / total).collect()
    } else {
        prior.iter().map(|v| v / prior_sum).collect()
    };
    let keep: Vec<usize> = (0..p)
        .filter(|&j| alpha[j] > 0.0 && alpha[j] >= 2.0 * prior[j])
        .collect();
    if keep.is_empty() {
        return 1.0;
    }
    let kept: Vec<f64> = keep.iter().map(|&j| alpha[j]).collect();
    let total = reduce::sum::<P>(&kept, false);
    let weights: Vec<f64> = kept.iter().map(|a| a / total).collect();
    let r = block(&keep);
    let squared: Vec<f64> = r.data().iter().map(|v| v * v).collect();
    let k = keep.len();
    let rw = matprod::<P>(
        Operand::Matrix(MatRef::new(k, k, &squared).expect("k by k")),
        Operand::Vector(&weights),
        1,
    )
    .expect("one weight per kept variable");
    let coherence = crossprod::<P>(Operand::Vector(&weights), Operand::Matrix(rw.as_ref()), 1)
        .expect("one weight per kept variable")
        .data()[0];
    // pmin(1, pmax(0, x)): a missing value stays missing.
    if is_na(coherence) || coherence.is_nan() {
        coherence
    } else {
        coherence.clamp(0.0, 1.0)
    }
}
