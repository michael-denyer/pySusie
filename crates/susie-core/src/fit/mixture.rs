//! The single-effect regression under a fixed mixture-of-normals prior: the log Bayes factor of
//! every variable at every prior variance of a grid, their mixture, and the mixture posterior.
//!
//! Derived from: susieR 4134b03 `R/mixture_prior.R` (`loglik_mixture_common`,
//! `calculate_posterior_moments_mixture_common`) and `R/single_effect_regression.R`
//! (`single_effect_regression`, the `fixed_mixture` branch).
//!
//! The path takes `betahat` and `shat2` as the data type's `compute_ser_statistics` gives them.
//! Unlike the scalar path it does not zero the statistics of a variable without variance, so
//! such a variable's posterior moments are NaN.

use super::ser::{
    PosteriorWeights, SerOutput, SerStats, Stabilized, compute_posterior_weights,
    lbf_stabilization, r_max,
};
use crate::data::params::{Params, PriorSpec};
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `params$prior_variance_grid` and `params$mixture_weights` of a fit whose prior method is
/// `"fixed_mixture"`, with what every effect update derives from them alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture<'a> {
    grid: &'a [f64],
    /// `log(w)`, which the mixture log Bayes factor adds.
    log_weights: Vec<f64>,
    /// `log(w + .Machine$double.eps)`, which the responsibilities add instead.
    log_weights_eps: Vec<f64>,
    /// `sum(w * grid)`, the prior variance the fit reports for every effect.
    effective_variance: f64,
}

impl<'a> Mixture<'a> {
    /// The mixture prior of `params`, or `None` for a scalar prior.
    pub(crate) fn of<P: OracleProfile>(params: &'a Params) -> Option<Mixture<'a>> {
        match &params.prior {
            PriorSpec::Scalar { .. } => None,
            PriorSpec::FixedMixture { grid, weights } => Some(Mixture::new::<P>(grid, weights)),
        }
    }

    /// Whether every prior variance of the grid is finite.
    pub(crate) fn is_finite(&self) -> bool {
        self.grid.iter().all(|v| v.is_finite())
    }

    /// The mixture of `grid` under `weights`, one weight per grid point.
    pub fn new<P: OracleProfile>(grid: &'a [f64], weights: &[f64]) -> Mixture<'a> {
        assert_eq!(grid.len(), weights.len(), "one weight per grid point");
        let weighted: Vec<f64> = weights.iter().zip(grid).map(|(w, v)| w * v).collect();
        Mixture {
            grid,
            log_weights: weights.iter().map(|w| w.ln()).collect(),
            log_weights_eps: weights.iter().map(|w| (w + f64::EPSILON).ln()).collect(),
            effective_variance: reduce::sum::<P>(&weighted, false),
        }
    }
}

/// `pmax(shat2, .Machine$double.eps)`, which keeps a missing value.
fn floor_at_epsilon(shat2: f64) -> f64 {
    if f64::EPSILON > shat2 {
        f64::EPSILON
    } else {
        shat2
    }
}

/// `apply(x, 1, max)` for a matrix with at least one column.
fn row_max(x: &Mat) -> Vec<f64> {
    let x = x.as_ref();
    let mut row = vec![0.0; x.ncol()];
    (0..x.nrow())
        .map(|i| {
            for (k, value) in row.iter_mut().enumerate() {
                *value = x.get(i, k);
            }
            r_max(&row)
        })
        .collect()
}

/// `single_effect_regression(data, params, model, l)` on the `fixed_mixture` path, up to
/// `compute_kl`: `loglik_mixture_common`, then `calculate_posterior_moments_mixture_common`.
/// `stats` is the data type's `compute_ser_statistics`.
pub fn single_effect_regression<P: OracleProfile>(
    mixture: &Mixture<'_>,
    stats: &SerStats,
    log_prior_weights: &[f64],
) -> SerOutput {
    let (p, k) = (stats.betahat.len(), mixture.grid.len());
    // chunks_exact_mut panics on a length of 0, and a matrix without rows has nothing to chunk.
    let column_len = p.max(1);
    let shat2_safe: Vec<f64> = stats.shat2.iter().map(|&s| floor_at_epsilon(s)).collect();

    // The Wakefield log Bayes factor of each variable at each grid point.
    let mut lbf_grid = Mat::zeros(p, k);
    for (column, &v) in lbf_grid
        .data_mut()
        .chunks_exact_mut(column_len)
        .zip(mixture.grid)
    {
        for ((out, &b), &s) in column.iter_mut().zip(&stats.betahat).zip(&shat2_safe) {
            *out = -0.5 * (1.0 + v / s).ln() + 0.5 * (b * b) * v / (s * (v + s));
        }
    }

    // log(sum_k w_k exp(lbf_jk)), shifted by each variable's largest term. One grid point is
    // copied, so that it equals the scalar prior's log Bayes factor exactly.
    let lbf_mix: Vec<f64> = if k == 1 {
        lbf_grid.data().to_vec()
    } else {
        let mut shifted = vec![0.0; k];
        (0..p)
            .map(|j| {
                for (kk, value) in shifted.iter_mut().enumerate() {
                    *value = lbf_grid.as_ref().get(j, kk) + mixture.log_weights[kk];
                }
                let max = r_max(&shifted);
                for value in shifted.iter_mut() {
                    *value = (*value - max).exp();
                }
                max + reduce::sum::<P>(&shifted, false).ln()
            })
            .collect()
    };
    let Stabilized { lbf, lpo } = lbf_stabilization(lbf_mix, log_prior_weights, &stats.shat2);
    let PosteriorWeights { alpha, lbf_model } = compute_posterior_weights::<P>(lpo);

    // The responsibility of each grid point for each variable, normalized over the grid.
    let mut r = lbf_grid.clone();
    for (column, &log_w) in r
        .data_mut()
        .chunks_exact_mut(column_len)
        .zip(&mixture.log_weights_eps)
    {
        for value in column.iter_mut() {
            *value += log_w;
        }
    }
    let max = row_max(&r);
    for column in r.data_mut().chunks_exact_mut(column_len) {
        for (value, &m) in column.iter_mut().zip(&max) {
            *value = (*value - m).exp();
        }
    }
    let total = reduce::row_sums::<P>(r.as_ref(), false);
    for column in r.data_mut().chunks_exact_mut(column_len) {
        for (value, &t) in column.iter_mut().zip(&total) {
            *value /= t;
        }
    }

    // Each grid point's conjugate posterior mean and second moment, weighted by responsibility.
    let mut mean = r.clone();
    let mut mean2 = r;
    for ((mean_column, mean2_column), &v) in mean
        .data_mut()
        .chunks_exact_mut(column_len)
        .zip(mean2.data_mut().chunks_exact_mut(column_len))
        .zip(mixture.grid)
    {
        for (((m, m2), &b), &s) in mean_column
            .iter_mut()
            .zip(mean2_column.iter_mut())
            .zip(&stats.betahat)
            .zip(&shat2_safe)
        {
            let post_var = v * s / (v + s);
            let post_mean = post_var / s * b;
            *m *= post_mean;
            *m2 *= post_var + post_mean * post_mean;
        }
    }

    SerOutput {
        alpha,
        mu: reduce::row_sums::<P>(mean.as_ref(), false),
        mu2: reduce::row_sums::<P>(mean2.as_ref(), false),
        lbf_variable: lbf,
        lbf_model,
        v: mixture.effective_variance,
        warnings: Vec::new(),
        lbf_grid: Some(lbf_grid),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::prior::PriorMethod as SerMethod;
    use crate::fit::ser::{SerInput, SerStats, log_prior_weights};
    use crate::rmath::profile::Binary64 as Profile;

    fn input<'a>(residuals: &'a [f64], weights: &'a [f64], lpw: &'a [f64]) -> SerInput<'a> {
        SerInput {
            residuals,
            predictor_weights: weights,
            residual_variance: 1.3,
            log_prior_weights: lpw,
            inflation: None,
        }
    }

    #[test]
    fn mixture_of_one_point_gives_the_fixed_prior_alpha() {
        let residuals = [3.5, -12.0, 0.4, 7.25, -1.0];
        let weights = [99.0, 101.5, 98.25, 100.0, 97.0];
        let lpw = log_prior_weights(&[0.2; 5]);
        let input = input(&residuals, &weights, &lpw);
        let stats = SerStats::of(&input);
        let grid = [0.37];
        let mixture = Mixture::new::<Profile>(&grid, &[1.0]);
        let mixed = single_effect_regression::<Profile>(&mixture, &stats, &lpw);
        let fixed = crate::fit::ser::single_effect_regression::<Profile>(
            &input,
            0.37,
            SerMethod::None,
            0.0,
        )
        .expect("a fixed prior has no update to fail");

        assert_eq!(mixed.alpha, fixed.alpha);
        assert_eq!(mixed.lbf_variable, fixed.lbf_variable);
        assert_eq!(mixed.lbf_model.to_bits(), fixed.lbf_model.to_bits());
        assert_eq!(mixed.v, 0.37);
        let grid = mixed.lbf_grid.expect("the mixture path keeps its grid");
        assert_eq!((grid.nrow(), grid.ncol()), (5, 1));
        assert_eq!(grid.data(), &fixed.lbf_variable[..]);
        // The moments agree to rounding: the mixture forms betahat as (1 / d) * r and the
        // scalar path as r / d.
        for (a, b) in mixed.mu.iter().zip(&fixed.mu) {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b.abs(), "{a} {b}");
        }
    }

    #[test]
    fn mixture_weights_move_the_posterior_toward_their_grid_point() {
        let residuals = [30.0, -2.0, 1.0];
        let weights = [100.0, 100.0, 100.0];
        let lpw = log_prior_weights(&[1.0 / 3.0; 3]);
        let stats = SerStats::of(&input(&residuals, &weights, &lpw));
        let grid = [0.001, 1.0];
        let at = |w: [f64; 2]| {
            let mixture = Mixture::new::<Profile>(&grid, &w);
            single_effect_regression::<Profile>(&mixture, &stats, &lpw)
        };
        let (small, large) = (at([1.0, 0.0]), at([0.0, 1.0]));
        let both = at([0.5, 0.5]);
        assert!(small.mu[0] < both.mu[0] && both.mu[0] <= large.mu[0]);
        assert!((both.v - 0.5005).abs() < 1e-15);
        assert_eq!(small.v, 0.001);
    }

    #[test]
    fn mixture_leaves_nan_moments_on_a_variable_without_variance() {
        let lpw = log_prior_weights(&[0.5; 2]);
        let stats = SerStats::of(&input(&[4.0, 0.0], &[50.0, 0.0], &lpw));
        let grid = [0.1, 1.0];
        let mixture = Mixture::new::<Profile>(&grid, &[0.5, 0.5]);
        let out = single_effect_regression::<Profile>(&mixture, &stats, &lpw);
        assert!(out.mu[0].is_finite() && out.mu[1].is_nan());
        assert_eq!(out.lbf_variable[1], 0.0);
    }
}
