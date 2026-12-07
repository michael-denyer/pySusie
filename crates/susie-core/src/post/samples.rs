//! Draws from the posterior of the effects, `susie_get_posterior_samples`.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R:206` (`susie_get_posterior_samples`).
//!
//! Each draw picks one variable per effect with `rmultinom(1, 1, alpha[l, ])` and its effect
//! size with `rnorm(1, mean, sd)`, in that order, so the generator ends where R's does.

use super::getters::assume_unit_scale;
use super::{FitView, Messages, PostError};
use crate::data::Message;
use crate::data::messages::warn_sqrt;
use crate::rmath::NA_REAL;
use crate::rmath::mat::Mat;
use crate::rmath::profile::OracleProfile;
use crate::rmath::random::{rmultinom, rnorm};
use crate::rmath::rng::MersenneTwister;

/// What `susie_get_posterior_samples` returns: two matrices of one row per variable and one
/// column per draw.
#[derive(Clone, Debug, PartialEq)]
pub struct PosteriorSamples {
    /// `b`: the sampled effect of each variable, summed over the effects that picked it.
    pub b: Mat,
    /// `gamma`: 1 where `b` is not zero, 0 where it is, and NA where it is NaN. A fit with a
    /// null column has a row for it in both matrices.
    pub gamma: Mat,
}

/// `susie_get_posterior_samples(susie_fit, num_samples)`. Effects whose prior variance is at
/// most 1e-9 are left out. The means and standard deviations are divided by
/// `X_column_scale_factors`, so the draws are on the scale of the original variables.
///
/// susieR fails on `num_samples = 0`, where its loop over `1:0` writes a column that does not
/// exist.
pub fn posterior_samples<P: OracleProfile>(
    fit: &FitView<'_>,
    num_samples: usize,
    rng: &mut MersenneTwister,
    msgs: &mut Messages,
) -> Result<PosteriorSamples, PostError> {
    let (l_count, p) = (fit.alpha.nrow(), fit.alpha.ncol());
    // which(V > 1e-9), or every effect when V is not numeric. A V longer than alpha can name an
    // effect past its last row, where the draw loop stops.
    let included: Vec<usize> = match fit.v {
        Some(v) => (0..v.len()).filter(|&l| v[l] > 1e-9).collect(),
        None => (0..l_count).collect(),
    };

    // sweep(mu, 2, scale, "/") and sweep(sqrt(mu2 - mu^2), 2, scale, "/").
    let scale = assume_unit_scale(fit.x_column_scale_factors, msgs);
    if scale.len() != 1 && scale.len() != p {
        return Err(PostError::Shape(
            "X_column_scale_factors must have one entry, or one per column of alpha",
        ));
    }
    let scale_of = |j: usize| scale[j % scale.len()];
    let mu = fit.mu.data();
    let mu2 = fit.mu2.data();
    let variance: Vec<f64> = mu.iter().zip(mu2).map(|(&m, &m2)| m2 - m * m).collect();
    warn_sqrt(variance.iter().copied(), msgs);
    let mean = |l: usize, j: usize| mu[l + j * l_count] / scale_of(j);
    let sd = |l: usize, j: usize| variance[l + j * l_count].sqrt() / scale_of(j);

    if num_samples == 0 {
        return Err(PostError::SubscriptOutOfBounds);
    }
    // Without effects, every effect is `1:nrow(alpha)`, which is `c(1, 0)`, and susieR's first
    // draw reads `alpha[1, ]`, which does not exist.
    if fit.v.is_none() && l_count == 0 {
        return Err(PostError::SubscriptOutOfBounds);
    }
    let cells = p
        .checked_mul(num_samples)
        .filter(|&c| c <= isize::MAX as usize / 16)
        .ok_or(PostError::TooLarge)?;
    let mut b_samples = vec![0.0; cells];
    let mut gamma_samples = vec![0.0; cells];
    let mut alpha_row = vec![0.0; p];
    for sample in 0..num_samples {
        let b = &mut b_samples[sample * p..(sample + 1) * p];
        for &l in &included {
            // pip[l, ], after the draws of the effects before it.
            if l >= l_count {
                return Err(PostError::SubscriptOutOfBounds);
            }
            for (j, a) in alpha_row.iter_mut().enumerate() {
                *a = fit.alpha.get(l, j);
            }
            let gamma_l = rmultinom::<P>(rng, 1, &alpha_row)?;
            let picked = gamma_l
                .iter()
                .position(|&g| g != 0)
                .expect("one trial lands in one class");
            let effect = rnorm::<P>(rng, mean(l, picked), sd(l, picked));
            if effect.is_nan() {
                // rnorm(1, ...) warns on each draw it cannot make.
                msgs.push(Message::r_warning("NAs produced"));
            }
            if effect.is_finite() {
                // b + gamma_l * effect adds a zero everywhere else.
                b[picked] += effect;
            } else {
                // 0 * effect is NaN for every variable the effect did not pick.
                for (v, &g) in b.iter_mut().zip(&gamma_l) {
                    *v += f64::from(g) * effect;
                }
            }
        }
        let gamma = &mut gamma_samples[sample * p..(sample + 1) * p];
        for (g, &v) in gamma.iter_mut().zip(b.iter()) {
            // as.numeric(b != 0), which is NA for a NaN.
            *g = if v.is_nan() {
                NA_REAL
            } else {
                f64::from(u8::from(v != 0.0))
            };
        }
    }
    Ok(PosteriorSamples {
        b: Mat::from_vec(p, num_samples, b_samples).expect("p by num_samples"),
        gamma: Mat::from_vec(p, num_samples, gamma_samples).expect("p by num_samples"),
    })
}
