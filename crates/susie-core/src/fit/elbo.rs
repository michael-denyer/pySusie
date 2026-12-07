//! The evidence lower bound for individual data: each effect's KL divergence, the expected
//! squared residuals and the expected log-likelihood.
//!
//! Derived from: susieR 4134b03 `R/individual_data_methods.R` (`SER_posterior_e_loglik.individual`,
//! `compute_kl.individual`, `get_ER2.individual`, `Eloglik.individual`) and `R/model_methods.R`
//! (`get_objective.default`), outside SuSiE-inf, SuSiE-ash and NIG. `slot` holds the terms a
//! slot prior adds to the objective.

use std::f64::consts::PI;

use super::design::Design;
use super::ibss::Model;
use crate::data::Error;
use crate::data::messages::stop;
use crate::rmath::dnorm::dnorm;
use crate::rmath::mat::Mat;
use crate::rmath::matprod::{Operand, matprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

pub(crate) use crate::rmath::ops::sum_product;

/// What `compute_kl.individual` reads for effect l, after the SER stored its posterior.
pub(crate) struct KlInput<'a> {
    /// `model$lbf[l]`.
    pub lbf: f64,
    /// `model$raw_residuals`, `y` minus the fit of the other effects.
    pub raw_residuals: &'a [f64],
    pub sigma2: f64,
    /// `data$n`.
    pub n: f64,
    pub predictor_weights: &'a [f64],
    /// `compute_Xb(X, alpha[l, ] * mu[l, ])`.
    pub xb: &'a [f64],
    /// `alpha[l, ] * mu2[l, ]`.
    pub eb2: &'a [f64],
}

/// `compute_kl.individual`: effect l's KL divergence, and `dnorm`'s warning when it raised one.
pub(crate) fn kl<P: OracleProfile>(k: &KlInput<'_>) -> (f64, Option<&'static str>) {
    let r = k.raw_residuals;
    let (density, warning) = dnorm::<P>(r, &[0.0], &[k.sigma2.sqrt()], true);
    let loglik_term = k.lbf + reduce::sum::<P>(&density, false);
    let e_loglik = -0.5 * k.n * (2.0 * PI * k.sigma2).ln()
        - 0.5 / k.sigma2
            * (sum_product::<P>(r, r) - 2.0 * sum_product::<P>(r, k.xb)
                + sum_product::<P>(k.predictor_weights, k.eb2));
    (-loglik_term + e_loglik, warning)
}

/// The element-wise product of two matrices of one shape.
pub(crate) fn hadamard(a: &Mat, b: &Mat) -> Mat {
    let data = a.data().iter().zip(b.data()).map(|(x, y)| x * y).collect();
    Mat::from_vec(a.nrow(), a.ncol(), data).expect("the product keeps the shape")
}

/// `get_ER2.individual`: the expected squared residuals. Under a slot prior effect l counts
/// with its weight `sw[l]`, as `sw * E[b'X'Xb] - sw^2 * ||X bbar||^2`.
pub(crate) fn er2<P: OracleProfile>(
    design: &Design<'_>,
    y: &[f64],
    model: &Model,
    predictor_weights: &[f64],
) -> f64 {
    let mut xr_l = design.mxt::<P>(hadamard(&model.alpha, &model.mu).as_ref());
    let postb2 = hadamard(&model.alpha, &model.mu2);
    let eb2 = matprod::<P>(
        Operand::Matrix(postb2.as_ref()),
        Operand::Vector(predictor_weights),
        design.threads(),
    )
    .expect("one predictor weight per variable");
    for v in xr_l.data_mut() {
        *v *= *v;
    }
    let xb2 = reduce::row_sums::<P>(xr_l.as_ref(), false);
    let resid2: Vec<f64> = y
        .iter()
        .zip(&model.fitted)
        .map(|(y, f)| {
            let d = y - f;
            d * d
        })
        .collect();
    let slots: Vec<f64> = match model.slot.as_ref().map(|slot| &slot.weights[..]) {
        Some(sw) => (0..xb2.len())
            .map(|l| sw[l] * eb2.data()[l] - sw[l] * sw[l] * xb2[l])
            .collect(),
        None => eb2.data().iter().zip(&xb2).map(|(a, b)| a - b).collect(),
    };
    reduce::sum::<P>(&resid2, false) + reduce::sum::<P>(&slots, false)
}

/// `Eloglik.individual` and `Eloglik.ss` without finite-reference inflation: the expected
/// log-likelihood from `get_ER2`'s value.
pub(crate) fn eloglik(n: f64, sigma2: f64, er2: f64) -> f64 {
    -n / 2.0 * (2.0 * PI * sigma2).ln() - 1.0 / (2.0 * sigma2) * er2
}

/// `get_objective.default` before the slot terms and its last step: `Eloglik(data, model)`
/// minus the KL divergences, skipping NA ones.
pub(crate) fn objective<P: OracleProfile>(eloglik: f64, kl: &[f64]) -> f64 {
    eloglik - reduce::sum::<P>(kl, true)
}

/// The last step of `get_objective.default`, which stops on an infinite objective.
pub(crate) fn finite(objective: f64) -> Result<f64, Error> {
    if objective.is_infinite() {
        return Err(stop("get_objective() produced an infinite ELBO value"));
    }
    Ok(objective)
}
