//! A fitted model's posterior and diagnostics as read by the next fit's warm start.
//!
//! Derived from: susieR 2.0.0 `R/iterative_bayesian_stepwise_selection.R` (`ibss_initialize`,
//! `ibss_finalize`) and `R/rss_mismatch.R` (`initialize_R_mismatch`,
//! `make_R_mismatch_ser_model`).

use super::credible_sets::CredibleSets;
use super::robj::{Given, RNum, Vector};
use crate::rmath::mat::Mat;

/// What a fit reads from `model_init`, a `susie` object in R: the posterior of every effect and,
/// when present, the prior variances, the residual variance and the prior weights.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInit {
    /// L by p, as are `mu` and `mu2` in a valid object.
    pub alpha: Mat,
    pub mu: Mat,
    pub mu2: Mat,
    /// `V` and `sigma2` as the caller gave them; the validation tests them with `is.numeric()`.
    pub v: Option<Given<Vec<f64>>>,
    pub sigma2: Option<Given<Vec<f64>>>,
    /// Validated but not otherwise read, as in R.
    pub pi: Option<Vec<f64>>,
    /// `model_init$R_finite_diagnostics$ser_model`, the one-effect model of the fit that the
    /// start came from. A fit with `R_mismatch` reports it as its own, since a warm start makes
    /// none.
    pub ser_model: Option<SerModel>,
    /// `model_init$R_finite_diagnostics$R_mismatch_init`, carried in the same way.
    pub mismatch_init: Option<InitRecord>,
}

/// `model$R_mismatch_init`, the record of the one-effect start.
#[derive(Clone, Debug, PartialEq)]
pub struct InitRecord {
    pub ld_coherence: f64,
    pub lambda_bias: f64,
    pub q_art: f64,
    pub artifact_flag: Option<bool>,
}

/// The one-effect model `make_R_mismatch_ser_model` builds at the start: effect 1 after its
/// first update, with its own credible set.
#[derive(Clone, Debug, PartialEq)]
pub struct SerModel {
    /// One row, as are `mu`, `mu2` and `lbf_variable`.
    pub alpha: Vec<f64>,
    pub mu: Vec<f64>,
    pub mu2: Vec<f64>,
    pub lbf: f64,
    pub lbf_variable: Vec<f64>,
    pub v: f64,
    pub kl: f64,
    pub sigma2: f64,
    pub pi: Vector<'static>,
    pub null_index: RNum,
    /// `data$z`, which R resolves to `z_marginal`.
    pub z: Vector<'static>,
    pub sets: Option<CredibleSets>,
    pub variable_names: Option<Vec<String>>,
}
