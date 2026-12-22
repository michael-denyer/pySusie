//! The options of `susie`, `susie_ss` and `susie_rss` with their defaults, the params object the
//! constructors build from them, and `validate_and_override_params`.
//!
//! Derived from: susieR 2.0.0 R/susie.R:348 (`susie`), :474 (`susie_ss`), :721 (`susie_rss`),
//! R/susie_rss_control.R:23 (`susie_rss_control`), R/mixture_prior.R:22
//! (`resolve_mixture_prior`) and R/susie_utils.R:622-854 (`validate_and_override_params`), and
//! R 4.5.2 `src/library/base/R/match.R` (`match.arg`).

pub mod enums;
pub mod options;
mod validate;

pub use enums::{
    Convergence, MismatchEstimator, NPurity, PriorMethod, PriorMethodChoice, RFinite, RMismatch,
    ResidualMethod, Unmappable, ZMethod,
};
pub use options::{
    ColMeansInput, CommonOptions, IndividualOptions, Lambda, MIXTURE_REFERENCE_P, ModelInit,
    RSS_PRIOR_VARIANCE, RssControl, RssLambdaOptions, RssOptions, RssParams, SerOptions,
    SerPriorMethod, SsOptions, Supported,
};

use super::messages::{Error, Message};
pub use super::robj::match_arg;
use super::robj::{RNum, RNumeric, RScalar, Vector};
use super::slot_prior::SlotPrior;
use validate::{Checked, validate_and_override_params};

/// Validated Normal-Inverse-Gamma hyperparameters (`params$alpha0`, `params$beta0`), present
/// iff `estimate_residual_method == "NIG"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NigPrior {
    pub alpha0: f64,
    pub beta0: f64,
}

/// Validated prior-variance specification: either a scalar prior method or a fixed mixture grid
/// whose grid and weights are guaranteed present together.
#[derive(Clone, Debug, PartialEq)]
pub enum PriorSpec {
    /// Scalar prior variance. `unused_mixture_weights` keeps caller-supplied weights only for R's
    /// `params_object` dump; no solver reads them without a grid.
    Scalar {
        method: PriorMethod,
        unused_mixture_weights: Option<Vec<f64>>,
    },
    /// Fixed mixture-of-normals prior (`estimate_prior_method == "fixed_mixture"`).
    FixedMixture { grid: Vec<f64>, weights: Vec<f64> },
}

impl PriorSpec {
    /// The prior variance method, or `None` for a fixed mixture, which updates no prior variance.
    pub fn method(&self) -> Option<PriorMethod> {
        match self {
            PriorSpec::Scalar { method, .. } => Some(*method),
            PriorSpec::FixedMixture { .. } => None,
        }
    }

    /// `params$estimate_prior_method`.
    pub fn r_str(&self) -> &'static str {
        self.method().map_or("fixed_mixture", PriorMethod::r_str)
    }

    pub fn grid(&self) -> Option<&[f64]> {
        match self {
            PriorSpec::Scalar { .. } => None,
            PriorSpec::FixedMixture { grid, .. } => Some(grid),
        }
    }

    pub fn weights(&self) -> Option<&[f64]> {
        match self {
            PriorSpec::Scalar {
                unused_mixture_weights,
                ..
            } => unused_mixture_weights.as_deref(),
            PriorSpec::FixedMixture { weights, .. } => Some(weights),
        }
    }
}

/// Convergence criterion and tolerances passed to `check_convergence` and `apply_lambda_guard`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergenceConfig {
    pub method: Convergence,
    pub tol: f64,
    pub prior_tol: f64,
}

/// The params object a constructor returns, after `validate_and_override_params`. Constructors
/// build one with [`Params::new`]; `refine` and greedy `L` derive theirs from a validated one by
/// struct update.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub l: f64,
    pub scaled_prior_variance: Vec<f64>,
    pub residual_variance: Option<RNumeric<Vec<f64>>>,
    pub prior_weights: Vector<'static>,
    pub null_weight: Option<f64>,
    pub estimate_residual_variance: bool,
    pub estimate_residual_method: ResidualMethod,
    pub estimate_prior_variance: bool,
    /// Scalar prior method or fixed mixture grid+weights.
    pub prior: PriorSpec,
    pub slot_prior: Option<SlotPrior>,
    pub unmappable_effects: Unmappable,
    pub check_null_threshold: f64,
    pub residual_variance_upperbound: f64,
    pub coverage: f64,
    /// `None` skips credible sets unless sufficient-statistics data use a median cutoff.
    pub min_abs_corr: Option<f64>,
    pub median_abs_corr: Option<f64>,
    pub compute_univariate_zscore: bool,
    pub max_iter: Option<f64>,
    pub convergence: ConvergenceConfig,
    pub verbose: bool,
    pub track_fit: bool,
    pub residual_variance_lowerbound: Option<f64>,
    pub refine: bool,
    pub n_purity: NPurity,
    pub n: RNum,
    /// Present iff `estimate_residual_method == "NIG"`, carrying validated `alpha0` and `beta0`.
    pub nig: Option<NigPrior>,
    pub intercept: bool,
    pub standardize: bool,
    /// Present for `susie_ss` and `susie_rss`, absent for `susie`.
    pub check_prior: Option<bool>,
    pub greedy_lbf_cutoff: f64,
    pub cs_extension_corr: Option<f64>,
    /// `as.integer(L_greedy)`, at most `L`.
    pub l_greedy: Option<i32>,
    pub model_init: Option<ModelInit>,
    /// The fields `summary_stats_constructor` appends.
    pub rss: Option<RssParams>,
}

/// The constructor-computed values that combine with [`CommonOptions`] to build [`Params`].
/// Callers start from [`ParamsInput::from_common`] and override only the fields their constructor
/// derives or adjusts.
pub(crate) struct ParamsInput {
    pub l: f64,
    pub scaled_prior_variance: RNumeric<Vec<f64>>,
    pub prior_weights: Vector<'static>,
    pub null_weight: Option<f64>,
    pub residual_variance_lowerbound: Option<f64>,
    pub max_iter: Option<f64>,
    pub n: RNum,
    pub intercept: bool,
    pub standardize: bool,
    pub compute_univariate_zscore: bool,
    pub check_prior: Option<bool>,
    pub model_init: Option<ModelInit>,
    /// `convergence_method`, which `susie_rss` sets to `"pip"` under `R_finite` or `R_mismatch`
    /// and for a list of panels.
    pub convergence_method: Convergence,
    /// `residual_variance`, which `susie_rss_lambda` shifts by `lambda`.
    pub residual_variance: Option<RNumeric<Vec<f64>>>,
    /// `residual_variance_upperbound`, which `susie_rss_lambda` sets to 1.
    pub residual_variance_upperbound: RScalar,
    /// The fields `summary_stats_constructor` appends, set on every `susie_rss` call and `None`
    /// elsewhere.
    pub rss: Option<RssParams>,
}

impl ParamsInput {
    /// Seeds every shared field from `c`, leaving constructors to override only what they compute.
    pub(crate) fn from_common(
        c: &CommonOptions,
        l: f64,
        n: RNum,
        prior_weights: Vector<'static>,
    ) -> ParamsInput {
        ParamsInput {
            l,
            scaled_prior_variance: c.scaled_prior_variance.clone(),
            prior_weights,
            null_weight: None,
            residual_variance_lowerbound: c.residual_variance_lowerbound,
            max_iter: c.max_iter,
            n,
            intercept: false,
            standardize: c.standardize,
            compute_univariate_zscore: false,
            check_prior: None,
            model_init: None,
            convergence_method: c.convergence_method,
            residual_variance: c.residual_variance.clone(),
            residual_variance_upperbound: c.residual_variance_upperbound.clone(),
            rss: None,
        }
    }
}

impl Params {
    /// Whether NIG residual-variance estimation is active (`params$use_NIG`).
    pub fn use_nig(&self) -> bool {
        self.nig.is_some()
    }

    /// The `params_object` list a constructor returns: the options the support check passed
    /// and what the constructor computed, through `validate_and_override_params`.
    pub(crate) fn new(
        supported: Supported,
        c: &CommonOptions,
        v: ParamsInput,
        log: &mut Vec<Message>,
    ) -> Result<Params, Error> {
        let checked = Checked::of(c, &v, log)?;
        let mut params = Params::assemble(supported, c, v, checked);
        validate_and_override_params(&mut params, c, log)?;
        Ok(params)
    }

    /// The `params_object` list of a constructor, before the rest of
    /// `validate_and_override_params`, with the mixture weights the support check resolved and
    /// the options that function checks first. A `prior_variance_grid`
    /// fixes the prior method and turns the estimation of the prior variance off, as
    /// `resolve_mixture_prior()` does before the constructor runs.
    fn assemble(supported: Supported, c: &CommonOptions, v: ParamsInput, s: Checked) -> Params {
        let Supported {
            prior_variance_grid,
            mixture_weights,
        } = supported;
        let (prior, is_mixture) = match prior_variance_grid {
            Some(grid) => (
                PriorSpec::FixedMixture {
                    grid,
                    weights: mixture_weights.expect("Supported resolves weights for every grid"),
                },
                true,
            ),
            None => (
                PriorSpec::Scalar {
                    method: c.estimate_prior_method.into(),
                    unused_mixture_weights: mixture_weights,
                },
                false,
            ),
        };
        Params {
            l: v.l,
            scaled_prior_variance: s.scaled_prior_variance,
            residual_variance: v.residual_variance,
            prior_weights: v.prior_weights,
            null_weight: v.null_weight,
            estimate_residual_variance: c.estimate_residual_variance,
            estimate_residual_method: c.estimate_residual_method,
            estimate_prior_variance: c.estimate_prior_variance && !is_mixture,
            prior,
            slot_prior: c.slot_prior.clone(),
            unmappable_effects: c.unmappable_effects,
            check_null_threshold: c.check_null_threshold,
            residual_variance_upperbound: s.residual_variance_upperbound,
            coverage: c.coverage,
            min_abs_corr: c.min_abs_corr,
            median_abs_corr: c.median_abs_corr,
            compute_univariate_zscore: v.compute_univariate_zscore,
            max_iter: v.max_iter,
            convergence: ConvergenceConfig {
                method: v.convergence_method,
                tol: s.tol,
                prior_tol: s.prior_tol,
            },
            verbose: c.verbose,
            track_fit: c.track_fit,
            residual_variance_lowerbound: v.residual_variance_lowerbound,
            refine: c.refine,
            n_purity: c.n_purity,
            n: v.n,
            nig: None,
            intercept: v.intercept,
            standardize: v.standardize,
            check_prior: v.check_prior,
            greedy_lbf_cutoff: s.greedy_lbf_cutoff,
            cs_extension_corr: s.cs_extension_corr,
            l_greedy: s.l_greedy,
            model_init: v.model_init,
            rss: v.rss,
        }
    }
}

/// `min(10, p)`, the default `L`, as a double.
pub(crate) fn default_l(p: usize) -> f64 {
    (p as f64).min(10.0)
}

#[cfg(test)]
mod tests;
