//! Option structs and defaults of the SuSiE fits and `susie_rss_control`.
//!
//! Derived from: susieR 2.0.0 R/susie.R:348 (`susie`), :474 (`susie_ss`), :721 (`susie_rss`),
//! R/susie_rss_control.R:23 (`susie_rss_control`) and R/mixture_prior.R:22
//! (`resolve_mixture_prior`), `R/susie_ser.R` (`susie_ser`), and `R/susie.R` (`susie_rss_lambda`).

use super::super::messages::{self, Error, Message, stop, unsupported};
use super::super::robj::{RNumeric, RScalar, Vector, match_arg};
use super::super::slot_prior::SlotPrior;
pub use super::super::warm_start::ModelInit;
use super::enums::{
    Convergence, MismatchEstimator, NPurity, PriorMethodChoice, RFinite, RMismatch, ResidualMethod,
    Unmappable, ZMethod,
};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The options `susie`, `susie_ss` and `susie_rss` share. [`CommonOptions::susie`],
/// [`CommonOptions::susie_ss`] and [`CommonOptions::susie_rss`] give each entry point's defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct CommonOptions {
    /// `None` is the entry point's default, `min(10, p)` for the caller's p.
    pub l: Option<f64>,
    /// A scalar, or one value per effect.
    pub scaled_prior_variance: RNumeric<Vec<f64>>,
    /// `None` is R's `NULL`, which the fit resolves to `var(y)`. `ibss_initialize` tests it with
    /// `is.numeric()`, then its length.
    pub residual_variance: Option<RNumeric<Vec<f64>>>,
    /// Its `names` reach `params$prior_weights`, as R keeps them.
    pub prior_weights: Option<Vector<'static>>,
    pub null_weight: f64,
    pub standardize: bool,
    pub estimate_residual_variance: bool,
    pub estimate_residual_method: ResidualMethod,
    /// The shape of the inverse-gamma prior on the residual variance, read only by the NIG
    /// method. `None` is R's `NULL`, which that method resolves to `1 / sqrt(n)`.
    pub alpha0: Option<RScalar>,
    /// Its scale, with the same default.
    pub beta0: Option<RScalar>,
    pub estimate_prior_variance: bool,
    /// Not read when `prior_variance_grid` is given.
    pub estimate_prior_method: PriorMethodChoice,
    /// The prior variances of a fixed mixture-of-normals prior on each effect. Giving it turns
    /// the estimation of the prior variance off, whatever `estimate_prior_variance` and
    /// `estimate_prior_method` say.
    pub prior_variance_grid: Option<Vec<f64>>,
    /// The weight of each grid point, uniform when `None`. Not read without a grid.
    pub mixture_weights: Option<Vec<f64>>,
    /// The prior on how many effects are active. `None` is R's `NULL`: every effect counts in
    /// full.
    pub slot_prior: Option<SlotPrior>,
    pub unmappable_effects: Unmappable,
    pub check_null_threshold: f64,
    pub prior_tol: RScalar,
    /// `None` is R's `NULL`. For `susie` that means `var(y) / 1e4`.
    pub residual_variance_lowerbound: Option<f64>,
    pub residual_variance_upperbound: RScalar,
    pub coverage: f64,
    /// `None` skips credible sets unless sufficient-statistics data use a median cutoff.
    pub min_abs_corr: Option<f64>,
    pub median_abs_corr: Option<f64>,
    /// `None` is R's `NULL`. For `susie_rss` that means 50, with a hint.
    pub max_iter: Option<f64>,
    /// `None` resolves to 1e-4.
    pub tol: Option<RScalar>,
    pub convergence_method: Convergence,
    pub verbose: bool,
    pub track_fit: bool,
    pub refine: bool,
    pub n_purity: NPurity,
    /// `None` is R's `NULL`: one IBSS run at the given `L`.
    pub l_greedy: Option<RScalar>,
    pub greedy_lbf_cutoff: RScalar,
    /// `None` is R's `NULL`: the credible sets are not extended by correlation.
    pub cs_extension_corr: Option<RScalar>,
    pub model_init: Option<ModelInit>,
    /// The deprecated name of `model_init`.
    pub s_init: Option<ModelInit>,
}

/// What the support check returns for options it passes: the mixture prior
/// `resolve_mixture_prior()` leaves on `params`, the grid and its weights. Only
/// [`CommonOptions::check_supported`] makes one, and [`super::Params::new`] requires it, so the
/// grid and the weights always come from one call's options.
#[derive(Clone, Debug)]
pub struct Supported {
    pub(super) prior_variance_grid: Option<Vec<f64>>,
    pub(super) mixture_weights: Option<Vec<f64>>,
}

impl CommonOptions {
    /// The defaults of `susie()`.
    pub fn susie() -> CommonOptions {
        CommonOptions {
            l: None,
            scaled_prior_variance: RNumeric::Dbl(vec![0.2]),
            residual_variance: None,
            prior_weights: None,
            null_weight: 0.0,
            standardize: true,
            estimate_residual_variance: true,
            estimate_residual_method: ResidualMethod::MoM,
            alpha0: None,
            beta0: None,
            estimate_prior_variance: true,
            estimate_prior_method: PriorMethodChoice::Optim,
            prior_variance_grid: None,
            mixture_weights: None,
            slot_prior: None,
            unmappable_effects: Unmappable::None,
            check_null_threshold: 0.0,
            prior_tol: RScalar::Dbl(1e-9),
            residual_variance_lowerbound: None,
            residual_variance_upperbound: RScalar::Dbl(f64::INFINITY),
            coverage: 0.95,
            min_abs_corr: Some(0.5),
            median_abs_corr: None,
            max_iter: Some(100.0),
            tol: None,
            convergence_method: Convergence::Elbo,
            verbose: false,
            track_fit: false,
            refine: false,
            n_purity: NPurity::Auto,
            l_greedy: None,
            greedy_lbf_cutoff: RScalar::Dbl(0.1),
            cs_extension_corr: None,
            model_init: None,
            s_init: None,
        }
    }

    /// The defaults of `susie_ss()`.
    pub fn susie_ss() -> CommonOptions {
        CommonOptions {
            residual_variance_lowerbound: Some(0.0),
            ..CommonOptions::susie()
        }
    }

    /// The defaults of `susie_rss()`.
    pub fn susie_rss() -> CommonOptions {
        CommonOptions {
            residual_variance_lowerbound: Some(0.0),
            estimate_residual_variance: false,
            max_iter: None,
            ..CommonOptions::susie()
        }
    }

    /// Checks platform/combination support and resolves the mixture prior, returning the
    /// [`Supported`] token [`super::Params::new`] requires.
    pub(crate) fn check_supported<P: OracleProfile>(&self) -> Result<Supported, Error> {
        if self.unmappable_effects.is_ash() {
            messages::refuse_unstable_armadillo::<P>()?;
        }
        let mixture_weights = self.mixture_weights::<P>()?;
        // susieR stops here by accident: the null column has no predictor weight, its NIG
        // posterior mean is 0 * NaN, and the convergence check then tests an NA. A weight R
        // rejects goes on to R's own error.
        // With unmappable effects R stops on NIG first, with its own message.
        let accepted = self.null_weight > 0.0 && self.null_weight < 1.0;
        let nig = self.estimate_residual_method == ResidualMethod::Nig;
        if nig && accepted && self.unmappable_effects == Unmappable::None {
            return Err(unsupported(
                "null_weight with estimate_residual_method = \"NIG\"",
            ));
        }
        Ok(Supported {
            prior_variance_grid: self.prior_variance_grid.clone(),
            mixture_weights,
        })
    }

    /// `params$mixture_weights` as `resolve_mixture_prior()` leaves it: uniform over the grid
    /// when the call gives none, and the caller's own, unchecked, when the call gives no grid.
    /// Fails where `stopifnot()` does, with its message.
    pub(crate) fn mixture_weights<P: OracleProfile>(&self) -> Result<Option<Vec<f64>>, Error> {
        let Some(grid) = &self.prior_variance_grid else {
            return Ok(self.mixture_weights.clone());
        };
        let k = grid.len();
        let weights = self
            .mixture_weights
            .clone()
            .unwrap_or_else(|| vec![1.0 / k as f64; k]);
        // all() of a comparison is FALSE or NA unless every element passes, and both stop.
        let checks = [
            (weights.len() == k, "length(mixture_weights) == K"),
            (
                grid.iter().all(|&v| v > 0.0),
                "all(prior_variance_grid > 0)",
            ),
            (
                weights.iter().all(|&w| w >= 0.0),
                "all(mixture_weights >= 0)",
            ),
            (
                (reduce::sum::<P>(&weights, false) - 1.0).abs() < 1e-8,
                "abs(sum(mixture_weights) - 1) < 1e-08",
            ),
        ];
        match checks.iter().find(|(holds, _)| !holds) {
            Some((_, expr)) => Err(stop(format!("{expr} is not TRUE"))),
            None => Ok(Some(weights)),
        }
    }

    /// `resolve_model_init(model_init, s_init)`: `s_init` stands in for `model_init`, with a
    /// deprecation hint, and giving both is an error.
    pub(crate) fn resolve_model_init(
        &self,
        log: &mut Vec<Message>,
    ) -> Result<Option<ModelInit>, Error> {
        let Some(s_init) = &self.s_init else {
            return Ok(self.model_init.clone());
        };
        if self.model_init.is_some() {
            return Err(stop(messages::S_INIT_AND_MODEL_INIT));
        }
        log.push(Message::hint(messages::S_INIT_DEPRECATED));
        Ok(Some(s_init.clone()))
    }
}

/// `susie()`'s options beyond the shared ones.
#[derive(Clone, Debug, PartialEq)]
pub struct IndividualOptions {
    pub common: CommonOptions,
    pub intercept: bool,
    pub compute_univariate_zscore: bool,
    pub na_rm: bool,
}

impl Default for IndividualOptions {
    fn default() -> IndividualOptions {
        IndividualOptions {
            common: CommonOptions::susie(),
            intercept: true,
            compute_univariate_zscore: false,
            na_rm: false,
        }
    }
}

/// `X_colmeans` of `susie_ss`: R's default `NA` (a logical) or numbers, one per variable or a
/// single value to recycle. Names are kept, as `compute_suff_stat()`'s `colMeans(X)` has them
/// when `X` has column names.
#[derive(Clone, Debug, PartialEq)]
pub enum ColMeansInput {
    Na,
    Values(Vector<'static>),
}

/// `susie_ss()`'s options beyond the shared ones.
#[derive(Clone, Debug, PartialEq)]
pub struct SsOptions {
    pub common: CommonOptions,
    pub x_colmeans: ColMeansInput,
    /// `None` is R's default `NA`.
    pub y_mean: Option<f64>,
    pub maf: Option<Vec<f64>>,
    pub maf_thresh: f64,
    pub check_input: bool,
    pub check_prior: bool,
    /// The tolerance of `check_input`'s positive-semidefinite test.
    pub r_tol: f64,
}

impl Default for SsOptions {
    fn default() -> SsOptions {
        SsOptions {
            common: CommonOptions::susie_ss(),
            x_colmeans: ColMeansInput::Na,
            y_mean: None,
            maf: None,
            maf_thresh: 0.0,
            check_input: false,
            check_prior: false,
            r_tol: 1e-8,
        }
    }
}

/// `susie_rss_control()`.
#[derive(Clone, Debug, PartialEq)]
pub struct RssControl {
    pub mismatch_estimator: MismatchEstimator,
    /// The p-value whose z-score, `qnorm(p / 2, lower.tail = FALSE)`, calibrates the prior odds
    /// for `R_mismatch = "eb_mix"`. `susie_rss_control()` accepts any value in (0, 1].
    pub mixture_reference_p: f64,
    pub qc_eigen_tol_rel: f64,
    pub qc_eigen_tol_abs: f64,
    pub artifact_threshold: f64,
    pub sensitivity_threshold: f64,
    pub r_tol: f64,
    pub check_input: bool,
    pub check_prior: bool,
}

/// `summary_stats_constructor`'s `prior_variance`, the scaled prior variance it uses without
/// `n`. `susie_rss()` has no such argument, so it is always this default.
pub const RSS_PRIOR_VARIANCE: f64 = 50.0;

/// The default `control$mixture_reference_p`.
pub const MIXTURE_REFERENCE_P: f64 = 5e-8;

impl Default for RssControl {
    fn default() -> RssControl {
        RssControl {
            mismatch_estimator: MismatchEstimator::Mle,
            mixture_reference_p: MIXTURE_REFERENCE_P,
            qc_eigen_tol_rel: 1e-3,
            qc_eigen_tol_abs: 0.0,
            artifact_threshold: 0.1,
            sensitivity_threshold: 30.0,
            r_tol: 1e-8,
            check_input: false,
            check_prior: true,
        }
    }
}

impl RssControl {
    /// The checks of `susie_rss_control()`, which `susie_rss` runs before its constructor.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let p = self.mixture_reference_p;
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(stop(messages::MIXTURE_P_INVALID));
        }
        let nonnegative = [
            ("qc_eigen_tol_rel", self.qc_eigen_tol_rel),
            ("qc_eigen_tol_abs", self.qc_eigen_tol_abs),
            ("sensitivity_threshold", self.sensitivity_threshold),
            ("r_tol", self.r_tol),
        ];
        if let Some((name, _)) = nonnegative.iter().find(|(_, v)| !v.is_finite() || *v < 0.0) {
            return Err(stop(messages::control_nonnegative(name)));
        }
        let a = self.artifact_threshold;
        if !a.is_finite() || !(0.0..=1.0).contains(&a) {
            return Err(stop(messages::ARTIFACT_THRESHOLD_INVALID));
        }
        Ok(())
    }
}

/// `susie_rss()`'s options beyond the shared ones.
#[derive(Clone, Debug, PartialEq)]
pub struct RssOptions {
    pub common: CommonOptions,
    pub z_method: ZMethod,
    pub maf: Option<Vec<f64>>,
    pub maf_thresh: f64,
    pub r_finite: Option<RFinite>,
    pub r_mismatch: RMismatch,
    pub control: RssControl,
}

impl Default for RssOptions {
    fn default() -> RssOptions {
        RssOptions {
            common: CommonOptions::susie_rss(),
            z_method: ZMethod::Wald,
            maf: None,
            maf_thresh: 0.0,
            r_finite: None,
            r_mismatch: RMismatch::None,
            control: RssControl::default(),
        }
    }
}

/// The params `summary_stats_constructor` appends after the sufficient-statistics constructor.
#[derive(Clone, Debug, PartialEq)]
pub struct RssParams {
    pub r_mismatch: RMismatch,
    pub r_mismatch_method: MismatchEstimator,
    pub eb_mix_ref: f64,
    pub eb_mix_z_ref: f64,
    pub eig_delta_rel: f64,
    pub eig_delta_abs: f64,
    pub artifact_threshold: f64,
    pub r_sensitivity_threshold: f64,
}

impl RssOptions {
    pub(crate) fn rss_params(&self, eb_mix_z_ref: f64) -> RssParams {
        let control = &self.control;
        RssParams {
            r_mismatch: self.r_mismatch,
            r_mismatch_method: control.mismatch_estimator,
            eb_mix_ref: control.mixture_reference_p,
            eb_mix_z_ref,
            eig_delta_rel: control.qc_eigen_tol_rel,
            eig_delta_abs: control.qc_eigen_tol_abs,
            artifact_threshold: control.artifact_threshold,
            r_sensitivity_threshold: control.sensitivity_threshold,
        }
    }
}

/// The `lambda` argument.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lambda {
    Value(f64),
    /// `lambda = "estimate"`: the mean squared projection of `z` on the null space of `R`.
    Estimate,
}

/// The arguments of `susie_rss_lambda` besides `z`, `R` and `n`.
#[derive(Clone, Debug, PartialEq)]
pub struct RssLambdaOptions {
    /// The options shared with the other entry points. `scaled_prior_variance` is not read:
    /// this path takes [`RssLambdaOptions::prior_variance`].
    pub common: CommonOptions,
    /// `None` when the call leaves `lambda` out, which is an error in R.
    pub lambda: Option<Lambda>,
    /// `identical(estimate_residual_method, "MLE")`, on which the constructor stops when false.
    /// `common.estimate_residual_method` stays MLE.
    pub residual_method_is_mle: bool,
    /// The constructor's `scaled_prior_variance`: a scalar, or one value per effect.
    pub prior_variance: RNumeric<Vec<f64>>,
    pub intercept_value: f64,
    pub z_method: ZMethod,
    pub maf: Option<Vec<f64>>,
    pub maf_thresh: f64,
    pub check_prior: bool,
    pub check_r: bool,
    pub check_z: bool,
    pub r_tol: f64,
}

impl Default for RssLambdaOptions {
    fn default() -> RssLambdaOptions {
        RssLambdaOptions {
            // `susie_rss_lambda()`'s defaults. Its reader never asks for the shared options
            // the function does not take. The constructor passes its own values for three of
            // them, `prior_variance` for `scaled_prior_variance`, `standardize = FALSE` and
            // `residual_variance_upperbound = 1`, so the values here go unread and only match
            // what the fit uses. `alpha0` and `beta0` stay unset where R fixes 0: only the NIG
            // method reads them, and this constructor stops on any residual method but MLE.
            common: CommonOptions {
                scaled_prior_variance: RNumeric::Dbl(vec![50.0]),
                standardize: false,
                residual_variance_lowerbound: Some(0.0),
                residual_variance_upperbound: RScalar::Dbl(1.0),
                estimate_residual_variance: false,
                estimate_residual_method: ResidualMethod::Mle,
                max_iter: None,
                ..CommonOptions::susie()
            },
            lambda: None,
            residual_method_is_mle: true,
            prior_variance: RNumeric::Dbl(vec![50.0]),
            intercept_value: 0.0,
            z_method: ZMethod::Wald,
            maf: None,
            maf_thresh: 0.0,
            check_prior: true,
            check_r: true,
            check_z: false,
            r_tol: 1e-8,
        }
    }
}

/// `estimate_prior_method` of `susie_ser()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SerPriorMethod {
    #[default]
    Optim,
    Simple,
}

impl SerPriorMethod {
    pub fn r_str(self) -> &'static str {
        match self {
            Self::Optim => "optim",
            Self::Simple => "simple",
        }
    }

    /// `match.arg(estimate_prior_method)` in `susie_ser()`.
    pub fn from_r_str(arg: &str) -> Result<Self, Error> {
        const ALL: [SerPriorMethod; 2] = [SerPriorMethod::Optim, SerPriorMethod::Simple];
        Ok(ALL[match_arg(arg, &ALL.map(SerPriorMethod::r_str))?])
    }
}

/// Options of `susie_ser()`, with susieR 2.0.0's defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct SerOptions {
    pub prior_variance: RScalar,
    pub scaled_prior_variance: RScalar,
    pub prior_weights: Option<Vector<'static>>,
    pub null_weight: RScalar,
    pub estimate_prior_method: SerPriorMethod,
    pub check_null_threshold: RScalar,
    pub prior_tol: RScalar,
    /// `None` is R's `NULL`, which skips credible-set construction and the no-LD hint.
    pub coverage: Option<RScalar>,
    pub ethres: Option<f64>,
}

impl Default for SerOptions {
    fn default() -> Self {
        SerOptions {
            prior_variance: RNumeric::Dbl(50.0),
            scaled_prior_variance: RNumeric::Dbl(0.2),
            prior_weights: None,
            null_weight: RNumeric::Dbl(0.0),
            estimate_prior_method: SerPriorMethod::Optim,
            check_null_threshold: RNumeric::Dbl(0.0),
            prior_tol: RNumeric::Dbl(1e-9),
            coverage: Some(RNumeric::Dbl(0.95)),
            ethres: None,
        }
    }
}
