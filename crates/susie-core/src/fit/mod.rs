//! IBSS and standalone SER fitting. [`susie`] fits individual data, [`susie_ss`] sufficient
//! statistics, [`susie_rss`] summary statistics and [`susie_ser`] standalone one-effect summary
//! statistics; the multi-effect entries run through one loop: [`ibss`] holds the model, its
//! initialization, the loop and the methods of individual data, `ss_methods` the methods of
//! sufficient statistics, `elbo` the objective, `converge` the convergence check, `residual` the
//! residual variance update, [`finalize`] the returned fit and [`track`] the history of
//! `track_fit`. `design` multiplies by the standardized `X` without forming it.
//!
//! Around the loop: `workhorse` is `susie_workhorse` over any data type, [`init`] starts a fit
//! from `model_init`, `greedy` grows `L` in rounds, `refine` refits around each credible set,
//! [`auto`] is `susie_auto` and [`trendfilter`] is `susie_trendfilter`. [`inf`] and [`ash`] are
//! the two `unmappable_effects` models.
//!
//! [`ser`] and [`prior`] hold the data-independent core of the single-effect regression (SER) and
//! its prior variance update, the part of `single_effect_regression` that individual data and
//! sufficient statistics (and so `susie_rss` with `lambda = 0`) share on the Gaussian
//! scalar-prior path. `rss_lambda` derives `betahat` and `shat2` from `SinvRj` and `RjSinvRj`
//! instead, so it needs an entry point that takes them directly.
//!
//! # The interface the data types call
//!
//! For individual data and sufficient statistics, `compute_residuals` leaves these on the model
//! for effect l, and the SER reads nothing else from the data:
//!
//! - `residuals`, `X'r` for individual data and `X'y - X'X b_{-l}` for sufficient statistics;
//! - `predictor_weights`, the constructor's `attr(X, "d")`, or for sufficient statistics
//!   `attr(XtX, "d")` (`attr(X, "d")` when the data object has no `XtX`);
//! - `residual_variance`, which is `sigma2` there;
//! - `shat2_inflation`, under `R_finite` or `R_mismatch` only, which [`mismatch`] computes and
//!   which multiplies `shat2`.
//!
//! The caller packs them into a [`ser::SerInput`] with the fit's
//! [`ser::log_prior_weights`]`(model$pi)`, computed once per fit, and calls
//! [`ser::single_effect_regression`] with `model$V[l]`, the prior method and
//! `check_null_threshold`. The call returns effect l's `alpha`, `mu`, `mu2`, `lbf_variable`,
//! `lbf` and `V`, ready to store, or [`prior::MissingValue`] where R stops because a log Bayes
//! factor in the prior variance update is NaN.
//!
//! `compute_ser_statistics` is [`ser::SerStats::of`] for both data types, so the data type
//! supplies `residuals` rather than `betahat`. R derives betahat twice, as
//! `(1 / predictor_weights) * residuals` for the log Bayes factors and as
//! `residuals / predictor_weights` for the posterior moments. The two differ in the last bit on 52
//! to 58 percent of the elements in the committed fixture fits, so [`ser::SerStats`] holds both.
//! The slice-level helpers keep R's arguments for callers that need one step alone:
//! [`ser::gaussian_ser_lbf`]`(betahat, shat2, V)`,
//! [`ser::lbf_stabilization`]`(lbf, log_prior_weights, shat2)`,
//! [`ser::compute_posterior_weights`]`(lpo)` and [`ser::gaussian_ser_moments`]`(betahat, shat2,
//! V)`.
//!
//! The KL divergence is the data type's `compute_kl`, run after the SER on its output. For
//! sufficient statistics it is [`ser::gaussian_ser_kl`], which forms `residuals /
//! predictor_weights` itself, because R pairs it there with `shat2` before the inflation. For
//! individual data it needs `X` times the posterior mean and the raw residuals, so it is in
//! `elbo`.
//!
//! Under a fixed mixture prior (`prior_variance_grid`) the mode hands the data type's
//! `compute_ser_statistics` to [`mixture::single_effect_regression`] instead, which updates no
//! prior variance.
//!
//! Not covered here: SuSiE-inf (`unmappable_effects = "inf"`, a linear-scale search on [0, 1]),
//! which [`inf`] runs, the NIG prior, which [`nig`] runs, and `uniroot`. SuSiE-inf gives the same
//! search its own objective and bounds, then calls the same null-check comparison,
//! `ser::lbf_model_at`, and the same tail after V, `ser::ser_at_v`.
//!
//! # Products the loop does not repeat
//!
//! `compute_residuals` multiplies the predictor by `alpha[l, ] * mu[l, ]`, the vector
//! `update_fitted_values` multiplied in that effect's previous update, and on the default start
//! the vector the initialization multiplied. The loop keeps each effect's product and reuses it.
//! `get_ER2.ss` takes the rows of `compute_BR` from the same products when `XtX` is bitwise
//! symmetric or the predictor is the factor matrix `X`. Debug builds assert every reuse against
//! a direct product, and [`Passes`] counts both.
//!
//! Original work: the module index, the interface notes above, the reuse of products, and R's
//! `sqrt(.Machine$double.eps)` as a constant.

pub mod ash;
pub mod auto;
pub(crate) mod converge;
mod design;
pub(crate) mod elbo;
mod entry;
mod fields;
pub mod finalize;
mod greedy;
pub mod hooks;
pub mod ibss;
mod individual_methods;
pub mod inf;
pub mod init;
pub mod mismatch;
pub mod mixture;
mod model;
pub mod nig;
pub(crate) mod omega;
pub mod panels;
pub mod phases;
pub mod prior;
mod refine;
pub(crate) mod residual;
pub mod ser;
pub mod slot;
mod ss_methods;
pub mod susie_ser;
pub mod track;
pub mod trendfilter;
pub(crate) mod workhorse;

pub use auto::{AutoOptions, susie_auto};
pub use design::{SparseKernels, sparse_kernels};
pub use fields::{Kind, Part, RField, RValue};
pub use finalize::{FittedField, MixtureFit, NigFit, PanelFit, SerFit, SusieFit, UnmappableFit};
pub use ibss::{
    FitContext, Model, Passes, SerTrace, ibss_initialize, susie, susie_rss, susie_ss,
    susie_workhorse, susie_workhorse_ss,
};
pub use init::{susie_init_coef, susie_init_coef_numeric};
pub use panels::susie_rss_panel_stage1;
pub use refine::block_ascent_change;
pub use susie_ser::{SerDataInput, SerOptions, SerPriorMethod, susie_ser};
pub use trendfilter::{susie_trendfilter, trend_filter_options};

pub(crate) use crate::rmath::ops::SQRT_DBL_EPSILON;

/// `.Machine$double.eps^0.25`, the default `tol` of R's `optimize()`: 2^-13.
pub(crate) const OPTIMIZE_TOL: f64 = 1.0 / 8192.0;
