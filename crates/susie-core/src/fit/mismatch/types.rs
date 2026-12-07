//! Data types for `R_finite` and `R_mismatch` diagnostics and runtime state.
//!
//! Derived from: susieR 4134b03 `R/rss_mismatch.R` (`compute_R_mismatch_state`,
//! `initialize_R_mismatch`, `make_R_mismatch_ser_model`) and `R/iterative_bayesian_stepwise_selection.R`
//! (`ibss_finalize`).

use super::kernels::BfAttenuation;
use crate::data::finite_reference::RFiniteDiagnostics;
use crate::data::params::{MismatchEstimator, RMismatch};
use crate::data::robj::RNum;
pub use crate::data::warm_start::{InitRecord, SerModel};
use crate::rmath::mat::Mat;

/// The region-level fields `compute_R_mismatch_state` leaves on the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub method: MismatchEstimator,
    pub q_art: f64,
    pub artifact_evaluable: bool,
    pub artifact_flag: bool,
    pub low_eigen_count: usize,
    pub low_eigen_fraction: f64,
    pub eig_delta: f64,
}

impl Region {
    /// `mode_label`.
    pub fn mode_label(&self) -> &'static str {
        if self.artifact_flag {
            "warning"
        } else {
            "normal"
        }
    }
}

/// One row of `R_mismatch_trace`, which `compute_R_mismatch_state` appends under `track_fit`.
/// Its `R_mismatch`, `R_mismatch_method` and `B` are the fit's.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceRow {
    /// The row's position, from 1.
    pub sweep: i32,
    /// Whether the row is the one-effect start's, phase `init_ser`, and not a sweep's.
    pub init_ser: bool,
    pub lambda_bias: f64,
    pub b_corrected: f64,
    pub sigma2: f64,
    pub n_effects: i32,
    pub n_nonzero_lbf: i32,
    /// The mean, median and maximum of the squared residuals whose scale is usable, NA when
    /// there is none.
    pub mean_r2: f64,
    pub median_r2: f64,
    pub max_r2: f64,
    /// The same of those scales.
    pub mean_s: f64,
    pub median_s: f64,
    pub max_s: f64,
    /// Their Spearman correlation, NA when either is constant.
    pub cor_r2_s: f64,
    pub q_art: f64,
    pub artifact_flag: bool,
    pub low_eigen_count: i32,
}

/// `lambda_bias` and `B_corrected`, which always transition together when `R_mismatch` is active.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LambdaEstimate {
    pub lambda_bias: f64,
    pub b_corrected: f64,
}

/// `model$R_mismatch_init` along with whether it was carried from `model_init` into a warm start
/// (which puts `R_mismatch_init` ahead of the region fields on the fit).
#[derive(Clone, Debug, PartialEq)]
pub struct MismatchInit {
    pub record: InitRecord,
    pub carried: bool,
}

/// What a fit with `R_finite` or `R_mismatch` adds to the `susie` object.
#[derive(Clone, Debug, PartialEq)]
pub struct MismatchFit {
    /// `R_mismatch` as given.
    pub mode: RMismatch,
    /// `R_finite_B`, stored as integer when it came from `nrow(X)` (`R_finite = TRUE`).
    pub b: RNum,
    /// `lambda_bias` and `B_corrected`, present with `R_mismatch`.
    pub lambda: Option<LambdaEstimate>,
    pub region: Option<Region>,
    pub init: Option<MismatchInit>,
    /// `R_mismatch_trace`, with `track_fit`.
    pub trace: Option<Vec<TraceRow>>,
    /// The static part of `R_finite_diagnostics`, and the names of its `Rhat_diag_deviation`.
    pub base: RFiniteDiagnostics,
    pub base_names: Option<Vec<String>>,
    /// `per_variable_penalty`: the last inflation minus 1.
    pub per_variable_penalty: Option<Vec<f64>>,
    pub ser_model: Option<SerModel>,
    pub bf_attenuation: Option<BfAttenuation>,
    /// `names(fit$sets$cs)`, which name the per-set entries of `bf_attenuation`.
    pub set_names: Vec<String>,
    pub r_reliability_flag: bool,
    /// Whether the fit carries `SER_fallback`, which `susie_rss` adds after `susie_workhorse`
    /// and the single-panel fits of a list of panels do not have.
    pub ser_fallback: bool,
}

impl RMismatch {
    pub(crate) fn starts_with_ser(self, reference_size: f64) -> bool {
        match self {
            Self::Eb | Self::EbMix | Self::EbForceInit => true,
            Self::EbSerInit => reference_size.is_infinite(),
            Self::None | Self::EbNoInit => false,
        }
    }
}

impl MismatchFit {
    /// `R_sensitivity_flag`, present with the attenuation summary.
    pub fn r_sensitivity_flag(&self) -> Option<bool> {
        self.bf_attenuation.as_ref().map(|b| b.flag)
    }
}

/// The mismatch fields of the model while it is being fitted.
#[derive(Clone, Debug, Default)]
pub(crate) struct MismatchState {
    pub(super) lambda: Option<LambdaEstimate>,
    /// `model$shat2_inflation`, as the last effect update left it through `Mismatch::keep`.
    pub(super) inflation: Option<Vec<f64>>,
    /// `model$R_bf_attenuation`, L by p.
    pub(super) attenuation: Option<Mat>,
    pub(super) region: Option<Region>,
    pub(super) init: Option<InitRecord>,
    pub(super) ser: Option<SerModel>,
    /// `model$runtime$lambda_bias_diff`.
    pub(super) lambda_bias_diff: Option<f64>,
    /// `model$R_mismatch_trace`.
    pub(super) trace: Vec<TraceRow>,
}
