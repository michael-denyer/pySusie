//! String-backed R option enums for `susie`, `susie_ss`, `susie_rss` and `susie_rss_control`.
//!
//! Derived from: susieR 2.0.0 R/susie.R (`susie`, `susie_ss`, `susie_rss`),
//! R/susie_rss_control.R (`susie_rss_control`) and R/mixture_prior.R (`resolve_mixture_prior`).

use super::super::messages::Error;
use super::super::robj::RChoice;

/// `estimate_residual_method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualMethod {
    MoM,
    Mle,
    /// The normal-inverse-gamma prior, PR9.
    Nig,
}

/// `estimate_prior_method` as the caller gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorMethodChoice {
    Optim,
    Em,
    Simple,
}

/// `estimate_prior_method` after the overrides: `"fixed_mixture"` when the call gives a
/// `prior_variance_grid`, else `"none"` when `estimate_prior_variance = FALSE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorMethod {
    Optim,
    Em,
    Simple,
    None,
    FixedMixture,
}

/// `unmappable_effects`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unmappable {
    None,
    Inf,
    Ash,
    AshFilterArchived,
}

/// `convergence_method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convergence {
    Elbo,
    Pip,
}

/// `n_purity`: `"auto"` or a number. The constructors store it; credible sets resolve it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NPurity {
    Auto,
    Value(f64),
}

/// `z_method` of `susie_rss`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZMethod {
    Wald,
    Score,
}

/// `control$mismatch_estimator`, stored as `R_mismatch_method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MismatchEstimator {
    Mle,
    Map,
}

/// `R_mismatch`. The three `EbXxxInit` values differ from `Eb` only in whether the fit starts
/// from a one-effect estimate of `lambda_bias`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RMismatch {
    None,
    Eb,
    EbMix,
    EbSerInit,
    EbForceInit,
    EbNoInit,
}

/// `R_finite`. `NULL` is `Option::None` on [`super::RssOptions::r_finite`].
#[derive(Clone, Debug, PartialEq)]
pub enum RFinite {
    False,
    True,
    /// A numeric value: the reference sample size. R stops on any length but 1.
    B(Vec<f64>),
}

impl RChoice for ResidualMethod {
    const ALL: &'static [Self] = &[Self::MoM, Self::Mle, Self::Nig];
    const CHOICES: &'static [&'static str] = &["MoM", "MLE", "NIG"];
}

impl ResidualMethod {
    pub fn r_str(self) -> &'static str {
        match self {
            ResidualMethod::MoM => "MoM",
            ResidualMethod::Mle => "MLE",
            ResidualMethod::Nig => "NIG",
        }
    }

    /// `match.arg(estimate_residual_method)` in `susie()`.
    pub fn from_r_str(arg: &str) -> Result<ResidualMethod, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

impl PriorMethod {
    pub fn r_str(self) -> &'static str {
        match self {
            PriorMethod::Optim => "optim",
            PriorMethod::Em => "EM",
            PriorMethod::Simple => "simple",
            PriorMethod::None => "none",
            PriorMethod::FixedMixture => "fixed_mixture",
        }
    }
}

impl From<PriorMethodChoice> for PriorMethod {
    fn from(c: PriorMethodChoice) -> PriorMethod {
        match c {
            PriorMethodChoice::Optim => PriorMethod::Optim,
            PriorMethodChoice::Em => PriorMethod::Em,
            PriorMethodChoice::Simple => PriorMethod::Simple,
        }
    }
}

impl RChoice for PriorMethodChoice {
    const ALL: &'static [Self] = &[Self::Optim, Self::Em, Self::Simple];
    const CHOICES: &'static [&'static str] = &["optim", "EM", "simple"];
}

impl PriorMethodChoice {
    /// `match.arg(estimate_prior_method)` in `resolve_mixture_prior()`.
    pub fn from_r_str(arg: &str) -> Result<PriorMethodChoice, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

impl RChoice for Unmappable {
    const ALL: &'static [Self] = &[Self::None, Self::Inf, Self::Ash, Self::AshFilterArchived];
    const CHOICES: &'static [&'static str] = &["none", "inf", "ash", "ash_filter_archived"];
}

impl Unmappable {
    pub fn r_str(self) -> &'static str {
        match self {
            Unmappable::None => "none",
            Unmappable::Inf => "inf",
            Unmappable::Ash => "ash",
            Unmappable::AshFilterArchived => "ash_filter_archived",
        }
    }

    /// Whether this is SuSiE-ash, under either masking.
    pub fn is_ash(self) -> bool {
        matches!(self, Unmappable::Ash | Unmappable::AshFilterArchived)
    }

    pub fn from_r_str(arg: &str) -> Result<Unmappable, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

impl RChoice for Convergence {
    const ALL: &'static [Self] = &[Self::Elbo, Self::Pip];
    const CHOICES: &'static [&'static str] = &["elbo", "pip"];
}

impl Convergence {
    pub fn r_str(self) -> &'static str {
        match self {
            Convergence::Elbo => "elbo",
            Convergence::Pip => "pip",
        }
    }

    /// `match.arg(convergence_method)` in `susie()`.
    pub fn from_r_str(arg: &str) -> Result<Convergence, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

impl NPurity {
    /// A character `n_purity`. R accepts any string here and stops only when credible-set purity
    /// first resolves it, with the error a missing number gets, so every string but `"auto"`
    /// becomes that missing number.
    pub fn from_r_str(arg: &str) -> NPurity {
        if arg == "auto" {
            NPurity::Auto
        } else {
            NPurity::Value(crate::rmath::NA_REAL)
        }
    }
}

impl RChoice for ZMethod {
    const ALL: &'static [Self] = &[Self::Wald, Self::Score];
    const CHOICES: &'static [&'static str] = &["wald", "score"];
}

impl RChoice for MismatchEstimator {
    const ALL: &'static [Self] = &[Self::Mle, Self::Map];
    const CHOICES: &'static [&'static str] = &["mle", "map"];
}

impl MismatchEstimator {
    pub fn r_str(self) -> &'static str {
        match self {
            MismatchEstimator::Mle => "mle",
            MismatchEstimator::Map => "map",
        }
    }
}

impl RChoice for RMismatch {
    const ALL: &'static [Self] = &[
        Self::None,
        Self::Eb,
        Self::EbMix,
        Self::EbSerInit,
        Self::EbForceInit,
        Self::EbNoInit,
    ];
    const CHOICES: &'static [&'static str] = &[
        "none",
        "eb",
        "eb_mix",
        "eb_ser_init",
        "eb_force_init",
        "eb_no_init",
    ];
}

impl RMismatch {
    pub fn r_str(self) -> &'static str {
        match self {
            RMismatch::None => "none",
            RMismatch::Eb => "eb",
            RMismatch::EbMix => "eb_mix",
            RMismatch::EbSerInit => "eb_ser_init",
            RMismatch::EbForceInit => "eb_force_init",
            RMismatch::EbNoInit => "eb_no_init",
        }
    }
}
