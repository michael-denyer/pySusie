//! Post-processing of a fitted model: credible sets, PIPs and the `susie_get_*` getters,
//! `summary`, `coef` and `predict`.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R`, `R/susie_utils.R`,
//! `R/summary.susie.R` and `R/predict.susie.R`.
//!
//! Indices are 0-based: a variable, an effect and `null_index` count from 0, and a missing null
//! column is `None` where susieR stores 0. Every function that can emit a susieR message or an R
//! warning appends it to a [`Messages`] sink in the order R raises it, with R's text verbatim.

pub mod attainable;
pub(crate) mod corr;
pub mod cs;
pub mod getters;
pub mod outcome;
pub mod pip;
pub mod predict;
pub mod purity;
pub mod samples;
pub mod summary;

use std::fmt;

use crate::data::{Error, Message};
use crate::rmath::mat::MatRef;
use crate::rmath::random::MultinomError;
use crate::rmath::rng::SampleError;

pub use cs::CredibleSets;

/// The conditions raised by one call, in order.
pub type Messages = Vec<Message>;

/// susieR's `warning_message(...)`, which R raises as a message.
pub(crate) fn warn(msgs: &mut Messages, text: &str) {
    msgs.push(Message::warning(text));
}

/// susieR's `warning_message(..., style = "hint")`.
pub(crate) fn hint(msgs: &mut Messages, text: &str) {
    msgs.push(Message::hint(text));
}

/// An error R would `stop()` with. `Display` gives R's `conditionMessage()`, except for the
/// variants marked as departures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PostError {
    /// `"<name> must be NULL or a single numeric value in [0, 1]."`
    Threshold(&'static str),
    /// `resolve_n_purity` on a non-number.
    NPurity,
    /// `get_purity` produced NA or NaN.
    PurityNan,
    /// An index past the end of X, Xcorr or alpha.
    SubscriptOutOfBounds,
    /// R's `if (NA)`.
    MissingValue,
    /// `summary` of a fit without `sets`.
    NoSets,
    /// `summary` of sets whose purity is squared or absent.
    ReplacementLengthZero,
    /// `predict(..., type = "coefficients")` with `newx`.
    NewxWithCoefficients,
    /// `match.arg(arg)` failing, with R's text.
    MatchArg(String),
    /// `predict(fit, newx)` on a fit whose intercept is NULL.
    ArgumentLengthZero,
    /// `newx %*% coef` with the wrong number of columns.
    NonConformable,
    /// `Xcorr + t(Xcorr)` on a non-square Xcorr.
    NonConformableArrays,
    /// `o[1:n]` with an NA `n`, from a NaN coverage, as raised inside `t(apply(...))` in `in_CS`
    /// (`t` is an S4 generic once Matrix is loaded).
    NaArgument,
    /// `colSums(M[include_idx, , drop = FALSE])` with an index past M's last row, as raised inside
    /// `colSums`'s S4 method dispatch.
    ColSumsSubscript,
    Sample(SampleError),
    /// `rmultinom` on a row of alpha that is not a probability vector.
    Multinom(MultinomError),
    /// `get_cs_correlation` with neither X nor Xcorr.
    NoCorrelation,
    /// `rownames(x) <- names` with the wrong number of names.
    DimnamesLength {
        given: usize,
        extent: usize,
    },
    /// Departure from susieR: a result too large to allocate, where R stops in `matrix()`.
    TooLarge,
    /// Departure from susieR: a one-column alpha with more than one effect, where `in_CS`
    /// transposes `apply()`'s vector and susieR returns sets of the wrong shape.
    OneVariable,
    /// Departure from susieR: inputs whose lengths disagree, which R would recycle, or an Xcorr
    /// wide enough that `Rfast::is.symmetric` reads past its end.
    Shape(&'static str),
}

impl fmt::Display for PostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PostError::Threshold(name) => {
                write!(
                    f,
                    "{name} must be NULL or a single numeric value in [0, 1]."
                )
            }
            PostError::NPurity => f.write_str("n_purity must be \"auto\" or a number"),
            PostError::PurityNan => f.write_str(
                "get_purity returned NaN/NA. Check for constant columns or data issues.",
            ),
            PostError::SubscriptOutOfBounds => f.write_str("subscript out of bounds"),
            PostError::MissingValue => f.write_str("missing value where TRUE/FALSE needed"),
            PostError::NoSets => f.write_str(
                "Cannot summarize SuSiE object because credible set information is not available",
            ),
            PostError::ReplacementLengthZero => f.write_str("replacement has length zero"),
            PostError::NewxWithCoefficients => {
                f.write_str("Do not supply newx when predicting coefficients")
            }
            PostError::MatchArg(text) => f.write_str(text),
            PostError::ArgumentLengthZero => f.write_str("argument is of length zero"),
            PostError::NonConformable => f.write_str("non-conformable arguments"),
            PostError::NonConformableArrays => f.write_str("non-conformable arrays"),
            PostError::NaArgument => f.write_str(
                "error in evaluating the argument 'x' in selecting a method for function 't': \
                 NA/NaN argument",
            ),
            PostError::ColSumsSubscript => f.write_str(
                "error in evaluating the argument 'x' in selecting a method for function \
                 'colSums': subscript out of bounds",
            ),
            PostError::Sample(e) => e.fmt(f),
            PostError::Multinom(e) => e.fmt(f),
            PostError::NoCorrelation => f.write_str("One of X or Xcorr must be specified"),
            PostError::DimnamesLength { given, extent } => write!(
                f,
                "length of 'dimnames' [1] not equal to array extent ({given} names for {extent})"
            ),
            PostError::TooLarge => f.write_str("the result is too large to allocate"),
            PostError::OneVariable => f.write_str(
                "credible sets of a one-variable fit with more than one effect are not supported",
            ),
            PostError::Shape(what) => write!(f, "inconsistent dimensions: {what}"),
        }
    }
}

impl std::error::Error for PostError {}

impl From<SampleError> for PostError {
    fn from(e: SampleError) -> Self {
        PostError::Sample(e)
    }
}

impl From<MultinomError> for PostError {
    fn from(e: MultinomError) -> Self {
        PostError::Multinom(e)
    }
}

impl From<PostError> for Error {
    fn from(e: PostError) -> Self {
        match e {
            PostError::OneVariable
            | PostError::Shape(_)
            | PostError::TooLarge
            | PostError::Multinom(MultinomError::TooManyTrials) => Error::Invalid(e.to_string()),
            r_error => Error::Stop(r_error.to_string()),
        }
    }
}

/// The fields of a susie fit the getters read, borrowed in R's layout. `alpha`, `mu` and `mu2`
/// are L by p, with the null column included when `null_index` is set.
#[derive(Clone, Copy, Debug)]
pub struct FitView<'a> {
    pub alpha: MatRef<'a>,
    pub mu: MatRef<'a>,
    pub mu2: MatRef<'a>,
    /// `fit$V`, or `None` when it is not numeric, which keeps every effect.
    pub v: Option<&'a [f64]>,
    pub lbf: &'a [f64],
    pub null_index: Option<usize>,
    pub elbo: &'a [f64],
    /// `fit$niter`: `None` where R has `NA_integer_`.
    pub niter: Option<i32>,
    pub sigma2: f64,
    /// `fit$intercept`: `None` when NULL. NA is a NaN.
    pub intercept: Option<f64>,
    pub x_column_scale_factors: Option<&'a [f64]>,
    /// `fit$fitted`: `None` for summary-statistics fits.
    pub fitted: Option<&'a [f64]>,
    /// `fit$sets`: `None` when the fit computed none.
    pub sets: Option<&'a CredibleSets>,
    pub pip: &'a [f64],
    /// `fit$slot_weights`: `None` for a fit without a slot prior.
    pub slot_weights: Option<&'a [f64]>,
    /// `fit$theta`, the unmappable effects of a SuSiE-inf fit: `None` for any other fit.
    pub theta: Option<&'a [f64]>,
}

impl<'a> FitView<'a> {
    /// Builds a validated view from `(alpha, mu, mu2)` with all optional fields defaulted.
    /// Callers may populate only the additional fields their getter reads, then call
    /// [`Self::validate`] if `slot_weights` was attached.
    pub fn from_effects(
        alpha: MatRef<'a>,
        mu: MatRef<'a>,
        mu2: MatRef<'a>,
    ) -> Result<FitView<'a>, PostError> {
        let shape = (alpha.nrow(), alpha.ncol());
        if (mu.nrow(), mu.ncol()) != shape || (mu2.nrow(), mu2.ncol()) != shape {
            return Err(PostError::Shape(
                "alpha, mu and mu2 must have the same shape",
            ));
        }
        Ok(FitView {
            alpha,
            mu,
            mu2,
            v: None,
            lbf: &[],
            null_index: None,
            elbo: &[],
            niter: None,
            sigma2: f64::NAN,
            intercept: None,
            x_column_scale_factors: None,
            fitted: None,
            sets: None,
            pip: &[],
            slot_weights: None,
            theta: None,
        })
    }

    /// Verifies effect matrix shapes and `slot_weights` length.
    pub fn validate(&self) -> Result<(), PostError> {
        let shape = (self.alpha.nrow(), self.alpha.ncol());
        if (self.mu.nrow(), self.mu.ncol()) != shape || (self.mu2.nrow(), self.mu2.ncol()) != shape
        {
            return Err(PostError::Shape(
                "alpha, mu and mu2 must have the same shape",
            ));
        }
        if self
            .slot_weights
            .is_some_and(|sw| sw.len() != self.alpha.nrow())
        {
            return Err(PostError::Shape(
                "slot_weights must have one entry per row of alpha",
            ));
        }
        Ok(())
    }

    /// `get_slot_weights(res)[l]`: effect l's slot weight, 1 when the fit has none.
    pub(crate) fn slot_weight(&self, l: usize) -> f64 {
        self.slot_weights.map_or(1.0, |sw| sw[l])
    }
}
