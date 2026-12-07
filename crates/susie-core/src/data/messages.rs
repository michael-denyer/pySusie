//! The messages, hints and errors the constructors raise, with susieR's text verbatim.
//!
//! Derived from: susieR 2.0.0 R/susie_utils.R:52 (`warning_message`), :89 (`force_pip`), :98
//! (`hint_sample_size_recommended`), :108 (`symmetrize_warned`), :116 (`replace_na_zero_warned`),
//! R/susie_constructors.R (the constructors' `stop()` and `warning_message()` calls), and
//! R/susie_rss_control.R:23 (`susie_rss_control`).
//!
//! A message's text is what R's `conditionMessage()` returns for it: `warning_message()` writes
//! `WARNING: ` or `HINT: ` before the body and `message()` ends it with a newline. Every one is an
//! R condition of class `message`. Under `options(warn = -1)` R turns `WARNING:` into `HINT:`; the
//! port always uses R's default, `warn = 0`. The one R warning, class `warning`, is `sqrt()`'s
//! "NaNs produced" (R 4.5.2 src/main/arithmetic.c, `math1`).

use std::fmt;

/// The R condition class a message was raised with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Message,
    Warning,
}

/// One message as R's condition handler sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub class: Class,
    pub text: String,
}

impl Message {
    /// `warning_message(..., style = "warning")`.
    pub fn warning(body: impl fmt::Display) -> Message {
        Message {
            class: Class::Message,
            text: format!("WARNING: {body}\n"),
        }
    }

    /// `warning_message(..., style = "hint")`.
    pub fn hint(body: impl fmt::Display) -> Message {
        Message {
            class: Class::Message,
            text: format!("HINT: {body}\n"),
        }
    }

    /// An R `warning(...)` (condition class `warning`).
    pub fn r_warning(text: impl Into<String>) -> Message {
        Message {
            class: Class::Warning,
            text: text.into(),
        }
    }
}

/// Why a constructor returned no object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// R's `stop()`, with the text of `conditionMessage()`.
    Stop(String),
    /// An option or input the port does not cover yet. Python raises it as `NotImplementedError`.
    Unsupported(&'static str),
    /// Input R accepts here and rejects later, or cannot pass at all, such as a `y` whose length
    /// differs from `nrow(X)`.
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Stop(text) | Error::Invalid(text) => f.write_str(text),
            Error::Unsupported(option) => write!(f, "{option} is not supported"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn stop(text: impl Into<String>) -> Error {
    Error::Stop(text.into())
}

pub(crate) fn unsupported(option: &'static str) -> Error {
    Error::Unsupported(option)
}

/// Refuses on a profile whose oracle has no stable reference for susieR's Armadillo code.
pub fn refuse_unstable_armadillo<P: crate::rmath::profile::OracleProfile>() -> Result<(), Error> {
    match P::ARMADILLO_REFUSAL {
        Some(option) => Err(unsupported(option)),
        None => Ok(()),
    }
}

/// Logs the warning R's `sqrt()` raises for this argument: one "NaNs produced" for the whole
/// call when any element is negative. `NaN` stays `NaN` and `-0` stays `-0`, without a warning.
/// Call it once per `sqrt()` in the R source, even where the port computes the root only once.
pub(crate) fn warn_sqrt(x: impl IntoIterator<Item = f64>, log: &mut Vec<Message>) {
    if x.into_iter().any(|v| v < 0.0) {
        log.push(Message::r_warning("NaNs produced"));
    }
}

/// In-place `sqrt(x)` with R's `"NaNs produced"` warning when any element is negative.
pub(crate) fn sqrt_warned(xs: &mut [f64], log: &mut Vec<Message>) {
    warn_sqrt(xs.iter().copied(), log);
    for v in xs {
        *v = v.sqrt();
    }
}

/// The error R raises when `if ()` meets `NA`, as from a comparison with `NaN`.
pub(crate) fn na_condition() -> Error {
    stop("missing value where TRUE/FALSE needed")
}

/// `as.character()` of a double, as `paste()` and `message()` print it: at most 15 significant
/// digits, in fixed notation unless scientific notation is strictly narrower (R's default
/// `scipen = 0`).
pub fn r_double_str(x: f64) -> String {
    if x.is_nan() {
        return if crate::rmath::is_na(x) { "NA" } else { "NaN" }.into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Inf" } else { "-Inf" }.into();
    }
    if x == 0.0 {
        return "0".into();
    }
    // The 15-significant-digit rounding gives the digits and the decimal exponent.
    let sci15 = format!("{:.14e}", x.abs());
    let (mantissa, exponent) = sci15.split_once('e').expect("exponent present");
    let exponent: i32 = exponent.parse().expect("integer exponent");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sig = digits.trim_end_matches('0').len().max(1);
    let neg = usize::from(x < 0.0);

    let fixed_decimals = (sig as i32 - 1 - exponent).max(0) as usize;
    let fixed_width =
        neg + if exponent >= 0 {
            exponent as usize + 1
        } else {
            1
        } + if fixed_decimals > 0 {
            1 + fixed_decimals
        } else {
            0
        };
    let exp_digits = if exponent.abs() >= 100 { 3 } else { 2 };
    let sci_width = neg + 1 + if sig > 1 { sig } else { 0 } + 2 + exp_digits;

    if fixed_width <= sci_width {
        format!("{x:.fixed_decimals$}")
    } else {
        let mant = format!("{:.*e}", sig - 1, x);
        let (m, e) = mant.split_once('e').expect("exponent present");
        let e: i32 = e.parse().expect("integer exponent");
        let sign = if e < 0 { '-' } else { '+' };
        format!("{m}e{sign}{:0exp_digits$}", e.abs())
    }
}

// --- message bodies ---------------------------------------------------------------------------

/// `individual_data_constructor` when `nrow(X) >= 2 * ncol(X)` (`R/susie_constructors.R:239`).
/// R prints `nrow(X)` as an integer and `2 * ncol(X)` as a double.
pub(crate) fn tall_x_hint(nrow: usize, ncol: usize) -> Message {
    Message::hint(format!(
        "nrow(X) = {nrow} >= 2 * ncol(X) = {}. Consider precomputing sufficient statistics with \
         compute_suff_stat() and fitting with susie_ss() instead -- this avoids holding X in \
         memory at every iteration and lets you reuse XtX across multiple y.",
        r_double_str(2.0 * ncol as f64)
    ))
}

/// `get_zscore.individual` on an `X` that is not a dense matrix
/// (`R/individual_data_methods.R:531`).
pub(crate) fn sparse_zscore_hint() -> Message {
    Message::hint(
        "Calculation of univariate regression z-scores is not implemented specifically for \
         sparse or trend filtering matrices, so this step may be slow if the matrix is large; \
         to skip this step set compute_univariate_zscore = FALSE.",
    )
}

/// The constant-column warning (`R/susie_constructors.R:254`), with 1-based column indices.
pub(crate) fn constant_columns_warning(columns: &[usize]) -> Message {
    let first: Vec<String> = columns.iter().take(10).map(|j| j.to_string()).collect();
    Message::warning(format!(
        "X contains {} constant columns (first few cols: {}).",
        columns.len(),
        first.join(", ")
    ))
}

/// `symmetrize_warned(M, name)`.
pub(crate) fn not_symmetric_warning(name: &str) -> Message {
    Message::warning(format!(
        "{name} is not symmetric; using ({name} + t({name}))/2."
    ))
}

/// `replace_na_zero_warned(v, name)`.
pub(crate) fn na_replaced_warning(name: &str) -> Message {
    Message::warning(format!("NA values in {name} are replaced with 0."))
}

/// `summary_stats_constructor` when `max_iter` is `NULL` (`R/susie_constructors.R:755`).
pub(crate) fn rss_max_iter_hint() -> Message {
    Message::hint(
        "Setting max_iter = 50 for the SuSiE RSS model because slow convergence is often a sign \
         of unstable summary-statistics fitting. To disable this message, explicitly set \
         max_iter = 50 or another value in the susie_rss() call.",
    )
}

/// `z_method = "score"` with `bhat` and `shat` (`R/susie_constructors.R:780`).
pub(crate) fn score_with_bhat_hint() -> Message {
    Message::hint(
        "z_method = \"score\" applies only to z-score input; bhat/shat are Wald-scale, so using \
         z_method = \"wald\".",
    )
}

/// `estimate_residual_variance = TRUE` on summary data (`R/susie_constructors.R:968`).
pub(crate) fn rss_residual_variance_warning() -> Message {
    Message::warning(
        "estimate_residual_variance = TRUE is not recommended unless R is the \"in-sample\" R \
         matrix; that is, the correlation matrix obtained using the exact same data matrix X \
         that was used for the other summary statistics. If R is in-sample, set R_finite = FALSE \
         to silence this warning. When covariates are included in the univariate regressions \
         that produced the summary statistics, also consider removing these effects from X \
         before computing R.",
    )
}

pub(crate) fn low_rank_needs_r_hint() -> Message {
    Message::hint(
        "X is provided as a low-rank factor matrix, but var_y/shat requires the full correlation \
         matrix R. Forming R = cov2cor(crossprod(X)/nrow(X)) and using the standard path.",
    )
}

/// `hint_sample_size_recommended()`.
pub(crate) fn sample_size_hint() -> Message {
    Message::hint(
        "Providing the sample size (n), or even a rough estimate of n, is highly recommended. \
         Without n, the implicit assumption is n is large (Inf) and the effect sizes are small \
         (close to zero).",
    )
}

/// `validate_and_override_params` when NIG is chosen and `tol` is `NULL`.
pub(crate) const NIG_TOL: &str =
    "tol was not specified; setting tol = 1e-6 for the NIG prior to improve convergence.";
/// When NIG is chosen with `estimate_residual_variance = FALSE`.
pub(crate) const NIG_ESTIMATES_RESIDUAL_VARIANCE: &str = "NIG prior integrates out residual variance, implying estimate_residual_variance = TRUE. Setting estimate_residual_variance = TRUE. To suppress this hint, explicitly set estimate_residual_variance = TRUE in the function call.";
/// `force_pip("NIG method with L > 1")`.
pub(crate) const NIG_FORCES_PIP: &str =
    "Switching to PIP-based convergence: NIG method with L > 1.";
/// `force_pip()` for a slot prior.
pub(crate) const SLOT_FORCES_PIP: &str = "Switching to PIP-based convergence: slot activity model \
     modifies fitted values by slot weights, making the standard ELBO invalid.";
/// `force_pip()` for unmappable effects.
pub(crate) const INF_FORCES_PIP: &str = "Switching to PIP-based convergence: unmappable effects \
     models (inf/ash) do not have a well-defined ELBO.";
/// `validate_and_override_params` when SuSiE-inf is asked to keep the residual variance fixed.
pub(crate) const INF_ESTIMATES_RESIDUAL_VARIANCE: &str = "unmappable_effects = 'inf' requires \
     estimate_residual_variance = TRUE to estimate the infinitesimal variance tau^2; overriding to TRUE.";
/// `validate_and_override_params`: `refine` with unmappable effects.
pub(crate) const INF_REFINE: &str = "Refinement is not supported with unmappable effects (inf/ash) \
     as it relies on ELBO, which is not well-defined for these models. Please set refine = FALSE.";
/// `validate_and_override_params`: the MLE method with SuSiE-inf.
pub(crate) const INF_MLE: &str = "estimate_residual_method = 'MLE' is not supported with \
     unmappable_effects = 'inf': the optimizer-based variance-component update is unstable for \
     SuSiE-inf. Use estimate_residual_method = 'MoM' (the default).";
/// `individual_data_constructor`: NIG with unmappable effects, which names the value given.
pub(crate) fn unmappable_nig(unmappable: &str) -> String {
    format!(
        "The combination of unmappable_effects = '{unmappable}' with estimate_residual_method = \
         'NIG' is not supported. Please use estimate_residual_method = 'MoM' or 'MLE' instead."
    )
}
/// `individual_data_constructor`: the EM prior method with either ash value. The text says
/// 'ash' for both.
pub(crate) const ASH_EM: &str = "The combination of unmappable_effects = 'ash' with \
     estimate_prior_method = 'EM' is not supported. Please use estimate_prior_method = 'optim' \
     instead.";
/// `summary_stats_constructor`: SuSiE-ash without `shat`, `var_y` or `n`.
pub(crate) const ASH_STANDARDIZED_SCALE: &str = "SuSiE-ash operates on a standardized scale \
     (var(y) = 1) unless bhat, shat, var_y and n are all provided. For best agreement with \
     individual-level analysis, provide all of them.";
/// The constructors' hint when unmappable effects override `intercept = FALSE`.
pub(crate) const UNMAPPABLE_CENTERS: &str =
    "Unmappable effects methods require centered data. Setting intercept=TRUE.";
/// The constructors' hint when unmappable effects override `standardize = FALSE`.
pub(crate) const UNMAPPABLE_SCALES: &str =
    "Unmappable effects methods require scaled data. Setting standardize=TRUE.";
/// When NIG is chosen with a prior method other than EM.
pub(crate) const NIG_FORCES_EM: &str =
    "NIG method works better with EM. Setting estimate_prior_method='EM'.";

// --- stop() texts -----------------------------------------------------------------------------

pub(crate) const X_HAS_NA: &str = "X contains NA values.";
pub(crate) const X_NOT_DOUBLE: &str = "Input X must be a double-precision matrix, or a sparse \
    matrix, or a trend filtering matrix.";
pub(crate) const X_NOT_NUMERIC: &str = "X must be a numeric matrix.";
pub(crate) const R_NOT_DOUBLE: &str =
    "Input R must be a double-precision matrix or a sparse matrix.";
pub(crate) const Y_HAS_NA: &str = "Input y must not contain missing values.";
pub(crate) const NULL_WEIGHT_NUMERIC: &str = "Null weight must be numeric.";
pub(crate) const NULL_WEIGHT_RANGE: &str = "Null weight must be between 0 and 1.";
pub(crate) const PRIOR_WEIGHTS_LENGTH: &str = "Prior weights must have length p.";
pub(crate) const PRIOR_WEIGHTS_ZERO: &str =
    "Prior weight should be greater than 0 for at least one variable.";
pub(crate) const PRIOR_TOL_NOT_NUMERIC: &str = "prior_tol must be a numeric scalar.";
pub(crate) const PRIOR_TOL_NEGATIVE: &str = "prior_tol must be non-negative.";
pub(crate) const TOL_INVALID: &str = "tol must be a non-negative numeric scalar.";
pub(crate) const CS_EXTENSION_CORR_INVALID: &str =
    "cs_extension_corr must be NULL or a single numeric value in [0, 1].";
pub(crate) const GREEDY_CUTOFF_INVALID: &str = "greedy_lbf_cutoff must be a numeric scalar.";
pub(crate) const L_GREEDY_INVALID: &str = "L_greedy must be NULL or a positive integer.";
pub(crate) const L_GREEDY_ABOVE_L: &str = "L_greedy is greater than L; using L instead.";
pub(crate) const S_INIT_AND_MODEL_INIT: &str = "Cannot specify both 's_init' and 'model_init'.";
pub(crate) const S_INIT_DEPRECATED: &str = "s_init is deprecated and will be removed in a future version of susieR. Please use model_init instead.";
pub(crate) const UPPERBOUND_NOT_NUMERIC: &str =
    "residual_variance_upperbound must be a numeric scalar.";
pub(crate) const UPPERBOUND_NOT_POSITIVE: &str = "residual_variance_upperbound must be positive.";
pub(crate) const SPV_NEGATIVE: &str = "Scaled prior variance should be positive number.";
pub(crate) const SPV_LENGTH: &str =
    "scaled_prior_variance must be a scalar or a vector of length L.";
pub(crate) const N_NOT_ABOVE_ONE: &str = "n must be greater than 1.";
pub(crate) const RESIDUAL_VARIANCE_NOT_NUMERIC: &str =
    "Input residual variance sigma2 must be numeric.";
pub(crate) const RESIDUAL_VARIANCE_NOT_SCALAR: &str =
    "Input residual variance sigma2 must be a scalar.";
pub(crate) const XTX_HAS_NA: &str = "Input XtX matrix contains NAs.";
pub(crate) const XTX_NOT_NUMERIC: &str = "XtX must be a numeric dense or sparse matrix.";
pub(crate) const XTY_INFINITE: &str = "Input Xty contains infinite values.";
pub(crate) const NON_CONFORMABLE: &str = "non-conformable arrays";
pub(crate) const COLMEANS_LENGTH_NULL: &str =
    "The length of X_colmeans does not agree with number of variables.";
pub(crate) const NEED_R_OR_X: &str =
    "Please provide either R (correlation matrix) or X (factor matrix).";
pub(crate) const R_AND_X: &str = "Please provide either R or X, but not both.";
pub(crate) const Z_AND_BHAT: &str = "Please provide either z or (bhat, shat), but not both.";
pub(crate) const NEED_Z_OR_BHAT: &str = "Please provide either z or (bhat, shat).";
pub(crate) const BHAT_SHAT_NOT_NUMERIC: &str = "bhat and shat must be numeric.";
pub(crate) const Z_NOT_NUMERIC: &str = "z must be numeric.";
/// The refusal of an `n` that is not one number or logical, such as a string or an empty vector,
/// where susieR compares it with 1 as a string or fails by accident.
pub(crate) const N_NOT_NUMBER: &str = "an n that is not one number or logical (susieR compares a \
    string with 1 as a string, or fails by accident)";
/// The refusal of a `model_init$sigma2` of another length than one, where susieR's
/// `if (sigma2 < 0)` fails by accident.
pub(crate) const SIGMA2_NOT_ONE_VALUE: &str = "a model_init$sigma2 that is not one value \
    (susieR's if (sigma2 < 0) fails by accident)";
/// The refusal of a `z` of strings that the PVE adjustment would compute with, where susieR
/// fails by accident.
pub(crate) const Z_NOT_NUMBER: &str = "a z of strings with an n above 1 (susieR's PVE adjustment \
    fails by accident)";
/// The refusal of a `z` of strings with a list of panels, where susieR's mixture constructor
/// fails by accident on `sqrt(n - 1) * z`.
pub(crate) const Z_STRINGS_PANELS: &str = "a z of strings with a list of panels (susieR's \
    mixture constructor fails by accident)";
/// The refusal of an `R` or `X` of strings once susieR computes with it, where it fails by
/// accident.
pub(crate) const MATRIX_OF_STRINGS: &str = "an R or X of strings (susieR fails on it by accident \
    once it computes with it)";
pub(crate) const BHAT_SHAT_LENGTHS: &str = "The lengths of bhat and shat do not agree.";
pub(crate) const BHAT_SHAT_NA: &str = "bhat, shat cannot have missing values.";
pub(crate) const SHAT_NOT_POSITIVE: &str = "shat cannot have zero or negative elements.";
pub(crate) const Z_EMPTY: &str = "Input vector z should have at least one element.";
pub(crate) const MIXTURE_P_INVALID: &str =
    "mixture_reference_p must be a single finite numeric value in (0, 1].";
pub(crate) const ARTIFACT_THRESHOLD_INVALID: &str =
    "artifact_threshold must be a single finite numeric value in [0, 1].";

/// `validate_and_override_params` when NIG is chosen without a usable `params$n`
/// (`R/susie_utils.R:794`). `n` is `paste(params$n, collapse = "")`.
pub(crate) fn nig_needs_n(n: &str) -> String {
    format!(
        "estimate_residual_method = \"NIG\" requires a valid sample size `n` (got n = {n}). \
         susie() infers n from nrow(X); for susie_ss() and susie_rss(), pass `n` explicitly."
    )
}

/// `susie_rss()`'s own check of the same, before the constructor (`R/susie_constructors.R:768`).
pub(crate) fn nig_rss_needs_n(n: Option<&super::SampleSize>) -> String {
    format!(
        "estimate_residual_method = \"NIG\" requires a valid sample size `n` (got n = {}). For \
         susie_rss(), pass `n` explicitly.",
        n.map(super::SampleSize::pasted).unwrap_or_default()
    )
}

/// When NIG's `alpha0` or `beta0` is not a positive finite number (`R/susie_utils.R:811`).
pub(crate) fn nig_prior_improper(alpha0: &str, beta0: &str) -> String {
    format!(
        "estimate_residual_method = \"NIG\" requires alpha0 > 0 and beta0 > 0 (proper \
         Inverse-Gamma prior). Got alpha0 = {alpha0}, beta0 = {beta0}. The default is alpha0 = \
         beta0 = 1/sqrt(n)."
    )
}

/// `sufficient_stats_constructor` when `ncol(XtX) != length(Xty)` (`R/susie_constructors.R:471`).
pub(crate) fn xtx_dimension(nrow: usize, ncol: usize, p: usize) -> String {
    format!("The dimension of XtX ({nrow} by {ncol}) does not agree with expected ({p} by {p}).")
}

/// `sufficient_stats_constructor`'s `paste()` leaves a space before the period.
pub(crate) fn maf_length_ss(len: usize) -> String {
    format!("The length of maf does not agree with expected {len} .")
}

pub(crate) fn maf_length_rss(len: usize) -> String {
    format!("The length of maf does not agree with expected {len}")
}

pub(crate) fn x_columns_xty(ncol: usize, len: usize) -> String {
    format!("The number of columns of X ({ncol}) does not agree with the length of Xty ({len}).")
}

pub(crate) fn x_columns(ncol: usize, p: usize) -> String {
    format!("The number of columns of X ({ncol}) does not agree with expected ({p}).")
}

/// The `X_colmeans` length check after standardization (`R/susie_constructors.R:603`). `p` is
/// an integer, or a double once the null column has been added.
pub(crate) fn colmeans_length(len: usize, p: &str) -> String {
    format!("`X_colmeans` length ({len}) does not match number of variables ({p}).")
}

/// `summary_stats_constructor` when `nrow(R) != length(z)` (`R/susie_constructors.R:999`).
pub(crate) fn r_dimension(nrow: usize, ncol: usize, p: usize) -> String {
    format!("The dimension of R ({nrow} x {ncol}) does not agree with expected ({p} x {p}).")
}

/// `susie_rss_control()` for a control value that must be nonnegative and finite.
pub(crate) fn control_nonnegative(name: &str) -> String {
    format!("{name} must be a single nonnegative finite numeric value.")
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected strings are R 4.5.2's as.character() on the oracle (oracle/run.sh probe).
    #[test]
    fn data_doubles_print_as_r_prints_them() {
        let cases = [
            (crate::rmath::NA_REAL, "NA"),
            (f64::NAN, "NaN"),
            (10.0, "10"),
            (24.0, "24"),
            (10000.0, "10000"),
            (1e5, "1e+05"),
            (2e5, "2e+05"),
            (120000.0, "120000"),
            (1e6, "1e+06"),
            (123456.0, "123456"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            (1e-4, "1e-04"),
            (1e15, "1e+15"),
            (1e16, "1e+16"),
            (1.23456789012345, "1.23456789012345"),
            (9876.54321098765, "9876.54321098765"),
            (-2.5e-7, "-2.5e-07"),
            (16.0, "16"),
            (1001.0, "1001"),
            (1.0 / 3.0, "0.333333333333333"),
            (123456789012.0, "123456789012"),
            (0.000123, "0.000123"),
            (1e-5, "1e-05"),
            (12345678.9, "12345678.9"),
            (2e-308, "2e-308"),
        ];
        for (x, want) in cases {
            assert_eq!(r_double_str(x), want, "as.character({x:e})");
        }
    }

    #[test]
    fn data_message_texts_carry_the_style_prefix_and_newline() {
        assert_eq!(
            not_symmetric_warning("XtX").text,
            "WARNING: XtX is not symmetric; using (XtX + t(XtX))/2.\n"
        );
        assert_eq!(
            constant_columns_warning(&[1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]).text,
            "WARNING: X contains 12 constant columns (first few cols: 1, 2, 3, 4, 5, 6, 8, 9, \
             10, 11).\n"
        );
        assert!(
            tall_x_hint(100000, 50000)
                .text
                .contains("= 1e+05. Consider")
        );
    }
}
