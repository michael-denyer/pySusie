//! Reads a call's options into the option types. Each entry point's reader is the one list of
//! its options: the names it reads, in the order R matches and checks them. The Python layer's
//! option dictionaries and the golden cases' arguments are two sources the same reader takes.
//!
//! Original work: the source trait and the reading order, which follows `match.arg()` in
//! susieR's entry points as `crates/susie-py` read it before.

use crate::data::Error;
use crate::data::messages::stop;
use crate::data::params::{
    ColMeansInput, CommonOptions, IndividualOptions, Lambda, ModelInit, NPurity, RFinite,
    RssControl, RssLambdaOptions, RssOptions, SerOptions, SerPriorMethod, SsOptions,
};
use crate::data::robj::{RArg, RChoice, RNumeric, RScalar, RVector, Vector};
use crate::data::slot_prior::SlotPrior;

/// Where a call's options come from. Each method gives `None` when the call leaves the option
/// out, so the default the reader starts from stands; a source that must hold every option fails
/// instead. An option that may be R's `NULL` comes as `Some(None)`. Decoding a value, and the
/// error for a value of the wrong type, belong to the source.
pub trait OptionSource {
    type Fail: From<Error>;
    /// The raw R value of `name`, or `None` when omitted. Powers the default R-type decoders below.
    fn r_arg(&mut self, name: &str) -> Result<Option<RArg>, Self::Fail>;
    fn number(&mut self, name: &str) -> Result<Option<f64>, Self::Fail>;
    fn nullable_number(&mut self, name: &str) -> Result<Option<Option<f64>>, Self::Fail>;
    fn flag(&mut self, name: &str) -> Result<Option<bool>, Self::Fail>;
    fn string(&mut self, name: &str) -> Result<Option<String>, Self::Fail>;
    /// R's `identical(x, value)` for a string `value`: whether the call gives that one string,
    /// without attributes. Any other value, `NULL` included, is `false`.
    fn identical(&mut self, name: &str, value: &str) -> Result<Option<bool>, Self::Fail>;
    fn nullable_numbers(&mut self, name: &str) -> Result<Option<Option<Vec<f64>>>, Self::Fail>;
    /// A numeric vector whose names the fit keeps.
    fn nullable_named(&mut self, name: &str)
    -> Result<Option<Option<Vector<'static>>>, Self::Fail>;
    /// `"estimate"` or a number.
    fn lambda(&mut self, name: &str) -> Result<Option<Option<Lambda>>, Self::Fail>;
    fn model_init(&mut self, name: &str) -> Result<Option<Option<ModelInit>>, Self::Fail>;
    fn slot_prior(&mut self, name: &str) -> Result<Option<Option<SlotPrior>>, Self::Fail>;
    /// Marks `name` as read where R does not look at it.
    fn skip(&mut self, name: &str);

    /// A scalar option R tests with `is.numeric()`, which a value that is not one double fails.
    fn scalar(&mut self, name: &str) -> Result<Option<RScalar>, Self::Fail> {
        Ok(self.r_arg(name)?.map(|arg| RScalar::scalar(&arg)))
    }

    fn nullable_scalar(&mut self, name: &str) -> Result<Option<Option<RScalar>>, Self::Fail> {
        Ok(self
            .r_arg(name)?
            .map(|arg| (!matches!(arg, RArg::Null)).then(|| RScalar::scalar(&arg))))
    }

    /// A vector option R tests with `is.numeric()`.
    fn numeric_vector(&mut self, name: &str) -> Result<Option<RNumeric<Vec<f64>>>, Self::Fail> {
        Ok(self.r_arg(name)?.map(|arg| RVector::vector(&arg)))
    }

    fn nullable_numeric_vector(
        &mut self,
        name: &str,
    ) -> Result<Option<Option<RVector>>, Self::Fail> {
        Ok(self
            .r_arg(name)?
            .map(|arg| (!matches!(arg, RArg::Null)).then(|| RVector::vector(&arg))))
    }

    /// A flag R tests with `is.logical()`, length one and not NA, as `susie_rss_control()`
    /// does: `Some(None)` for any other value.
    fn r_flag(&mut self, name: &str) -> Result<Option<Option<bool>>, Self::Fail> {
        Ok(self.r_arg(name)?.map(|arg| arg.scalar_flag()))
    }

    /// `"auto"` or a number.
    fn n_purity(&mut self, name: &str) -> Result<Option<NPurity>, Self::Fail> {
        Ok(self.r_arg(name)?.map(|arg| match arg {
            RArg::Character(v) if v.len() == 1 => {
                NPurity::from_r_str(v[0].as_deref().unwrap_or(""))
            }
            // `resolve_n_purity()` stops on NaN, as on any value that is not one number.
            other => NPurity::Value(RScalar::scalar(&other).or_nan()),
        }))
    }

    /// A logical, or the reference sample size.
    fn r_finite(&mut self, name: &str) -> Result<Option<Option<RFinite>>, Self::Fail> {
        Ok(self.r_arg(name)?.map(|arg| match arg {
            RArg::Null => None,
            RArg::Logical(b) if b[..] == [Some(true)] => Some(RFinite::True),
            RArg::Logical(b) if b[..] == [Some(false)] => Some(RFinite::False),
            RArg::Numeric(b) => Some(RFinite::B(b)),
            // R stops on any other value with its message for a size that is not finite.
            _ => Some(RFinite::B(vec![f64::NAN])),
        }))
    }
}

/// Sets `slot` when the call gives a value.
fn set<T>(slot: &mut T, given: Option<T>) {
    if let Some(value) = given {
        *slot = value;
    }
}

/// `match.arg(arg, choices)` on a string option implementing [`RChoice`].
fn read_choice<S: OptionSource, T: RChoice>(
    src: &mut S,
    name: &str,
    slot: &mut T,
) -> Result<(), S::Fail> {
    if let Some(arg) = src.string(name)? {
        *slot = T::from_r_str(&arg)?;
    }
    Ok(())
}

/// Which of the shared options an entry point takes. `susie_rss_lambda()` lacks seven of them,
/// whose values `rss_lambda_constructor` fixes (`R/susie_constructors.R:1633-1672`):
/// `unmappable_effects`, `scaled_prior_variance`, `standardize`, `alpha0`, `beta0`,
/// `residual_variance_upperbound` and `s_init`. Its reader never asks for them, and
/// [`RssLambdaOptions::default`] holds the values its fit uses. It tests
/// `estimate_residual_method` with `identical()` rather than `match.arg`, so its own reader
/// reads that one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shared {
    All,
    RssLambda,
}

impl CommonOptions {
    /// The options every entry point shares. R matches `unmappable_effects`,
    /// `estimate_residual_method` and `convergence_method` first, then the entry point's own
    /// strings (`between`), then `estimate_prior_method` in `resolve_mixture_prior()`, which
    /// does not read it when the call gives a `prior_variance_grid`.
    pub fn read<S: OptionSource>(
        &mut self,
        src: &mut S,
        between: impl FnOnce(&mut S) -> Result<(), S::Fail>,
    ) -> Result<(), S::Fail> {
        self.read_shared(src, Shared::All, between)
    }

    fn read_shared<S: OptionSource>(
        &mut self,
        src: &mut S,
        shared: Shared,
        between: impl FnOnce(&mut S) -> Result<(), S::Fail>,
    ) -> Result<(), S::Fail> {
        let all = shared == Shared::All;
        if all {
            read_choice(src, "unmappable_effects", &mut self.unmappable_effects)?;
            read_choice(
                src,
                "estimate_residual_method",
                &mut self.estimate_residual_method,
            )?;
        }
        read_choice(src, "convergence_method", &mut self.convergence_method)?;
        between(src)?;
        set(
            &mut self.prior_variance_grid,
            src.nullable_numbers("prior_variance_grid")?,
        );
        set(
            &mut self.mixture_weights,
            src.nullable_numbers("mixture_weights")?,
        );
        if self.prior_variance_grid.is_none() {
            read_choice(
                src,
                "estimate_prior_method",
                &mut self.estimate_prior_method,
            )?;
        } else {
            src.skip("estimate_prior_method");
        }

        // Remaining shared options (order after `match.arg` prefix does not affect R errors).
        set(&mut self.l, src.nullable_number("L")?);
        set(
            &mut self.residual_variance,
            src.nullable_numeric_vector("residual_variance")?,
        );
        set(
            &mut self.prior_weights,
            src.nullable_named("prior_weights")?,
        );
        // `normalize_null_weight()` stops on NA with its message for a value that is not one
        // number, and R's `NULL` is no null column, as 0 is.
        set(
            &mut self.null_weight,
            src.nullable_scalar("null_weight")?
                .map(|v| v.map_or(0.0, |w| w.or_nan())),
        );
        set(
            &mut self.estimate_residual_variance,
            src.flag("estimate_residual_variance")?,
        );
        set(
            &mut self.estimate_prior_variance,
            src.flag("estimate_prior_variance")?,
        );
        set(
            &mut self.check_null_threshold,
            src.number("check_null_threshold")?,
        );
        set(&mut self.prior_tol, src.scalar("prior_tol")?);
        set(
            &mut self.residual_variance_lowerbound,
            src.nullable_number("residual_variance_lowerbound")?,
        );
        set(&mut self.coverage, src.number("coverage")?);
        set(
            &mut self.min_abs_corr,
            nullable_finite_checked(src, "min_abs_corr")?,
        );
        set(
            &mut self.median_abs_corr,
            nullable_finite_checked(src, "median_abs_corr")?,
        );
        set(&mut self.max_iter, src.nullable_number("max_iter")?);
        set(&mut self.tol, src.nullable_scalar("tol")?);
        set(&mut self.verbose, src.flag("verbose")?);
        set(&mut self.track_fit, src.flag("track_fit")?);
        set(&mut self.refine, src.flag("refine")?);
        set(&mut self.n_purity, src.n_purity("n_purity")?);
        set(&mut self.l_greedy, src.nullable_scalar("L_greedy")?);
        set(
            &mut self.greedy_lbf_cutoff,
            src.scalar("greedy_lbf_cutoff")?,
        );
        set(
            &mut self.cs_extension_corr,
            src.nullable_scalar("cs_extension_corr")?,
        );
        set(&mut self.model_init, src.model_init("model_init")?);
        set(&mut self.slot_prior, src.slot_prior("slot_prior")?);
        if all {
            set(
                &mut self.scaled_prior_variance,
                src.numeric_vector("scaled_prior_variance")?,
            );
            set(&mut self.standardize, src.flag("standardize")?);
            set(&mut self.alpha0, src.nullable_scalar("alpha0")?);
            set(&mut self.beta0, src.nullable_scalar("beta0")?);
            set(
                &mut self.residual_variance_upperbound,
                src.scalar("residual_variance_upperbound")?,
            );
            set(&mut self.s_init, src.model_init("s_init")?);
        }
        Ok(())
    }
}

impl IndividualOptions {
    /// `susie()`'s options.
    pub fn read<S: OptionSource>(&mut self, src: &mut S) -> Result<(), S::Fail> {
        self.common.read(src, |_| Ok(()))?;
        set(&mut self.intercept, src.flag("intercept")?);
        set(
            &mut self.compute_univariate_zscore,
            src.flag("compute_univariate_zscore")?,
        );
        set(&mut self.na_rm, src.flag("na.rm")?);
        Ok(())
    }
}

impl SsOptions {
    /// `susie_ss()`'s options.
    pub fn read<S: OptionSource>(&mut self, src: &mut S) -> Result<(), S::Fail> {
        self.common.read(src, |_| Ok(()))?;
        if let Some(colmeans) = src.nullable_named("X_colmeans")? {
            self.x_colmeans = colmeans.map_or(ColMeansInput::Na, ColMeansInput::Values);
        }
        set(&mut self.y_mean, src.nullable_number("y_mean")?);
        set(&mut self.maf, src.nullable_numbers("maf")?);
        set(&mut self.maf_thresh, src.number("maf_thresh")?);
        set(&mut self.check_input, src.flag("check_input")?);
        set(&mut self.check_prior, src.flag("check_prior")?);
        set(&mut self.r_tol, src.number("r_tol")?);
        Ok(())
    }
}

impl RssOptions {
    /// `susie_rss()`'s options, with `control`, `susie_rss_control()`'s, from its own source.
    /// R matches `z_method` and `R_mismatch` between the shared strings and
    /// `estimate_prior_method`, and then checks the control list, as
    /// `validate_susie_rss_control()` does.
    pub fn read<S: OptionSource>(&mut self, src: &mut S, control: &mut S) -> Result<(), S::Fail> {
        let (z, mismatch, ctl) = (&mut self.z_method, &mut self.r_mismatch, &mut self.control);
        self.common.read(src, |src| {
            read_choice(src, "z_method", z)?;
            read_choice(src, "R_mismatch", mismatch)?;
            ctl.read(control)
        })?;
        set(&mut self.maf, src.nullable_numbers("maf")?);
        set(&mut self.maf_thresh, src.number("maf_thresh")?);
        set(&mut self.r_finite, src.r_finite("R_finite")?);
        Ok(())
    }
}

/// A scalar option whose check stops on a value that is not finite with the message it gives
/// for one `is.numeric()` refuses, so that value is read as NaN.
fn finite_checked<S: OptionSource>(src: &mut S, name: &str) -> Result<Option<f64>, S::Fail> {
    Ok(src.scalar(name)?.map(|v| v.or_nan()))
}

fn nullable_finite_checked<S: OptionSource>(
    src: &mut S,
    name: &str,
) -> Result<Option<Option<f64>>, S::Fail> {
    Ok(src
        .nullable_scalar(name)?
        .map(|v| v.map(|given| given.or_nan())))
}

impl RssControl {
    /// `susie_rss_control()` on the call's arguments, in R's order: `match.arg()` on
    /// `mismatch_estimator`, then [`RssControl::validate`] on the numbers, which stops on a
    /// number read as NaN as on one that is not a number, then the flags.
    pub fn read<S: OptionSource>(&mut self, src: &mut S) -> Result<(), S::Fail> {
        read_choice(src, "mismatch_estimator", &mut self.mismatch_estimator)?;
        set(
            &mut self.mixture_reference_p,
            finite_checked(src, "mixture_reference_p")?,
        );
        set(
            &mut self.qc_eigen_tol_rel,
            finite_checked(src, "qc_eigen_tol_rel")?,
        );
        set(
            &mut self.qc_eigen_tol_abs,
            finite_checked(src, "qc_eigen_tol_abs")?,
        );
        set(
            &mut self.artifact_threshold,
            finite_checked(src, "artifact_threshold")?,
        );
        set(
            &mut self.sensitivity_threshold,
            finite_checked(src, "sensitivity_threshold")?,
        );
        set(&mut self.r_tol, finite_checked(src, "r_tol")?);
        let flags = [
            ("check_input", src.r_flag("check_input")?),
            ("check_prior", src.r_flag("check_prior")?),
        ];
        self.validate()?;
        if let Some((name, _)) = flags.iter().find(|(_, flag)| *flag == Some(None)) {
            return Err(stop(format!("{name} must be TRUE or FALSE.")).into());
        }
        set(&mut self.check_input, flags[0].1.flatten());
        set(&mut self.check_prior, flags[1].1.flatten());
        Ok(())
    }
}

impl RssLambdaOptions {
    /// `susie_rss_lambda()`'s options. R matches `z_method` between the shared strings and
    /// `estimate_prior_method`.
    pub fn read<S: OptionSource>(&mut self, src: &mut S) -> Result<(), S::Fail> {
        let z = &mut self.z_method;
        self.common.read_shared(src, Shared::RssLambda, |src| {
            read_choice(src, "z_method", z)
        })?;
        set(
            &mut self.residual_method_is_mle,
            src.identical("estimate_residual_method", "MLE")?,
        );
        set(&mut self.lambda, src.lambda("lambda")?);
        set(
            &mut self.prior_variance,
            src.numeric_vector("prior_variance")?,
        );
        set(&mut self.intercept_value, src.number("intercept_value")?);
        set(&mut self.maf, src.nullable_numbers("maf")?);
        set(&mut self.maf_thresh, src.number("maf_thresh")?);
        set(&mut self.check_prior, src.flag("check_prior")?);
        set(&mut self.check_r, src.flag("check_R")?);
        set(&mut self.check_z, src.flag("check_z")?);
        set(&mut self.r_tol, src.number("r_tol")?);
        Ok(())
    }
}

impl SerOptions {
    /// `susie_ser()`'s options. `match.arg(estimate_prior_method)` runs first, as in R.
    pub fn read<S: OptionSource>(&mut self, src: &mut S) -> Result<(), S::Fail> {
        if let Some(arg) = src.string("estimate_prior_method")? {
            self.estimate_prior_method = SerPriorMethod::from_r_str(&arg)?;
        }
        set(&mut self.prior_variance, src.scalar("prior_variance")?);
        set(
            &mut self.scaled_prior_variance,
            src.scalar("scaled_prior_variance")?,
        );
        set(
            &mut self.prior_weights,
            src.nullable_named("prior_weights")?,
        );
        set(
            &mut self.null_weight,
            src.nullable_scalar("null_weight")?
                .map(|v| v.unwrap_or(RNumeric::Dbl(0.0))),
        );
        set(
            &mut self.check_null_threshold,
            src.scalar("check_null_threshold")?,
        );
        set(&mut self.prior_tol, src.scalar("prior_tol")?);
        set(&mut self.coverage, src.nullable_scalar("coverage")?);
        set(&mut self.ethres, src.nullable_number("ethres")?);
        Ok(())
    }
}

/// A source that gives no option and records each name a reader asks for, so the names an
/// entry point reads come from its reader rather than a list kept beside it.
#[derive(Default)]
pub struct Names(pub Vec<String>);

impl Names {
    fn ask<T>(&mut self, name: &str) -> Result<Option<T>, Error> {
        self.0.push(name.to_owned());
        Ok(None)
    }
}

impl OptionSource for Names {
    type Fail = Error;

    fn r_arg(&mut self, name: &str) -> Result<Option<RArg>, Error> {
        self.ask(name)
    }

    fn number(&mut self, name: &str) -> Result<Option<f64>, Error> {
        self.ask(name)
    }

    fn nullable_number(&mut self, name: &str) -> Result<Option<Option<f64>>, Error> {
        self.ask(name)
    }

    fn flag(&mut self, name: &str) -> Result<Option<bool>, Error> {
        self.ask(name)
    }

    fn string(&mut self, name: &str) -> Result<Option<String>, Error> {
        self.ask(name)
    }

    fn identical(&mut self, name: &str, _: &str) -> Result<Option<bool>, Error> {
        self.ask(name)
    }

    fn nullable_numbers(&mut self, name: &str) -> Result<Option<Option<Vec<f64>>>, Error> {
        self.ask(name)
    }

    fn nullable_named(&mut self, name: &str) -> Result<Option<Option<Vector<'static>>>, Error> {
        self.ask(name)
    }

    fn lambda(&mut self, name: &str) -> Result<Option<Option<Lambda>>, Error> {
        self.ask(name)
    }

    fn model_init(&mut self, name: &str) -> Result<Option<Option<ModelInit>>, Error> {
        self.ask(name)
    }

    fn slot_prior(&mut self, name: &str) -> Result<Option<Option<SlotPrior>>, Error> {
        self.ask(name)
    }

    fn skip(&mut self, name: &str) {
        self.0.push(name.to_owned());
    }
}

/// The options each entry point reads, under R's names, in the order it reads them:
/// `susie`, `susie_ss`, `susie_rss`, `susie_rss_control` (the `control` of `susie_rss`),
/// `susie_rss_lambda` and `susie_ser`.
pub fn entry_names() -> Vec<(&'static str, Vec<String>)> {
    fn names(read: impl FnOnce(&mut Names) -> Result<(), Error>) -> Vec<String> {
        let mut names = Names::default();
        read(&mut names).expect("a source that gives nothing leaves every default");
        names.0
    }
    let mut control = Names::default();
    let rss = names(|n| RssOptions::default().read(n, &mut control));
    vec![
        ("susie", names(|n| IndividualOptions::default().read(n))),
        ("susie_ss", names(|n| SsOptions::default().read(n))),
        ("susie_rss", rss),
        ("susie_rss_control", control.0),
        (
            "susie_rss_lambda",
            names(|n| RssLambdaOptions::default().read(n)),
        ),
        ("susie_ser", names(|n| SerOptions::default().read(n))),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_point_reads_the_prior_method_without_a_grid() {
        for (entry, names) in entry_names() {
            if entry == "susie_rss_control" {
                assert_eq!(names[0], "mismatch_estimator");
                continue;
            }
            assert!(
                names.iter().any(|n| n == "estimate_prior_method"),
                "{entry}"
            );
            let mut sorted = names.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), names.len(), "{entry} reads a name twice");
        }
    }

    #[test]
    fn rss_lambda_reads_only_the_options_its_signature_has() {
        // `susie_rss_lambda()`'s arguments (`R/susie.R:927-968`) less the data (`z`, `R`, `n`,
        // `X`) and `init_only`, which the Python layer refuses.
        let mut signature = [
            "L",
            "lambda",
            "maf",
            "maf_thresh",
            "prior_variance",
            "residual_variance",
            "prior_weights",
            "null_weight",
            "intercept_value",
            "estimate_residual_variance",
            "estimate_residual_method",
            "z_method",
            "estimate_prior_variance",
            "estimate_prior_method",
            "prior_variance_grid",
            "mixture_weights",
            "check_null_threshold",
            "prior_tol",
            "residual_variance_lowerbound",
            "model_init",
            "coverage",
            "min_abs_corr",
            "max_iter",
            "L_greedy",
            "greedy_lbf_cutoff",
            "tol",
            "convergence_method",
            "verbose",
            "track_fit",
            "check_prior",
            "check_R",
            "check_z",
            "n_purity",
            "median_abs_corr",
            "cs_extension_corr",
            "r_tol",
            "refine",
            "slot_prior",
        ];
        signature.sort_unstable();
        let (_, mut read) = entry_names()
            .into_iter()
            .find(|(entry, _)| *entry == "susie_rss_lambda")
            .expect("susie_rss_lambda's names");
        read.sort();
        assert_eq!(read, signature);
    }

    #[test]
    fn ser_reads_only_the_options_its_signature_has() {
        // `susie_ser()`'s arguments (`R/susie_ser.R:55-68`) less the data (`z`, `bhat`, `shat`,
        // `n`, `var_y`).
        let mut signature = [
            "prior_variance",
            "scaled_prior_variance",
            "prior_weights",
            "null_weight",
            "estimate_prior_method",
            "check_null_threshold",
            "prior_tol",
            "coverage",
            "ethres",
        ];
        signature.sort_unstable();
        let (_, mut read) = entry_names()
            .into_iter()
            .find(|(entry, _)| *entry == "susie_ser")
            .expect("susie_ser's names");
        read.sort();
        assert_eq!(read, signature);
    }
}
