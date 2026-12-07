//! `susie_auto`: three fits per value of `L` (a small fixed residual variance, then an estimated
//! one, then estimated prior variances), doubling `L` until some prior variance is zero, and a
//! last fit at the default tolerance.
//!
//! Derived from: susieR 4134b03 `R/susie_auto.R` (`susie_auto`), outside the `verbose` lines.

use super::finalize::SusieFit;
use super::ibss::{FitContext, susie};
use crate::data::params::{IndividualOptions, ModelInit};
use crate::data::{Error, RNumeric, RScalar, Vector, XMatrix};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `susie_auto()`'s own arguments. What R passes on through `...` is the `IndividualOptions`
/// given beside them, whose `L`, `tol`, `max_iter`, `standardize`, `intercept`, `model_init`,
/// `estimate_residual_variance` and `estimate_prior_variance` these replace. R raises an error
/// when `...` names one of those.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoOptions {
    pub l_init: usize,
    /// Any number, as in R: a negative one skips the doubling and infinity never stops it.
    pub l_max: f64,
    /// The tolerance of every fit but the last. `None` is R's `NULL`, which `susie()` resolves
    /// to its default.
    pub init_tol: Option<RScalar>,
    pub standardize: bool,
    pub intercept: bool,
    pub max_iter: f64,
    /// The tolerance of the last fit, with the same `None`.
    pub tol: Option<RScalar>,
}

impl Default for AutoOptions {
    fn default() -> AutoOptions {
        AutoOptions {
            l_init: 1,
            l_max: 512.0,
            init_tol: Some(RScalar::Dbl(1.0)),
            standardize: true,
            intercept: true,
            max_iter: 100.0,
            tol: Some(RScalar::Dbl(1e-2)),
        }
    }
}

/// One `susie(X, y, ...)` call on the caller's data, which stays borrowed.
fn fit<P: OracleProfile>(
    x: &XMatrix<'_>,
    y: &Vector<'_>,
    opts: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let x = x.borrowed();
    let y = Vector {
        data: y.data.as_ref().into(),
        names: y.names.clone(),
    };
    susie::<P>(x, y, opts, ctx)
}

/// `opts` for a `susie()` call started from `init`, with `L` at its number of effects.
fn started(
    mut opts: IndividualOptions,
    init: ModelInit,
    estimate_residual_variance: bool,
    estimate_prior_variance: bool,
) -> IndividualOptions {
    opts.common.l = Some(init.alpha.nrow() as f64);
    opts.common.model_init = Some(init);
    opts.common.estimate_residual_variance = estimate_residual_variance;
    opts.common.estimate_prior_variance = estimate_prior_variance;
    opts
}

/// The three stages for one value of `L`: `first` holds the residual variance fixed, the second
/// estimates it, and the third estimates the prior variances too. Each stage starts from the
/// one before, with its number of effects.
fn stages<P: OracleProfile>(
    x: &XMatrix<'_>,
    y: &Vector<'_>,
    base: &IndividualOptions,
    first: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let mut current = fit::<P>(x, y, first, ctx)?;
    // The second call supplies model_init explicitly as well as through the caller's dots.
    if base.common.model_init.is_some() {
        return Err(crate::data::messages::stop(
            "formal argument \"model_init\" matched by multiple actual arguments",
        ));
    }
    for estimate_prior_variance in [false, true] {
        let opts = started(
            base.clone(),
            ModelInit::from_fit(&current),
            true,
            estimate_prior_variance,
        );
        current = fit::<P>(x, y, &opts, ctx)?;
    }
    Ok(current)
}

/// `susie_auto(X, y, L_init, L_max, init_tol, standardize, intercept, max_iter, tol, ...)`.
pub fn susie_auto<P: OracleProfile>(
    x: &XMatrix<'_>,
    y: &Vector<'_>,
    auto: &AutoOptions,
    passed: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    if auto.l_init == 0 {
        return Err(Error::Invalid("L_init must be at least 1".into()));
    }
    let mut base = passed.clone();
    base.intercept = auto.intercept;
    base.common.standardize = auto.standardize;
    base.common.max_iter = Some(auto.max_iter);
    base.common.tol = auto.init_tol.clone();

    // 0.01 * sd(y)^2, which is not the bits of 0.01 * var(y).
    let sd = reduce::sd::<P>(&y.data, false);
    let small_variance = 0.01 * (sd * sd);

    let mut l = auto.l_init;
    let mut first = base.clone();
    first.common.l = Some(l as f64);
    first.common.residual_variance = Some(RNumeric::Dbl(vec![small_variance]));
    first.common.scaled_prior_variance = RNumeric::Dbl(vec![1.0]);
    first.common.estimate_residual_variance = false;
    first.common.estimate_prior_variance = false;
    let mut current = stages::<P>(x, y, &base, &first, ctx)?;

    // L is large enough once some prior variance is zero.
    loop {
        // R's vectorized AND: FALSE & NA is FALSE, TRUE & NA is NA.
        if current.v.iter().any(|&v| v <= 0.0) || l as f64 > auto.l_max {
            break;
        }
        if auto.l_max.is_nan() || current.v.iter().any(|v| v.is_nan()) {
            return Err(crate::data::messages::na_condition());
        }
        let mut start = ModelInit::from_fit(&current);
        for _ in 0..l {
            start.add_null_effect(1.0);
        }
        start.sigma2 = Some(vec![small_variance].into());
        l *= 2;
        let first = started(base.clone(), start, false, false);
        current = stages::<P>(x, y, &base, &first, ctx)?;
    }

    let mut last = started(base, ModelInit::from_fit(&current), true, true);
    last.common.tol = auto.tol.clone();
    fit::<P>(x, y, &last, ctx)
}
