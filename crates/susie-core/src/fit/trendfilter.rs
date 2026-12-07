//! `susie_trendfilter`: SuSiE on the trend-filtering basis of an order, where coefficient j is
//! the change of the mean (order 0) between observations j and j + 1.
//!
//! Derived from: susieR 4134b03 `R/susie_trendfilter.R` (`susie_trendfilter`,
//! `estimate_mad_residual_variance`).

use super::finalize::SusieFit;
use super::ibss::FitContext;
use super::workhorse::workhorse;
use crate::data::messages::{na_condition, stop};
use crate::data::params::{IndividualOptions, ModelInit};
use crate::data::{
    Class, Constructed, Error, Message, RNumeric, TrendFilterData, Vector, trend_filter_constructor,
};
use crate::rmath::cor::median;
use crate::rmath::profile::OracleProfile;

/// `susie()`'s defaults as `susie_trendfilter()` calls it: `standardize = FALSE`.
pub fn trend_filter_options() -> IndividualOptions {
    let mut opts = IndividualOptions::default();
    opts.common.standardize = false;
    opts
}

/// `estimate_mad_residual_variance(y)`: half the squared median of `abs(diff(y)) / 0.6745`.
fn mad_residual_variance<P: OracleProfile>(y: &[f64]) -> Result<f64, Error> {
    // median() of nothing, or of a vector with a missing value, is NA, and `if (NA == 0)` fails.
    if y.len() < 2 || y.iter().any(|v| v.is_nan()) {
        return Err(na_condition());
    }
    let steps: Vec<f64> = y
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs() / 0.6745)
        .collect();
    // Two infinities of one sign differ by NaN, and median() of that is NA as well.
    if steps.iter().any(|s| s.is_nan()) {
        return Err(na_condition());
    }
    let m = median::<P>(&steps);
    let sigma2 = 0.5 * (m * m);
    if sigma2 == 0.0 {
        return Err(stop(
            "Cannot use median absolute deviation (MAD) to initialize residual variance because \
             MAD = 0 for the input data. Please set 'use_mad = FALSE'",
        ));
    }
    Ok(sigma2)
}

/// `susie(X, y, ...)` on the trend-filtering matrix of `order`.
fn fit<P: OracleProfile>(
    y: &Vector<'_>,
    order: u32,
    opts: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    let y = Vector {
        data: y.data.as_ref().into(),
        names: y.names.clone(),
    };
    let built = trend_filter_constructor::<P>(y, order, opts, ctx.log)?;
    workhorse::<P, _>(&built.data, &built.params, ctx)
}

/// The trend wrapper forwards `init_only` to both constructors. The first result in the MAD
/// path contains data and params, which supply no warm-start model fields to the second.
pub fn prepare<P: OracleProfile>(
    y: &Vector<'_>,
    order: u32,
    use_mad: bool,
    opts: &IndividualOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<TrendFilterData>, Error> {
    if order > 0 {
        log.push(Message::hint("order > 0 is not recommended."));
    }
    if use_mad && opts.common.model_init.is_none() {
        let mut first = opts.clone();
        first.common.estimate_residual_variance = false;
        first.common.residual_variance =
            Some(RNumeric::Dbl(vec![mad_residual_variance::<P>(&y.data)?]));
        let before = log.len();
        let started = trend_filter_constructor::<P>(y.clone(), order, &first, log);
        let raised = log.split_off(before);
        log.extend(raised.into_iter().filter(|m| m.class != Class::Warning));
        started?;
    }
    trend_filter_constructor::<P>(y.clone(), order, opts, log)
}

/// `susie_trendfilter(y, order, standardize, use_mad, ...)`. `opts` holds `standardize` and
/// what R passes on through `...`; start from [`trend_filter_options`].
///
/// With `use_mad` and no `model_init`, a first fit holds the residual variance at the MAD
/// estimate, and the returned fit starts from it. R runs that first fit inside
/// `suppressWarnings()`, so its R warnings are dropped while its messages stay.
pub fn susie_trendfilter<P: OracleProfile>(
    y: &Vector<'_>,
    order: u32,
    use_mad: bool,
    opts: &IndividualOptions,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    if order > 0 {
        ctx.log.push(Message::hint("order > 0 is not recommended."));
    }
    if !use_mad || opts.common.model_init.is_some() {
        return fit::<P>(y, order, opts, ctx);
    }
    let mad = mad_residual_variance::<P>(&y.data)?;
    let mut first = opts.clone();
    first.common.estimate_residual_variance = false;
    first.common.residual_variance = Some(RNumeric::Dbl(vec![mad]));
    let before = ctx.log.len();
    let started = fit::<P>(y, order, &first, ctx);
    let raised = ctx.log.split_off(before);
    ctx.log
        .extend(raised.into_iter().filter(|m| m.class != Class::Warning));
    let mut second = opts.clone();
    second.common.model_init = Some(ModelInit::from_fit(&started?));
    fit::<P>(y, order, &second, ctx)
}

#[cfg(all(test, oracle_profile, not(kani)))]
mod tests {
    use super::*;
    use crate::rmath::profile::Host as P;

    #[test]
    fn trendfilter_mad_of_a_step_series_is_an_error() {
        let y: Vec<f64> = (0..40).map(|i| f64::from(u8::from(i >= 20))).collect();
        assert_eq!(
            mad_residual_variance::<P>(&y),
            Err(stop(
                "Cannot use median absolute deviation (MAD) to initialize residual variance \
                 because MAD = 0 for the input data. Please set 'use_mad = FALSE'"
            ))
        );
        assert_eq!(mad_residual_variance::<P>(&[1.0]), Err(na_condition()));
        let infinite = [f64::INFINITY, f64::INFINITY, 0.0, 1.0];
        assert_eq!(mad_residual_variance::<P>(&infinite), Err(na_condition()));
    }
}
