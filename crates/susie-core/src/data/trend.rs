//! The data object of `susie_trendfilter`: `individual_data_constructor` on the trend-filtering
//! matrix, an n by n basis that susieR represents by its order alone.
//!
//! Derived from: susieR 4134b03 `R/susie_constructors.R` (`individual_data_constructor`, the
//! path of a `tfmatrix`), `R/susie_utils.R` (`compute_colstats`, its trend-filtering branch) and
//! `R/susie_trendfilter_utils.R` (`compute_tf_cm`, `compute_tf_csd`, `compute_tf_d`).
//!
//! Refused as invalid input, because susieR's own code loses the `tfmatrix` attributes there
//! and goes on with an all-zero matrix: a null column (`cbind(X, 0)`) and `na.rm` with a
//! missing `y` (`X[samples_kept, ]`). `compute_univariate_zscore` is refused too; it reads the
//! matrix itself, which is never formed here.

use super::Constructed;
use super::messages::{self, Error, Message, stop, unsupported};
use super::params::{
    IndividualOptions, Params, ParamsInput, ResidualMethod, Unmappable, default_l,
};
use super::robj::{RNum, Vector};
use super::weights::{normalize_null_weight, normalize_prior_weights};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// The `data` object of a trend-filtering fit. `X` is n by n and never formed.
#[derive(Clone, Debug, PartialEq)]
pub struct TrendFilterData {
    /// `attr(X, "order")`.
    pub order: u32,
    /// `attr(X, "scaled:center")`.
    pub x_center: Vec<f64>,
    /// `attr(X, "scaled:scale")`.
    pub x_scale: Vec<f64>,
    /// `attr(X, "d")`.
    pub x_d: Vec<f64>,
    /// `y`, centered when the intercept is fitted.
    pub y: Vector<'static>,
    pub mean_y: f64,
    pub n: RNum,
    pub p: RNum,
}

/// `cumsum(base)` applied `times` times.
fn cumsum_times<P: OracleProfile>(mut base: Vec<f64>, times: u32) -> Vec<f64> {
    for _ in 0..times {
        base = reduce::cumsum::<P>(&base);
    }
    base
}

/// `compute_tf_cm(order, n)`: the column means of the basis.
fn tf_cm<P: OracleProfile>(order: u32, n: usize) -> Vec<f64> {
    let mut base = vec![1.0; n];
    for _ in 0..=order {
        base = reduce::cumsum::<P>(&base).iter().map(|v| -v).collect();
    }
    base.iter().map(|v| v / n as f64).collect()
}

/// `compute_tf_d(order, n)` with its defaults, `colSums(X^2)` of the unscaled basis.
fn tf_colsumsq<P: OracleProfile>(order: u32, n: usize) -> Vec<f64> {
    let base = cumsum_times::<P>(vec![-1.0; n], order);
    let squares: Vec<f64> = base.iter().map(|b| b * b).collect();
    reduce::cumsum::<P>(&squares)
}

/// `compute_colstats(X, center, scale)` for a trend-filtering matrix: `cm`, `csd` and `d`.
pub(crate) fn tf_colstats<P: OracleProfile>(
    order: u32,
    n: usize,
    center: bool,
    scale: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nf = n as f64;
    let cm = tf_cm::<P>(order, n);
    let colsumsq = tf_colsumsq::<P>(order, n);
    let csd: Vec<f64> = colsumsq
        .iter()
        .zip(&cm)
        .map(|(&d, &m)| {
            let sd = ((d / nf - m * m) * nf / (nf - 1.0)).sqrt();
            if sd == 0.0 { 1.0 } else { sd }
        })
        .collect();
    let d: Vec<f64> = if center {
        let mut d = vec![nf - 1.0; n];
        if order == 0
            && let Some(last) = d.last_mut()
        {
            *last = 0.0;
        }
        if !scale {
            for (d, s) in d.iter_mut().zip(&csd) {
                *d *= s * s;
            }
        }
        d
    } else {
        let mut d = colsumsq;
        if scale {
            for (d, s) in d.iter_mut().zip(&csd) {
                *d /= s * s;
            }
        }
        d
    };
    (
        if center { cm } else { vec![0.0; n] },
        if scale { csd } else { vec![1.0; n] },
        d,
    )
}

/// The error for an option susieR itself does not carry through for a trend-filtering matrix.
fn refused(option: &str) -> Error {
    Error::Invalid(format!(
        "{option} is not supported with a trend filtering matrix"
    ))
}

/// `individual_data_constructor(X, y, ...)` for the trend-filtering matrix of `order` with one
/// column per entry of `y`.
pub fn trend_filter_constructor<P: OracleProfile>(
    y: Vector<'_>,
    order: u32,
    opts: &IndividualOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<TrendFilterData>, Error> {
    let c = &opts.common;
    // susieR's add_eigen_decomposition standardizes the all-zero placeholder that stands for the
    // trend-filtering basis, whose decomposition has one nonzero eigenvalue and is not the basis
    // the fit multiplies by (`oracle/probes/inf-combinations.R`).
    if c.unmappable_effects == Unmappable::Inf {
        return Err(unsupported(
            "unmappable_effects = \"inf\" in susie_trendfilter (susieR decomposes the all-zero \
             placeholder of the trend-filtering X, not its basis, and returns an inconsistent fit)",
        ));
    }
    if c.unmappable_effects.is_ash() {
        return Err(unsupported(
            "unmappable_effects = \"ash\" in susie_trendfilter (susieR stops by accident with \
             \"Not compatible with requested type\")",
        ));
    }
    let supported = c.check_supported::<P>()?;
    // With its default intercept susieR stops here by accident, on an NA in a test: the
    // centred constant column of the basis has no predictor weight. The port refuses every
    // NIG trend-filtering fit.
    if c.estimate_residual_method == ResidualMethod::Nig {
        return Err(unsupported(
            "susie_trendfilter with estimate_residual_method = \"NIG\"",
        ));
    }
    let model_init = c.resolve_model_init(log)?;
    let n = y.len();
    let l = c.l.unwrap_or_else(|| default_l(n));
    if y.data.iter().any(|v| v.is_nan()) {
        if !opts.na_rm {
            return Err(stop(messages::Y_HAS_NA));
        }
        return Err(refused("na.rm with a missing y"));
    }
    let residual_variance_lowerbound = match c.residual_variance_lowerbound {
        Some(v) => v,
        None => reduce::var::<P>(&y.data, false) / 1e4,
    };
    let mean_y = reduce::mean::<P>(&y.data, false);

    let nw = normalize_null_weight(c.null_weight, c.prior_weights.clone(), n)?;
    if nw.add_null() {
        return Err(refused("null_weight"));
    }
    if opts.compute_univariate_zscore {
        return Err(refused("compute_univariate_zscore"));
    }
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights.clone(), n)?;
    let y = if opts.intercept {
        y.map(|v| v - mean_y)
    } else {
        y.into_owned()
    };
    let (x_center, x_scale, x_d) = tf_colstats::<P>(order, n, opts.intercept, c.standardize);

    let n_r = RNum::from_count(n)?;
    let params = Params::new(
        supported,
        c,
        ParamsInput {
            null_weight: nw.null_weight,
            residual_variance_lowerbound: Some(residual_variance_lowerbound),
            intercept: opts.intercept,
            model_init,
            ..ParamsInput::from_common(c, l, n_r, prior_weights)
        },
        log,
    )?;

    Ok(Constructed {
        data: TrendFilterData {
            order,
            x_center,
            x_scale,
            x_d,
            y,
            mean_y,
            n: n_r,
            p: n_r,
        },
        params,
    })
}

#[cfg(all(test, oracle_profile, not(kani)))]
mod tests {
    use super::*;
    use crate::rmath::profile::Host as P;

    /// The order-0 basis: column j holds j + 1 zeros followed by ones, negated.
    fn basis(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|j| (0..n).map(|i| if i <= j { -1.0 } else { 0.0 }).collect())
            .collect()
    }

    #[test]
    fn trend_refuses_what_susier_does_not_carry_through() {
        let y = || Vector::new(vec![0.5, 1.5, -0.25, 2.0, 0.0]);
        let refusal = |opts: &IndividualOptions, y: Vector<'_>| match trend_filter_constructor::<P>(
            y,
            0,
            opts,
            &mut Vec::new(),
        ) {
            Err(Error::Invalid(text)) => text,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let mut opts = IndividualOptions::default();
        opts.common.null_weight = 0.2;
        assert_eq!(
            refusal(&opts, y()),
            "null_weight is not supported with a trend filtering matrix"
        );
        let opts = IndividualOptions {
            compute_univariate_zscore: true,
            ..IndividualOptions::default()
        };
        assert_eq!(
            refusal(&opts, y()),
            "compute_univariate_zscore is not supported with a trend filtering matrix"
        );
        let mut opts = IndividualOptions {
            na_rm: true,
            ..IndividualOptions::default()
        };
        let missing = Vector::new(vec![0.5, f64::NAN, 1.0]);
        assert_eq!(
            refusal(&opts, missing.clone()),
            "na.rm with a missing y is not supported with a trend filtering matrix"
        );
        opts.na_rm = false;
        assert_eq!(
            trend_filter_constructor::<P>(missing, 0, &opts, &mut Vec::new()).map(|_| ()),
            Err(stop(messages::Y_HAS_NA))
        );
    }

    #[test]
    fn trend_colstats_match_the_explicit_order_0_basis() {
        let n = 7;
        let (cm, csd, d) = tf_colstats::<P>(0, n, true, false);
        for (j, col) in basis(n).iter().enumerate() {
            let mean = reduce::mean::<P>(col, false);
            assert!((cm[j] - mean).abs() < 1e-15, "cm[{j}]");
            let squares: Vec<f64> = col.iter().map(|v| (v - mean) * (v - mean)).collect();
            let centered = reduce::sum::<P>(&squares, false);
            assert!((d[j] - centered).abs() < 1e-12, "d[{j}]");
        }
        assert_eq!(csd, vec![1.0; n]);
        let (cm, csd, d) = tf_colstats::<P>(0, n, false, true);
        assert_eq!(cm, vec![0.0; n]);
        // The last column is constant, so its standard deviation is replaced by 1.
        assert_eq!(csd[n - 1], 1.0);
        assert_eq!(d[n - 1], n as f64);
    }
}
