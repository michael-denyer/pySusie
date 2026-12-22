//! `mr.ash`, susieR's individual-level adaptive shrinkage regression frontend.
//!
//! Derived from: susieR 2.0.0 `R/mr.ash.R` (`mr.ash`, `var.n`, `set_default_tolerance`),
//! `R/univariate_regression.R` (`remove_covariate`), and R 4.5.2 `src/library/base/R/solve.R`
//! (`solve.default`, which reaches LAPACK `dgesv`).

use super::caisa::{self, CaisaError, CaisaInput, CaisaOutput, Order, SigmaUpdate};
use super::{cpp11_int, non_conformable, refuse_unstable_armadillo, threads};
use crate::data::messages::{Class, Error, Message, stop, unsupported};
use crate::data::params::match_arg;
use crate::rmath::arma::direct_max_iter;
use crate::rmath::arma::rng::ArmaRng;
use crate::rmath::cfmt::format_exp;
use crate::rmath::cor::median;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{MatprodError, Operand, matprod};
use crate::rmath::ops::col_sums_sq;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `update.order`.
#[derive(Debug)]
pub enum UpdateOrder<'a> {
    /// `NULL`: the columns in turn.
    Sequential,
    /// A numeric vector of 1-based columns, read again every sweep.
    Listed(&'a [f64]),
    /// `"random"`: a fresh permutation per sweep from Armadillo's generator.
    Random(&'a mut ArmaRng),
}

/// Validates `sa2` as `mr.ash` checks it before reading the data.
fn check_sa2(sa2: Option<&[f64]>) -> Result<(), Error> {
    if let Some(sa2) = sa2 {
        if sa2.iter().any(|&v| v < 0.0) {
            return Err(stop(
                "all the mixture component variances must be non-negative.",
            ));
        }
        if sa2.is_empty() || sa2.iter().any(|v| v.is_nan()) {
            return Err(unsupported("sa2 that is empty or has a missing value"));
        }
        if sa2[0] != 0.0 {
            return Err(stop(
                "the first mixture component variance sa2[1] must be 0.",
            ));
        }
    }
    Ok(())
}

/// The checks `mr.ash` makes before it reads the data, in its order: `sa2`, then `Z`, then
/// `match.arg` on `method_q` and on `method_g`, which takes no other part in the fit.
pub fn check_arguments(
    sa2: Option<&[f64]>,
    z_given: bool,
    method_q: &str,
    method_g: &str,
) -> Result<SigmaUpdate, Error> {
    check_sa2(sa2)?;
    if z_given {
        return Err(stop(
            "covariates are not currently fully implemented; Z should be set to NULL",
        ));
    }
    let method_q = match match_arg(method_q, &["sigma_dep_q", "sigma_indep_q"])? {
        0 => SigmaUpdate::DependentQ,
        _ => SigmaUpdate::IndependentQ,
    };
    match_arg(method_g, &["caisa", "accelerate", "block"])?;
    Ok(method_q)
}

/// The arguments of `mr.ash` after `X` and `y`, once [`check_arguments`] has read `Z`,
/// `method_q` and `method_g`.
#[derive(Debug)]
pub struct MrAshOptions<'a> {
    pub sa2: Option<&'a [f64]>,
    pub method_q: SigmaUpdate,
    /// R's number, converted to an `int` where `caisa_cpp` receives it.
    pub max_iter: f64,
    pub min_iter: f64,
    pub beta_init: Option<&'a [f64]>,
    pub update_pi: bool,
    pub pi: Option<&'a [f64]>,
    pub update_sigma2: bool,
    pub sigma2: Option<f64>,
    pub update_order: UpdateOrder<'a>,
    pub standardize: bool,
    pub intercept: bool,
    /// `tol$convtol`.
    pub convtol: f64,
    /// `tol$epstol`.
    pub epstol: f64,
}

impl Default for MrAshOptions<'_> {
    fn default() -> Self {
        MrAshOptions {
            sa2: None,
            method_q: SigmaUpdate::DependentQ,
            max_iter: 1000.0,
            min_iter: 1.0,
            beta_init: None,
            update_pi: true,
            pi: None,
            update_sigma2: true,
            sigma2: None,
            update_order: UpdateOrder::Sequential,
            standardize: false,
            intercept: true,
            convtol: 1e-4,
            epstol: 1e-12,
        }
    }
}

/// `fit$data`: what `remove_covariate` made of `X` and `y`, with `w` and `sa2`.
#[derive(Clone, Debug, PartialEq)]
pub struct MrAshData {
    /// `X` centered when the fit has an intercept and scaled when it standardizes.
    pub x: Mat,
    /// `attr(X, "scaled:center")`.
    pub center: Option<Vec<f64>>,
    /// `attr(X, "scaled:scale")`.
    pub scale: Option<Vec<f64>>,
    /// `y` less its mean when the fit has an intercept.
    pub y: Vec<f64>,
    /// Whether `Z` is the column of ones of an intercept. Without one `Z` is `NULL`.
    pub has_z: bool,
    /// `ZtZiZX`: `(Z'Z)^-1 Z'X`, a row of column means with an intercept and zeros without.
    pub ztzi_zx: Vec<f64>,
    /// `ZtZiZy`: the mean of `y` with an intercept, 0 without.
    pub ztzi_zy: f64,
    /// `colSums(X^2)` of the processed `X`.
    pub w: Vec<f64>,
    pub sa2: Vec<f64>,
}

/// `fit$update.order`, the 0-based coordinates `caisa_cpp` was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderUsed {
    /// `rep(0:(p-1), max.iter)`.
    Sequential {
        p: usize,
        max_iter: usize,
    },
    /// `period` repeated `times` times.
    Repeated {
        period: Vec<i32>,
        times: usize,
    },
    Listed(Vec<i32>),
}

impl OrderUsed {
    /// The whole vector, as R holds it.
    pub fn to_vec(&self) -> Vec<i32> {
        match self {
            OrderUsed::Sequential { p, max_iter } => {
                let period: Vec<i32> = (0..*p as i32).collect();
                period.repeat(*max_iter)
            }
            OrderUsed::Repeated { period, times } => period.repeat(*times),
            OrderUsed::Listed(order) => order.clone(),
        }
    }
}

/// A `mr.ash` fit.
#[derive(Clone, Debug, PartialEq)]
pub struct MrAshFit {
    pub beta: Vec<f64>,
    pub sigma2: f64,
    pub pi: Vec<f64>,
    pub iter: usize,
    pub varobj: Vec<f64>,
    pub intercept: f64,
    pub data: MrAshData,
    pub update_order: OrderUsed,
    /// The line `caisa_cpp` prints with `verbose = TRUE`, without its newline.
    pub terminated: String,
}

/// `mr.ash`'s default `sa2` before scaling: `(2^((0:24) / 25) - 1)^2`.
fn default_sa2_grid() -> Vec<f64> {
    (0..25)
        .map(|k| {
            let v = 2f64.powf(f64::from(k) / 25.0) - 1.0;
            v * v
        })
        .collect()
}

/// `mr.ash`'s default variance grid, scaled by `n / median_w`.
pub(crate) fn scale_default_sa2_grid(median_w: f64, n: f64) -> Vec<f64> {
    default_sa2_grid()
        .into_iter()
        .map(|v| v / median_w * n)
        .collect()
}

/// The mixture weights `mr.ash` starts from when it is given `beta.init` and no `pi`.
fn initial_pi<P: OracleProfile>(beta: &[f64], w: &[f64], sa2: &[f64], sigma2: f64) -> Vec<f64> {
    let p = beta.len();
    let k = sa2.len();
    // `S = outer(1/w, sa2, '+') * sigma2`, then `Phi = -beta^2/S/2 - log(S)/2`.
    let mut phi = Mat::zeros(p, k);
    let data = phi.data_mut();
    for c in 0..k {
        for j in 0..p {
            let s = (1.0 / w[j] + sa2[c]) * sigma2;
            data[c * p + j] = -(beta[j] * beta[j]) / s / 2.0 - s.ln() / 2.0;
        }
    }
    // `Phi = exp(Phi - apply(Phi, 1, max))`, then `Phi / rowSums(Phi)`.
    for j in 0..p {
        let top = direct_max_iter((0..k).map(|c| data[c * p + j]));
        for c in 0..k {
            data[c * p + j] = (data[c * p + j] - top).exp();
        }
    }
    let totals = reduce::row_sums::<P>(phi.as_ref(), false);
    let data = phi.data_mut();
    for c in 0..k {
        for j in 0..p {
            data[c * p + j] /= totals[j];
        }
    }
    reduce::col_means::<P>(phi.as_ref(), false)
}

fn all_finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

/// What `mr.ash` has computed by the time it calls `caisa_cpp`.
struct Prepared {
    scaled: reduce::Scaled,
    y_used: Vec<f64>,
    ztzi_zx: Vec<f64>,
    ztzi_zy: f64,
    beta: Vec<f64>,
    r: Vec<f64>,
    sigma2: f64,
    w: Vec<f64>,
    sa2: Vec<f64>,
    pi: Vec<f64>,
    min_iter: i64,
}

/// Checks R executes before drawing any random update order, returning `(max_iter, random_draws)`.
fn validate_pre_draw(
    n: usize,
    p: usize,
    y_len: usize,
    opts: &MrAshOptions<'_>,
) -> Result<(i32, u64), Error> {
    check_sa2(opts.sa2)?;
    if n == 0 || p == 0 {
        return Err(unsupported(
            "mr.ash with an X that has no rows or no columns",
        ));
    }
    // R's stops before it draws: `y %*% Z` in `remove_covariate`, `X %*% beta` on a
    // `beta.init` that R does not recycle to `ncol(X)`, then `y - X %*% beta` on a longer `y`.
    if opts.intercept && y_len != n {
        return Err(stop(MatprodError::NonConformable.to_string()));
    }
    let beta_len = opts.beta_init.map_or(p, <[f64]>::len);
    if p != 1 && (beta_len == 0 || beta_len > p || (beta_len != p && !opts.standardize)) {
        return Err(stop(MatprodError::NonConformable.to_string()));
    }
    // A one-column `X` takes `beta.init` as a row, so the product has `beta.init` columns.
    let fitted_len = n * if p == 1 { beta_len } else { 1 };
    if y_len > fitted_len {
        return Err(stop(format!(
            "dims [product {fitted_len}] do not match the length of object [{y_len}]",
        )));
    }
    // `rep(o, max.iter)` builds a fixed order and stops on a `times` that is NA or negative
    // after truncation; `random_order` and `caisa_cpp` take `max.iter` as an `int`.
    let period_len = match opts.update_order {
        UpdateOrder::Sequential => p,
        UpdateOrder::Listed(order) => order.len(),
        UpdateOrder::Random(_) => 0,
    };
    // rep returns an empty input immediately. Otherwise the repeated vector must fit
    // R_XLEN_T_MAX, including on R builds that support long vectors.
    const R_XLEN_T_MAX: f64 = (1u64 << 52) as f64;
    if period_len > 0
        && !(0.0..=R_XLEN_T_MAX).contains(&(opts.max_iter.trunc() * period_len as f64))
    {
        return Err(stop("invalid 'times' argument"));
    }
    let max_iter = cpp11_int(opts.max_iter)?;
    let draws = match opts.update_order {
        UpdateOrder::Random(_) if max_iter >= 1 => p as u64 * max_iter as u64,
        _ => 0,
    };
    if draws > i32::MAX as u64 {
        // `arma::uvec o(p * numiter)` overflows `int`, and Armadillo stops before it draws.
        return Err(unsupported(
            "update.order = \"random\" with ncol(X) * max.iter above 2^31 - 1",
        ));
    }
    Ok((max_iter, draws))
}

/// `remove_covariate` up to the arguments of `caisa_cpp`, after R's own stops on the lengths.
/// Every error here is one R meets only after it has drawn a random order.
fn prepare<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    opts: &MrAshOptions<'_>,
) -> Result<Prepared, Error> {
    let (n, p) = (x.nrow(), x.ncol());
    if y.len() != n {
        // Without an intercept R recycles `y` in `y - X %*% beta` where `y` is the shorter.
        return Err(unsupported(
            "mr.ash with a y whose length differs from nrow(X)",
        ));
    }
    if !all_finite(x.data()) || !all_finite(y) {
        return Err(unsupported(
            "mr.ash with a missing or infinite value in X or y",
        ));
    }

    // `remove_covariate(X, y, NULL, standardize, intercept)`.
    let (scaled, y_used, ztzi_zx, ztzi_zy) = if opts.intercept {
        let ones = vec![1.0; n];
        let z = MatRef::new(n, 1, &ones).expect("n by 1");
        let z_row = MatRef::new(1, n, &ones).expect("1 by n");
        // `solve(ZtZ, b)` with the 1 by 1 `forceSymmetric(crossprod(Z))`. susieR does not import
        // Matrix's `solve`, so the call reaches base `solve`, which takes `as.matrix(ZtZ)` to
        // LAPACK `dgesv`, and its triangular solve divides by `n`.
        let count = n as f64;
        let y_sum =
            matprod::<P>(Operand::Vector(y), Operand::Matrix(z), 1).map_err(non_conformable)?;
        let x_sums = matprod::<P>(Operand::Matrix(z_row), Operand::Matrix(x), threads(n * p))
            .map_err(non_conformable)?;
        let ztzi_zx: Vec<f64> = x_sums.data().iter().map(|&s| s / count).collect();
        let scaled = reduce::scale::<P>(x, true, opts.standardize);
        let alpha = reduce::mean::<P>(y, false);
        let centered: Vec<f64> = y.iter().map(|&v| v - alpha).collect();
        (scaled, centered, ztzi_zx, y_sum.data()[0] / count)
    } else {
        let scaled = if opts.standardize {
            reduce::scale::<P>(x, false, true)
        } else {
            reduce::Scaled {
                x: Mat::from_vec(n, p, x.data().to_vec()).expect("the shape of X"),
                center: None,
                scale: None,
            }
        };
        (scaled, y.to_vec(), vec![0.0; p], 0.0)
    };
    if !all_finite(scaled.x.data()) {
        // `scale` divides a column without variance by 0, and R's fit is NaN with an `sa2` of NA.
        return Err(unsupported(
            "mr.ash with standardize and a column of X that has no variance",
        ));
    }
    let xs = scaled.x.as_ref();

    let mut beta = match opts.beta_init {
        None => vec![0.0; p],
        Some(init) if init.len() != p => {
            // R recycles `beta.init` against the scale, or reads it as a row for a one-column `X`.
            return Err(unsupported(
                "mr.ash with a beta.init whose length differs from ncol(X)",
            ));
        }
        Some(init) => match &scaled.scale {
            Some(scale) => init.iter().zip(scale).map(|(&b, &s)| b * s).collect(),
            None => init.to_vec(),
        },
    };
    beta[0] += 0.0;

    // `r = y - X %*% beta`. From a zero `beta` and a finite `X` the product is `+0`.
    let r: Vec<f64> = if opts.beta_init.is_none() {
        y_used.clone()
    } else {
        let fitted = matprod::<P>(Operand::Matrix(xs), Operand::Vector(&beta), threads(n * p))
            .map_err(non_conformable)?;
        y_used
            .iter()
            .zip(fitted.data())
            .map(|(&v, &f)| v - f)
            .collect()
    };

    // `var.n(r)`.
    let sigma2 = opts.sigma2.unwrap_or_else(|| {
        let mean = reduce::mean::<P>(&r, false);
        let squares: Vec<f64> = r
            .iter()
            .map(|&v| {
                let a = v - mean;
                a * a
            })
            .collect();
        reduce::sum::<P>(&squares, false) / n as f64
    });
    if sigma2.is_nan() || sigma2 <= 0.0 {
        // caisa_cpp divides by it: susieR stops on a missing value or returns a fit of NaN.
        return Err(unsupported(
            "mr.ash with a residual variance that is not positive, such as a constant y,",
        ));
    }

    let w = col_sums_sq::<P>(xs, false);
    let sa2: Vec<f64> = match opts.sa2 {
        Some(sa2) => sa2.to_vec(),
        None => {
            let middle = median::<P>(&w);
            if middle == 0.0 {
                // The grid divides by it, and its first point becomes 0 / 0.
                return Err(unsupported(
                    "mr.ash without sa2 when half of the columns of X have no variance",
                ));
            }
            scale_default_sa2_grid(middle, n as f64)
        }
    };
    let k = sa2.len();

    let mut pi = match (opts.pi, opts.beta_init) {
        (Some(pi), _) => {
            if pi.len() != k {
                return Err(unsupported("pi whose length differs from that of sa2"));
            }
            pi.to_vec()
        }
        (None, None) => vec![1.0 / k as f64; k],
        (None, Some(_)) => initial_pi::<P>(&beta, &w, &sa2, sigma2),
    };
    pi[0] += 0.0;

    // `caisa_cpp` converts `min.iter` after `random_order` has drawn.
    let min_iter = i64::from(cpp11_int(opts.min_iter)?);
    Ok(Prepared {
        scaled,
        y_used,
        ztzi_zx,
        ztzi_zy,
        beta,
        r,
        sigma2,
        w,
        sa2,
        pi,
        min_iter,
    })
}

enum BuiltOrder {
    Cyclic,
    Repeated { period: Vec<usize>, times: usize },
    Listed(Vec<usize>),
}

impl BuiltOrder {
    fn as_order(&self) -> Order<'_> {
        match self {
            BuiltOrder::Cyclic => Order::Cyclic,
            BuiltOrder::Repeated { period, times } => Order::Repeated {
                period,
                times: *times,
            },
            BuiltOrder::Listed(period) => Order::Listed(period),
        }
    }
}

fn build_update_order(
    update_order: &mut UpdateOrder<'_>,
    p: usize,
    max_iter: usize,
) -> Result<(BuiltOrder, OrderUsed), Error> {
    match update_order {
        UpdateOrder::Sequential => Ok((BuiltOrder::Cyclic, OrderUsed::Sequential { p, max_iter })),
        UpdateOrder::Listed(listed) => {
            // `as.integer(update.order - 1)`.
            let mut zero_based = Vec::with_capacity(listed.len());
            for &v in *listed {
                let shifted = (v - 1.0).trunc();
                if shifted.is_nan() || shifted.abs() > f64::from(i32::MAX) {
                    return Err(unsupported(
                        "update.order with an entry that is not an integer R can hold",
                    ));
                }
                zero_based.push(shifted as i32);
            }
            // A negative entry becomes a huge unsigned index in the C++ code.
            let period = zero_based
                .iter()
                .map(|&j| usize::try_from(j).unwrap_or(usize::MAX))
                .collect();
            Ok((
                BuiltOrder::Repeated {
                    period,
                    times: max_iter,
                },
                OrderUsed::Repeated {
                    period: zero_based,
                    times: max_iter,
                },
            ))
        }
        UpdateOrder::Random(rng) => {
            let period = rng.random_order(p, max_iter);
            let listed = period.iter().map(|&j| j as i32).collect();
            Ok((BuiltOrder::Listed(period), OrderUsed::Listed(listed)))
        }
    }
}

fn finalize_fit<P: OracleProfile>(
    out: CaisaOutput,
    prepared: Prepared,
    order_used: OrderUsed,
    opts: &MrAshOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<MrAshFit, Error> {
    let Prepared {
        scaled,
        y_used,
        ztzi_zx,
        ztzi_zy,
        w,
        sa2,
        ..
    } = prepared;
    let p = scaled.x.ncol();
    let k = sa2.len();

    let terminated = format!(
        "Mr.ASH terminated at iteration {}: max|beta|={}, sigma2={}, pi0={:.4}",
        out.iter,
        format_exp(direct_max_iter(out.beta.iter().map(|b| b.abs())), 4),
        format_exp(out.sigma2, 4),
        out.pi[0]
    );

    // `ZtZiZy - ZtZiZX %*% beta`, on the scale the loop ran on.
    let slope_part = if opts.intercept {
        let row = MatRef::new(1, p, &ztzi_zx).expect("1 by p");
        matprod::<P>(Operand::Matrix(row), Operand::Vector(&out.beta), 1)
    } else {
        matprod::<P>(Operand::Vector(&ztzi_zx), Operand::Vector(&out.beta), 1)
    }
    .map_err(non_conformable)?;
    let intercept = ztzi_zy - slope_part.data()[0];

    let beta = match &scaled.scale {
        Some(scale) => out.beta.iter().zip(scale).map(|(&b, &s)| b / s).collect(),
        None => out.beta,
    };

    if opts.update_pi {
        let last = out.pi[k - 1];
        let bound = 1.0 / k as f64;
        if last.is_nan() {
            // R stops on the missing value in `if (update.pi & out$pi[K] > 1/K)`.
            return Err(unsupported(
                "a mr.ash fit whose mixture proportions are not numbers",
            ));
        }
        if last > bound {
            log.push(Message {
                class: Class::Warning,
                text: format!(
                    "The mixture proportion associated with the largest prior variance is \
                     greater than {}; this indicates that the model fit could be improved by \
                     using a larger setting of the prior variance. Consider increasing the \
                     range of the variances \"sa2\".",
                    format_exp(bound, 2)
                ),
            });
        }
    }
    if out.sigma2.is_nan() || out.pi.iter().chain(&beta).any(|v| v.is_nan()) {
        // R returns it, such as from a `beta.init` and a constant column without `update.pi`.
        return Err(unsupported(
            "a mr.ash fit that holds values that are not numbers",
        ));
    }

    Ok(MrAshFit {
        beta,
        sigma2: out.sigma2,
        pi: out.pi,
        iter: out.iter,
        varobj: out.varobj,
        intercept,
        data: MrAshData {
            x: scaled.x,
            center: scaled.center,
            scale: scaled.scale,
            y: y_used,
            has_z: opts.intercept,
            ztzi_zx,
            ztzi_zy,
            w,
            sa2,
        },
        update_order: order_used,
        terminated,
    })
}

/// `mr.ash(X, y, ...)`. Only [`UpdateOrder::Random`] carries and draws from Armadillo's generator.
/// Where R draws a random order and then fails, the port refuses and leaves the generator where
/// R's generator is. R's warning goes to `log`.
pub fn mr_ash<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    opts: &mut MrAshOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<MrAshFit, Error> {
    refuse_unstable_armadillo::<P>()?;
    let (n, p) = (x.nrow(), x.ncol());
    let (max_iter, draws) = validate_pre_draw(n, p, y.len(), opts)?;
    let prepared = match prepare::<P>(x, y, opts) {
        Ok(prepared) => prepared,
        Err(e) => {
            if let UpdateOrder::Random(rng) = &mut opts.update_order {
                rng.discard(draws);
            }
            return Err(e);
        }
    };

    if max_iter < 1 {
        return Err(unsupported("mr.ash with max.iter below 1"));
    }
    let max_iter = max_iter as usize;
    let (built_order, order_used) = build_update_order(&mut opts.update_order, p, max_iter)?;

    let out = caisa::caisa::<P>(&CaisaInput {
        x: prepared.scaled.x.as_ref(),
        w: &prepared.w,
        sa2: &prepared.sa2,
        pi: &prepared.pi,
        beta: &prepared.beta,
        r: &prepared.r,
        sigma2: prepared.sigma2,
        order: built_order.as_order(),
        max_iter,
        min_iter: prepared.min_iter,
        convtol: opts.convtol,
        epstol: opts.epstol,
        method_q: opts.method_q,
        update_pi: opts.update_pi,
        update_sigma: opts.update_sigma2,
    })
    .map_err(|e| match e {
        CaisaError::OrderTooShort => {
            unsupported("update.order with fewer entries than the sweeps read")
        }
        CaisaError::OrderOutOfRange => {
            unsupported("update.order with an entry that is not a column of X")
        }
        CaisaError::NoSweep => unsupported("mr.ash with max.iter below 1"),
        CaisaError::InvalidDimensions => Error::Invalid("inconsistent caisa dimensions".into()),
    })?;

    finalize_fit::<P>(out, prepared, order_used, opts, log)
}
