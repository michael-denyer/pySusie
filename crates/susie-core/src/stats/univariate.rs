//! susieR's marginal regressions: `univariate_regression`, `calc_z`,
//! `compute_marginal_bhat_shat` and `is_symmetric_matrix`.
//!
//! Derived from: susieR 2.0.0 R/univariate_regression.R (`univariate_regression`, `calc_z`,
//! `compute_marginal_bhat_shat`), R/susie_utils.R:202 (`is_symmetric_matrix`) and :289
//! (`calc_stderr`), and R 4.5.2 src/library/stats/R/lm.R (`lm.fit`, `summary.lm`), which the
//! fallback of `univariate_regression` runs through `lm()`.
//!
//! `univariate_regression` computes every column inside one `try()`. When any column raises an
//! R error, such as `chol()` on the cross-product of a constant column, R discards every column
//! and recomputes all of them with `summary(lm(y ~ X[, i]))`, whose standard errors come from the
//! QR factor rather than from `chol(crossprod())`, so their bits differ. The port does the same.
//! Messages and warnings raised inside the `try()` before the error stay in the log.

use crate::data::messages::{Error, Message, na_condition, stop, unsupported, warn_sqrt};
use crate::data::robj::RChoice;
use crate::rmath::lapack::{backsolve, chol, chol2inv};
use crate::rmath::linpack::{Dqrls, lm_fit};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{self, Operand, crossprod_self};
use crate::rmath::ops::col_sums_sq;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce::{mean, scale, sum, var};
use crate::rmath::rfast::col_vars;
use crate::rmath::{blas, is_na};

pub use crate::rmath::rfast::is_symmetric as is_symmetric_matrix;

/// `.lm.fit`'s default `tol`.
const LM_TOL: f64 = 1e-7;

/// `univariate_regression`'s `method`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// `.lm.fit` per column, the default.
    #[default]
    LmFit,
    /// The closed-form 2 by 2 normal equations per column.
    SumStats,
}

impl RChoice for Method {
    const ALL: &'static [Self] = &[Self::LmFit, Self::SumStats];
    const CHOICES: &'static [&'static str] = &["lmfit", "sumstats"];
}

impl Method {
    pub fn r_str(self) -> &'static str {
        match self {
            Method::LmFit => "lmfit",
            Method::SumStats => "sumstats",
        }
    }

    /// `match.arg(method)` in `univariate_regression`.
    pub fn from_r_str(arg: &str) -> Result<Method, Error> {
        <Self as RChoice>::from_r_str(arg)
    }
}

/// A response as R sees it: a plain vector, or a matrix such as `data_small$y`, which is 47 by 1.
#[derive(Clone, Copy, Debug)]
pub enum Outcome<'a> {
    Vector(&'a [f64]),
    Matrix(MatRef<'a>),
}

impl<'a> Outcome<'a> {
    pub fn data(&self) -> &'a [f64] {
        match self {
            Outcome::Vector(v) => v,
            Outcome::Matrix(m) => m.data(),
        }
    }
}

/// The arguments of `univariate_regression` after `X` and `y`, with R's defaults.
#[derive(Clone, Copy, Debug)]
pub struct UnivariateOptions<'a> {
    /// `Z`, covariates regressed out of `y` first.
    pub z: Option<MatRef<'a>>,
    pub center: bool,
    pub scale: bool,
    pub return_residuals: bool,
    pub method: Method,
}

impl Default for UnivariateOptions<'_> {
    fn default() -> Self {
        UnivariateOptions {
            z: None,
            center: true,
            scale: false,
            return_residuals: false,
            method: Method::LmFit,
        }
    }
}

/// `univariate_regression`'s list.
#[derive(Clone, Debug, PartialEq)]
pub struct Univariate {
    pub betahat: Vec<f64>,
    pub sebetahat: Vec<f64>,
    /// `residuals`, present when `return_residuals` is set and `Z` is given: `y` after the
    /// covariates were regressed out. It is an n by 1 matrix in R when `y` was one.
    pub residuals: Option<Vec<f64>>,
}

/// `warning_message("Column ", i, " has zero variance after centering/scaling")`, `i` 1-based.
fn zero_variance(i: usize) -> Message {
    Message::warning(format!(
        "Column {i} has zero variance after centering/scaling"
    ))
}

fn perfect_fit_warning() -> Message {
    Message::r_warning("essentially perfect fit: summary may be unreliable")
}

fn squares(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| x * x).collect()
}

fn products(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x * y).collect()
}

/// `cbind(1, x)`.
fn with_intercept(x: &[f64]) -> Vec<f64> {
    let mut d = vec![1.0; x.len()];
    d.extend_from_slice(x);
    d
}

/// BLAS threads for a product of `work` multiply-adds.
pub(super) fn threads(work: usize) -> usize {
    let max = blas::max_threads();
    blas::threads_for(work, max)
}

/// `calc_stderr(X, residuals)`:
/// `sqrt(diag(sum(residuals^2) / (nrow(X) - 2) * chol2inv(chol(crossprod(X)))))`. Errors carry
/// the R message of `chol` or `chol2inv`; `sqrt`'s warning goes to `log`.
pub fn calc_stderr<P: OracleProfile>(
    design: MatRef<'_>,
    residuals: &[f64],
    log: &mut Vec<Message>,
) -> Result<Vec<f64>, String> {
    let c = sum::<P>(&squares(residuals), false) / (design.nrow() as f64 - 2.0);
    let xtx = crossprod_self::<P>(design, 1);
    let inv = chol2inv(chol(xtx.as_ref())?.as_ref())?;
    let k = inv.nrow();
    let d: Vec<f64> = (0..k).map(|i| c * inv.as_ref().get(i, i)).collect();
    warn_sqrt(d.iter().copied(), log);
    Ok(d.iter().map(|v| v.sqrt()).collect())
}

/// The `.lm.fit` branch inside `try()`.
fn lmfit_columns<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    log: &mut Vec<Message>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = x.nrow();
    let (mut b, mut se) = (Vec::with_capacity(x.ncol()), Vec::with_capacity(x.ncol()));
    for i in 0..x.ncol() {
        let design = with_intercept(x.col(i));
        let g = lm_fit::<P>(&design, n, 2, y, LM_TOL, true)?;
        let dm = MatRef::new(n, 2, &design).expect("n by 2");
        let s = calc_stderr::<P>(dm, &g.residuals, log)?;
        b.push(g.coefficients[1]);
        se.push(s[1]);
    }
    Ok((b, se))
}

/// The `"sumstats"` branch inside `try()`.
fn sumstats_columns<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    log: &mut Vec<Message>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = y.len() as f64;
    let sy = sum::<P>(y, false);
    let yy = sum::<P>(&squares(y), false);
    let (mut b, mut se) = (Vec::with_capacity(x.ncol()), Vec::with_capacity(x.ncol()));
    for i in 0..x.ncol() {
        let xi = x.col(i);
        let sx = sum::<P>(xi, false);
        let sxx = sum::<P>(&squares(xi), false);
        let sxy = sum::<P>(&products(xi, y), false);
        let det = n * sxx - sx * sx;
        if !det.is_finite() || det <= 0.0 {
            log.push(zero_variance(i + 1));
            b.push(0.0);
            se.push(0.0);
            continue;
        }
        let xtx = Mat::from_vec(2, 2, vec![n, sx, sx, sxx]).expect("2 by 2");
        let xty = [sy, sxy];
        let r = chol(xtx.as_ref())?;
        let rd = r.data();
        let rt = [rd[0], rd[2], rd[1], rd[3]];
        let rt = MatRef::new(2, 2, &rt).expect("2 by 2");
        let beta = backsolve::<P>(
            r.as_ref(),
            &backsolve::<P>(rt, &xty, false, false)?,
            true,
            false,
        )?;
        let s1 = sum::<P>(&products(&beta, &xty), false);
        let v = matprod::matprod::<P>(Operand::Matrix(xtx.as_ref()), Operand::Vector(&beta), 1)
            .expect("conformable");
        let quad = matprod::crossprod::<P>(Operand::Vector(&beta), Operand::Matrix(v.as_ref()), 1)
            .expect("conformable");
        let rss = yy - 2.0 * s1 + quad.data()[0];
        let sigma2 = rss / (n - 2.0);
        let inv = chol2inv(r.as_ref())?;
        let var_slope = sigma2 * inv.as_ref().get(1, 1);
        warn_sqrt([var_slope], log);
        b.push(beta[1]);
        se.push(var_slope.sqrt());
    }
    Ok((b, se))
}

/// What `summary(lm(y ~ x))$coef` holds for one column: the estimates and standard errors of the
/// coefficients up to the rank.
struct LmCoef {
    est: Vec<f64>,
    se: Vec<f64>,
}

/// `summary.lm` on `lm.fit(cbind(1, x), y)`, as far as `$coefficients` needs, with its warning.
fn summary_lm<P: OracleProfile>(
    fit: &Dqrls,
    n: usize,
    y: &[f64],
    log: &mut Vec<Message>,
) -> Result<LmCoef, Error> {
    let p = fit.rank;
    if p == 0 {
        return Ok(LmCoef {
            est: Vec::new(),
            se: Vec::new(),
        });
    }
    let rdf = (n - p) as f64;
    let r = &fit.residuals;
    // lm.fit's fitted values, `y - z$residuals`.
    let f: Vec<f64> = y.iter().zip(r).map(|(&a, &b)| a - b).collect();
    let rss = sum::<P>(&squares(r), false);
    let resvar = rss / rdf;
    if resvar.is_finite() {
        let m = mean::<P>(&f, false);
        let threshold = (m * m + var::<P>(&f, false)) * 1e-30;
        if threshold.is_nan() {
            return Err(na_condition());
        }
        if resvar < threshold {
            log.push(perfect_fit_warning());
        }
    }
    let mut block = vec![0.0; p * p];
    for j in 0..p {
        for i in 0..p {
            block[i + j * p] = fit.qr[i + j * n];
        }
    }
    let inv = chol2inv(MatRef::new(p, p, &block).expect("p by p")).map_err(stop)?;
    let d: Vec<f64> = (0..p).map(|i| inv.as_ref().get(i, i) * resvar).collect();
    warn_sqrt(d.iter().copied(), log);
    // `coef[pivot] <- coef` then `coef[pivot[1:p]]` returns the pivoted solution itself.
    Ok(LmCoef {
        est: fit.coefficients[..p].to_vec(),
        se: d.iter().map(|v| v.sqrt()).collect(),
    })
}

/// The fallback after `try()` fails: `summary(lm(y ~ X[, i]))$coef` per column.
fn lm_columns<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    log: &mut Vec<Message>,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    // model.response() drops the dim of a one-column matrix y, so lm() fits it as a vector.
    let (mut b, mut se) = (Vec::with_capacity(x.ncol()), Vec::with_capacity(x.ncol()));
    for i in 0..x.ncol() {
        // model.frame's na.omit: NaN entries of X are already 0, so only NA is dropped.
        let keep: Vec<usize> = (0..x.nrow()).filter(|&r| !is_na(x.get(r, i))).collect();
        if keep.is_empty() {
            return Err(stop("0 (non-NA) cases"));
        }
        let xk: Vec<f64> = keep.iter().map(|&r| x.get(r, i)).collect();
        let yk: Vec<f64> = keep.iter().map(|&r| y[r]).collect();
        let n = keep.len();
        let fit = lm_fit::<P>(&with_intercept(&xk), n, 2, &yk, LM_TOL, false).map_err(stop)?;
        let first = summary_lm::<P>(&fit, n, &yk, log)?;
        if first.est.len() == 2 {
            // `summary(lm(y ~ X[,i]))$coef[2, 1:2]` refits and summarizes again.
            let again = summary_lm::<P>(&fit, n, &yk, log)?;
            b.push(again.est[1]);
            se.push(again.se[1]);
        } else {
            log.push(zero_variance(i + 1));
            b.push(0.0);
            se.push(0.0);
        }
    }
    Ok((b, se))
}

/// `univariate_regression(X, y, Z, center, scale, return_residuals, method)`.
pub fn univariate_regression<P: OracleProfile>(
    x: MatRef<'_>,
    y: Outcome<'_>,
    opts: &UnivariateOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<Univariate, Error> {
    if let Outcome::Matrix(m) = y
        && m.ncol() != 1
    {
        return Err(unsupported(
            "univariate_regression with a y of more than one column",
        ));
    }
    let y = y.data();
    if y.len() != x.nrow() {
        return Err(Error::Invalid(format!(
            "y has length {} but X has {} rows",
            y.len(),
            x.nrow()
        )));
    }
    // y_na <- which(is.na(y)); X <- X[-y_na, ]; y <- y[-y_na]
    let kept: Vec<usize> = (0..y.len()).filter(|&i| !y[i].is_nan()).collect();
    let owned_x: Mat;
    let (xs_ref, mut y): (MatRef<'_>, Vec<f64>) = if kept.len() == y.len() {
        (x, y.to_vec())
    } else {
        if kept.is_empty() || (kept.len() == 1 && x.ncol() > 1) {
            // X[-y_na, ] drops to a vector, which scale() then reads as one column, and with no
            // row left cbind(1, X[, i]) drops the empty column.
            return Err(unsupported(
                "univariate_regression with fewer than two non-NA y",
            ));
        }
        let mut d = Vec::with_capacity(kept.len() * x.ncol());
        for j in 0..x.ncol() {
            d.extend(kept.iter().map(|&i| x.get(i, j)));
        }
        owned_x = Mat::from_vec(kept.len(), x.ncol(), d).expect("kept rows");
        (owned_x.as_ref(), kept.iter().map(|&i| y[i]).collect())
    };
    if opts.center {
        let m = mean::<P>(&y, false);
        for v in &mut y {
            *v -= m;
        }
    }
    let mut xs = scale::<P>(xs_ref, opts.center, opts.scale).x;
    for v in xs.data_mut() {
        if v.is_nan() && !is_na(*v) {
            *v = 0.0;
        }
    }
    if let Some(z) = opts.z {
        let z = if opts.center {
            scale::<P>(z, true, opts.scale).x
        } else {
            Mat::from_vec(z.nrow(), z.ncol(), z.data().to_vec()).expect("same shape")
        };
        y = lm_fit::<P>(z.data(), z.nrow(), z.ncol(), &y, LM_TOL, true)
            .map_err(stop)?
            .residuals;
    }
    let xr = xs.as_ref();
    let tried = match opts.method {
        Method::LmFit => lmfit_columns::<P>(xr, &y, log),
        Method::SumStats => sumstats_columns::<P>(xr, &y, log),
    };
    let (betahat, sebetahat) = match tried {
        Ok(out) => out,
        Err(_) => lm_columns::<P>(xr, &y, log)?,
    };
    let residuals = (opts.return_residuals && opts.z.is_some()).then_some(y);
    Ok(Univariate {
        betahat,
        sebetahat,
        residuals,
    })
}

/// `calc_z(X, y, center, scale)` for a vector `y`: `betahat / sebetahat` of
/// `univariate_regression(X, y, center = center, scale = scale)`. R's defaults are
/// `center = FALSE, scale = FALSE`; `susie(compute_univariate_zscore = TRUE)` passes
/// `center = intercept, scale = standardize`. Messages R raises along the way, such as the
/// zero-variance warning of the `lm()` fallback, are appended to `log` in order.
pub fn calc_z<P: OracleProfile>(
    x: MatRef<'_>,
    y: &[f64],
    center: bool,
    scale: bool,
    log: &mut Vec<Message>,
) -> Result<Vec<f64>, Error> {
    let opts = UnivariateOptions {
        center,
        scale,
        ..UnivariateOptions::default()
    };
    let out = univariate_regression::<P>(x, Outcome::Vector(y), &opts, log)?;
    Ok(out
        .betahat
        .iter()
        .zip(&out.sebetahat)
        .map(|(&b, &s)| b / s)
        .collect())
}

/// `calc_z(X, Y, center, scale)` for a matrix `Y`: one column of z-scores per column of `Y`,
/// bound with `cbind`, so the result is `ncol(X)` by `ncol(Y)`.
pub fn calc_z_matrix<P: OracleProfile>(
    x: MatRef<'_>,
    y: MatRef<'_>,
    center: bool,
    scale: bool,
    log: &mut Vec<Message>,
) -> Result<Mat, Error> {
    let mut data = Vec::with_capacity(x.ncol() * y.ncol());
    for t in 0..y.ncol() {
        data.extend(calc_z::<P>(x, y.col(t), center, scale, log)?);
    }
    Ok(Mat::from_vec(x.ncol(), y.ncol(), data).expect("p by T"))
}

/// `compute_marginal_bhat_shat`'s list, both `ncol(X)` by `ncol(Y)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Marginal {
    pub bhat: Mat,
    pub shat: Mat,
}

/// `compute_marginal_bhat_shat(X, Y, predictor_weights, sigma2)`.
pub fn compute_marginal_bhat_shat<P: OracleProfile>(
    x: MatRef<'_>,
    y: Outcome<'_>,
    predictor_weights: Option<&[f64]>,
    sigma2: Option<f64>,
    log: &mut Vec<Message>,
) -> Result<Marginal, Error> {
    // A vector Y becomes matrix(Y, ncol = 1).
    let ymat = match y {
        Outcome::Vector(v) => MatRef::new(v.len(), 1, v).expect("n by 1"),
        Outcome::Matrix(m) => m,
    };
    let (n, jx, ty) = (ymat.nrow(), x.ncol(), ymat.ncol());
    let pw = match predictor_weights {
        Some(w) => w.to_vec(),
        None => col_sums_sq::<P>(x, false),
    };
    if pw.len() != jx {
        return Err(Error::Invalid(format!(
            "predictor_weights has length {} but X has {jx} columns",
            pw.len()
        )));
    }
    let mut bhat = matprod::crossprod::<P>(
        Operand::Matrix(x),
        Operand::Matrix(ymat),
        threads(x.nrow() * jx * ty),
    )
    .map_err(|e| stop(e.to_string()))?;
    for (k, v) in bhat.data_mut().iter_mut().enumerate() {
        *v /= pw[k % jx];
    }
    let shat = match sigma2 {
        Some(s2) => {
            let col: Vec<f64> = pw.iter().map(|&w| s2 / w).collect();
            warn_sqrt(col.iter().copied(), log);
            let col: Vec<f64> = col.iter().map(|v| v.sqrt()).collect();
            let mut data = Vec::with_capacity(jx * ty);
            for _ in 0..ty {
                data.extend_from_slice(&col);
            }
            Mat::from_vec(jx, ty, data).expect("J by T")
        }
        None => {
            let mut v = Vec::with_capacity(jx * ty);
            for t in 0..ty {
                let yt = ymat.col(t);
                let bt = &bhat.data()[t * jx..(t + 1) * jx];
                // Y[, t] - sweep(X, 2, Bhat[, t], "*")
                let mut resid = vec![0.0; x.nrow() * jx];
                for j in 0..jx {
                    for (i, r) in resid[j * x.nrow()..(j + 1) * x.nrow()]
                        .iter_mut()
                        .enumerate()
                    {
                        *r = yt[i] - x.get(i, j) * bt[j];
                    }
                }
                v.extend(col_vars(MatRef::new(x.nrow(), jx, &resid).expect("n by J")));
            }
            // sqrt(pmax(Shat, 1e-64)) / sqrt(n - 1)
            let floored: Vec<f64> = v
                .iter()
                .map(|&s| if 1e-64 > s { 1e-64 } else { s })
                .collect();
            warn_sqrt(floored.iter().copied(), log);
            let nm1 = n as f64 - 1.0;
            warn_sqrt([nm1], log);
            let denom = nm1.sqrt();
            let data = floored.iter().map(|s| s.sqrt() / denom).collect();
            Mat::from_vec(jx, ty, data).expect("J by T")
        }
    };
    Ok(Marginal { bhat, shat })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64 as Plain;

    fn design() -> Vec<f64> {
        // 6 by 3: a varying column, a constant column, a varying column.
        vec![
            0.3, -1.2, 0.8, 2.1, -0.4, 0.9, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, -2.0, 0.1, 0.7, 0.2, 1.1,
            -0.6,
        ]
    }

    const Y: [f64; 6] = [1.0, -0.5, 0.25, 2.0, -1.5, 0.75];

    #[test]
    fn a_constant_column_sends_every_column_to_the_lm_fallback() {
        let d = design();
        let x = MatRef::new(6, 3, &d).unwrap();
        let mut log = Vec::new();
        let out = univariate_regression::<Plain>(
            x,
            Outcome::Vector(&Y),
            &UnivariateOptions::default(),
            &mut log,
        )
        .unwrap();
        assert_eq!(log, vec![zero_variance(2)]);
        assert_eq!((out.betahat[1], out.sebetahat[1]), (0.0, 0.0));
        assert!(out.sebetahat[0] > 0.0 && out.sebetahat[2] > 0.0);
        // Without the constant column the .lm.fit branch runs and warns nothing.
        let d2: Vec<f64> = d[..6].iter().chain(&d[12..]).copied().collect();
        let x2 = MatRef::new(6, 2, &d2).unwrap();
        let mut log2 = Vec::new();
        let out2 = univariate_regression::<Plain>(
            x2,
            Outcome::Vector(&Y),
            &UnivariateOptions::default(),
            &mut log2,
        )
        .unwrap();
        assert!(log2.is_empty());
        assert_eq!(out2.betahat[0], out.betahat[0]);
        assert_ne!(out2.sebetahat[0].to_bits(), 0);
    }

    #[test]
    fn sumstats_warns_on_a_constant_column_and_keeps_going() {
        let d = design();
        let x = MatRef::new(6, 3, &d).unwrap();
        let mut log = Vec::new();
        let opts = UnivariateOptions {
            method: Method::SumStats,
            ..UnivariateOptions::default()
        };
        let out = univariate_regression::<Plain>(x, Outcome::Vector(&Y), &opts, &mut log).unwrap();
        assert_eq!(log, vec![zero_variance(2)]);
        assert_eq!(out.betahat.len(), 3);
        assert_eq!((out.betahat[1], out.sebetahat[1]), (0.0, 0.0));
    }

    #[test]
    fn na_responses_drop_their_rows_and_covariates_give_residuals() {
        let d = design();
        let x = MatRef::new(6, 3, &d[..18]).unwrap();
        let mut y = Y;
        y[2] = crate::rmath::NA_REAL;
        let mut log = Vec::new();
        let out = calc_z::<Plain>(x, &y, true, true, &mut log).unwrap();
        assert_eq!(out.len(), 3);
        let z = [0.5, -0.1, 0.3, 0.9, -0.7, 0.2];
        let zm = MatRef::new(6, 1, &z).unwrap();
        let opts = UnivariateOptions {
            z: Some(zm),
            return_residuals: true,
            ..UnivariateOptions::default()
        };
        let x2 = MatRef::new(6, 1, &d[..6]).unwrap();
        let out = univariate_regression::<Plain>(x2, Outcome::Vector(&Y), &opts, &mut log).unwrap();
        assert_eq!(out.residuals.map(|r| r.len()), Some(6));
    }

    #[test]
    fn method_matches_r_arguments() {
        assert_eq!(Method::from_r_str("sum").unwrap(), Method::SumStats);
        assert_eq!(Method::from_r_str("lmfit").unwrap(), Method::LmFit);
        assert!(Method::from_r_str("qr").is_err());
    }
}
