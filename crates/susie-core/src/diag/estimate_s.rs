//! `estimate_s_rss`: how inconsistent the z-scores are with the LD matrix, by three estimators.
//!
//! Derived from: susieR 4134b03 `R/susie_rss_utils.R` (`estimate_s_rss`).

use super::{Ld, Spectrum, prepare, pve_adjust, threads};
use crate::data::messages::{Error, Message, stop};
use crate::rmath::brent::optim_brent;
use crate::rmath::dnorm::dnorm;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, crossprod, matprod, tcrossprod};
use crate::rmath::ops::SQRT_DBL_EPSILON;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// Estimator for `estimate_s_rss`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateSMethod {
    NullMle,
    NullPartialMle,
    NullPseudoMle,
}

impl EstimateSMethod {
    pub fn from_r_str(method: &str) -> Result<Self, Error> {
        match method {
            "null-mle" => Ok(Self::NullMle),
            "null-partialmle" => Ok(Self::NullPartialMle),
            "null-pseudomle" => Ok(Self::NullPseudoMle),
            _ => Err(stop("The method is not implemented")),
        }
    }
}

/// `estimate_s_rss(z, R, n, r_tol, method)`. `n` is `None` when the R call leaves it out.
pub fn estimate_s_rss<P: OracleProfile>(
    z: &[f64],
    ld: Ld<'_>,
    n: Option<f64>,
    r_tol: f64,
    method: EstimateSMethod,
    log: &mut Vec<Message>,
) -> Result<f64, Error> {
    estimate::<P>(z, ld, n, r_tol, || Ok(method), log)
}

/// The R-facing entry point, which validates the method after the LD and sample size.
pub fn estimate_s_rss_from_r<P: OracleProfile>(
    z: &[f64],
    ld: Ld<'_>,
    n: Option<f64>,
    r_tol: f64,
    method: &str,
    log: &mut Vec<Message>,
) -> Result<f64, Error> {
    estimate::<P>(z, ld, n, r_tol, || EstimateSMethod::from_r_str(method), log)
}

fn estimate<P: OracleProfile>(
    z: &[f64],
    ld: Ld<'_>,
    n: Option<f64>,
    r_tol: f64,
    method: impl FnOnce() -> Result<EstimateSMethod, Error>,
    log: &mut Vec<Message>,
) -> Result<f64, Error> {
    let (z, eigen) = prepare(z, ld, r_tol, log)?;
    let z = pve_adjust(z, n, log)?;
    match method()? {
        EstimateSMethod::NullMle => Ok(null_mle::<P>(&z, &eigen, log)),
        EstimateSMethod::NullPartialMle => Ok(null_partial_mle::<P>(&z, &eigen)),
        EstimateSMethod::NullPseudoMle if z.is_empty() => Err(stop("subscript out of bounds")),
        EstimateSMethod::NullPseudoMle => Ok(null_pseudo_mle::<P>(&z, &eigen, log)),
    }
}

/// `optim(0.5, fn, method = "Brent", lower = 0, upper = 1)$par`, with the warnings `optim`
/// raises for a non-finite objective.
fn minimize_on_unit_interval<P: OracleProfile>(
    f: impl FnMut(f64) -> f64,
    log: &mut Vec<Message>,
) -> f64 {
    let opt = optim_brent::<P>(f, 0.0, 1.0, SQRT_DBL_EPSILON).expect("the bounds are 0 and 1");
    log.extend(opt.warnings.iter().copied().map(Message::r_warning));
    opt.argmin
}

/// The maximum-likelihood `s` under `z | R ~ N(0, (1 - s) R + s I)`.
fn null_mle<P: OracleProfile>(z: &[f64], eigen: &Spectrum<'_>, log: &mut Vec<Message>) -> f64 {
    let p = z.len();
    let t = threads(p);
    // ztv = crossprod(z, eigenld$vectors), a 1 by p matrix.
    let ztv = crossprod::<P>(Operand::Vector(z), Operand::Matrix(eigen.vectors()), t)
        .expect("one z-score per variable");
    let d = &eigen.values;
    let negloglik = |s: f64| {
        let denom: Vec<f64> = d.iter().map(|&d| (1.0 - s) * d + s).collect();
        let logs: Vec<f64> = denom.iter().map(|v| v.ln()).collect();
        let scaled: Vec<f64> = ztv.data().iter().zip(&denom).map(|(v, d)| v / d).collect();
        let scaled = MatRef::new(1, p, &scaled).expect("1 by p");
        let quad = tcrossprod::<P>(Operand::Matrix(scaled), Operand::Matrix(ztv.as_ref()), t)
            .expect("both are 1 by p");
        0.5 * reduce::sum::<P>(&logs, false) + 0.5 * quad.data()[0]
    };
    minimize_on_unit_interval::<P>(negloglik, log)
}

/// The mean squared projection of `z` on the eigenvectors whose eigenvalue is zero, and 0 when
/// there is none.
fn null_partial_mle<P: OracleProfile>(z: &[f64], eigen: &Spectrum<'_>) -> f64 {
    let p = z.len();
    let colspace: Vec<usize> = (0..p).filter(|&k| eigen.values[k] > 0.0).collect();
    if colspace.len() == p {
        return 0.0;
    }
    // eigenld$vectors[, -colspace]. A negative index of length 0 selects no column, so with no
    // positive eigenvalue R divides 0 by 0.
    let null: Vec<usize> = if colspace.is_empty() {
        Vec::new()
    } else {
        (0..p).filter(|&k| eigen.values[k] <= 0.0).collect()
    };
    if null.is_empty() {
        return f64::NAN;
    }
    let v = eigen.vectors();
    let mut columns = Vec::with_capacity(p * null.len());
    for &k in &null {
        columns.extend_from_slice(v.col(k));
    }
    let u2 = MatRef::new(p, null.len(), &columns).expect("p rows per column");
    let znull = crossprod::<P>(Operand::Matrix(u2), Operand::Vector(z), threads(p))
        .expect("one z-score per variable");
    let squares: Vec<f64> = znull.data().iter().map(|v| v * v).collect();
    reduce::sum::<P>(&squares, false) / squares.len() as f64
}

/// `eigenld$vectors %*% (t(eigenld$vectors) * w)`, where `w` scales the rows of the transpose.
pub(super) fn weighted_outer<P: OracleProfile>(eigen: &Spectrum<'_>, w: &[f64]) -> Mat {
    let v = eigen.vectors();
    let p = w.len();
    let mut scaled = vec![0.0; p * p];
    for j in 0..p {
        for k in 0..p {
            scaled[k + j * p] = v.get(j, k) * w[k];
        }
    }
    let scaled = MatRef::new(p, p, &scaled).expect("p by p");
    matprod::<P>(Operand::Matrix(v), Operand::Matrix(scaled), threads(p)).expect("both p by p")
}

/// Each `z[i]` given the others under precision matrix `precision`: the conditional means
/// `-(1 / precision[i, i]) * precision[i, -i] %*% z[-i]` and variances `1 / precision[i, i]`.
pub(super) fn conditional_moments<P: OracleProfile>(
    precision: &Mat,
    z: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let p = z.len();
    let m = precision.as_ref();
    let mut row = Vec::with_capacity(p.saturating_sub(1));
    let mut others = Vec::with_capacity(p.saturating_sub(1));
    let mut mean = Vec::with_capacity(p);
    let mut var = Vec::with_capacity(p);
    for i in 0..p {
        row.clear();
        others.clear();
        for j in (0..p).filter(|&j| j != i) {
            row.push(m.get(i, j));
            others.push(z[j]);
        }
        let dot = matprod::<P>(Operand::Vector(&row), Operand::Vector(&others), 1)
            .expect("equal lengths");
        let pii = m.get(i, i);
        mean.push(-(1.0 / pii) * dot.data()[0]);
        var.push(1.0 / pii);
    }
    (mean, var)
}

/// The `s` that maximizes the pseudolikelihood `prod_j p(z_j | z_{-j}, s, R)`.
fn null_pseudo_mle<P: OracleProfile>(
    z: &[f64],
    eigen: &Spectrum<'_>,
    log: &mut Vec<Message>,
) -> f64 {
    minimize_on_unit_interval::<P>(
        |s| {
            let w: Vec<f64> = eigen
                .values
                .iter()
                .map(|&d| 1.0 / ((1.0 - s) * d + s))
                .collect();
            let precision = weighted_outer::<P>(eigen, &w);
            let (mean, var) = conditional_moments::<P>(&precision, z);
            let sd: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
            let (density, _) = dnorm::<P>(z, &mean, &sd, true);
            -reduce::sum::<P>(&density, false)
        },
        log,
    )
}
