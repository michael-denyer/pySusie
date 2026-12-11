//! The `conditional_dist` table of `kriging_rss`: each z-score's distribution given the others,
//! and the likelihood ratio that flags a flipped allele.
//!
//! Derived from: susieR 4134b03 `R/susie_rss_utils.R` (`kriging_rss`), and R 4.5.2
//! src/library/base/R/outer.R (`outer`), which multiplies through `%*%`.
//!
//! Everything up to the mixture weights follows R's operation order. The weights come from
//! [`super::mixsqp`], whose truncated SVD draws from R's random stream, so `logLR` depends on the
//! stream as well; `z`, `condmean`, `condvar` and `z_std_diff` do not. The plot is not produced.

use super::estimate_s::{EstimateSMethod, conditional_moments, estimate_s_rss, weighted_outer};
use super::mixsqp::{TOL_SVD, mixsqp_log};
use super::tsvd::tsvd;
use super::{Ld, prepare, pve_adjust, threads};
use crate::data::messages::{Error, Message, na_condition, stop};
use crate::rmath::dnorm::dnorm;
use crate::rmath::mat::MatRef;
use crate::rmath::matprod::{Operand, matprod};
use crate::rmath::ops::r_max;
use crate::rmath::profile::OracleProfile;
use crate::rmath::rng::MersenneTwister;

/// The `conditional_dist` data frame, one row per variable.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionalDist {
    /// The z-scores after missing values become 0 and the PVE adjustment.
    pub z: Vec<f64>,
    pub condmean: Vec<f64>,
    pub condvar: Vec<f64>,
    pub z_std_diff: Vec<f64>,
    /// The log likelihood ratio of the sign-flipped z-score against the observed one.
    pub log_lr: Vec<f64>,
}

impl ConditionalDist {
    /// The rows R's vignettes mark as possible allele flips: `logLR > 2 & abs(z) > 2`, 0-based.
    pub fn outliers(&self) -> Vec<usize> {
        (0..self.z.len())
            .filter(|&i| self.log_lr[i] > 2.0 && self.z[i].abs() > 2.0)
            .collect()
    }
}

/// R's warnings when mixsqp drops all-zero columns or runs out of iterations.
const ZERO_COLUMNS: &str = "One or more columns of \"L\" are all zeros; solution entries \
                            associated with these columns are trivially zero";
const NOT_CONVERGED: &str = "Failed to converge within iterations limit.";

/// `dnorm(x, sd = sd_mtx, log = TRUE)` with each row's maximum subtracted: the matrix and the
/// maxima.
fn scaled_loglik<P: OracleProfile>(x: &[f64], sd: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let p = x.len();
    let (mut llik, _) = dnorm::<P>(x, &[0.0], sd, true);
    let lfactors: Vec<f64> = (0..p)
        .map(|i| {
            let row: Vec<f64> = (0..k).map(|c| llik[i + c * p]).collect();
            r_max(&row)
        })
        .collect();
    for c in 0..k {
        for i in 0..p {
            llik[i + c * p] -= lfactors[i];
        }
    }
    (llik, lfactors)
}

/// `drop(log(exp(matrix_llik) %*% (w + 1e-15))) + lfactors`.
fn mixture_loglik<P: OracleProfile>(
    llik: &[f64],
    lfactors: &[f64],
    w: &[f64],
    threads: usize,
) -> Vec<f64> {
    let (p, k) = (lfactors.len(), w.len());
    let likelihood: Vec<f64> = llik.iter().map(|v| v.exp()).collect();
    let weights: Vec<f64> = w.iter().map(|v| v + 1e-15).collect();
    let mixed = matprod::<P>(
        Operand::Matrix(MatRef::new(p, k, &likelihood).expect("p by k")),
        Operand::Vector(&weights),
        threads,
    )
    .expect("one weight per grid point");
    mixed
        .data()
        .iter()
        .zip(lfactors)
        .map(|(v, f)| v.ln() + f)
        .collect()
}

/// `kriging_rss(z, R, n, r_tol, s)$conditional_dist`. `n` is `None` when the R call leaves it
/// out, and `s` is `None` for R's default, `estimate_s_rss(z, R, n, r_tol, method =
/// "null-mle")`, which reuses the decomposition this function took or computed.
///
/// `rng` supplies the random start of mixsqp's truncated SVD; seed it as R's `set.seed` before
/// the call to reproduce R's `logLR`. Nothing before mixsqp draws from it.
pub fn kriging_rss<P: OracleProfile>(
    z: &[f64],
    ld: Ld<'_>,
    n: Option<f64>,
    r_tol: f64,
    s: Option<f64>,
    rng: &mut MersenneTwister,
    log: &mut Vec<Message>,
) -> Result<ConditionalDist, Error> {
    let (z, eigen) = prepare(z, ld, r_tol, log)?;
    let p = z.len();

    // force(s): the default is evaluated here, on the z-scores with their NAs replaced and on R
    // with the untouched decomposition attached.
    let s = match s {
        Some(s) => s,
        None => {
            let ld = Ld {
                r: ld.r,
                eigen: Some(&eigen.attached),
            };
            estimate_s_rss::<P>(&z, ld, n, r_tol, EstimateSMethod::NullMle, log)?
        }
    };
    if s.is_nan() {
        return Err(na_condition());
    }
    let s = if s > 1.0 {
        log.push(Message::warning(
            "The given s is greater than 1. We replace it with 0.8.",
        ));
        0.8
    } else if s < 0.0 {
        return Err(stop("The s must be non-negative"));
    } else {
        s
    };

    let z = pve_adjust(z, n, log)?;
    if p == 0 {
        return Err(stop("subscript out of bounds"));
    }

    let dinv: Vec<f64> = eigen
        .values
        .iter()
        .map(|&d| {
            let v = 1.0 / ((1.0 - s) * d + s);
            if v.is_infinite() { 0.0 } else { v }
        })
        .collect();
    let precision = weighted_outer::<P>(&eigen, &dinv);
    let (condmean, condvar) = conditional_moments::<P>(&precision, &z);
    let root: Vec<f64> = condvar.iter().map(|v| v.sqrt()).collect();
    let z_std_diff: Vec<f64> = (0..p).map(|i| (z[i] - condmean[i]) / root[i]).collect();

    // The grid of scale factors, from 0.8 up to twice the largest standardized difference.
    let squares: Vec<f64> = z_std_diff.iter().map(|v| v * v).collect();
    let largest = r_max(&squares);
    if largest.is_nan() {
        return Err(na_condition());
    }
    if largest.is_infinite() {
        return Err(stop("'from' must be a finite number"));
    }
    let a_min = 0.8;
    let a_max = if largest < 1.0 {
        2.0
    } else {
        2.0 * largest.sqrt()
    };
    let npoint = ((a_max / a_min).log2() / 1.05f64.log2()).ceil();
    let a_grid: Vec<f64> = (0..=npoint as i64)
        .map(|k| 1.05f64.powf((k - npoint as i64) as f64) * a_max)
        .collect();
    let k = a_grid.len();
    let t = threads(p);

    // sd_mtx = outer(sqrt(condvar), a_grid), which R computes as a matrix product.
    let sd = matprod::<P>(
        Operand::Matrix(MatRef::new(p, 1, &root).expect("p by 1")),
        Operand::Matrix(MatRef::new(1, k, &a_grid).expect("1 by k")),
        t,
    )
    .expect("p by 1 times 1 by k");

    let observed: Vec<f64> = (0..p).map(|i| z[i] - condmean[i]).collect();
    let (llik0, lfactors0) = scaled_loglik::<P>(&observed, sd.data(), k);
    let mixture = mixsqp_log::<P>(&llik0, p, k, |l| tsvd::<P>(l, TOL_SVD, rng))?;
    if mixture.zero_columns {
        log.push(Message::r_warning(ZERO_COLUMNS));
    }
    if !mixture.converged {
        log.push(Message::r_warning(NOT_CONVERGED));
    }
    let logl0 = mixture_loglik::<P>(&llik0, &lfactors0, &mixture.x, t);

    let flipped: Vec<f64> = (0..p).map(|i| z[i] + condmean[i]).collect();
    let (llik1, lfactors1) = scaled_loglik::<P>(&flipped, sd.data(), k);
    let logl1 = mixture_loglik::<P>(&llik1, &lfactors1, &mixture.x, t);

    let log_lr = logl1.iter().zip(&logl0).map(|(a, b)| a - b).collect();
    Ok(ConditionalDist {
        z,
        condmean,
        condvar,
        z_std_diff,
        log_lr,
    })
}
