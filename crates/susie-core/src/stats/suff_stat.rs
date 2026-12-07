//! `compute_suff_stat`: the sufficient statistics `susie_ss()` takes, from individual data.
//!
//! Derived from: susieR 2.0.0 R/susie_rss_utils.R:82 (`compute_suff_stat`) and
//! R/susie_utils.R:225 (`compute_colSds`). `colMeans` and `crossprod` are imported from Matrix,
//! whose methods for a base matrix are base R's; `compute_colSds` of a base matrix is
//! `matrixStats::colSds`.

use crate::data::messages::{Error, stop};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{self, Operand, crossprod_self, tcrossprod_self};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce::{col_means, col_sds, mean, sum};

use super::univariate::{Outcome, threads};

/// `compute_suff_stat`'s list.
#[derive(Clone, Debug, PartialEq)]
pub struct SuffStat {
    pub xtx: Mat,
    pub xty: Vec<f64>,
    pub yty: f64,
    /// `length(y)`, an R integer.
    pub n: i32,
    pub y_mean: f64,
    pub x_colmeans: Vec<f64>,
}

/// `compute_suff_stat(X, y, standardize)`. A matrix `y` keeps its shape through `y - y_mean`, so
/// an n by 1 `y` stops at `y %*% X` with R's "non-conformable arguments", before the p by p
/// cross-product is formed.
pub fn compute_suff_stat<P: OracleProfile>(
    x: MatRef<'_>,
    y: Outcome<'_>,
    standardize: bool,
) -> Result<SuffStat, Error> {
    let y_mean = mean::<P>(y.data(), false);
    let yc: Vec<f64> = y.data().iter().map(|&v| v - y_mean).collect();
    let yop = match y {
        Outcome::Vector(_) => Operand::Vector(&yc),
        Outcome::Matrix(m) => {
            Operand::Matrix(MatRef::new(m.nrow(), m.ncol(), &yc).expect("same shape"))
        }
    };
    let (n, p) = (x.nrow(), x.ncol());
    let mu = col_means::<P>(x, false);
    let s = col_sds(x, false);
    let mut xty = matprod::matprod::<P>(yop, Operand::Matrix(x), threads(n * p))
        .map_err(|e| stop(e.to_string()))?
        .into_vec();
    let mut xtx = crossprod_self::<P>(x, threads(n * p * p / 2));
    let mu_col = MatRef::new(p, 1, &mu).expect("p by 1");
    let mm = tcrossprod_self::<P>(mu_col, threads(p * p / 2));
    let nf = n as f64;
    for (v, &m) in xtx.data_mut().iter_mut().zip(mm.data()) {
        *v -= nf * m;
    }
    if standardize {
        // t(XtX / s) / s in place: entry (i, j) becomes (XtX[j, i] / s[j]) / s[i].
        let d = xtx.data_mut();
        for j in 0..p {
            for i in 0..j {
                let a = d[i + j * p] / s[i];
                let b = d[j + i * p] / s[j];
                d[i + j * p] = b / s[i];
                d[j + i * p] = a / s[j];
            }
            let diag = d[j + j * p];
            d[j + j * p] = (diag / s[j]) / s[j];
        }
        for (v, &si) in xty.iter_mut().zip(&s) {
            *v /= si;
        }
    }
    let sq: Vec<f64> = yc.iter().map(|&v| v * v).collect();
    Ok(SuffStat {
        xtx,
        xty,
        yty: sum::<P>(&sq, false),
        n: yc.len() as i32,
        y_mean,
        x_colmeans: mu,
    })
}
