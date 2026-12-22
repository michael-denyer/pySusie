//! Variable orderings for `mr.ash`: `univar.order`, `absolute.order`, and `path.order`.
//!
//! Derived from: susieR 2.0.0 `R/univariate_regression.R` (`univar.order`, `absolute.order`,
//! `path.order`).

use super::{non_conformable, threads};
use crate::data::messages::{Error, unsupported};
use crate::rmath::mat::MatRef;
use crate::rmath::matprod::{Operand, matprod};
use crate::rmath::order::order_decreasing;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `univar.order(X, y)`: the columns by decreasing `abs(t(X) %*% y / colMeans(X^2))`, 0-based.
pub fn univar_order<P: OracleProfile>(x: MatRef<'_>, y: &[f64]) -> Result<Vec<usize>, Error> {
    let (n, p) = (x.nrow(), x.ncol());
    let mut squares = vec![0.0; n];
    let colnorm: Vec<f64> = (0..p)
        .map(|j| {
            for (s, &v) in squares.iter_mut().zip(x.col(j)) {
                *s = v * v;
            }
            let column = MatRef::new(n, 1, &squares).expect("one column");
            reduce::col_means::<P>(column, false)[0]
        })
        .collect();
    let xt = x.transpose();
    let xty = matprod::<P>(
        Operand::Matrix(xt.as_ref()),
        Operand::Vector(y),
        threads(n * p),
    )
    .map_err(non_conformable)?;
    let score: Vec<f64> = xty
        .data()
        .iter()
        .zip(colnorm.iter().cycle())
        .map(|(&v, &c)| (v / c).abs())
        .collect();
    Ok(order_decreasing(&score))
}

/// `absolute.order(beta)`: by decreasing magnitude, 0-based.
pub fn absolute_order(beta: &[f64]) -> Vec<usize> {
    let magnitude: Vec<f64> = beta.iter().map(|v| v.abs()).collect();
    order_decreasing(&magnitude)
}

/// `path.order(fit)` from `coef(fit)`, a matrix with the intercept in its first row and one
/// column per penalty: the variables in the order they enter the path, then the rest, 0-based.
///
/// susieR adds the variables of a later column with `crt_path[-which(crt_path %in%
/// path_order)]`, which is empty when none of them entered before. So a column whose variables
/// are all new adds nothing, and the port keeps that.
pub fn path_order(coefficients: MatRef<'_>) -> Result<Vec<usize>, Error> {
    let p = coefficients.nrow().saturating_sub(1);
    let columns = coefficients.ncol();
    if p < 2 || columns < 2 {
        // `coef(fit)[-1, ]` drops to a vector, and `dim()` of it is NULL.
        return Err(unsupported(
            "path.order with fewer than two variables or two penalties",
        ));
    }
    let mut path: Vec<usize> = Vec::new();
    let mut entered = vec![false; p];
    for c in 0..columns {
        let column = &coefficients.col(c)[1..];
        // `which(x != 0)` drops NaN, whose comparison is NA.
        let current: Vec<usize> = (0..p)
            .filter(|&j| column[j] != 0.0 && !column[j].is_nan())
            .collect();
        if current.is_empty() {
            continue;
        }
        if path.is_empty() {
            path = current;
        } else if current.iter().any(|&j| entered[j]) {
            path.extend(current.iter().copied().filter(|&j| !entered[j]));
        }
        for &j in &path {
            entered[j] = true;
        }
    }
    if path.is_empty() {
        // `seq(1, p)[-NULL]` is an error in R.
        return Err(unsupported("path.order on a path with no variable"));
    }
    let rest = (0..p).filter(|&j| !entered[j]);
    Ok(path.iter().copied().chain(rest).collect())
}
