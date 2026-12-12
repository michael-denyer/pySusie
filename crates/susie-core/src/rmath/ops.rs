//! Pure R matrix and vector operations shared across `data`, `diag`, `post`, `fit` and
//! `rss_lambda`.
//!
//! Derived from: R 4.5.2 `src/main/summary.c` (`rmax`, `rmin`), `src/main/array.c` (`which.max`),
//! and susieR 2.0.0 `R/susie_utils.R` (`standardize_X`, `safe_cor`, `safe_cov2cor`,
//! `low_eigen_projection_fraction`), and `R/single_effect_regression.R` (`gaussian_ser_lbf`).

use super::blas;
use super::is_na;
use super::mat::{Mat, MatRef};
use super::matprod::{Operand, crossprod, crossprod_self, matprod};
use super::profile::OracleProfile;
use super::reduce;
use super::rfast;

/// `sqrt(.Machine$double.eps)`, which is 2^-26 exactly.
pub const SQRT_DBL_EPSILON: f64 = 1.0 / 67_108_864.0;

/// One element of [`gaussian_ser_lbf`].
pub fn lbf_one(betahat: f64, shat2: f64, v: f64) -> f64 {
    if !betahat.is_finite() || !shat2.is_finite() {
        return 0.0;
    }
    // pmax(shat2, .Machine$double.eps) on a finite value.
    let s = if f64::EPSILON > shat2 {
        f64::EPSILON
    } else {
        shat2
    };
    -0.5 * (1.0 + v / s).ln() + 0.5 * (betahat * betahat) * v / (s * (v + s))
}

/// `gaussian_ser_lbf(betahat, shat2, V)`: the Wakefield log Bayes factor of each variable, 0 where
/// `betahat` or `shat2` is not finite.
pub fn gaussian_ser_lbf(betahat: &[f64], shat2: &[f64], v: f64) -> Vec<f64> {
    betahat
        .iter()
        .zip(shat2)
        .map(|(&b, &s2)| lbf_one(b, s2, v))
        .collect()
}

/// `max(x)` for a non-empty double vector, as `rmax` in `summary.c`: the first largest value, or NA
/// when any value is NA, else the last NaN.
pub fn r_max(x: &[f64]) -> f64 {
    debug_assert!(!x.is_empty(), "R's max warns and returns -Inf on no values");
    let mut s = f64::NEG_INFINITY;
    let mut updated = false;
    for &v in x {
        if v.is_nan() {
            if !is_na(s) {
                s = v;
            }
            updated = true;
        } else if v > s || !updated {
            s = v;
            updated = true;
        }
    }
    s
}

/// `min(x)` for a non-empty double vector, as `rmin` in `summary.c`: the first smallest value, or
/// NA when any value is NA, else the last NaN.
pub fn r_min(x: &[f64]) -> f64 {
    debug_assert!(!x.is_empty(), "R's min warns and returns Inf on no values");
    let mut s = f64::INFINITY;
    let mut updated = false;
    for &v in x {
        if v.is_nan() {
            if !is_na(s) {
                s = v;
            }
            updated = true;
        } else if v < s || !updated {
            s = v;
            updated = true;
        }
    }
    s
}

/// `which.max(x)`: the first index of the largest value, skipping NaN, or `None` when every value
/// is NaN or `x` is empty.
pub fn which_max(x: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &v) in x.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|b| v > x[b]) {
            best = Some(i);
        }
    }
    best
}

/// `pmax(x, 0)`: 0 replaces a value below it; NaN and `-0` stay.
pub fn pmax0(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| if 0.0 > v { 0.0 } else { v }).collect()
}

/// `(M + t(M)) / 2` for a square matrix `m`.
pub fn symmetrize(m: MatRef<'_>) -> Mat {
    let n = m.nrow();
    debug_assert_eq!(n, m.ncol(), "symmetrize expects a square matrix");
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            out.push((m.get(i, j) + m.get(j, i)) / 2.0);
        }
    }
    Mat::from_vec(n, n, out).expect("n by n")
}

/// `sum(x * y)`, accumulated in R's `LDOUBLE`.
pub fn sum_product<P: OracleProfile>(x: &[f64], y: &[f64]) -> f64 {
    let terms: Vec<f64> = x.iter().zip(y).map(|(a, b)| a * b).collect();
    reduce::sum::<P>(&terms, false)
}

/// `colSums(X^2, na.rm = na_rm)`, accumulated in R's `LDOUBLE`.
pub fn col_sums_sq<P: OracleProfile>(x: MatRef<'_>, na_rm: bool) -> Vec<f64> {
    let sq: Vec<f64> = x.data().iter().map(|&v| v * v).collect();
    reduce::col_sums::<P>(
        MatRef::new(x.nrow(), x.ncol(), &sq).expect("same shape as X"),
        na_rm,
    )
}

/// `standardize_X(X)`: each column centered and divided by `sd * sqrt(n)` with the population
/// standard deviation, so that `crossprod` of the result is `cor(X)`. A column whose `sd` is below
/// `.Machine$double.eps` is centered and divided by `sqrt(n)` alone.
pub fn standardize_x<P: OracleProfile>(x: MatRef<'_>) -> Mat {
    let (n, p) = (x.nrow(), x.ncol());
    let nf = n as f64;
    let cm = reduce::col_means::<P>(x, false);
    let mut data = x.data().to_vec();
    for (column, &m) in data.chunks_exact_mut(n.max(1)).zip(&cm) {
        for v in column {
            *v -= m;
        }
    }
    let css = col_sums_sq::<P>(MatRef::new(n, p, &data).expect("same shape as X"), false);
    let root_n = nf.sqrt();
    for (column, &ss) in data.chunks_exact_mut(n.max(1)).zip(&css) {
        let sd = (ss / nf).sqrt();
        let sd = if sd < f64::EPSILON { 1.0 } else { sd };
        let factor = 1.0 / (sd * root_n);
        for v in column {
            *v *= factor;
        }
    }
    Mat::from_vec(n, p, data).expect("same shape as X")
}

/// `1 / d` with every zero of `d` mapped to 0, as `d_inv[d == 0] <- 0` does.
pub fn inverse_or_zero(d: &[f64]) -> Vec<f64> {
    d.iter()
        .map(|&v| if v == 0.0 { 0.0 } else { 1.0 / v })
        .collect()
}

/// Marker error returned by [`safe_cor`] when `any(css == 0)` evaluates to `NA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafeCorNa;

/// `safe_cor(X)`: `Rfast::cora(X)`, unless some column's centered sum of squares is exactly 0.
/// Returns `(cor, warned_sqrt)` where `warned_sqrt` is true when `sqrt(var)` produced NaNs from
/// negative centered sums of squares.
///
/// Its `p` by `p` cross product runs on up to the calling thread's budget, which leaves the bits
/// unchanged.
pub fn safe_cor<P: OracleProfile>(x: MatRef<'_>) -> Result<(Mat, bool), SafeCorNa> {
    let (n, p) = (x.nrow(), x.ncol());
    let threads = blas::threads_for(n * p * p / 2, blas::max_threads());
    let nf = n as f64;
    let cm = reduce::col_means::<P>(x, false);
    let colsq = col_sums_sq::<P>(x, false);
    let css: Vec<f64> = colsq
        .iter()
        .zip(&cm)
        .map(|(&s, &m)| s - nf * (m * m))
        .collect();
    // `any(css == 0)` is NA, and `if` fails, when no column is 0 and one is NaN.
    if !css.contains(&0.0) {
        if css.iter().any(|c| c.is_nan()) {
            return Err(SafeCorNa);
        }
        return Ok((rfast::cora::<P>(x, threads), false));
    }
    let var: Vec<f64> = css.iter().map(|&c| c / nf).collect();
    let warned = var.iter().any(|&v| v < 0.0);
    let roots: Vec<f64> = var.iter().map(|v| v.sqrt()).collect();
    let sds_inv = inverse_or_zero(&roots);
    let mut scaled = x.data().to_vec();
    for j in 0..p {
        for v in &mut scaled[j * n..(j + 1) * n] {
            *v = (*v - cm[j]) * sds_inv[j];
        }
    }
    let mut r = crossprod_self::<P>(
        MatRef::new(n, p, &scaled).expect("same shape as X"),
        threads,
    );
    let rd = r.data_mut();
    for v in rd.iter_mut() {
        *v /= nf;
    }
    for j in 0..p {
        rd[j + j * p] = 1.0;
    }
    Ok((r, warned))
}

/// `safe_cov2cor(V)`: `V[j, i] * d_inv[j] * d_inv[i]` at `(i, j)`, where `d_inv` is
/// `1 / sqrt(diag(V))` with zeros kept at 0, and a unit diagonal. Returns `(cor, warned_sqrt)`.
pub fn safe_cov2cor(v: MatRef<'_>) -> (Mat, bool) {
    let k = v.nrow();
    let diag: Vec<f64> = (0..k).map(|i| v.get(i, i)).collect();
    let warned = diag.iter().any(|&d| d < 0.0);
    let roots: Vec<f64> = diag.iter().map(|d| d.sqrt()).collect();
    let d_inv = inverse_or_zero(&roots);
    let mut r = Mat::zeros(k, k);
    let rd = r.data_mut();
    for j in 0..k {
        for i in 0..k {
            rd[i + j * k] = if i == j {
                1.0
            } else {
                v.get(j, i) * d_inv[j] * d_inv[i]
            };
        }
    }
    (r, warned)
}

/// What `low_eigen_projection_fraction(eigen_A, b, eigen_tol, norm_floor)` returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowProjection {
    pub fraction: f64,
    pub evaluable: bool,
    pub low_eigen_count: usize,
}

/// `low_eigen_projection_fraction`: the share of `sum(b^2)` outside the span of the eigenvectors
/// whose eigenvalue is above `eigen_tol`.
pub fn low_eigen_projection_fraction<P: OracleProfile>(
    values: &[f64],
    vectors: MatRef<'_>,
    b: &[f64],
    eigen_tol: f64,
    norm_floor: f64,
) -> LowProjection {
    let p = values.len();
    let low_eigen_count = values.iter().filter(|&&d| d <= eigen_tol).count();
    let b_norm = sum_product::<P>(b, b);
    if low_eigen_count == 0 || b_norm <= norm_floor {
        return LowProjection {
            fraction: 0.0,
            evaluable: false,
            low_eigen_count,
        };
    }
    let mut high = Vec::with_capacity(p * (p - low_eigen_count));
    for k in (0..p).filter(|&k| values[k] > eigen_tol) {
        high.extend_from_slice(vectors.col(k));
    }
    let threads = blas::threads_for(high.len(), blas::max_threads());
    let b_low: Vec<f64> = match MatRef::new(p, high.len() / p, &high) {
        Some(v_high) if v_high.ncol() > 0 => {
            let coeff = crossprod::<P>(Operand::Matrix(v_high), Operand::Vector(b), threads)
                .expect("one entry of b per row");
            let fitted = matprod::<P>(
                Operand::Matrix(v_high),
                Operand::Vector(coeff.data()),
                threads,
            )
            .expect("one coefficient per column");
            b.iter().zip(fitted.data()).map(|(b, f)| b - f).collect()
        }
        // With no eigenvalue above the tolerance, V_high has no column and its product is 0.
        _ => b.iter().map(|b| b - 0.0).collect(),
    };
    let fraction = sum_product::<P>(&b_low, &b_low) / b_norm;
    LowProjection {
        fraction: if 1.0 < fraction { 1.0 } else { fraction },
        evaluable: true,
        low_eigen_count,
    }
}
