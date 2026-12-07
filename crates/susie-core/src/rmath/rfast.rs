//! The Rfast routines susieR calls: `colmeans`, `rowsums`, `cora`, `upper_tri`, `med` and
//! `is.symmetric` in its purity code, and `colVars` in `compute_marginal_bhat_shat`.
//!
//! Derived from: Armadillo 15.2.3 `op_mean_meat.hpp` (`direct_mean`, `direct_mean_robust`) and
//! `arrayops_meat.hpp` (`accumulate`), which Rfast 2.1.5.2's `colmeans` calls, Rfast's R
//! source of `cora`, printed on the oracle, and Rfast 2.1.5.2 `inst/include/Rfast/vector.hpp`
//! (`var`) and `inst/include/Rfast/matrix.hpp` (`colVars`), read from the CRAN source mirror. The
//! image ships Rfast as a binary, so its C++ routines
//! are reproduced from their outputs on the oracle, recorded by `oracle/post/probe.R`: Rfast's
//! reductions add in binary64, not in R's 80-bit `long double`.

use super::mat::{Mat, MatRef};
use super::matprod::{self, Operand, Product};
use super::profile::OracleProfile;

/// `Rfast::colmeans(x)`: Armadillo's `mean(X, 0)`. Each column is summed in two binary64
/// accumulators, even and odd positions, then divided by its length. When that mean is not
/// finite and every entry is, a running mean replaces it.
pub fn colmeans(x: MatRef<'_>) -> Vec<f64> {
    (0..x.ncol()).map(|j| armadillo_mean(x.col(j))).collect()
}

fn armadillo_mean(v: &[f64]) -> f64 {
    let n = v.len();
    let (mut acc1, mut acc2) = (0.0, 0.0);
    let mut pairs = v.chunks_exact(2);
    for p in &mut pairs {
        acc1 += p[0];
        acc2 += p[1];
    }
    if let [last] = pairs.remainder() {
        acc1 += last;
    }
    let mean = (acc1 + acc2) / n as f64;
    if mean.is_finite() || v.iter().any(|x| !x.is_finite()) {
        return mean;
    }
    let mut r = 0.0;
    for (i, &x) in v.iter().enumerate() {
        r += (x - r) / (i + 1) as f64;
    }
    r
}

/// `Rfast::rowsums(x)`: each row summed in binary64, across the columns in order.
pub fn rowsums(x: MatRef<'_>) -> Vec<f64> {
    let mut acc = vec![0.0; x.nrow()];
    for j in 0..x.ncol() {
        for (a, &v) in acc.iter_mut().zip(x.col(j)) {
            *a += v;
        }
    }
    acc
}

/// `Rfast::cora(x)` with `large = FALSE`: `mat <- t(x) - colmeans(x)`, then
/// `mat <- mat / sqrt(rowsums(mat^2))`, then base R's `tcrossprod(mat)`.
pub fn cora<P: OracleProfile>(x: MatRef<'_>, threads: usize) -> Mat {
    let (n, p) = (x.nrow(), x.ncol());
    let cm = colmeans(x);
    // `mat` is p by n: element (j, i) is x[i, j] - cm[j].
    let mut mat = Mat::zeros(p, n);
    let md = mat.data_mut();
    for j in 0..p {
        for (i, &v) in x.col(j).iter().enumerate() {
            md[j + i * p] = v - cm[j];
        }
    }
    let sq: Vec<f64> = md.iter().map(|&v| v * v).collect();
    let rs = rowsums(MatRef::new(p, n, &sq).expect("same shape as mat"));
    for (k, v) in md.iter_mut().enumerate() {
        *v /= rs[k % p].sqrt();
    }
    matprod::product::<P>(
        Product::TCrossProd,
        Operand::Matrix(mat.as_ref()),
        None,
        threads,
    )
    .expect("tcrossprod of one matrix is always conformable")
    .z
}

/// `Rfast::upper_tri(x)` with `diag = FALSE`: the entries above the diagonal in column-major
/// order, as `x[upper.tri(x)]`.
pub fn upper_tri(x: MatRef<'_>) -> Vec<f64> {
    let mut out = Vec::new();
    for j in 1..x.ncol() {
        out.extend_from_slice(&x.col(j)[..j.min(x.nrow())]);
    }
    out
}

/// `Rfast::med(x)`: the middle order statistic, or for an even length the two middle ones
/// averaged in binary64, `(a + b) / 2`. NaN entries sort last; susieR rejects them later.
pub fn med(x: &[f64]) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut v = x.to_vec();
    let cmp = |a: &f64, b: &f64| {
        a.partial_cmp(b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    };
    if n % 2 == 1 {
        let (_, m, _) = v.select_nth_unstable_by(n / 2, cmp);
        return *m;
    }
    let (_, a, rest) = v.select_nth_unstable_by(n / 2 - 1, cmp);
    let a = *a;
    let b = rest
        .iter()
        .copied()
        .min_by(cmp)
        .expect("an even length leaves a value above the middle");
    (a + b) / 2.0
}

/// `Rfast::colVars(x)` with the defaults `std = FALSE`, `na.rm = FALSE` (Rfast 2.1.5.2,
/// `inst/include/Rfast/vector.hpp:29`, `Rfast::var`): one pass per column with two binary64
/// accumulators, `sum1 += v * v` and `sum2 += v`, then `(sum1 - sum2 * sum2 / n) / (n - 1)`.
/// `Rfast.so` on the oracle has no fused multiply-add.
pub fn col_vars(x: MatRef<'_>) -> Vec<f64> {
    (0..x.ncol())
        .map(|j| {
            let col = x.col(j);
            let (mut sum1, mut sum2) = (0.0f64, 0.0f64);
            for &v in col {
                sum1 += v * v;
                sum2 += v;
            }
            let n = col.len() as f64;
            (sum1 - sum2 * sum2 / n) / (n - 1.0)
        })
        .collect()
}

/// `Rfast::is.symmetric(x)` (Rfast 2.1.5.2, `inst/include/Rfast/matrix.hpp:900`): for `i` in
/// `1..ncol` and `j` in `0..i` it compares the column-major entries at offsets `j + nrow * i` and
/// `i + nrow * j`, and stops at the first pair that is not `==`. A NaN pair is not symmetric, `0`
/// against `-0` is, and the diagonal is not read. Rcpp does not check the row, so a tall matrix
/// compares its leading square block and a wide one compares entries of other columns.
///
/// Returns `None` where Rfast would read past the end of `x`, which only a matrix with
/// `ncol >= nrow + 2` reaches, and only when every earlier pair compared equal.
pub fn is_symmetric(x: MatRef<'_>) -> Option<bool> {
    let (nrow, data) = (x.nrow(), x.data());
    for i in 1..x.ncol() {
        for j in 0..i {
            if data.get(j + nrow * i)? != data.get(i + nrow * j)? {
                return Some(false);
            }
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(nrow: usize, ncol: usize, data: &[f64]) -> Option<bool> {
        is_symmetric(MatRef::new(nrow, ncol, data).unwrap())
    }

    #[test]
    fn is_symmetric_reads_flat_offsets_like_rfast() {
        // Tall: the leading 2 by 2 block, the third row unread.
        assert_eq!(sym(3, 2, &[1.0, 5.0, 9.0, 5.0, 1.0, 8.0]), Some(true));
        assert_eq!(sym(3, 2, &[1.0, 5.0, 9.0, 4.0, 1.0, 8.0]), Some(false));
        // Wide 2 by 3: offsets 1 and 2, 2 and 4, 4 and 5, so a symmetric leading block is not enough.
        assert_eq!(sym(2, 3, &[1.0, 5.0, 5.0, 1.0, 7.0, 7.0]), Some(false));
        assert_eq!(sym(2, 3, &[1.0, 5.0, 5.0, 1.0, 5.0, 5.0]), Some(true));
        // Wide 2 by 4 with every pair equal: Rfast reads offset 8 of 8.
        assert_eq!(sym(2, 4, &[0.5; 8]), None);
        // A mismatch before the out-of-bounds read stops the loop, as in Rfast.
        assert_eq!(
            sym(2, 4, &[0.5, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
            Some(false)
        );
        assert_eq!(sym(0, 1, &[]), Some(true));
    }
}
