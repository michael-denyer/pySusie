//! The Armadillo operations susieR's `caisa_cpp` and `mr_ash_rss_cpp` reach, in Armadillo's
//! operation order, and its random generator in [`rng`]. `Rfast::colmeans` and mixsqp call
//! Armadillo 15.2.3, as RcppArmadillo ships it, and reach [`accumulate`] and
//! `direct_max_iter` here. 15.2.3's `arrayops::accumulate` and `op_max::direct_max` are the
//! same code as 14.2.2's.
//!
//! Derived from: Armadillo 14.2.2 `op_dot_meat.hpp`, `fn_accu.hpp`, `arrayops_meat.hpp`,
//! `op_max_meat.hpp`, `op_norm_meat.hpp`, `mul_gemv.hpp` and `glue_times_meat.hpp`, as
//! cpp11armadillo ships them to the oracle.
//!
//! susieR's shared library on the oracle is built `-O2 -march=x86-64 -fopenmp` and holds no
//! fused multiply-add, so every Armadillo loop here is a product rounded, then a sum rounded.
//! The library imports three BLAS routines, `ddot`, `dnrm2` and `dgemv`, which go to the
//! replicas of the reference BLAS in `rmath`.

pub mod rng;

use crate::rmath::blas;
use crate::rmath::mat::MatRef;
use crate::rmath::profile::OracleProfile;
use crate::rmath::refblas;

/// The length above which `op_dot::direct_dot` leaves its own loop for BLAS `ddot`.
pub const DOT_BLAS_ABOVE: usize = 32;

/// The element count from which Armadillo runs an expensive element-wise expression (`exp`,
/// `log`, `sqrt`) in an OpenMP region: `ARMA_OPENMP_THRESHOLD`.
pub const OPENMP_THRESHOLD: usize = 320;

/// Armadillo's two-accumulator sum of `term(i)` for `i` in `0..n`: even indices into one
/// accumulator, odd into the other, then `val1 + val2`. `accu_proxy_linear`,
/// `op_dot::apply_proxy_linear`, `op_dot::direct_dot_arma` and `arrayops::accumulate` all
/// share the shape.
#[inline(always)]
pub fn pairwise(n: usize, mut term: impl FnMut(usize) -> f64) -> f64 {
    let mut val1 = 0.0;
    let mut val2 = 0.0;
    let mut i = 0;
    while i + 1 < n {
        val1 += term(i);
        val2 += term(i + 1);
        i += 2;
    }
    if i < n {
        val1 += term(i);
    }
    val1 + val2
}

/// `arrayops::accumulate`, which is `sum()` and `accu()` of a vector held in memory.
pub fn accumulate(x: &[f64]) -> f64 {
    pairwise(x.len(), |i| x[i])
}

/// `op_dot::direct_dot`, which is `dot(a, b)` of two vectors held in memory: Armadillo's own
/// loop up to 32 elements and BLAS `ddot` above.
pub fn dot<P: OracleProfile>(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() <= DOT_BLAS_ABOVE {
        pairwise(a.len(), |i| a[i] * b[i])
    } else {
        refblas::ddot::<P>(a.len(), a, 1, b, 1)
    }
}

/// `op_max::direct_max`, which is `max()` of a vector held in memory: the largest element,
/// starting from the most negative double, so a NaN is never picked.
pub(crate) fn direct_max(x: &[f64]) -> f64 {
    direct_max_iter(x.iter().copied())
}

/// `op_max::direct_max` over an arbitrary iterator of doubles (NaN-ignoring).
///
/// Armadillo keeps two maxima, of the even and of the odd positions, and returns the odd one
/// unless the even one is greater. This loop keeps one. The two differ only in the sign of a zero
/// maximum: on `[0.0, -0.0]` Armadillo returns `-0.0` and this returns `0.0`.
pub(crate) fn direct_max_iter(values: impl Iterator<Item = f64>) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    for v in values {
        if v > max_val {
            max_val = v;
        }
    }
    max_val
}

/// Armadillo's in-place softmax: subtract `direct_max`, exponentiate, divide by `accumulate`.
pub(crate) fn softmax_in_place(x: &mut [f64]) {
    let top = direct_max(x);
    for v in x.iter_mut() {
        *v = (*v - top).exp();
    }
    let total = accumulate(x);
    for v in x.iter_mut() {
        *v /= total;
    }
}

/// Relative L2 convergence check shared by `caisa_cpp` and `mr_ash_sufficient`:
/// `norm(old - new, 2) < tol * max(1, norm(new, 2))`.
pub(crate) fn converged<P: OracleProfile>(old: &[f64], new: &[f64], tol: f64) -> bool {
    let beta_norm = norm2::<P>(new);
    let scale = if 1.0 < beta_norm { beta_norm } else { 1.0 };
    norm2_diff(old, new) < tol * scale
}

/// `op_norm::vec_norm_2_direct_robust`: the 2-norm after scaling by the largest magnitude.
fn norm2_robust(x: &[f64]) -> f64 {
    let mut max_val = f64::MIN;
    for &v in x {
        let a = v.abs();
        if a > max_val {
            max_val = a;
        }
    }
    if max_val == 0.0 {
        return 0.0;
    }
    let acc = pairwise(x.len(), |i| {
        let v = x[i] / max_val;
        v * v
    });
    acc.sqrt() * max_val
}

/// `norm(x, 2)` of a vector held in memory (`op_norm::vec_norm_2_direct_std`): BLAS `dnrm2`
/// at every length, and the scaled loop when that is zero or not finite.
pub fn norm2<P: OracleProfile>(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let out = refblas::dnrm2::<P>(x.len(), x, 1);
    if out != 0.0 && out.is_finite() {
        if out < 0.0 { 0.0 } else { out }
    } else {
        norm2_robust(x)
    }
}

/// `norm(a - b, 2)`, an expression Armadillo does not hand to BLAS (`op_norm::vec_norm_2` on a
/// proxy): the two-accumulator sum of squares, and the scaled loop on the difference when the
/// root is zero or not finite.
pub fn norm2_diff(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    let acc = pairwise(a.len(), |i| {
        let d = a[i] - b[i];
        d * d
    });
    let root = acc.sqrt();
    if root != 0.0 && root.is_finite() {
        root
    } else {
        let diff: Vec<f64> = a.iter().zip(b).map(|(&x, &y)| x - y).collect();
        norm2_robust(&diff)
    }
}

/// `gemv_emul_tinysq`: Armadillo's own product for a square matrix of at most four rows.
/// `trans` reads the matrix transposed.
fn gemv_tiny(a: MatRef<'_>, x: &[f64], y: &mut [f64], trans: bool) {
    let n = a.nrow();
    let at = |row: usize, col: usize| {
        if trans {
            a.get(col, row)
        } else {
            a.get(row, col)
        }
    };
    for (row, out) in y.iter_mut().enumerate() {
        let mut acc = at(row, 0) * x[0];
        for (col, &xc) in x.iter().enumerate().take(n).skip(1) {
            acc += at(row, col) * xc;
        }
        *out = acc;
    }
}

/// `gemv<trans>::apply`, Armadillo's `A * x` or `A.t() * x`: its own loop for a square matrix
/// of at most four rows, BLAS `dgemv` otherwise.
pub fn gemv<P: OracleProfile>(a: MatRef<'_>, x: &[f64], y: &mut [f64], trans: bool) {
    if a.nrow() <= 4 && a.nrow() == a.ncol() {
        gemv_tiny(a, x, y, trans);
    } else if trans {
        blas::dgemv_t::<P>(a, x, y, 1);
    } else {
        blas::dgemv_n::<P>(
            a,
            x,
            y,
            blas::threads_for(a.nrow() * a.ncol(), blas::max_threads()),
        );
    }
}

/// `as_scalar(x.t() * A * x)` for a square `A`. Armadillo forms the row vector `x.t() * A`
/// first, because both orders cost the same storage, and then multiplies it by `x` through
/// `gemv` on the one-column matrix `x`.
pub fn quad_form<P: OracleProfile>(a: MatRef<'_>, x: &[f64]) -> f64 {
    let p = x.len();
    let mut row = vec![0.0; p];
    gemv::<P>(a, x, &mut row, true);
    let column = MatRef::new(p, 1, x).expect("a vector is a one-column matrix");
    let mut out = [0.0];
    gemv::<P>(column, &row, &mut out, true);
    out[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_splits_even_and_odd_indices() {
        // 1 + 2^-53 rounds to 1, so the order of the additions shows.
        let tiny = 2f64.powi(-53);
        let x = [1.0, tiny, tiny, tiny, tiny];
        // Even indices: (1 + tiny) + tiny = 1. Odd indices: tiny + tiny = 2^-52. Total 1 + 2^-52.
        assert_eq!(accumulate(&x), 1.0 + 2f64.powi(-52));
        let mut in_turn = 0.0;
        for v in x {
            in_turn += v;
        }
        assert_eq!(in_turn, 1.0);
    }

    #[test]
    fn norm2_of_zeros_and_of_nothing_is_zero() {
        use crate::rmath::profile::Binary64;

        assert_eq!(norm2::<Binary64>(&[]), 0.0);
        assert_eq!(norm2::<Binary64>(&[0.0, -0.0, 0.0]), 0.0);
        assert_eq!(norm2_diff(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn norm2_diff_survives_an_overflowing_square() {
        let a = [1e200, 1e200];
        let b = [-1e200, 0.0];
        let expected = (4.0f64 / 4.0 + 1.0 / 4.0).sqrt() * 2e200;
        assert_eq!(norm2_diff(&a, &b), expected);
    }
}
