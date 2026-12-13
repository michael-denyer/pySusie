//! Armadillo solver selection for the mixsqp active-set search.
//!
//! Derived from: Armadillo 15.2.3 (RcppArmadillo 15.2.3-1) `glue_solve_meat.hpp`,
//! `op_chol_meat.hpp`, `band_helper.hpp`, `trimat_helper.hpp` and `sym_helper.hpp`.

use crate::data::messages::{Error, stop, unsupported};
use crate::rmath::mat::Mat;
use susie_lapack::armadillo::{self as lapack, Factored};

/// `band_helper::is_band`: whether `solve()` would take `a`, `n` by `n`, as a band matrix.
fn is_band(a: &Mat) -> bool {
    let n = a.nrow();
    if n < 32 {
        return false;
    }
    let corners = [
        (n - 2, 0),
        (n - 1, 0),
        (n - 2, 1),
        (n - 1, 1),
        (0, n - 2),
        (1, n - 2),
        (0, n - 1),
        (1, n - 1),
    ];
    if corners.iter().any(|&at| a[at] != 0.0) {
        return false;
    }
    let (mut kl, mut ku) = (0, 0);
    for col in 0..n {
        let first = (0..col).find(|&row| a[(row, col)] != 0.0).unwrap_or(col);
        let last = (col + 1..n)
            .rev()
            .find(|&row| a[(row, col)] != 0.0)
            .unwrap_or(col);
        let (below, above) = (last - col, col - first);
        if below > kl || above > ku {
            kl = kl.max(below);
            ku = ku.max(above);
            if n * (kl + ku + 1) - (kl * (kl + 1) + ku * (ku + 1)) / 2 > n * n / 4 {
                return false;
            }
        }
    }
    true
}

/// `band_helper::is_band_upper`: whether `chol()` would take `a` as a band matrix.
fn is_band_upper(a: &Mat) -> bool {
    let n = a.nrow();
    if n < 32 {
        return false;
    }
    if [(0, n - 2), (1, n - 2), (0, n - 1), (1, n - 1)]
        .iter()
        .any(|&at| a[at] != 0.0)
    {
        return false;
    }
    let mut ku = 0;
    for col in 0..n {
        let first = (0..col).find(|&row| a[(row, col)] != 0.0).unwrap_or(col);
        if col - first > ku {
            ku = col - first;
            if n * (ku + 1) - ku * (ku + 1) / 2 > (n * n - n * (n - 1) / 2) / 4 {
                return false;
            }
        }
    }
    true
}

/// `trimat_helper::is_triu` (`upper`) or `is_tril`: whether every element below (above) the
/// diagonal is zero.
fn is_triangular(a: &Mat, upper: bool) -> bool {
    let n = a.nrow();
    n >= 2
        && (0..n).all(|col| {
            let mut off = if upper { col + 1..n } else { 0..col };
            off.all(|row| a[(row, col)] == 0.0)
        })
}

/// `sym_helper::guess_sympd(A, 16)`: the necessary conditions for a positive definite matrix
/// that `solve()` checks before it tries Cholesky.
fn guess_sympd(a: &Mat) -> bool {
    let n = a.nrow();
    if n < 16 {
        return false;
    }
    let tol = 100.0 * f64::EPSILON;
    let mut below_tol = true;
    let mut max_diag = 0.0;
    for j in 0..n {
        let d = a[(j, j)];
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        if d >= tol {
            below_tol = false;
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    if below_tol {
        return false;
    }
    for j in 0..n - 1 {
        let ajj = a[(j, j)];
        for i in j + 1..n {
            let (aij, aji) = (a[(i, j)], a[(j, i)]);
            let (aij_abs, aji_abs) = (aij.abs(), aji.abs());
            if aij_abs >= max_diag {
                return false;
            }
            let delta = (aij - aji).abs();
            if delta > tol && delta > aij_abs.max(aji_abs) * tol {
                return false;
            }
            if aij_abs + aij_abs >= a[(i, i)] + ajj {
                return false;
            }
        }
    }
    true
}

/// The `chol()` and `solve()` paths taken, counted under test so the gates can show that none
/// reached a path this port refuses.
pub(super) mod census {
    pub(in crate::diag::mixsqp) const CHOL: &str = "chol()";
    pub(in crate::diag::mixsqp) const CHOL_BAND: &str = "chol() on a band matrix";
    pub(in crate::diag::mixsqp) const SOLVE: &str = "solve()";
    pub(in crate::diag::mixsqp) const SOLVE_BAND: &str = "solve() on a band matrix";
    pub(in crate::diag::mixsqp) const SOLVE_TRIANGULAR: &str = "solve() on a triangular matrix";

    #[cfg(test)]
    thread_local! {
        static TAKEN: std::cell::RefCell<std::collections::BTreeMap<&'static str, usize>> =
            const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    }

    #[cfg(test)]
    pub(super) fn record(path: &'static str) {
        TAKEN.with(|t| *t.borrow_mut().entry(path).or_default() += 1);
    }

    #[cfg(not(test))]
    pub(super) fn record(_: &'static str) {}

    /// The counts on this thread since the last call.
    #[cfg(test)]
    pub(in crate::diag::mixsqp) fn take() -> std::collections::BTreeMap<&'static str, usize> {
        TAKEN.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

/// `chol(R, B)` as `compute_activeset_searchdir` reads it: whether `DPOTRF('U')` factors `B`.
pub(super) fn chol_succeeds(b: &Mat) -> Result<bool, Error> {
    if is_band_upper(b) {
        census::record(census::CHOL_BAND);
        return Err(unsupported("mixsqp's chol() on a band matrix"));
    }
    census::record(census::CHOL);
    let mut a = b.data().to_vec();
    susie_lapack::dpotrf_upper(b.nrow(), &mut a)
        .map(|info| info == 0)
        .map_err(|e| Error::Invalid(e.to_string()))
}

/// `solve(B, rhs)` without options for a square `B` (`glue_solve_gen_full`): LAPACK's Cholesky
/// or LU solve, and when that fails or its condition estimate is below machine epsilon, the
/// minimum-norm least-squares solution of `DGELSD`. Armadillo's band and triangular solvers,
/// which no oracle run of mixsqp has reached, are refused.
pub(super) fn solve(b: &Mat, rhs: &[f64]) -> Result<Vec<f64>, Error> {
    let n = b.nrow();
    let lapack_error = |e: susie_lapack::Error| Error::Invalid(e.to_string());
    if is_band(b) {
        census::record(census::SOLVE_BAND);
        return Err(unsupported("mixsqp's solve() on a band matrix"));
    }
    if is_triangular(b, true) || is_triangular(b, false) {
        census::record(census::SOLVE_TRIANGULAR);
        return Err(unsupported("mixsqp's solve() on a triangular matrix"));
    }
    census::record(census::SOLVE);
    let mut out = rhs.to_vec();
    let lu = |out: &mut Vec<f64>| {
        out.copy_from_slice(rhs);
        let mut a = b.data().to_vec();
        lapack::solve_square_rcond(n, &mut a, out).map_err(lapack_error)
    };
    let factored = if guess_sympd(b) {
        let mut a = b.data().to_vec();
        match lapack::solve_sympd_rcond(n, &mut a, &mut out).map_err(lapack_error)? {
            Factored::Failed => lu(&mut out)?,
            solved => solved,
        }
    } else {
        lu(&mut out)?
    };
    if let Factored::Solved { rcond } = factored
        && rcond >= f64::EPSILON
    {
        return Ok(out);
    }
    out.copy_from_slice(rhs);
    let mut a = b.data().to_vec();
    if lapack::solve_approx_svd(n, &mut a, &mut out).map_err(lapack_error)? {
        Ok(out)
    } else {
        Err(stop("solve(): solution not found"))
    }
}
