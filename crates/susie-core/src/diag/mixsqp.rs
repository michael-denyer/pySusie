//! The mixture weights `kriging_rss` fits: `mixsqp(L, log = TRUE, control = list(verbose =
//! FALSE))$x`, the maximum-likelihood weights of a mixture whose component likelihoods are the
//! columns of `L`.
//!
//! Derived from: mixsqp 0.3-54 `R/mixsqp.R` (`mixsqp`, `run.mixem.updates`), `R/misc.R`,
//! `src/mixsqp.cpp` (`mixsqp_rcpp`, `compute_grad`, `feasible_stepsize`, `activesetqp`,
//! `compute_activeset_searchdir`, `backtracking_line_search`), `src/mixem.cpp` (`mixem_rcpp`,
//! `mixem_update`), `src/objective.cpp` and `src/misc.cpp`; Armadillo 15.2.3, as RcppArmadillo
//! 15.2.3-1 ships it, for the operation order: `glue_solve_meat.hpp`, `op_chol_meat.hpp`,
//! `band_helper.hpp`, `trimat_helper.hpp`, `sym_helper.hpp`, `mul_syrk.hpp`, `mul_gemv.hpp`,
//! `mul_gemm.hpp`, `glue_times_meat.hpp`, `unwrap.hpp`, `op_accu_meat.hpp`, `op_dot_meat.hpp`
//! and `op_min_meat.hpp`.
//!
//! This is mixsqp in R's operation order: the Armadillo expressions as the oracle's build
//! evaluates them, and the BLAS and LAPACK routines it calls as the reference routines it links.
//! The oracle's `mixsqp.so` holds no fused multiply-add. With the default `tol.svd`, R hands `L`
//! to `tsvd`, a truncated SVD that irlba computes from a random start, and when the factors `U`
//! and `V` have lower rank than `L`, runs on `tcrossprod(U, V)` and the factors instead: the EM
//! steps read the product, the SQP objective and gradient read the factors. [`mixsqp_log`] takes
//! that `tsvd` call from its caller.

use susie_lapack::armadillo::{self as lapack, Factored};

use super::tsvd::LowRank;
use crate::data::messages::{Error, stop, unsupported};
use crate::mrash::arma;
use crate::rmath::blas;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, tcrossprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// mixsqp's control defaults (`mixsqp_control_default`), the ones `kriging_rss` runs with.
const CONVTOL_SQP: f64 = 1e-8;
const CONVTOL_ACTIVESET: f64 = 1e-10;
const ZERO_THRESHOLD_SOLUTION: f64 = 1e-8;
const ZERO_THRESHOLD_SEARCHDIR: f64 = 1e-14;
const SUFFDECR_LINESEARCH: f64 = 0.01;
const STEPSIZEREDUCE: f64 = 0.75;
const MINSTEPSIZE: f64 = 1e-8;
const IDENTITY_CONTRIB_INCREASE: f64 = 10.0;
const EPS: f64 = 1e-8;
const MAXITER_SQP: usize = 1000;
const NUMITER_EM: usize = 10;
/// `tol.svd`, the tolerance mixsqp hands `tsvd`.
pub(super) const TOL_SVD: f64 = 1e-6;

/// R's error when a step leaves some row of `L x` at or below zero.
const OBJECTIVE_INFINITE: &str = "Objective is -Inf";

/// One row of mixsqp's `progress` table; `None` is R's `NA`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Step {
    pub objective: f64,
    pub max_rdual: Option<f64>,
    pub nnz: usize,
    pub stepsize: Option<f64>,
    pub max_diff: Option<f64>,
    pub nqp: Option<usize>,
    pub nls: Option<usize>,
}

/// What mixsqp reports beside the weights.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mixture {
    /// The mixture weights, one per column of `L`, summing to 1.
    pub x: Vec<f64>,
    /// False when the SQP iterations ran out, where R warns.
    pub converged: bool,
    /// Columns of `L` without a positive entry, whose weight is 0, where R warns.
    pub zero_columns: bool,
    /// The EM warm-up's rows, then the SQP iterations'.
    pub progress: Vec<Step>,
}

/// Armadillo's `min()` of a vector: the smallest element, from `+Inf`, so a NaN is never picked.
fn smallest(x: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::INFINITY;
    for v in x {
        if v < best {
            best = v;
        }
    }
    best
}

/// Armadillo's `max()` of a vector, from `-Inf`.
fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for v in x {
        if v > best {
            best = v;
        }
    }
    best
}

/// Armadillo's `index_min()`: the index of the first smallest element.
fn index_min(x: &[f64]) -> usize {
    let (mut best, mut at) = (f64::INFINITY, 0);
    for (k, &v) in x.iter().enumerate() {
        if v < best {
            best = v;
            at = k;
        }
    }
    at
}

/// The likelihood matrix and weights mixsqp's objective and gradient read: `L` (`n` by `m`), the
/// factors with `L = tcrossprod(U, V)` when R kept the truncated SVD, the row weights `w`, and
/// the safeguard `e` added to every row of `L x`. With factors, the objective and gradient read
/// them instead of `L`. mixsqp's `z` is 0 here: with `log = TRUE` the rows are normalized before
/// `normalize.rows` could log a factor.
#[derive(Clone, Copy)]
struct Problem<'a> {
    l: MatRef<'a>,
    factors: Option<&'a LowRank>,
    w: &'a [f64],
    e: &'a [f64],
}

impl Problem<'_> {
    /// The problem as the EM steps and the 5-argument `compute_objective` read it: on `L`, even
    /// with factors.
    fn on_l(&self) -> Self {
        Problem {
            factors: None,
            ..*self
        }
    }

    /// `L x + e`, or `U (t(V) x) + e` with factors.
    fn rows<P: OracleProfile>(&self, x: &[f64]) -> Vec<f64> {
        let mut u = vec![0.0; self.l.nrow()];
        match self.factors {
            None => arma::gemv::<P>(self.l, x, &mut u, false),
            Some(f) => {
                let mut vx = vec![0.0; f.v.ncol()];
                arma::gemv::<P>(f.v.as_ref(), x, &mut vx, true);
                arma::gemv::<P>(f.u.as_ref(), &vx, &mut u, false);
            }
        }
        for (ui, ei) in u.iter_mut().zip(self.e) {
            *ui += ei;
        }
        u
    }

    /// `compute_objective`: `-sum(w * (z + log(L x + e)))`, a sum Armadillo takes over the
    /// expression with two accumulators.
    fn objective<P: OracleProfile>(&self, x: &[f64]) -> Result<f64, Error> {
        let u = self.rows::<P>(x);
        if smallest(u.iter().copied()) <= 0.0 {
            return Err(stop(OBJECTIVE_INFINITE));
        }
        Ok(-arma::pairwise(u.len(), |i| self.w[i] * (0.0 + u[i].ln())))
    }

    /// `compute_grad`: the gradient `g = -t(L) (w / u)` and Hessian `H = t(Z) Z` at `x`, where
    /// `u = L x + e` and `Z` is `L` with row `i` scaled by `sqrt(w[i]) / u[i]`. With factors,
    /// `g = -V (t(U) (w / u))`, `Z` scales `U` instead, and `H = V t(Z) Z t(V)`.
    fn gradient<P: OracleProfile>(&self, x: &[f64], g: &mut [f64], h: &mut Mat, z: &mut Mat) {
        let (n, m) = (self.l.nrow(), self.l.ncol());
        let u = self.rows::<P>(x);
        let scaled = match self.factors {
            None => {
                // `-trans(L)` is materialized and multiplied with alpha -1: Armadillo's own
                // product when it is square with at most four rows, else DGEMV, whose sums are
                // those of DGEMV 'T' on `L` with the vector negated.
                if n == m && n <= 4 {
                    let ratio: Vec<f64> = self.w.iter().zip(&u).map(|(w, u)| w / u).collect();
                    arma::gemv::<P>(self.l, &ratio, g, true);
                    for v in g.iter_mut() {
                        *v = -*v;
                    }
                } else {
                    let ratio: Vec<f64> = self.w.iter().zip(&u).map(|(w, u)| -(w / u)).collect();
                    blas::dgemv_t::<P>(self.l, &ratio, g, 1);
                }
                self.l
            }
            Some(f) => {
                let ratio: Vec<f64> = self.w.iter().zip(&u).map(|(w, u)| w / u).collect();
                let mut t = vec![0.0; f.u.ncol()];
                arma::gemv::<P>(f.u.as_ref(), &ratio, &mut t, true);
                // `-V` reaches DGEMV 'N' as alpha -1, which scales the vector before the products.
                // `V` has more rows than columns, so never Armadillo's own small product.
                let t: Vec<f64> = t.iter().map(|v| -v).collect();
                let threads = blas::threads_for(m * t.len(), blas::max_threads());
                blas::dgemv_n::<P>(f.v.as_ref(), &t, g, threads);
                f.u.as_ref()
            }
        };
        z.data_mut().copy_from_slice(scaled.data());
        let scale: Vec<f64> = self.w.iter().zip(&u).map(|(w, u)| w.sqrt() / u).collect();
        for j in 0..z.ncol() {
            for (v, s) in z.col_mut(j).iter_mut().zip(&scale) {
                *v *= s;
            }
        }
        match self.factors {
            None => cross_product::<P>(z.as_ref(), h),
            Some(f) => *h = sandwich::<P>(f.v.as_ref(), z.as_ref()),
        }
    }
}

/// `V * (trans(Z) * Z) * trans(V)`. Armadillo forms `trans(Z) * Z` through `syrk`, then, since
/// both orders store an `m` by `k` intermediate, multiplies `V` by it first: DGEMM 'N', 'N', then
/// DGEMM 'N', 'T' with `V`. Neither factor is square, so neither is Armadillo's own small product.
fn sandwich<P: OracleProfile>(v: MatRef<'_>, z: MatRef<'_>) -> Mat {
    let k = z.ncol();
    let mut s = Mat::zeros(k, k);
    cross_product::<P>(z, &mut s);
    let threads = blas::threads_for(v.nrow() * k, blas::max_threads());
    let vs = blas::dgemm_nn::<P>(v, s.as_ref(), threads);
    blas::dgemm_nt::<P>(vs.as_ref(), v, threads)
}

/// `trans(Z) * Z`, which Armadillo hands to `syrk`: its own outer product for a vector, its own
/// dots for at most 48 elements, else DSYRK on the upper triangle, copied to the lower.
fn cross_product<P: OracleProfile>(z: MatRef<'_>, h: &mut Mat) {
    let (n, m) = (z.nrow(), z.ncol());
    if m == 1 {
        h[(0, 0)] = arma::dot::<P>(z.col(0), z.col(0));
    } else if n == 1 {
        let row = z.data();
        for a in 0..m {
            for b in a..m {
                let v = row[a] * row[b];
                h[(a, b)] = v;
                h[(b, a)] = v;
            }
        }
    } else if n * m <= 48 {
        for a in 0..m {
            for b in a..m {
                let v = arma::dot::<P>(z.col(a), z.col(b));
                h[(a, b)] = v;
                h[(b, a)] = v;
            }
        }
    } else {
        *h = blas::dsyrk_ut::<P>(z, 1);
        for b in 1..m {
            for a in 0..b {
                h[(b, a)] = h[(a, b)];
            }
        }
    }
}

/// `mixem_update`: one EM step on `x`, with `p` the scratch copy of `L`.
fn em_update<P: OracleProfile>(l: MatRef<'_>, w: &[f64], x: &mut [f64], p: &mut Mat) {
    const E: f64 = 1e-15;
    let m = l.ncol();
    p.data_mut().copy_from_slice(l.data());
    for (j, &xj) in x.iter().enumerate() {
        let s = xj + E;
        for v in p.col_mut(j) {
            *v *= s;
        }
    }
    // `max(P, 1)` and `sum(P, 1)` take the first column, then fold in the others in order.
    let mut b = p.col(0).to_vec();
    for j in 1..m {
        for (bi, &v) in b.iter_mut().zip(p.col(j)) {
            if v > *bi {
                *bi = v;
            }
        }
    }
    for j in 0..m {
        for (v, bi) in p.col_mut(j).iter_mut().zip(&b) {
            *v = *v / bi + E;
        }
    }
    b.copy_from_slice(p.col(0));
    for j in 1..m {
        for (bi, &v) in b.iter_mut().zip(p.col(j)) {
            *bi += v;
        }
    }
    for j in 0..m {
        for (v, bi) in p.col_mut(j).iter_mut().zip(&b) {
            *v /= bi;
        }
    }
    arma::gemv::<P>(p.as_ref(), w, x, true);
}

/// `feasible_stepsize`: the largest step in [0, 1] along `p` that keeps `x >= 0`, and the
/// coordinate that bounds it, which is set whenever some `p` is negative.
fn feasible_stepsize(x: &[f64], p: &[f64]) -> (Option<usize>, f64) {
    let negative: Vec<usize> = (0..p.len()).filter(|&k| p[k] < 0.0).collect();
    if negative.is_empty() {
        return (None, 1.0);
    }
    let t: Vec<f64> = negative.iter().map(|&k| -x[k] / p[k]).collect();
    let j = index_min(&t);
    (Some(negative[j]), if t[j] < 1.0 { t[j] } else { 1.0 })
}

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
mod census {
    pub(super) const CHOL: &str = "chol()";
    pub(super) const CHOL_BAND: &str = "chol() on a band matrix";
    pub(super) const SOLVE: &str = "solve()";
    pub(super) const SOLVE_BAND: &str = "solve() on a band matrix";
    pub(super) const SOLVE_TRIANGULAR: &str = "solve() on a triangular matrix";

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
    pub(super) fn take() -> std::collections::BTreeMap<&'static str, usize> {
        TAKEN.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

/// `chol(R, B)` as `compute_activeset_searchdir` reads it: whether `DPOTRF('U')` factors `B`.
fn chol_succeeds(b: &Mat) -> Result<bool, Error> {
    if is_band_upper(b) {
        census::record(census::CHOL_BAND);
        return Err(unsupported("mixsqp's chol() on a band matrix"));
    }
    census::record(census::CHOL);
    let mut a = b.data().to_vec();
    lapack::chol_upper_succeeds(b.nrow(), &mut a).map_err(|e| Error::Invalid(e.to_string()))
}

/// `solve(B, rhs)` without options for a square `B` (`glue_solve_gen_full`): LAPACK's Cholesky
/// or LU solve, and when that fails or its condition estimate is below machine epsilon, the
/// minimum-norm least-squares solution of `DGELSD`. Armadillo's band and triangular solvers,
/// which no oracle run of mixsqp has reached, are refused.
fn solve(b: &Mat, rhs: &[f64]) -> Result<Vec<f64>, Error> {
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

/// `compute_activeset_searchdir`: `solve(H + a I, -y)`, where `a` grows from 0 until the
/// modified Hessian is positive definite (Nocedal and Wright, algorithm 3.3).
fn searchdir(h: &Mat, y: &[f64]) -> Result<Vec<f64>, Error> {
    const A0: f64 = 1e-15;
    const AMAX: f64 = 1e15;
    let n = y.len();
    let dmin = smallest((0..n).map(|k| h[(k, k)]));
    let mut a = if dmin > A0 { 0.0 } else { A0 - dmin };
    let mut b = Mat::zeros(n, n);
    loop {
        for col in 0..n {
            for row in 0..n {
                let identity = if row == col { 1.0 } else { 0.0 };
                b[(row, col)] = h[(row, col)] + identity * a;
            }
        }
        if a * IDENTITY_CONTRIB_INCREASE > AMAX || chol_succeeds(&b)? {
            break;
        }
        a = if a <= 0.0 {
            A0
        } else {
            a * IDENTITY_CONTRIB_INCREASE
        };
    }
    let rhs: Vec<f64> = y.iter().map(|v| -v).collect();
    solve(&b, &rhs)
}

/// `activesetqp`: the active-set method for the quadratic subproblem (Nocedal and Wright,
/// p. 472), starting from `y`, which it overwrites with the solution. Returns the iterations
/// taken, counting the one that stops.
fn activeset_qp<P: OracleProfile>(
    h: &Mat,
    g: &[f64],
    y: &mut [f64],
    maxiter: usize,
) -> Result<usize, Error> {
    let m = g.len();
    // The coordinates outside the working set; the others are held at zero.
    let mut free: Vec<bool> = y.iter().map(|&v| v > 0.0).collect();
    let mut iter = 0;
    while iter < maxiter {
        let inside: Vec<usize> = (0..m).filter(|&k| free[k]).collect();
        let held: Vec<usize> = (0..m).filter(|&k| !free[k]).collect();
        for &k in &held {
            y[k] = 0.0;
        }
        let s = inside.len();
        let mut hs = Mat::zeros(s, s);
        for (b, &jb) in inside.iter().enumerate() {
            for (a, &ja) in inside.iter().enumerate() {
                hs[(a, b)] = h[(ja, jb)];
            }
        }
        let ys: Vec<f64> = inside.iter().map(|&k| y[k]).collect();
        let mut hy = vec![0.0; s];
        arma::gemv::<P>(hs.as_ref(), &ys, &mut hy, false);
        let bs: Vec<f64> = inside.iter().zip(&hy).map(|(&k, v)| g[k] + v).collect();
        let ps = searchdir(&hs, &bs)?;
        let mut p = vec![0.0; m];
        for (&k, &v) in inside.iter().zip(&ps) {
            p[k] = v;
        }
        if largest(p.iter().map(|v| v.abs())) <= ZERO_THRESHOLD_SEARCHDIR {
            // The multipliers of the held coordinates decide whether this is the solution.
            let mut hy = vec![0.0; m];
            arma::gemv::<P>(h.as_ref(), y, &mut hy, false);
            let held_b: Vec<f64> = held.iter().map(|&k| g[k] + hy[k]).collect();
            if held.is_empty() || smallest(held_b.iter().copied()) >= -CONVTOL_ACTIVESET {
                return Ok(iter + 1);
            }
            free[held[index_min(&held_b)]] = true;
        } else {
            let (blocking, a) = feasible_stepsize(y, &p);
            for (yk, pk) in y.iter_mut().zip(&p) {
                *yk += a * pk;
                if *yk < 0.0 {
                    *yk = 0.0;
                }
            }
            if let Some(k) = blocking
                && a < 1.0
                && s > 1
            {
                free[k] = false;
                y[k] = 0.0;
            }
        }
        iter += 1;
    }
    Ok(iter)
}

/// `backtracking_line_search` from `x` toward `y` (Nocedal and Wright, p. 37): the objectives
/// computed, the step taken and the accepted point.
fn line_search<P: OracleProfile>(
    f: f64,
    problem: &Problem<'_>,
    g: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<(usize, f64, Vec<f64>), Error> {
    let p: Vec<f64> = y.iter().zip(x).map(|(y, x)| y - x).collect();
    let (_, afeas) = feasible_stepsize(x, &p);
    let blend = |a: f64| -> Vec<f64> {
        y.iter()
            .zip(x)
            .map(|(y, x)| a * y + (1.0 - a) * x)
            .collect()
    };
    if afeas <= MINSTEPSIZE {
        return Ok((0, afeas, blend(afeas)));
    }
    let slope = arma::pairwise(x.len(), |i| (y[i] - x[i]) * (g[i] + 1.0));
    let mut a = if 1.0 < afeas { 1.0 } else { afeas };
    let mut nls = 0;
    loop {
        let xnew = blend(a);
        let fnew = problem.objective::<P>(&xnew)?;
        nls += 1;
        if smallest(xnew.iter().copied()) >= 0.0
            && fnew + arma::accumulate(&xnew)
                <= f + arma::accumulate(x) + SUFFDECR_LINESEARCH * a * slope
        {
            return Ok((nls, a, xnew));
        }
        if a * STEPSIZEREDUCE < MINSTEPSIZE {
            let xnew = blend(MINSTEPSIZE);
            return Ok(if smallest(xnew.iter().copied()) < 0.0 {
                (nls, 0.0, x.to_vec())
            } else {
                (nls, MINSTEPSIZE, xnew)
            });
        }
        a *= STEPSIZEREDUCE;
    }
}

/// The largest absolute change between two weight vectors.
fn max_diff(new: &[f64], old: &[f64]) -> f64 {
    largest(new.iter().zip(old).map(|(a, b)| (a - b).abs()))
}

/// R's `NA` for the SQP columns mixsqp leaves at -1.
fn na_if_negative(v: f64) -> Option<f64> {
    if v < 0.0 { None } else { Some(v) }
}

/// `mixem_rcpp`: `numiter` EM steps from `x`, as `run.mixem.updates` reports them. Its objective
/// reads `L` even when the SQP iterations read the factors.
fn em<P: OracleProfile>(
    problem: &Problem<'_>,
    x: &mut [f64],
    numiter: usize,
    progress: &mut Vec<Step>,
) -> Result<(), Error> {
    let problem = problem.on_l();
    let mut p = Mat::zeros(problem.l.nrow(), problem.l.ncol());
    for _ in 0..numiter {
        let old = x.to_vec();
        em_update::<P>(problem.l, problem.w, x, &mut p);
        progress.push(Step {
            objective: problem.objective::<P>(x)?,
            max_rdual: None,
            nnz: x.iter().filter(|&&v| v > ZERO_THRESHOLD_SOLUTION).count(),
            stepsize: Some(1.0),
            max_diff: Some(max_diff(x, &old)),
            nqp: None,
            nls: None,
        });
    }
    Ok(())
}

/// `mixsqp_rcpp` on the full matrix with `runem = TRUE`: SQP steps until the largest dual
/// residual is within the tolerance. True when it converged.
fn sqp<P: OracleProfile>(
    problem: &Problem<'_>,
    x: &mut Vec<f64>,
    maxiter: usize,
    maxiter_activeset: usize,
    progress: &mut Vec<Step>,
) -> Result<bool, Error> {
    let (n, m) = (problem.l.nrow(), problem.l.ncol());
    let mut p = Mat::zeros(n, m);
    let mut z = Mat::zeros(n, problem.factors.map_or(m, |f| f.u.ncol()));
    let mut g = vec![0.0; m];
    let mut h = Mat::zeros(m, m);
    for _ in 0..maxiter {
        let old = x.clone();
        em_update::<P>(problem.l, problem.w, x, &mut p);
        let nonzero: Vec<usize> = (0..m).filter(|&k| x[k] > ZERO_THRESHOLD_SOLUTION).collect();
        for v in x.iter_mut() {
            if *v <= ZERO_THRESHOLD_SOLUTION {
                *v = 0.0;
            }
        }
        let objective = problem.objective::<P>(x)?;
        problem.gradient::<P>(x, &mut g, &mut h, &mut z);
        let gmin = 1.0 + smallest(nonzero.iter().map(|&k| g[k]));
        let mut step = Step {
            objective,
            max_rdual: Some(-gmin),
            nnz: x.iter().filter(|&&v| v > 0.0).count(),
            stepsize: None,
            max_diff: None,
            nqp: None,
            nls: None,
        };
        if gmin >= -CONVTOL_SQP {
            progress.push(step);
            return Ok(true);
        }
        let mut hx = vec![0.0; m];
        arma::gemv::<P>(h.as_ref(), x, &mut hx, false);
        let ghat: Vec<f64> = g.iter().zip(&hx).map(|(g, v)| g - v + 1.0).collect();
        let mut y = x.clone();
        let nqp = activeset_qp::<P>(&h, &ghat, &mut y, maxiter_activeset)?;
        let (nls, stepsize, xnew) = line_search::<P>(objective, problem, &g, x, &y)?;
        step.stepsize = na_if_negative(stepsize);
        step.max_diff = na_if_negative(max_diff(&xnew, &old));
        step.nqp = Some(nqp);
        step.nls = Some(nls);
        progress.push(step);
        *x = xnew;
    }
    Ok(false)
}

/// mixsqp's problem after the checks and preparation of `mixsqp()`.
enum Prepared {
    /// At most one column has a positive entry; R returns its indicator without optimizing.
    Trivial(Vec<f64>),
    Problem {
        /// `L` without its all-zero columns.
        l: Mat,
        w: Vec<f64>,
        x0: Vec<f64>,
        /// The columns of the original `L` that `l` keeps.
        nonzero: Vec<usize>,
        maxiter_activeset: usize,
    },
}

/// `mixsqp()`'s handling of its inputs for `log = TRUE` and the default `w`, `x0` and controls,
/// up to the call of the compiled code.
fn prepare<P: OracleProfile>(loglik: &[f64], n: usize, m: usize) -> Result<Prepared, Error> {
    assert_eq!(loglik.len(), n * m);
    let rowmax: Vec<f64> = (0..n)
        .map(|i| largest((0..m).map(|j| loglik[i + j * n])))
        .collect();
    let full = Mat::from_vec(
        n,
        m,
        loglik
            .iter()
            .enumerate()
            .map(|(k, v)| (v - rowmax[k % n]).exp())
            .collect(),
    )
    .expect("n by m");
    if n == 0 || m == 0 || full.data().iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(stop(
            "Input argument \"L\" should be a numeric matrix with >= 2 columns, >= 1 rows, all \
             its entries should be non-negative, finite and not NA, and some entries should be \
             positive",
        ));
    }
    let nonzero: Vec<usize> = (0..m)
        .filter(|&j| largest(full.col(j).iter().copied()) > 0.0)
        .collect();
    if m == 1 || nonzero.len() <= 1 {
        let mut x = vec![0.0; m];
        for &j in &nonzero {
            x[j] = 1.0;
        }
        return Ok(Prepared::Trivial(x));
    }
    let w = vec![1.0 / reduce::sum::<P>(&vec![1.0; n], false); n];
    let mut x0 = vec![1.0 / reduce::sum::<P>(&vec![1.0; m], false); m];
    let l = if nonzero.len() < m {
        x0 = nonzero.iter().map(|&j| x0[j]).collect();
        let total = reduce::sum::<P>(&x0, false);
        for v in &mut x0 {
            *v /= total;
        }
        full.columns(&nonzero)
    } else {
        full
    };
    Ok(Prepared::Problem {
        l,
        w,
        x0,
        nonzero,
        maxiter_activeset: 20.min(m + 1),
    })
}

/// `mixsqp()`'s truncated SVD of the prepared `L`: R calls `tsvd` only when `L` keeps more than
/// four columns, and keeps the factors only when they have lower rank than `L`, which it then
/// replaces by `tcrossprod(U, V)`.
fn factor<P: OracleProfile>(
    l: Mat,
    tsvd: impl FnOnce(MatRef<'_>) -> Result<Option<LowRank>, Error>,
) -> Result<(Mat, Option<LowRank>), Error> {
    let factors = if l.ncol() > 4 {
        tsvd(l.as_ref())?.filter(|f| f.u.ncol() < l.ncol())
    } else {
        None
    };
    Ok(match factors {
        Some(f) => {
            let product = tcrossprod::<P>(
                Operand::Matrix(f.u.as_ref()),
                Operand::Matrix(f.v.as_ref()),
                blas::threads_for(l.nrow() * l.ncol(), blas::max_threads()),
            )
            .expect("U and V have the same number of columns");
            (product, Some(f))
        }
        None => (l, None),
    })
}

/// `eps - min(0, min(L))` for every row: the safeguard on `L x`, raised by any negative entry of
/// `L`, which `tcrossprod(U, V)` can hold.
fn safeguard(l: &Mat) -> Vec<f64> {
    let lmin = smallest(l.data().iter().copied());
    vec![EPS - if 0.0 < lmin { 0.0 } else { lmin }; l.nrow()]
}

/// `mixsqp(L, log = TRUE, control = list(verbose = FALSE))` for an `n` by `m` matrix of
/// log-likelihoods, column-major, with equal weights on the rows and a uniform start.
///
/// `tsvd` is mixsqp's `tsvd(L, 1e-6)` on the prepared `L`, which R calls only when `L` keeps
/// more than four columns, so a caller that draws from R's stream there draws only when R does.
/// `Ok(None)` is R's `NULL`, and keeps mixsqp on `L` itself, as `tol.svd = 0` does.
pub(super) fn mixsqp_log<P: OracleProfile>(
    loglik: &[f64],
    n: usize,
    m: usize,
    tsvd: impl FnOnce(MatRef<'_>) -> Result<Option<LowRank>, Error>,
) -> Result<Mixture, Error> {
    let (l, w, mut x, nonzero, maxiter_activeset) = match prepare::<P>(loglik, n, m)? {
        Prepared::Trivial(x) => {
            return Ok(Mixture {
                x,
                converged: true,
                zero_columns: true,
                progress: Vec::new(),
            });
        }
        Prepared::Problem {
            l,
            w,
            x0,
            nonzero,
            maxiter_activeset,
        } => (l, w, x0, nonzero, maxiter_activeset),
    };
    let (l, factors) = factor::<P>(l, tsvd)?;
    let e = safeguard(&l);
    let problem = Problem {
        l: l.as_ref(),
        factors: factors.as_ref(),
        w: &w,
        e: &e,
    };
    let mut progress = Vec::new();
    em::<P>(&problem, &mut x, NUMITER_EM, &mut progress)?;
    let converged = sqp::<P>(
        &problem,
        &mut x,
        MAXITER_SQP,
        maxiter_activeset,
        &mut progress,
    )?;
    let total = reduce::sum::<P>(&x, false);
    let mut out = vec![0.0; m];
    for (&j, v) in nonzero.iter().zip(&x) {
        out[j] = v / total;
    }
    Ok(Mixture {
        x: out,
        converged,
        zero_columns: nonzero.len() < m,
        progress,
    })
}

#[cfg(test)]
mod tests;
