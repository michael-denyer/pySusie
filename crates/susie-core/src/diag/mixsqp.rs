//! The mixture weights `kriging_rss` fits: `mixsqp(L, log = TRUE, control = list(verbose =
//! FALSE))$x`, the maximum-likelihood weights of a mixture whose component likelihoods are the
//! columns of `L`.
//!
//! Derived from: mixsqp 0.3-54 `R/mixsqp.R` (`mixsqp`), `src/mixsqp.cpp` (`mixsqp_rcpp`,
//! `compute_grad`, `activesetqp`, `compute_activeset_searchdir`, `backtracking_line_search`),
//! `src/mixem.cpp` (`mixem_update`) and `src/objective.cpp` (`compute_objective`).
//!
//! This is the one tier C kernel. mixsqp replaces `L` with a truncated SVD when `L` has more
//! than four columns and is numerically low-rank, and computes that SVD with irlba from a random
//! start. The port always works on `L` itself, so its weights agree with R's to the optimiser's
//! tolerance and not bit for bit, and it leaves R's random stream alone. Armadillo's operation
//! order is not reproduced either.

use crate::rmath::lapack::eigen_symmetric;
use crate::rmath::mat::Mat;

/// `A x`.
fn mat_times(a: &Mat, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrow()];
    for (j, &xj) in x.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(a.col(j)) {
            *o += v * xj;
        }
    }
    out
}

/// `A' x`.
fn mat_t_times(a: &Mat, x: &[f64]) -> Vec<f64> {
    (0..a.ncol()).map(|j| dot(a.col(j), x)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

fn total(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in x {
        s += v;
    }
    s
}

fn smallest(x: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &v in x {
        if v < m {
            m = v;
        }
    }
    m
}

/// The index of the first smallest value.
fn index_min(x: &[f64]) -> usize {
    let mut at = 0;
    for (k, &v) in x.iter().enumerate() {
        if v < x[at] {
            at = k;
        }
    }
    at
}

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

/// What mixsqp reports beside the weights.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mixture {
    /// The mixture weights, one per column of `L`, summing to 1.
    pub x: Vec<f64>,
    /// False when the SQP iterations ran out, where R warns.
    pub converged: bool,
    /// Columns of `L` without a positive entry, whose weight is 0, where R warns.
    pub zero_columns: bool,
}

/// R's error when a step leaves some row of `L x` at or below zero.
const OBJECTIVE_INFINITE: &str = "Objective is -Inf";

/// `compute_objective`: `-sum(w * log(L x + eps))`, with mixsqp's `z` equal to 0.
fn objective(l: &Mat, w: &[f64], x: &[f64]) -> Result<f64, String> {
    let u = mat_times(l, x);
    let mut f = 0.0;
    for (ui, wi) in u.iter().zip(w) {
        let ui = ui + EPS;
        if ui <= 0.0 {
            return Err(OBJECTIVE_INFINITE.into());
        }
        f -= wi * ui.ln();
    }
    Ok(f)
}

/// `mixem_update`: one EM step on the weights, reusing `scratch` (same shape as `l`).
fn em_update(l: &Mat, w: &[f64], x: &mut [f64], scratch: &mut Mat) {
    const E: f64 = 1e-15;
    let (nrow, ncol) = (l.nrow(), l.ncol());
    scratch.data_mut().copy_from_slice(l.data());
    for (j, xj) in x.iter().enumerate() {
        for v in scratch.col_mut(j) {
            *v *= xj + E;
        }
    }
    for i in 0..nrow {
        let mut max = f64::NEG_INFINITY;
        for j in 0..ncol {
            max = max.max(scratch[(i, j)]);
        }
        let mut sum = 0.0;
        for j in 0..ncol {
            let v = scratch[(i, j)] / max + E;
            scratch[(i, j)] = v;
            sum += v;
        }
        for j in 0..ncol {
            scratch[(i, j)] /= sum;
        }
    }
    x.copy_from_slice(&mat_t_times(scratch, w));
}

/// `compute_grad`: the gradient and Hessian of the objective at `x`, reusing `scratch`.
fn gradient(l: &Mat, w: &[f64], x: &[f64], scratch: &mut Mat) -> (Vec<f64>, Mat) {
    let u: Vec<f64> = mat_times(l, x).iter().map(|v| v + EPS).collect();
    let ratio: Vec<f64> = w.iter().zip(&u).map(|(w, u)| w / u).collect();
    let g: Vec<f64> = mat_t_times(l, &ratio).iter().map(|v| -v).collect();
    let (nrow, m) = (l.nrow(), l.ncol());
    scratch.data_mut().copy_from_slice(l.data());
    for i in 0..nrow {
        let scale = w[i].sqrt() / u[i];
        for j in 0..m {
            scratch[(i, j)] *= scale;
        }
    }
    let mut h = Mat::zeros(m, m);
    for a in 0..m {
        for b in a..m {
            let v = dot(scratch.col(a), scratch.col(b));
            h[(a, b)] = v;
            h[(b, a)] = v;
        }
    }
    (g, h)
}

/// `feasible_stepsize`: the largest step in [0, 1] along `p` that keeps `x >= 0`, and the
/// coordinate that bounds it, which is set whenever some `p` is negative.
fn feasible_stepsize(x: &[f64], p: &[f64]) -> (Option<usize>, f64) {
    let mut best: Option<(usize, f64)> = None;
    for (k, (&xk, &pk)) in x.iter().zip(p).enumerate() {
        if pk < 0.0 {
            let t = -xk / pk;
            if best.is_none_or(|(_, b)| t < b) {
                best = Some((k, t));
            }
        }
    }
    match best {
        Some((k, t)) => (Some(k), if t < 1.0 { t } else { 1.0 }),
        None => (None, 1.0),
    }
}

/// The upper Cholesky factor of a symmetric matrix, or `None` when it is not positive definite.
fn cholesky(b: &Mat) -> Option<Mat> {
    let n = b.nrow();
    let mut r = Mat::zeros(n, n);
    for j in 0..n {
        let mut d = b[(j, j)];
        for k in 0..j {
            d -= r[(k, j)] * r[(k, j)];
        }
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        r[(j, j)] = d;
        for c in j + 1..n {
            let mut v = b[(j, c)];
            for k in 0..j {
                v -= r[(k, j)] * r[(k, c)];
            }
            r[(j, c)] = v / d;
        }
    }
    Some(r)
}

/// `solve(B, rhs)` from the Cholesky factor `R` of `B = R'R`.
fn cholesky_solve(r: &Mat, rhs: &[f64]) -> Vec<f64> {
    let n = r.nrow();
    let mut y = rhs.to_vec();
    for i in 0..n {
        for k in 0..i {
            y[i] -= r[(k, i)] * y[k];
        }
        y[i] /= r[(i, i)];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= r[(i, k)] * y[k];
        }
        y[i] /= r[(i, i)];
    }
    y
}

/// LU factorization with partial pivoting (`P B = L U`), storing `L` (unit diagonal) strictly
/// below the diagonal and `U` on and above the diagonal of `lu`.
struct LuFactor {
    lu: Mat,
    pivots: Vec<usize>,
}

/// Factors `b` once in `O(n^3)` time; returns `None` when `b` is singular or holds a NaN pivot.
fn lu_factor(b: &Mat) -> Option<LuFactor> {
    let n = b.nrow();
    let mut a = b.clone();
    let mut pivots = Vec::with_capacity(n);
    for c in 0..n {
        let mut pivot = c;
        for i in c + 1..n {
            if a[(i, c)].abs() > a[(pivot, c)].abs() {
                pivot = i;
            }
        }
        if a[(pivot, c)] == 0.0 || a[(pivot, c)].is_nan() {
            return None;
        }
        pivots.push(pivot);
        if pivot != c {
            for j in 0..n {
                a.data_mut().swap(c + j * n, pivot + j * n);
            }
        }
        let diag = a[(c, c)];
        for i in c + 1..n {
            let f = a[(i, c)] / diag;
            a[(i, c)] = f;
            for j in c + 1..n {
                let v = a[(c, j)];
                a[(i, j)] -= f * v;
            }
        }
    }
    Some(LuFactor { lu: a, pivots })
}

/// `solve(B, rhs)` in `O(n^2)` time from a precomputed [`LuFactor`].
fn lu_solve_factored(factor: &LuFactor, rhs: &[f64]) -> Vec<f64> {
    let n = factor.lu.nrow();
    let mut y = rhs.to_vec();
    for (c, &pivot) in factor.pivots.iter().enumerate() {
        if pivot != c {
            y.swap(c, pivot);
        }
    }
    for i in 0..n {
        for k in 0..i {
            y[i] -= factor.lu[(i, k)] * y[k];
        }
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= factor.lu[(i, k)] * y[k];
        }
        y[i] /= factor.lu[(i, i)];
    }
    y
}

/// The 1-norm of a square matrix: its largest absolute column sum.
fn norm1(a: &Mat) -> f64 {
    let mut largest = 0.0f64;
    for j in 0..a.ncol() {
        let mut sum = 0.0;
        for v in a.col(j) {
            sum += v.abs();
        }
        largest = largest.max(sum);
    }
    largest
}

/// A precomputed factorization of `B` for `O(n^2)` right-hand-side solves.
enum Factor<'a> {
    Cholesky(&'a Mat),
    Lu(LuFactor),
}

impl Factor<'_> {
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        match self {
            Factor::Cholesky(r) => cholesky_solve(r, rhs),
            Factor::Lu(lu) => lu_solve_factored(lu, rhs),
        }
    }
}

/// Armadillo's `solve(B, rhs)` for a symmetric `B`, as far as the result depends on more than
/// rounding. Armadillo factors `B` (by Cholesky when it looks positive definite, else by LU),
/// takes LAPACK's estimate of the reciprocal 1-norm condition number, and when that is below
/// machine epsilon replaces the solution with the minimum-norm least-squares one from an SVD
/// that drops singular values below `n * eps` times the largest. The stopping rule of mixsqp
/// looks only at the non-zero weights, so on an ill-conditioned problem which of the two
/// solutions the search direction takes decides which weights survive.
///
/// Here the condition number is computed from the inverse instead of estimated, and the SVD is
/// `eigen()`'s decomposition, whose absolute eigenvalues are a symmetric matrix's singular
/// values.
fn arma_solve(b: &Mat, rhs: &[f64], cholesky_factor: Option<&Mat>) -> Result<Vec<f64>, String> {
    let n = b.nrow();
    let factor = match cholesky_factor {
        Some(r) => Some(Factor::Cholesky(r)),
        None => lu_factor(b).map(Factor::Lu),
    };
    if let Some(factor) = factor {
        // The 1-norm of the inverse, one column at a time, reusing the single O(n^3) factor.
        let mut inverse_norm = 0.0f64;
        let mut unit = vec![0.0; n];
        for j in 0..n {
            unit[j] = 1.0;
            let column = factor.solve(&unit);
            let mut sum = 0.0;
            for v in &column {
                sum += v.abs();
            }
            inverse_norm = inverse_norm.max(sum);
            unit[j] = 0.0;
        }
        let rcond = 1.0 / (norm1(b) * inverse_norm);
        if rcond >= f64::EPSILON {
            return Ok(factor.solve(rhs));
        }
    }
    let Ok(eigen) = eigen_symmetric(b.as_ref()) else {
        return Err("solve(): solution not found".into());
    };
    let mut largest = 0.0f64;
    for value in &eigen.values {
        largest = largest.max(value.abs());
    }
    let cutoff = n as f64 * f64::EPSILON * largest;
    let vectors = eigen.vectors.as_ref();
    let mut x = vec![0.0; n];
    for (k, &value) in eigen.values.iter().enumerate() {
        if value.abs() <= cutoff {
            continue;
        }
        let column = vectors.col(k);
        let coefficient = dot(column, rhs) / value;
        for (xi, vi) in x.iter_mut().zip(column) {
            *xi += coefficient * vi;
        }
    }
    Ok(x)
}

/// `compute_activeset_searchdir`: `solve(H + a I, -y)`, where `a` grows from 0 until the
/// modified Hessian is positive definite (Nocedal and Wright, algorithm 3.3).
fn searchdir(h: &Mat, y: &[f64]) -> Result<Vec<f64>, String> {
    const A0: f64 = 1e-15;
    const AMAX: f64 = 1e15;
    let n = y.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut smallest_diag = f64::INFINITY;
    for k in 0..n {
        smallest_diag = smallest_diag.min(h[(k, k)]);
    }
    let mut a = if smallest_diag > A0 {
        0.0
    } else {
        A0 - smallest_diag
    };
    let rhs: Vec<f64> = y.iter().map(|v| -v).collect();
    loop {
        let mut b = h.clone();
        for k in 0..n {
            b[(k, k)] += a;
        }
        if a * IDENTITY_CONTRIB_INCREASE > AMAX {
            return arma_solve(&b, &rhs, None);
        }
        if let Some(r) = cholesky(&b) {
            return arma_solve(&b, &rhs, Some(&r));
        }
        a = if a <= 0.0 {
            A0
        } else {
            a * IDENTITY_CONTRIB_INCREASE
        };
    }
}

/// `activesetqp`: the active-set method for the quadratic subproblem (Nocedal and Wright,
/// p. 472), starting from `y`, which it overwrites with the solution.
fn activeset_qp(h: &Mat, g: &[f64], y: &mut [f64], maxiter: usize) -> Result<(), String> {
    let m = g.len();
    // The coordinates outside the working set; the others are held at zero.
    let mut free: Vec<bool> = y.iter().map(|&v| v > 0.0).collect();
    for _ in 0..maxiter {
        let inside: Vec<usize> = (0..m).filter(|&k| free[k]).collect();
        let held: Vec<usize> = (0..m).filter(|&k| !free[k]).collect();
        for &k in &held {
            y[k] = 0.0;
        }
        let mut hs = Mat::zeros(inside.len(), inside.len());
        for (b, &jb) in inside.iter().enumerate() {
            for (a, &ja) in inside.iter().enumerate() {
                hs[(a, b)] = h[(ja, jb)];
            }
        }
        let ys: Vec<f64> = inside.iter().map(|&k| y[k]).collect();
        let hy = mat_times(&hs, &ys);
        let bs: Vec<f64> = inside.iter().zip(&hy).map(|(&k, v)| g[k] + v).collect();
        let ps = searchdir(&hs, &bs)?;
        let mut p = vec![0.0; m];
        for (&k, &v) in inside.iter().zip(&ps) {
            p[k] = v;
        }
        let mut norm = 0.0f64;
        for v in &p {
            norm = norm.max(v.abs());
        }
        if norm <= ZERO_THRESHOLD_SEARCHDIR {
            // The multipliers of the held coordinates decide whether this is the solution.
            let hy = mat_times(h, y);
            let b: Vec<f64> = g.iter().zip(&hy).map(|(g, v)| g + v).collect();
            let held_b: Vec<f64> = held.iter().map(|&k| b[k]).collect();
            if held.is_empty() || smallest(&held_b) >= -CONVTOL_ACTIVESET {
                break;
            }
            free[held[index_min(&held_b)]] = true;
        } else {
            let (blocking, a) = feasible_stepsize(y, &p);
            let add = blocking.is_some() && a < 1.0 && inside.len() > 1;
            for (yk, pk) in y.iter_mut().zip(&p) {
                *yk += a * pk;
                if *yk < 0.0 {
                    *yk = 0.0;
                }
            }
            if let (true, Some(k)) = (add, blocking) {
                free[k] = false;
                y[k] = 0.0;
            }
        }
    }
    Ok(())
}

/// `backtracking_line_search` from `x` toward `y` (Nocedal and Wright, p. 37): the accepted
/// point.
fn line_search(
    f: f64,
    l: &Mat,
    w: &[f64],
    g: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<Vec<f64>, String> {
    let p: Vec<f64> = y.iter().zip(x).map(|(y, x)| y - x).collect();
    let (_, afeas) = feasible_stepsize(x, &p);
    let blend = |a: f64| -> Vec<f64> {
        y.iter()
            .zip(x)
            .map(|(y, x)| a * y + (1.0 - a) * x)
            .collect()
    };
    if afeas <= MINSTEPSIZE {
        return Ok(blend(afeas));
    }
    let mut slope = 0.0;
    for (pk, gk) in p.iter().zip(g) {
        slope += pk * (gk + 1.0);
    }
    let reference = f + total(x);
    let mut a = afeas.min(1.0);
    loop {
        let xnew = blend(a);
        let fnew = objective(l, w, &xnew)?;
        if smallest(&xnew) >= 0.0
            && fnew + total(&xnew) <= reference + SUFFDECR_LINESEARCH * a * slope
        {
            return Ok(xnew);
        }
        if a * STEPSIZEREDUCE < MINSTEPSIZE {
            let xnew = blend(MINSTEPSIZE);
            return Ok(if smallest(&xnew) < 0.0 {
                x.to_vec()
            } else {
                xnew
            });
        }
        a *= STEPSIZEREDUCE;
    }
}

/// `mixsqp_rcpp` on the full matrix, after the EM warm-up: SQP steps until the largest dual
/// residual is within the tolerance.
fn sqp(l: &Mat, w: &[f64], x: &mut Vec<f64>, scratch: &mut Mat) -> Result<bool, String> {
    let m = l.ncol();
    let maxiter_activeset = 20.min(m + 1);
    for _ in 0..MAXITER_SQP {
        em_update(l, w, x, scratch);
        for v in x.iter_mut() {
            if *v <= ZERO_THRESHOLD_SOLUTION {
                *v = 0.0;
            }
        }
        let f = objective(l, w, x)?;
        let (g, h) = gradient(l, w, x, scratch);
        let positive: Vec<f64> = (0..m).filter(|&k| x[k] > 0.0).map(|k| g[k]).collect();
        if 1.0 + smallest(&positive) >= -CONVTOL_SQP {
            return Ok(true);
        }
        let hx = mat_times(&h, x);
        let ghat: Vec<f64> = g.iter().zip(&hx).map(|(g, v)| g - v + 1.0).collect();
        let mut y = x.clone();
        activeset_qp(&h, &ghat, &mut y, maxiter_activeset)?;
        *x = line_search(f, l, w, &g, x, &y)?;
    }
    Ok(false)
}

/// `mixsqp(exp(loglik), control = list(verbose = FALSE))` for an `n` by `m` matrix of
/// log-likelihoods, column-major, whose rows each have maximum 0, with equal weights on the
/// rows and a uniform start. The error is the text of R's `stop()`.
pub(super) fn mixsqp_log(loglik: &[f64], n: usize, m: usize) -> Result<Mixture, String> {
    assert_eq!(loglik.len(), n * m);
    let full = Mat::from_vec(n, m, loglik.iter().map(|v| v.exp()).collect()).expect("n by m");
    if n == 0 || m == 0 || full.data().iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(
            "Input argument \"L\" should be a numeric matrix with >= 2 columns, >= 1 rows, all \
             its entries should be non-negative, finite and not NA, and some entries should be \
             positive"
                .into(),
        );
    }
    let nonzero: Vec<usize> = (0..m)
        .filter(|&j| full.col(j).iter().any(|&v| v > 0.0))
        .collect();
    if m == 1 || nonzero.len() <= 1 {
        let mut x = vec![0.0; m];
        for &j in &nonzero {
            x[j] = 1.0;
        }
        return Ok(Mixture {
            x,
            converged: true,
            zero_columns: true,
        });
    }
    let mut l = Mat::zeros(n, nonzero.len());
    for (k, &j) in nonzero.iter().enumerate() {
        l.col_mut(k).copy_from_slice(full.col(j));
    }
    let mut scratch = Mat::zeros(n, nonzero.len());
    let w = vec![1.0 / n as f64; n];
    let mut x = vec![1.0 / nonzero.len() as f64; nonzero.len()];
    for _ in 0..NUMITER_EM {
        em_update(&l, &w, &mut x, &mut scratch);
    }
    let converged = sqp(&l, &w, &mut x, &mut scratch)?;
    let sum = total(&x);
    let mut out = vec![0.0; m];
    for (&j, v) in nonzero.iter().zip(&x) {
        out[j] = v / sum;
    }
    Ok(Mixture {
        x: out,
        converged,
        zero_columns: nonzero.len() < m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With two components whose likelihoods are each 1 on their own rows and 0 on the other's,
    /// the weights are the shares of the rows.
    #[test]
    fn mixsqp_recovers_the_row_shares_of_two_disjoint_components() {
        let (n, m) = (10, 2);
        let mut loglik = vec![f64::NEG_INFINITY; n * m];
        for i in 0..n {
            let j = usize::from(i >= 7);
            loglik[i + j * n] = 0.0;
        }
        let fit = mixsqp_log(&loglik, n, m).unwrap();
        assert!(fit.converged);
        assert!((fit.x[0] - 0.7).abs() < 1e-6, "{:?}", fit.x);
        assert!((fit.x[1] - 0.3).abs() < 1e-6, "{:?}", fit.x);
    }

    /// The solution satisfies the optimality conditions of the problem mixsqp solves: every
    /// gradient entry is at least -1, with equality where the weight is positive.
    #[test]
    fn mixsqp_solution_meets_the_optimality_conditions() {
        let (n, m) = (40, 6);
        let mut loglik = vec![0.0; n * m];
        for i in 0..n {
            let x = (i as f64 * 0.37).sin() * 3.0;
            let mut max = f64::NEG_INFINITY;
            for j in 0..m {
                let sd = 0.5 * 1.6f64.powi(j as i32);
                let v = -0.5 * (x / sd) * (x / sd) - sd.ln();
                loglik[i + j * n] = v;
                max = max.max(v);
            }
            for j in 0..m {
                loglik[i + j * n] -= max;
            }
        }
        let fit = mixsqp_log(&loglik, n, m).unwrap();
        assert!(fit.converged);
        assert!((total(&fit.x) - 1.0).abs() < 1e-12);
        let l = Mat::from_vec(n, m, loglik.iter().map(|v| v.exp()).collect()).unwrap();
        let mut scratch = Mat::zeros(n, m);
        let w = vec![1.0 / n as f64; n];
        let (g, _) = gradient(&l, &w, &fit.x, &mut scratch);
        for (j, &gj) in g.iter().enumerate() {
            assert!(gj >= -1.0 - 1e-6, "column {j}: {gj}");
            if fit.x[j] > 1e-6 {
                assert!((gj + 1.0).abs() < 1e-6, "column {j}: {gj}");
            }
        }
    }

    #[test]
    fn lu_factor_matches_exact_solution_and_rejects_singular() {
        // Non-symmetric / indefinite system: [[0, 2], [3, 1]] x = [4, 5] => x = [1, 2].
        let a = Mat::from_vec(2, 2, vec![0.0, 3.0, 2.0, 1.0]).unwrap();
        let factor = lu_factor(&a).expect("invertible");
        let x = lu_solve_factored(&factor, &[4.0, 5.0]);
        assert!(
            (x[0] - 1.0).abs() < 1e-15 && (x[1] - 2.0).abs() < 1e-15,
            "{x:?}"
        );
        let singular = Mat::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        assert!(lu_factor(&singular).is_none());
    }
}
