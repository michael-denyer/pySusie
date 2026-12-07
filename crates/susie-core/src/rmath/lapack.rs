//! R's LAPACK and triangular-solve adapters: `chol`, `chol2inv`, `backsolve`/`forwardsolve`,
//! `eigen(x, symmetric = TRUE)`, `svd(x, nu, nv)`, and `solve(a, b, tol)`.
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_chol`, `La_chol2inv`, `La_rs`,
//! `La_svd`, `La_solve`), src/main/array.c (`do_backsolve`), src/library/base/R/{chol,backsolve,
//! eigen,svd,La.svd,solve}.R; C's `%g` conversion as C99 7.19.6.1 defines it.
//!
//! `dpotrf`, `dpotri`, `dpstrf`, `dsyevr`, `dgesdd`, `dgesv`, `dlange`, and `dgecon` come from
//! the vendored reference LAPACK 3.12.0 in `susie-lapack`, matched bit for bit against the oracle
//! in the potrf, eigen, svd, and chol-solve gates. `dtrsm` is the port of reference BLAS in
//! `refblas`.

use super::cfmt::format_g;
use super::mat::{Mat, MatRef};
use super::profile::OracleProfile;
use super::refblas::{At, Uplo, dtrsm_left};

/// R's warning when `dpstrf` returns `INFO > 0`.
pub const RANK_DEFICIENT: &str = "the matrix is either rank-deficient or not positive definite";

/// `.Machine$double.eps`, `solve.default`'s `tol`.
pub const DEFAULT_TOL: f64 = f64::EPSILON;

/// What `chol(x, pivot = TRUE, tol)` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct CholPivot {
    /// The `n` by `n` result: the factor in the upper triangle, zeros below it.
    pub r: Mat,
    /// `attr(, "pivot")`, 1-based.
    pub pivot: Vec<i32>,
    /// `attr(, "rank")`.
    pub rank: usize,
    /// R warned with [`RANK_DEFICIENT`].
    pub warned: bool,
}

/// What `eigen(x, symmetric = TRUE)` returns: the eigenvalues in decreasing order and the matrix
/// whose column `k` is the eigenvector of `values[k]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Eigen {
    pub values: Vec<f64>,
    pub vectors: Mat,
}

impl Eigen {
    /// Whether this is a full eigendecomposition of a p by p matrix.
    pub(crate) fn is_square_of_size(&self, p: usize) -> bool {
        self.values.len() == p && self.vectors.nrow() == p && self.vectors.ncol() == p
    }
}

/// What `svd(x, nu, nv)` returns: the singular values in decreasing order, the first `nu` left
/// singular vectors when `nu > 0` and the first `nv` right singular vectors when `nv > 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    pub d: Vec<f64>,
    /// `n` by `nu`.
    pub u: Option<Mat>,
    /// `p` by `nv`.
    pub v: Option<Mat>,
}

/// Formats `La_chol` / `La_solve`'s invalid-argument `INFO < 0` stop message.
fn format_invalid_arg(e: susie_lapack::Error) -> String {
    match e {
        susie_lapack::Error::Info { routine, code } => {
            format!(
                "argument {} of Lapack routine {routine} had invalid value",
                -code
            )
        }
        other => other.to_string(),
    }
}

/// Maps `susie_lapack::Error::NotFinite` to R's shared message for `eigen()` and `svd()`.
fn format_finite_or_lapack(e: susie_lapack::Error) -> String {
    match e {
        susie_lapack::Error::NotFinite => "infinite or missing values in 'x'".into(),
        other => other.to_string(),
    }
}

/// Validates a non-empty square matrix and returns a copy with its strictly lower triangle zeroed.
fn prepare_upper_square(x: MatRef<'_>) -> Result<(usize, Vec<f64>), String> {
    let (m, n) = (x.nrow(), x.ncol());
    if m != n {
        return Err("'a' must be a square matrix".into());
    }
    if m == 0 {
        return Err("'a' must have dims > 0".into());
    }
    let mut ans = x.data().to_vec();
    for j in 0..n {
        for v in &mut ans[j * n + j + 1..(j + 1) * n] {
            *v = 0.0;
        }
    }
    Ok((n, ans))
}

/// `chol(x)` for a square double matrix: `La_chol` with `pivot = FALSE`. The lower triangle of
/// the result is zero. Errors carry R's message.
pub fn chol(x: MatRef<'_>) -> Result<Mat, String> {
    let (n, mut ans) = prepare_upper_square(x)?;
    let info = susie_lapack::dpotrf_upper(n, &mut ans).map_err(|e| e.to_string())?;
    if info != 0 {
        return Err(format!("the leading minor of order {info} is not positive"));
    }
    Ok(Mat::from_vec(n, n, ans).expect("n by n"))
}

/// `chol(x, pivot = TRUE, tol)`. The error is R's message. R checks neither symmetry nor
/// finiteness, and neither does this function.
pub fn chol_pivot(x: MatRef<'_>, tol: f64) -> Result<CholPivot, String> {
    let (n, mut a) = prepare_upper_square(x)?;
    let f = susie_lapack::dpstrf_upper(n, &mut a, tol).map_err(format_invalid_arg)?;
    Ok(CholPivot {
        r: Mat::from_vec(n, n, a).expect("n * n values"),
        pivot: f.pivot,
        rank: f.rank,
        warned: f.deficient,
    })
}

/// `chol2inv(x)` with the default `size = NCOL(x)`: `La_chol2inv`, the inverse of `t(R) %*% R`
/// from the upper triangle of `x`. Errors carry R's message.
pub fn chol2inv(x: MatRef<'_>) -> Result<Mat, String> {
    let (m, sz) = (x.nrow(), x.ncol());
    if sz == 0 {
        return Err("'size' argument must be a positive integer".into());
    }
    if sz > m {
        return Err(format!("'size' cannot exceed nrow(x) = {m}"));
    }
    let mut ans = vec![0.0; sz * sz];
    for j in 0..sz {
        for i in 0..=j {
            ans[i + j * sz] = x.get(i, j);
        }
    }
    let info = susie_lapack::dpotri_upper(sz, &mut ans).map_err(|e| e.to_string())?;
    if info != 0 {
        return Err(format!(
            "element ({info}, {info}) is zero, so the inverse cannot be computed"
        ));
    }
    for j in 0..sz {
        for i in j + 1..sz {
            ans[i + j * sz] = ans[j + i * sz];
        }
    }
    Ok(Mat::from_vec(sz, sz, ans).expect("size by size"))
}

/// `backsolve(r, x, k = ncol(r), upper.tri, transpose)` for a vector `x` (`forwardsolve` is the
/// same with `upper_tri = false`). Errors carry R's message.
pub fn backsolve<P: OracleProfile>(
    r: MatRef<'_>,
    x: &[f64],
    upper_tri: bool,
    transpose: bool,
) -> Result<Vec<f64>, String> {
    backsolve_cols::<P>(r, x, x.len(), 1, upper_tri, transpose)
}

/// `backsolve(r, x, k = ncol(r), upper.tri, transpose)` for an `nrx` by `ncx` column-major `x`:
/// `do_backsolve`'s zero-diagonal check, then `DTRSM` from the left on a copy of the first `k`
/// rows of each column of `x`. Returns the `k` by `ncx` result. Errors carry R's message.
pub fn backsolve_cols<P: OracleProfile>(
    r: MatRef<'_>,
    x: &[f64],
    nrx: usize,
    ncx: usize,
    upper_tri: bool,
    transpose: bool,
) -> Result<Vec<f64>, String> {
    debug_assert_eq!(x.len(), nrx * ncx);
    let (nrr, k) = (r.nrow(), r.ncol());
    if k == 0 || k > nrr || k > nrx {
        return Err("invalid 'k' argument".into());
    }
    for i in 0..k {
        if r.data()[i * (nrr + 1)] == 0.0 {
            return Err(format!(
                "singular matrix in 'backsolve'. First zero in diagonal [{}]",
                i + 1
            ));
        }
    }
    let mut ans = Vec::with_capacity(k * ncx);
    for column in x.chunks_exact(nrx.max(1)).take(ncx) {
        ans.extend_from_slice(&column[..k]);
    }
    let uplo = if upper_tri { Uplo::Upper } else { Uplo::Lower };
    dtrsm_left::<P>(
        uplo,
        transpose,
        k,
        ncx,
        1.0,
        r.data(),
        At { off: 0, ld: nrr },
        &mut ans,
        At { off: 0, ld: k },
    );
    Ok(ans)
}

/// `eigen(x, symmetric = TRUE)`. Only the lower triangle of `x` is read, as in R. The error is
/// R's message. Finiteness is checked once inside `susie_lapack::dsyevr_all`.
pub fn eigen_symmetric(x: MatRef<'_>) -> Result<Eigen, String> {
    let n = x.nrow();
    if n == 0 {
        return Err("0 x 0 matrix".into());
    }
    if n != x.ncol() {
        return Err("non-square matrix in 'eigen'".into());
    }
    let mut a = x.data().to_vec();
    let ascending = susie_lapack::dsyevr_all(n, &mut a).map_err(format_finite_or_lapack)?;
    // ord <- rev(seq_along(values)); values[ord]; vectors[, ord].
    let values = ascending.values.iter().rev().copied().collect();
    let mut vectors = Vec::with_capacity(n * n);
    for column in ascending.vectors.chunks_exact(n).rev() {
        vectors.extend_from_slice(column);
    }
    Ok(Eigen {
        values,
        vectors: Mat::from_vec(n, n, vectors).expect("n columns of n values"),
    })
}

/// `svd(x, nu, nv)` for `x` of `n` rows and `p` columns. The error is R's message. Finiteness is
/// checked once inside `susie_lapack::dgesdd_s`.
///
/// # Panics
///
/// When `nu` and `nv` are both 0 or either exceeds `min(n, p)`. `La.svd` then picks `dgesdd`'s
/// job `"N"` or `"A"`, which the gate did not check; every call susieR makes is job `"S"`.
pub fn svd(x: MatRef<'_>, nu: usize, nv: usize) -> Result<Svd, String> {
    let (n, p) = (x.nrow(), x.ncol());
    if n == 0 || p == 0 {
        return Err("a dimension is zero".into());
    }
    let np = n.min(p);
    assert!(
        (nu > 0 || nv > 0) && nu <= np && nv <= np,
        "svd(nu = {nu}, nv = {nv}) of a {n} by {p} matrix is not dgesdd's job \"S\""
    );
    let mut a = x.data().to_vec();
    let thin = susie_lapack::dgesdd_s(n, p, &mut a).map_err(format_finite_or_lapack)?;
    // res$u[, seq_len(nu), drop = FALSE]: the first nu columns of the n by np factor.
    let u = (nu > 0).then(|| {
        let mut u = thin.u;
        u.truncate(n * nu);
        Mat::from_vec(n, nu, u).expect("nu columns of n values")
    });
    // t(res$vt[seq_len(nv), , drop = FALSE]): row k of the np by p factor is column k of v.
    let v = (nv > 0).then(|| {
        let mut v = Vec::with_capacity(p * nv);
        for k in 0..nv {
            v.extend((0..p).map(|j| thin.vt[k + j * np]));
        }
        Mat::from_vec(p, nv, v).expect("nv columns of p values")
    });
    Ok(Svd { d: thin.d, u, v })
}

/// The solution of `solve(a, b, tol)` for an `n` by `p` matrix `b`, or a vector when `b` is one.
/// The error is R's message.
pub fn solve(a: MatRef<'_>, b: MatRef<'_>, tol: f64) -> Result<Mat, String> {
    let n = a.nrow();
    if n == 0 {
        return Err("'a' is 0-diml".into());
    }
    if a.ncol() != n {
        return Err(format!("'a' ({n} x {}) must be square", a.ncol()));
    }
    let p = b.ncol();
    if p == 0 {
        return Err("no right-hand side in 'b'".into());
    }
    if b.nrow() != n {
        return Err(format!(
            "'b' ({} x {p}) must be compatible with 'a' ({n} x {n})",
            b.nrow()
        ));
    }
    let mut lu = a.data().to_vec();
    let mut x = b.data().to_vec();
    let mut factors = susie_lapack::dgesv(n, p, &mut lu, &mut x).map_err(|e| match e {
        susie_lapack::GesvError::Singular(i) => {
            format!("Lapack routine dgesv: system is exactly singular: U[{i},{i}] = 0")
        }
        susie_lapack::GesvError::Call(other) => format_invalid_arg(other),
    })?;
    // "LAPACK 3.11.0 fails here if A contains NaNs": no condition check on such factors.
    if lu.iter().all(|v| v.is_finite()) && tol > 0.0 {
        let rcond = susie_lapack::rcond_one(n, a.data(), &lu, &mut factors.ipiv)
            .map_err(|e| e.to_string())?;
        if rcond < tol {
            return Err(format!(
                "system is computationally singular: reciprocal condition number = {}",
                format_g(rcond)
            ));
        }
    }
    Ok(Mat::from_vec(n, p, x).expect("n * p values"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(n: usize, data: &[f64]) -> MatRef<'_> {
        MatRef::new(n, n, data).unwrap()
    }

    #[test]
    fn chol_of_a_2_by_2_and_its_inverse() {
        let a = [4.0, 2.0, 2.0, 5.0];
        let r = chol(m(2, &a)).unwrap();
        assert_eq!(r.data(), &[2.0, 0.0, 1.0, 2.0]);
        let inv = chol2inv(r.as_ref()).unwrap();
        // inv(A) = [5, -2; -2, 4] / 16.
        assert_eq!(inv.data(), &[0.3125, -0.125, -0.125, 0.25]);
    }

    #[test]
    fn chol_errors_name_the_failing_minor() {
        assert_eq!(
            chol(m(2, &[1.0, 2.0, 2.0, 1.0])).unwrap_err(),
            "the leading minor of order 2 is not positive"
        );
        assert_eq!(
            chol2inv(m(2, &[2.0, 0.0, 1.0, 0.0])).unwrap_err(),
            "element (2, 2) is zero, so the inverse cannot be computed"
        );
    }

    #[test]
    fn backsolve_and_forwardsolve_invert_the_factor() {
        use super::super::profile::Binary64;

        let r = [2.0, 0.0, 1.0, 2.0];
        let rt = [2.0, 1.0, 0.0, 2.0];
        let z = backsolve::<Binary64>(m(2, &rt), &[4.0, 6.0], false, false).unwrap();
        assert_eq!(z, vec![2.0, 2.0]);
        let b = backsolve::<Binary64>(m(2, &r), &z, true, false).unwrap();
        assert_eq!(b, vec![0.5, 1.0]);
    }

    #[test]
    fn chol_pivot_zeroes_lower_triangle_and_reports_rank() {
        let x = [4.0, 99.0, 2.0, 3.0];
        let c = chol_pivot(MatRef::new(2, 2, &x).unwrap(), -1.0).unwrap();
        assert_eq!(c.r.data()[1], 0.0);
        assert_eq!((c.rank, c.warned), (2, false));
        let ones = [1.0; 9];
        let c = chol_pivot(MatRef::new(3, 3, &ones).unwrap(), -1.0).unwrap();
        assert_eq!((c.rank, c.warned), (1, true));
        let rect = [1.0; 6];
        assert_eq!(
            chol_pivot(MatRef::new(2, 3, &rect).unwrap(), -1.0),
            Err("'a' must be a square matrix".into())
        );
    }

    #[test]
    fn eigen_orders_the_values_from_largest_to_smallest() {
        let x = [2.0, 1.0, 1.0, 2.0];
        let e = eigen_symmetric(MatRef::new(2, 2, &x).unwrap()).unwrap();
        assert_eq!(e.values, vec![3.0, 1.0]);
        // The first column is the eigenvector of 3, whose entries are equal.
        let v = e.vectors.data();
        assert!((v[0] - v[1]).abs() < 1e-15, "{v:?}");
        assert!((v[2] + v[3]).abs() < 1e-15, "{v:?}");
    }

    #[test]
    fn eigen_refuses_what_r_refuses() {
        let nan = [1.0, f64::NAN, f64::NAN, 1.0];
        assert_eq!(
            eigen_symmetric(MatRef::new(2, 2, &nan).unwrap()).unwrap_err(),
            "infinite or missing values in 'x'"
        );
        let wide = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(
            eigen_symmetric(MatRef::new(2, 3, &wide).unwrap()).unwrap_err(),
            "non-square matrix in 'eigen'"
        );
    }

    /// `u diag(d) t(v)` gives back the matrix, for a tall and a wide shape.
    #[test]
    fn svd_rebuilds_a_small_matrix() {
        let x = [
            1.0, -2.0, 0.5, 3.0, 4.0, 1.0, -1.0, 0.25, 2.0, 0.0, 1.5, -3.0,
        ];
        for (n, p) in [(4, 3), (3, 4)] {
            let m = MatRef::new(n, p, &x).unwrap();
            let k = n.min(p);
            let s = svd(m, k, k).unwrap();
            let (u, v) = (s.u.unwrap(), s.v.unwrap());
            assert!(s.d.windows(2).all(|w| w[0] >= w[1]), "{:?}", s.d);
            for i in 0..n {
                for j in 0..p {
                    let rebuilt: f64 = (0..k)
                        .map(|c| u.as_ref().get(i, c) * s.d[c] * v.as_ref().get(j, c))
                        .sum();
                    assert!((rebuilt - m.get(i, j)).abs() < 1e-12, "{n}x{p} [{i}, {j}]");
                }
            }
        }
    }

    #[test]
    fn svd_drops_the_factor_it_is_not_asked_for() {
        let x = [3.0, 0.0, 0.0, 0.0, 4.0, 0.0];
        let s = svd(MatRef::new(3, 2, &x).unwrap(), 0, 2).unwrap();
        assert!(
            (s.d[0] - 4.0).abs() < 1e-12 && (s.d[1] - 3.0).abs() < 1e-12,
            "{:?}",
            s.d
        );
        assert!(s.u.is_none());
        assert_eq!(s.v.unwrap().nrow(), 2);
        let s = svd(MatRef::new(3, 2, &x).unwrap(), 1, 0).unwrap();
        assert_eq!(s.u.unwrap().ncol(), 1);
        assert!(s.v.is_none());
    }

    #[test]
    fn svd_refuses_what_r_refuses() {
        let nan = [1.0, f64::NAN];
        assert_eq!(
            svd(MatRef::new(2, 1, &nan).unwrap(), 1, 1).unwrap_err(),
            "infinite or missing values in 'x'"
        );
        assert_eq!(
            svd(MatRef::new(3, 0, &[]).unwrap(), 0, 0).unwrap_err(),
            "a dimension is zero"
        );
    }

    #[test]
    fn singular_systems_stop_with_rs_messages() {
        let one = [1.0, 1.0];
        let b = MatRef::new(2, 1, &one).unwrap();
        let a = [1.0, 2.0, 2.0, 4.0];
        assert_eq!(
            solve(MatRef::new(2, 2, &a).unwrap(), b, DEFAULT_TOL),
            Err("Lapack routine dgesv: system is exactly singular: U[2,2] = 0".into())
        );
        let a = [2.0, 1.0, 1.0, 3.0];
        assert_eq!(
            solve(MatRef::new(2, 2, &a).unwrap(), b, 0.5),
            Err("system is computationally singular: reciprocal condition number = 0.3125".into())
        );
    }
}
