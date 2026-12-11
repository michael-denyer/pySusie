//! The LAPACK call sequences of Armadillo 15.2.3's dense `chol()` and `solve()`, as mixsqp 0.3-54
//! reaches them through RcppArmadillo 15.2.3-1 in `compute_activeset_searchdir`.
//!
//! `solve(A, B)` without options factors a dense matrix it guesses to be symmetric positive
//! definite by Cholesky (`DLANSY`, `DPOTRF`, `DPOTRS`, `DPOCON`) and any other by LU (`DLANGE`,
//! `DGETRF`, `DGETRS`, `DGECON`). When that fails or the condition estimate is below machine
//! epsilon, it takes the minimum-norm least-squares solution of `DGELSD` instead. The choice
//! between them is Armadillo's own logic without arithmetic, which the caller makes; each
//! function here is one `auxlib` routine's calls, in order. The band and triangular solvers are
//! not bound.
//!
//! Derived from: Armadillo 15.2.3 `auxlib_meat.hpp` (`auxlib::chol`, `solve_sympd_rcond`,
//! `solve_square_rcond`, `solve_approx_svd`, `lu_rcond`, `lu_rcond_sympd`), for the call
//! sequences.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim, checked_square};

unsafe extern "C" {
    fn dpotrf_(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    fn dpotrs_(
        uplo: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        b: *mut c_double,
        ldb: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    fn dpocon_(
        uplo: *const c_char,
        n: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        anorm: *const c_double,
        rcond: *mut c_double,
        work: *mut c_double,
        iwork: *mut c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    fn dlansy_(
        norm: *const c_char,
        uplo: *const c_char,
        n: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        work: *mut c_double,
        norm_len: usize,
        uplo_len: usize,
    ) -> c_double;
    fn dlange_(
        norm: *const c_char,
        m: *const c_int,
        n: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        work: *mut c_double,
        norm_len: usize,
    ) -> c_double;
    fn dgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
    fn dgetrs_(
        trans: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        ipiv: *const c_int,
        b: *mut c_double,
        ldb: *const c_int,
        info: *mut c_int,
        trans_len: usize,
    );
    fn dgecon_(
        norm: *const c_char,
        n: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        anorm: *const c_double,
        rcond: *mut c_double,
        work: *mut c_double,
        iwork: *mut c_int,
        info: *mut c_int,
        norm_len: usize,
    );
    fn dgelsd_(
        m: *const c_int,
        n: *const c_int,
        nrhs: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        b: *mut c_double,
        ldb: *const c_int,
        s: *mut c_double,
        rcond: *const c_double,
        rank: *mut c_int,
        work: *mut c_double,
        lwork: *const c_int,
        iwork: *mut c_int,
        info: *mut c_int,
    );
}

/// `auxlib::chol` for the upper factor: `DPOTRF('U')` on `a`, `n` by `n` and column-major, which
/// it overwrites. True when `INFO` is 0, the only part of the result mixsqp reads.
pub fn chol_upper_succeeds(n: usize, a: &mut [f64]) -> Result<bool, Error> {
    let order = checked_square(n, a.len())?;
    let uplo = b'U' as c_char;
    let mut info: c_int = 0;
    // SAFETY: `a` holds n * n values with leading dimension n. DPOTRF keeps no pointer.
    unsafe { dpotrf_(&uplo, &order, a.as_mut_ptr(), &order, &mut info, 1) };
    if info < 0 {
        return Err(Error::info("dpotrf", info));
    }
    Ok(info == 0)
}

/// What a factored solve returned, as Armadillo reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Factored {
    /// The factorization failed, so the right-hand side holds no solution.
    Failed,
    /// The right-hand side holds the solution, and this is the reciprocal condition estimate,
    /// 0 when the estimate itself failed.
    Solved { rcond: f64 },
}

/// Checks that `b` holds the one right-hand side of an `n` by `n` system.
fn check_rhs(n: usize, b: &[f64]) -> Result<(), Error> {
    if b.len() == n {
        Ok(())
    } else {
        Err(Error::Shape {
            rows: n,
            cols: 1,
            len: b.len(),
        })
    }
}

/// `auxlib::solve_sympd_rcond` with one right-hand side: `DLANSY('1', 'L')` of `a`, `DPOTRF('L')`,
/// `DPOTRS('L')` on `b`, then `DPOCON('L')` with work arrays of `3 n` and `n`. `a` is `n` by `n`,
/// column-major, and becomes the factor; `b` holds `n` values and becomes the solution.
pub fn solve_sympd_rcond(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<Factored, Error> {
    let order = checked_square(n, a.len())?;
    check_rhs(n, b)?;
    let (one, lower) = (b'1' as c_char, b'L' as c_char);
    let nrhs: c_int = 1;
    let mut info: c_int = 0;
    let mut work = vec![0.0; 3 * n];
    let mut iwork: Vec<c_int> = vec![0; n];
    // SAFETY: `a` holds n * n values with leading dimension n, `b` holds n, `work` 3 n and
    // `iwork` n, at least what each routine documents. None keeps a pointer.
    unsafe {
        let anorm = dlansy_(
            &one,
            &lower,
            &order,
            a.as_ptr(),
            &order,
            work.as_mut_ptr(),
            1,
            1,
        );
        dpotrf_(&lower, &order, a.as_mut_ptr(), &order, &mut info, 1);
        if info != 0 {
            return Ok(Factored::Failed);
        }
        dpotrs_(
            &lower,
            &order,
            &nrhs,
            a.as_ptr(),
            &order,
            b.as_mut_ptr(),
            &order,
            &mut info,
            1,
        );
        if info != 0 {
            return Err(Error::info("dpotrs", info));
        }
        let mut rcond = 0.0;
        dpocon_(
            &lower,
            &order,
            a.as_ptr(),
            &order,
            &anorm,
            &mut rcond,
            work.as_mut_ptr(),
            iwork.as_mut_ptr(),
            &mut info,
            1,
        );
        Ok(Factored::Solved {
            rcond: if info == 0 { rcond } else { 0.0 },
        })
    }
}

/// `auxlib::solve_square_rcond` with one right-hand side: `DLANGE('1')` of `a`, `DGETRF`,
/// `DGETRS('N')` on `b`, then `DGECON('1')` with work arrays of `4 n` and `n`. `a` becomes the
/// LU factors and `b` the solution.
pub fn solve_square_rcond(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<Factored, Error> {
    let order = checked_square(n, a.len())?;
    check_rhs(n, b)?;
    let (one, no_trans) = (b'1' as c_char, b'N' as c_char);
    let nrhs: c_int = 1;
    let mut info: c_int = 0;
    let mut ipiv: Vec<c_int> = vec![0; n + 2];
    let mut work = vec![0.0; 4 * n];
    let mut iwork: Vec<c_int> = vec![0; n];
    // SAFETY: as in `solve_sympd_rcond`, with `ipiv` of n + 2 and `work` of 4 n.
    unsafe {
        let anorm = dlange_(
            &one,
            &order,
            &order,
            a.as_ptr(),
            &order,
            work.as_mut_ptr(),
            1,
        );
        dgetrf_(
            &order,
            &order,
            a.as_mut_ptr(),
            &order,
            ipiv.as_mut_ptr(),
            &mut info,
        );
        if info != 0 {
            return Ok(Factored::Failed);
        }
        dgetrs_(
            &no_trans,
            &order,
            &nrhs,
            a.as_ptr(),
            &order,
            ipiv.as_ptr(),
            b.as_mut_ptr(),
            &order,
            &mut info,
            1,
        );
        if info != 0 {
            return Err(Error::info("dgetrs", info));
        }
        let mut rcond = 0.0;
        dgecon_(
            &one,
            &order,
            a.as_ptr(),
            &order,
            &anorm,
            &mut rcond,
            work.as_mut_ptr(),
            iwork.as_mut_ptr(),
            &mut info,
            1,
        );
        Ok(Factored::Solved {
            rcond: if info == 0 { rcond } else { 0.0 },
        })
    }
}

/// `SMLSIZ`, which `ILAENV(9, 'DGELSD', ...)` returns for every argument.
const SMLSIZ: c_int = 25;

/// `auxlib::solve_approx_svd` for a square `a` and one right-hand side: `DGELSD` with
/// `rcond = n * eps`, after a workspace query, with workspaces of at least Armadillo's own
/// minimum sizes. `a` is destroyed; `b` becomes the minimum-norm least-squares solution.
/// Returns false where Armadillo does: when `a` or `b` holds a value that is not finite, which
/// it checks first, or when `DGELSD` reports that its SVD did not converge.
pub fn solve_approx_svd(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<bool, Error> {
    let order = checked_square(n, a.len())?;
    check_rhs(n, b)?;
    if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return Ok(false);
    }
    let nrhs: c_int = 1;
    let rcond = n as f64 * f64::EPSILON;
    let min_mn = order;
    let smlsiz_p1 = SMLSIZ + 1;
    let nlvl = (1 + (f64::from(min_mn) / f64::from(smlsiz_p1)).log2() as c_int).max(0);
    let lwork_min = 12 * min_mn
        + 2 * min_mn * SMLSIZ
        + 8 * min_mn * nlvl
        + min_mn * nrhs
        + smlsiz_p1 * smlsiz_p1;
    let liwork_min = (3 * min_mn * nlvl + 11 * min_mn).max(1);
    let mut s = vec![0.0; n];
    let mut rank: c_int = 0;
    let mut info: c_int = 0;
    let mut work_query = [0.0; 2];
    let mut iwork_query: [c_int; 2] = [0; 2];
    let query: c_int = -1;
    // SAFETY: `a` holds n * n values and `b` n, both with leading dimension n, and `s` holds
    // n. A query (`LWORK = -1`) writes only the first element of each workspace.
    unsafe {
        dgelsd_(
            &order,
            &order,
            &nrhs,
            a.as_mut_ptr(),
            &order,
            b.as_mut_ptr(),
            &order,
            s.as_mut_ptr(),
            &rcond,
            &mut rank,
            work_query.as_mut_ptr(),
            &query,
            iwork_query.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Ok(false);
    }
    let lwork = (work_query[0] as c_int).max(lwork_min);
    let liwork = iwork_query[0].max(liwork_min);
    let mut work = vec![0.0; checked_dim(lwork as usize)? as usize];
    let mut iwork: Vec<c_int> = vec![0; checked_dim(liwork as usize)? as usize];
    // SAFETY: as above, with `work` and `iwork` of the sizes passed.
    unsafe {
        dgelsd_(
            &order,
            &order,
            &nrhs,
            a.as_mut_ptr(),
            &order,
            b.as_mut_ptr(),
            &order,
            s.as_mut_ptr(),
            &rcond,
            &mut rank,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    Ok(info == 0)
}
