//! Reference LAPACK 3.12.0 `dpotrf` and `dpotri`, the Cholesky factorization and the inverse from
//! it, called as R's `La_chol` calls the first for `chol(x)` and `La_chol2inv` the second for
//! `chol2inv(x)`.
//!
//! Above order 64, `ILAENV`'s block size for all three of `DPOTRF`, `DTRTRI` and `DLAUUM`, the
//! routines take their blocked paths over `DSYRK`, `DGEMM`, `DTRSM` and `DTRMM`. The potrf gate
//! matched the vendored sources bit for bit against the oracle's `chol()` and `chol2inv()` on both
//! sides of every block boundary up to order 1025 (`docs/gates/potrf-gate.md`).
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_chol`, `La_chol2inv`), for the call
//! sequence.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_square};

unsafe extern "C" {
    /// `DPOTRF` as gfortran exports it: every argument by reference, and the length of the
    /// character argument appended by value.
    pub(super) fn dpotrf_(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    /// `DPOTRI`, with the same calling convention.
    fn dpotri_(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
}

type Routine = unsafe extern "C" fn(
    *const c_char,
    *const c_int,
    *mut c_double,
    *const c_int,
    *mut c_int,
    usize,
);

fn call_upper(
    routine: Routine,
    name: &'static str,
    n: usize,
    a: &mut [f64],
) -> Result<usize, Error> {
    let order = checked_square(n, a.len())?;
    let uplo = b'U' as c_char;
    let mut info: c_int = 0;
    // SAFETY: `a` holds n * n values with leading dimension n, the size both routines document.
    // Neither keeps a pointer after it returns.
    unsafe { routine(&uplo, &order, a.as_mut_ptr(), &order, &mut info, 1) };
    if info < 0 {
        return Err(Error::info(name, info));
    }
    Ok(info as usize)
}

/// `DPOTRF('U', n, a, n, info)`: the upper Cholesky factor over the upper triangle of the `n` by
/// `n` column-major `a`, whose lower triangle the routine neither reads nor writes. Returns
/// `INFO`, 0 on success or the order of the leading minor that is not positive.
pub fn dpotrf_upper(n: usize, a: &mut [f64]) -> Result<usize, Error> {
    call_upper(dpotrf_, "dpotrf", n, a)
}

/// `DPOTRI('U', n, a, n, info)`: the upper triangle of `inv(U**T U)` from the factor `U` in the
/// upper triangle of `a`. Returns `INFO`, 0 on success or the 1-based index of a zero diagonal
/// entry of `U`.
pub fn dpotri_upper(n: usize, a: &mut [f64]) -> Result<usize, Error> {
    call_upper(dpotri_, "dpotri", n, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_2_by_2_factor_and_inverse() {
        let mut a = vec![4.0, 0.0, 2.0, 5.0];
        assert_eq!(dpotrf_upper(2, &mut a), Ok(0));
        assert_eq!(a, vec![2.0, 0.0, 1.0, 2.0]);
        assert_eq!(dpotri_upper(2, &mut a), Ok(0));
        // inv((4 2; 2 5)) = (5 -2; -2 4) / 16, upper triangle.
        assert_eq!((a[0], a[2], a[3]), (0.3125, -0.125, 0.25));
    }

    #[test]
    fn failures_name_the_minor_and_the_zero() {
        assert_eq!(dpotrf_upper(2, &mut [1.0, 0.0, 2.0, 1.0]), Ok(2));
        assert_eq!(dpotri_upper(2, &mut [2.0, 0.0, 1.0, 0.0]), Ok(2));
        assert_eq!(dpotrf_upper(0, &mut []), Err(Error::Order(0)));
    }
}
