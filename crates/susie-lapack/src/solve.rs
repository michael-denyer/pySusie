//! Reference LAPACK 3.12.0 `dgesv`, `dlange` and `dgecon`, called as R's `La_solve` calls them
//! for `solve(a, b, tol)`.
//!
//! The kernel gate matched the vendored sources bit for bit against the oracle's `solve()` on 160
//! systems of order 1 to 200, the solution, the reciprocal condition number and R's two stops
//! included (`docs/gates/chol-solve-gate.md`).
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_solve`), for the call sequence.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim, checked_rect, checked_square};

unsafe extern "C" {
    fn dgesv_(
        n: *const c_int,
        nrhs: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        ipiv: *mut c_int,
        b: *mut c_double,
        ldb: *const c_int,
        info: *mut c_int,
    );
    /// `DLANGE` returns its value as a Fortran double function result.
    pub(super) fn dlange_(
        norm: *const c_char,
        m: *const c_int,
        n: *const c_int,
        a: *const c_double,
        lda: *const c_int,
        work: *mut c_double,
        norm_len: usize,
    ) -> c_double;
    pub(super) fn dgecon_(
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
}

/// The LU factorization `DGESV` leaves in `a`, with its row interchanges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lu {
    /// 1-based, as LAPACK gives it.
    pub ipiv: Vec<i32>,
}

/// Why [`dgesv`] returned no solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GesvError {
    /// The arguments: a shape, an order, or a negative `INFO`.
    Call(Error),
    /// `INFO = i > 0`: `U[i, i]` is exactly zero. R stops with "system is exactly singular".
    Singular(usize),
}

/// `DGESV(n, nrhs, a, n, ipiv, b, n, info)`, the call `La_solve` makes on a copy of `a`. `a` is
/// `n` by `n` and `b` is `n` by `nrhs`, both column-major; the routine overwrites `a` with its LU
/// factors and `b` with the solution.
pub fn dgesv(n: usize, nrhs: usize, a: &mut [f64], b: &mut [f64]) -> Result<Lu, GesvError> {
    let rows = checked_square(n, a.len()).map_err(GesvError::Call)?;
    let (_, cols) = checked_rect(n, nrhs, b.len()).map_err(GesvError::Call)?;
    let mut ipiv: Vec<c_int> = vec![0; n];
    let mut info = 0;
    // SAFETY: `a` holds n * n values and `b` n * nrhs, both with leading dimension n, and
    // `ipiv` holds n, the sizes DGESV documents. The routine keeps no pointer after it returns.
    unsafe {
        dgesv_(
            &rows,
            &cols,
            a.as_mut_ptr(),
            &rows,
            ipiv.as_mut_ptr(),
            b.as_mut_ptr(),
            &rows,
            &mut info,
        );
    }
    match info {
        0 => Ok(Lu { ipiv }),
        i if i > 0 => Err(GesvError::Singular(i as usize)),
        code => Err(GesvError::Call(Error::info("dgesv", code))),
    }
}

/// The reciprocal condition number in the 1-norm that `La_solve` compares with `tol`:
/// `DLANGE('1')` of the original `a`, then `DGECON('1')` on the LU factors `lu` of [`dgesv`],
/// with a work array of `4 n` and `ipiv` as the integer workspace, which `DGECON` overwrites.
/// `La_solve` ignores `DGECON`'s `INFO`, and so does this function.
pub fn rcond_one(n: usize, a: &[f64], lu: &[f64], ipiv: &mut [i32]) -> Result<f64, Error> {
    if n.checked_mul(n) != Some(a.len()) || a.len() != lu.len() || ipiv.len() != n {
        return Err(Error::Shape {
            rows: n,
            cols: n,
            len: a.len().min(lu.len()),
        });
    }
    let rows = checked_dim(n)?;
    let work_len = n.checked_mul(4).ok_or(Error::Order(n))?;
    checked_dim(work_len)?;
    let norm = b'1' as c_char;
    let mut work = vec![0.0; work_len];
    let mut rcond = 0.0;
    let mut info = 0;
    // SAFETY: `a` and `lu` hold n * n values with leading dimension n, `work` holds 4 n and
    // `ipiv` n, at least the sizes DLANGE and DGECON document; DLANGE does not touch its work
    // array for the 1-norm, which is why La_solve passes NULL. Neither keeps a pointer.
    unsafe {
        let anorm = dlange_(
            &norm,
            &rows,
            &rows,
            a.as_ptr(),
            &rows,
            std::ptr::null_mut(),
            1,
        );
        dgecon_(
            &norm,
            &rows,
            lu.as_ptr(),
            &rows,
            &anorm,
            &mut rcond,
            work.as_mut_ptr(),
            ipiv.as_mut_ptr(),
            &mut info,
            1,
        );
    }
    Ok(rcond)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_two_by_two_system_is_solved() {
        let a0 = vec![2.0, 1.0, 1.0, 3.0];
        let mut a = a0.clone();
        let mut b = vec![3.0, 4.0];
        let mut lu = dgesv(2, 1, &mut a, &mut b).unwrap();
        assert!(
            (b[0] - 1.0).abs() < 1e-15 && (b[1] - 1.0).abs() < 1e-15,
            "{b:?}"
        );
        let rcond = rcond_one(2, &a0, &a, &mut lu.ipiv).unwrap();
        // ||A||_1 = 4 and ||A^-1||_1 = 4 / 5, so rcond = 5 / 16.
        assert!((rcond - 0.3125).abs() < 1e-15, "{rcond}");
    }

    #[test]
    fn an_exactly_singular_system_reports_its_zero_pivot() {
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![1.0, 1.0];
        assert_eq!(dgesv(2, 1, &mut a, &mut b), Err(GesvError::Singular(2)));
    }
}
