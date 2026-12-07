//! Reference LAPACK 3.12.0 `dpstrf`, the pivoted Cholesky factorization, called as R's `La_chol`
//! calls it for `chol(x, pivot = TRUE, tol)`.
//!
//! The kernel gate matched the vendored sources bit for bit against the oracle's `chol()` on 79
//! matrices up to order 1001, the factor, the pivot, the rank and the warning included
//! (`docs/gates/chol-solve-gate.md`).
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_chol`), for the call sequence.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim, checked_square};

unsafe extern "C" {
    /// `DPSTRF` as gfortran exports it: every argument by reference, and the length of the
    /// character argument appended by value.
    fn dpstrf_(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        piv: *mut c_int,
        rank: *mut c_int,
        tol: *const c_double,
        work: *mut c_double,
        info: *mut c_int,
        uplo_len: usize,
    );
}

/// What `DPSTRF('U', ...)` leaves besides the factor it writes over `a`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pstrf {
    /// The pivot, 1-based as LAPACK and R give it.
    pub pivot: Vec<i32>,
    /// The computed rank.
    pub rank: usize,
    /// `INFO > 0`: the matrix is rank-deficient or not positive definite. R warns on it.
    pub deficient: bool,
}

/// `DPSTRF('U', n, a, n, piv, rank, tol, work, info)` with a work array of `2 n`, which is the
/// call `La_chol` makes. `a` is `n` by `n`, column-major; the routine reads and overwrites its
/// upper triangle, and `La_chol` zeroes the lower triangle first, which the caller does.
///
/// R checks neither symmetry nor finiteness here, and neither does this function: the gate
/// covers NaN and infinite entries. A negative `INFO` is `Error::Info`, as R stops on it.
pub fn dpstrf_upper(n: usize, a: &mut [f64], tol: f64) -> Result<Pstrf, Error> {
    let order = checked_square(n, a.len())?;
    let work_len = n.checked_mul(2).ok_or(Error::Order(n))?;
    checked_dim(work_len)?;
    let uplo = b'U' as c_char;
    let mut pivot: Vec<c_int> = vec![0; n];
    let mut work = vec![0.0; work_len];
    let (mut rank, mut info) = (0, 0);
    // SAFETY: `a` holds n * n values with leading dimension n, `piv` holds n and `work` holds
    // 2 n, the sizes DPSTRF documents. The routine keeps no pointer after it returns.
    unsafe {
        dpstrf_(
            &uplo,
            &order,
            a.as_mut_ptr(),
            &order,
            pivot.as_mut_ptr(),
            &mut rank,
            &tol,
            work.as_mut_ptr(),
            &mut info,
            1,
        );
    }
    if info < 0 {
        return Err(Error::info("dpstrf", info));
    }
    let rank = usize::try_from(rank).map_err(|_| Error::info("dpstrf", info))?;
    Ok(Pstrf {
        pivot,
        rank,
        deficient: info > 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_positive_definite_matrix_has_full_rank_and_rebuilds() {
        // (4 2; 2 3): the larger diagonal entry pivots first, so piv = (1, 2).
        let mut a = vec![4.0, 0.0, 2.0, 3.0];
        let f = dpstrf_upper(2, &mut a, -1.0).unwrap();
        assert_eq!(
            f,
            Pstrf {
                pivot: vec![1, 2],
                rank: 2,
                deficient: false
            }
        );
        assert_eq!(a[0], 2.0);
        assert_eq!(a[2], 1.0);
        assert!((a[3] - 2f64.sqrt()).abs() < 1e-15, "{a:?}");
    }

    #[test]
    fn a_rank_one_matrix_is_flagged_deficient() {
        let mut a = vec![1.0, 0.0, 1.0, 1.0];
        let f = dpstrf_upper(2, &mut a, -1.0).unwrap();
        assert_eq!(f.rank, 1);
        assert!(f.deficient);
    }

    #[test]
    fn a_wrong_length_and_an_empty_matrix_are_refused() {
        assert_eq!(
            dpstrf_upper(2, &mut [0.0; 3], -1.0),
            Err(Error::Shape {
                rows: 2,
                cols: 2,
                len: 3
            })
        );
        assert_eq!(dpstrf_upper(0, &mut [], -1.0), Err(Error::Order(0)));
    }
}
