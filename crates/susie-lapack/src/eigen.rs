//! Reference LAPACK 3.12.0 `dsyevr`, called as R's `La_rs` calls it for
//! `eigen(x, symmetric = TRUE)`.
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_rs`), for the call sequence.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim, checked_iwork, checked_lwork, checked_square};

unsafe extern "C" {
    /// `DSYEVR` as gfortran exports it: every argument by reference, and the lengths of the
    /// three character arguments appended by value.
    fn dsyevr_(
        jobz: *const c_char,
        range: *const c_char,
        uplo: *const c_char,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        vl: *const c_double,
        vu: *const c_double,
        il: *const c_int,
        iu: *const c_int,
        abstol: *const c_double,
        m: *mut c_int,
        w: *mut c_double,
        z: *mut c_double,
        ldz: *const c_int,
        isuppz: *mut c_int,
        work: *mut c_double,
        lwork: *const c_int,
        iwork: *mut c_int,
        liwork: *const c_int,
        info: *mut c_int,
        jobz_len: usize,
        range_len: usize,
        uplo_len: usize,
    );
}

/// Every eigenvalue and eigenvector of a symmetric matrix, as `DSYEVR` returns them.
#[derive(Clone, Debug, PartialEq)]
pub struct Eigen {
    /// The eigenvalues in ascending order.
    pub values: Vec<f64>,
    /// The eigenvectors, column-major, column `k` belonging to `values[k]`.
    pub vectors: Vec<f64>,
}

/// `DSYEVR('V', 'A', 'L', ...)` with `abstol = 0`, after a workspace query, which is the call
/// `La_rs` makes for `eigen(x, symmetric = TRUE)`. `a` is `n` by `n`, column-major; only its
/// lower triangle is read, and the routine overwrites it.
///
/// The values must be finite, as R requires before the call: LAPACK's behaviour on NaN is not
/// part of what this crate reproduces, so such a matrix is refused.
pub fn dsyevr_all(n: usize, a: &mut [f64]) -> Result<Eigen, Error> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(Error::Shape {
            rows: n,
            cols: n,
            len: a.len(),
        });
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err(Error::NotFinite);
    }
    let order = checked_square(n, a.len())?;
    let isuppz_len = n.checked_mul(2).ok_or(Error::Order(n))?;
    checked_dim(isuppz_len)?;
    let (jobz, range, uplo) = (b'V' as c_char, b'A' as c_char, b'L' as c_char);
    let (vl, vu, abstol) = (0.0, 0.0, 0.0);
    let (il, iu) = (0, 0);
    let mut m = 0;
    let mut info = 0;
    let mut values = vec![0.0; n];
    let mut vectors = vec![0.0; a.len()];
    let mut isuppz = vec![0; isuppz_len];

    let mut call = |work: &mut [f64], lwork: c_int, iwork: &mut [c_int], liwork: c_int| -> c_int {
        // SAFETY: every pointer is to a live buffer of the size DSYEVR documents for these
        // arguments: `a` and `z` hold n * n values with leading dimension n, `w` holds n,
        // `isuppz` holds 2 * n, and `work` and `iwork` hold `lwork` and `liwork` values, or one
        // each for the workspace query. The routine keeps no pointer after it returns.
        unsafe {
            dsyevr_(
                &jobz,
                &range,
                &uplo,
                &order,
                a.as_mut_ptr(),
                &order,
                &vl,
                &vu,
                &il,
                &iu,
                &abstol,
                &mut m,
                values.as_mut_ptr(),
                vectors.as_mut_ptr(),
                &order,
                isuppz.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
                1,
                1,
                1,
            );
        }
        info
    };

    let (mut work_size, mut iwork_size) = ([0.0], [0]);
    match call(&mut work_size, -1, &mut iwork_size, -1) {
        0 => {}
        info => return Err(Error::info("dsyevr", info)),
    }
    let (work_len, lwork) = checked_lwork(work_size[0], n)?;
    let (iwork_len, liwork) = checked_iwork(iwork_size[0], n)?;
    let mut work = vec![0.0; work_len];
    let mut iwork = vec![0; iwork_len];
    match call(&mut work, lwork, &mut iwork, liwork) {
        0 => Ok(Eigen { values, vectors }),
        info => Err(Error::info("dsyevr", info)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_two_by_two_matrix_has_its_closed_form_eigenvalues() {
        let mut a = vec![2.0, 1.0, 1.0, 2.0];
        let eigen = dsyevr_all(2, &mut a).unwrap();
        assert_eq!(eigen.values, vec![1.0, 3.0]);
        let v = &eigen.vectors;
        assert!((v[0].abs() - 0.5f64.sqrt()).abs() < 1e-15, "{v:?}");
        assert!((v[0] + v[1]).abs() < 1e-15, "{v:?}");
        assert!((v[2] - v[3]).abs() < 1e-15, "{v:?}");
    }

    /// Orders above the blocked crossover reach dsytrd's blocked path and dormtr's string
    /// concatenation, which the C shim supplies.
    #[test]
    fn a_diagonal_matrix_of_order_200_returns_its_diagonal_sorted() {
        let n = 200;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i + i * n] = (n - i) as f64;
        }
        let eigen = dsyevr_all(n, &mut a).unwrap();
        for (k, value) in eigen.values.iter().enumerate() {
            assert!((value - (k + 1) as f64).abs() < 1e-11, "{k}: {value}");
        }
    }

    #[test]
    fn a_wrong_length_and_an_empty_matrix_are_refused() {
        assert_eq!(
            dsyevr_all(3, &mut [0.0; 8]),
            Err(Error::Shape {
                rows: 3,
                cols: 3,
                len: 8
            })
        );
        assert_eq!(dsyevr_all(0, &mut []), Err(Error::Order(0)));
    }
}
