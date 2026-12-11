//! Reference LAPACK 3.12.0 `dgesdd` with job `"O"` on a square matrix, called as irlba 2.3.7's
//! `irlb` calls it on its projected bidiagonal matrix.
//!
//! Derived from: irlba 2.3.7 `src/irlb.c` (`irlb`), for the call: `BU` passed as both `A` and
//! `U`, a fixed `LWORK` of `7 * work * (1 + work)` with no workspace query, and `INFO` ignored.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim};

unsafe extern "C" {
    /// `DGESDD` as gfortran exports it, the length of the character argument appended by value.
    fn dgesdd_(
        jobz: *const c_char,
        m: *const c_int,
        n: *const c_int,
        a: *mut c_double,
        lda: *const c_int,
        s: *mut c_double,
        u: *mut c_double,
        ldu: *const c_int,
        vt: *mut c_double,
        ldvt: *const c_int,
        work: *mut c_double,
        lwork: *const c_int,
        iwork: *mut c_int,
        info: *mut c_int,
        jobz_len: usize,
    );
}

/// `DGESDD('O', N, N, A, N, S, A, N, VT, N, WORK, LWORK, IWORK, INFO)` with `LWORK = 7N(N + 1)`,
/// as irlba's `irlb` makes it. On return `a` holds the left singular vectors, `s` the singular
/// values in decreasing order and `vt` the transposed right singular vectors, all `n` by `n`
/// column-major. The return value is LAPACK's `INFO`, which irlba ignores.
///
/// Values must be finite: LAPACK's behaviour on NaN is not part of what this crate reproduces.
pub fn dgesdd_o_square(
    n: usize,
    a: &mut [f64],
    s: &mut [f64],
    vt: &mut [f64],
) -> Result<i32, Error> {
    let order = checked_dim(n)?;
    let lwork = n
        .checked_add(1)
        .and_then(|n1| n1.checked_mul(7 * n))
        .and_then(|w| c_int::try_from(w).ok())
        .ok_or(Error::Order(n))?;
    if n.checked_mul(n) != Some(a.len()) {
        return Err(Error::Shape {
            rows: n,
            cols: n,
            len: a.len(),
        });
    }
    assert!(
        s.len() == n && vt.len() == n * n,
        "dgesdd_o_square: s and vt must hold n and n * n values"
    );
    if !a.iter().all(|v| v.is_finite()) {
        return Err(Error::NotFinite);
    }
    let jobz = b'O' as c_char;
    let mut info = 0;
    let mut work = vec![0.0; lwork as usize];
    let mut iwork: Vec<c_int> = vec![0; 8 * n];
    let a = a.as_mut_ptr();
    // SAFETY: `a` holds n * n values with leading dimension n; `U` is not referenced for job "O"
    // with M >= N, so passing `a` again, as irlb does, aliases nothing that is written. `s` holds
    // n values, `vt` n * n with leading dimension n, `work` LWORK values and `iwork` the 8n
    // integers DGESDD documents. The routine keeps no pointer after it returns.
    unsafe {
        dgesdd_(
            &jobz,
            &order,
            &order,
            a,
            &order,
            s.as_mut_ptr(),
            a,
            &order,
            vt.as_mut_ptr(),
            &order,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
            1,
        );
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_o_overwrites_a_with_u_and_reconstructs_the_matrix() {
        let n = 4;
        let orig: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 11) as f64 - 5.0)
            .collect();
        let mut a = orig.clone();
        let (mut s, mut vt) = (vec![0.0; n], vec![0.0; n * n]);
        assert_eq!(dgesdd_o_square(n, &mut a, &mut s, &mut vt), Ok(0));
        assert!(s.windows(2).all(|w| w[0] >= w[1]), "{s:?}");
        for i in 0..n {
            for j in 0..n {
                let x: f64 = (0..n).map(|k| a[i + k * n] * s[k] * vt[k + j * n]).sum();
                assert!((x - orig[i + j * n]).abs() < 1e-12, "({i}, {j})");
            }
        }
    }

    #[test]
    fn a_wrong_length_and_a_nan_are_refused() {
        let (mut s, mut vt) = (vec![0.0; 2], vec![0.0; 4]);
        assert_eq!(
            dgesdd_o_square(2, &mut [0.0; 3], &mut s, &mut vt),
            Err(Error::Shape {
                rows: 2,
                cols: 2,
                len: 3
            })
        );
        let mut a = [1.0, f64::NAN, 0.0, 1.0];
        assert_eq!(
            dgesdd_o_square(2, &mut a, &mut s, &mut vt),
            Err(Error::NotFinite)
        );
    }
}
