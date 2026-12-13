//! Reference LAPACK 3.12.0 `dgesdd` with job `"S"`, called as R's `La_svd` calls it.
//!
//! The svd gate matched the vendored sources bit for bit against the oracle's `La.svd()` on
//! 106 matrices (`docs/gates/svd-gate.md`). `La.svd` picks job `"S"` whenever `nu` and `nv`
//! are at most `min(n, p)`, which covers every call susieR makes; the other jobs take other
//! branches of the routine, which the gate did not check, so they are not bound.
//!
//! Derived from: R 4.5.2 src/modules/lapack/Lapack.c (`La_svd`), for the call sequence.

use std::ffi::{c_char, c_double, c_int};

use super::{Error, checked_dim, checked_lwork};

unsafe extern "C" {
    /// `DGESDD` as gfortran exports it: every argument by reference, and the length of the
    /// character argument appended by value.
    pub(super) fn dgesdd_(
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

/// The thin singular value decomposition `a = u diag(d) vt` that `DGESDD` returns for job `"S"`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// The `min(m, n)` singular values, in decreasing order.
    pub d: Vec<f64>,
    /// `m` by `min(m, n)`, column-major.
    pub u: Vec<f64>,
    /// `min(m, n)` by `n`, column-major.
    pub vt: Vec<f64>,
}

/// `MINWRK`, the least workspace `DGESDD` takes for job `"S"` on a `k` by `l` or `l` by `k`
/// matrix with `k <= l`: paths 3 and 3t when `l >= MNTHR = INT(k * 11 / 6)`, else paths 5s and
/// 5ts, with `BDSPAC = 3k^2 + 4k`. The routine forms it in 32-bit INTEGER, where a larger value
/// wraps and passes its own `LWORK < MINWRK` check, so the caller refuses such a size.
fn min_lwork(k: usize, l: usize) -> u128 {
    let (k, l) = (k as u128, l as u128);
    let bdspac = 3 * k * k + 4 * k;
    if l >= k * 11 / 6 {
        bdspac + k * k + 3 * k
    } else {
        3 * k + l.max(bdspac)
    }
}

/// `DGESDD('S', ...)` after a workspace query, with an integer workspace of `8 * min(m, n)`,
/// which is the call `La_svd` makes for `La.svd(x)`. `a` is `m` by `n`, column-major, and the
/// routine overwrites it.
///
/// The values must be finite, as R requires before the call: LAPACK's behaviour on NaN is not
/// part of what this crate reproduces, so such a matrix is refused. A non-zero `INFO` from
/// either call is `Error::Info`, as R stops on it. A size whose workspace does not fit LAPACK's
/// 32-bit integers is `Error::Order(min(m, n))`, refused before anything is allocated.
pub fn dgesdd_s(m: usize, n: usize, a: &mut [f64]) -> Result<Svd, Error> {
    let (rows, cols) = (checked_dim(m)?, checked_dim(n)?);
    let k = m.min(n);
    if c_int::try_from(min_lwork(k, m.max(n))).is_err() {
        return Err(Error::Order(k));
    }
    if m.checked_mul(n) != Some(a.len()) {
        return Err(Error::Shape {
            rows: m,
            cols: n,
            len: a.len(),
        });
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err(Error::NotFinite);
    }
    let ld_vt = rows.min(cols);
    let iwork_len = k.checked_mul(8).ok_or(Error::Order(k))?;
    checked_dim(iwork_len)?;
    let jobz = b'S' as c_char;
    let mut info = 0;
    let mut d = vec![0.0; k];
    let mut u = vec![0.0; m * k];
    let mut vt = vec![0.0; k * n];
    let mut iwork: Vec<c_int> = vec![0; iwork_len];

    let mut call = |work: &mut [f64], lwork: c_int| -> c_int {
        // SAFETY: every pointer is to a live buffer of the size DGESDD documents for job "S":
        // `a` holds m * n values with leading dimension m, `s` holds min(m, n), `u` holds
        // m * min(m, n) with leading dimension m, `vt` holds min(m, n) * n with leading
        // dimension min(m, n), `iwork` holds 8 * min(m, n), and `work` holds `lwork` values, or
        // one for the workspace query. The routine keeps no pointer after it returns.
        unsafe {
            dgesdd_(
                &jobz,
                &rows,
                &cols,
                a.as_mut_ptr(),
                &rows,
                d.as_mut_ptr(),
                u.as_mut_ptr(),
                &rows,
                vt.as_mut_ptr(),
                &ld_vt,
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &mut info,
                1,
            );
        }
        info
    };

    let mut size = [0.0];
    match call(&mut size, -1) {
        0 => {}
        code => return Err(Error::info("dgesdd", code)),
    }
    // lwork = (int) tmp: C truncates toward zero. The query returns at least MINWRK.
    let (work_len, lwork) = checked_lwork(size[0], k)?;
    let mut work = vec![0.0; work_len];
    match call(&mut work, lwork) {
        0 => Ok(Svd { d, u, vt }),
        code => Err(Error::info("dgesdd", code)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diagonal_matrix_has_its_diagonal_as_singular_values() {
        let mut a = vec![3.0, 0.0, 0.0, 0.0, 4.0, 0.0];
        let svd = dgesdd_s(3, 2, &mut a).unwrap();
        assert!(
            (svd.d[0] - 4.0).abs() < 1e-12 && (svd.d[1] - 3.0).abs() < 1e-12,
            "{:?}",
            svd.d
        );
        assert_eq!(svd.u.len(), 6);
        assert_eq!(svd.vt.len(), 4);
    }

    /// What the workspace query returns in `WORK(1)` for an `m` by `n` matrix.
    fn queried_lwork(m: c_int, n: c_int) -> f64 {
        let jobz = b'S' as c_char;
        let mut one = [0.0];
        let mut iwork = [0];
        let (mut work, mut info) = ([0.0], 0);
        // SAFETY: with LWORK = -1 DGESDD only checks its arguments and writes WORK(1); it reads
        // no other array, so the one-element buffers stand in for every matrix.
        unsafe {
            dgesdd_(
                &jobz,
                &m,
                &n,
                one.as_mut_ptr(),
                &m,
                one.as_mut_ptr(),
                one.as_mut_ptr(),
                &m,
                one.as_mut_ptr(),
                &m.min(n),
                work.as_mut_ptr(),
                &-1,
                iwork.as_mut_ptr(),
                &mut info,
                1,
            );
        }
        assert_eq!(info, 0, "{m} by {n}");
        work[0]
    }

    #[test]
    fn the_workspace_floor_is_the_one_dgesdd_queries_at_the_edge_of_its_integers() {
        // Paths 3 and 3t, then 5s and 5ts, each at the largest k whose workspace fits; at that
        // size the bidiagonal workspace outweighs every blocked term of the query.
        for (m, n) in [
            (42476, 23169),
            (23169, 42476),
            (42475, 23169),
            (23169, 42475),
            (26753, 26753),
        ] {
            let k = m.min(n) as usize;
            let floor = min_lwork(k, m.max(n) as usize);
            assert_eq!(queried_lwork(m, n), floor as f64, "{m} by {n}");
        }
    }

    #[test]
    fn a_workspace_beyond_lapacks_integers_is_refused_before_any_allocation() {
        // 44000 by 24000 needs 4k^2 + 7k = 2,304,168,000 doubles, which DGESDD's INTEGER wraps to
        // -1,990,799,296; 26755 by 26755 needs 3k^2 + 7k, which wraps to a small positive size.
        for (m, n, k) in [
            (44000, 24000, 24000),
            (24000, 44000, 24000),
            (26755, 26755, 26755),
        ] {
            assert_eq!(dgesdd_s(m, n, &mut []), Err(Error::Order(k)), "{m} by {n}");
        }
        assert_eq!(
            dgesdd_s(26753, 26753, &mut []),
            Err(Error::Shape {
                rows: 26753,
                cols: 26753,
                len: 0
            })
        );
    }

    #[test]
    fn a_wrong_length_an_empty_matrix_and_a_nan_are_refused() {
        assert_eq!(
            dgesdd_s(3, 2, &mut [0.0; 5]),
            Err(Error::Shape {
                rows: 3,
                cols: 2,
                len: 5
            })
        );
        assert_eq!(dgesdd_s(0, 2, &mut []), Err(Error::Order(0)));
        assert_eq!(dgesdd_s(1, 1, &mut [f64::NAN]), Err(Error::NotFinite));
    }
}
