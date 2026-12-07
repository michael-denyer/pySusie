//! R's least-squares QR: LINPACK `dqrdc2` (Householder QR with R's limited column pivoting),
//! `dqrsl` and `dqrls`, and the `.lm.fit` wrapper `Cdqrls` that calls them.
//!
//! Derived from: R 4.5.2 src/appl/dqrdc2.f, src/appl/dqrsl.f, src/appl/dqrls.f and
//! src/library/stats/src/lm.c (`Cdqrls`), read at the 4.5.2 release commit `de4b0ef` of R's
//! source mirror.
//!
//! The oracle's `libR.so` calls `ddot`, `daxpy`, `dscal` and `dnrm2` from the reference BLAS
//! ([`super::refblas`]). The x86_64 Linux build has no fused multiply-add; the macOS arm64 one
//! fuses `dqrdc2`'s norm downdate alone ([`FusedSite::LinpackQrNorm`]).
//! `max(tt, 0)` compiles to `maxsd`, which gives 0 for a NaN `tt`, and `sign(nrmxl, x(l,l))` to a
//! copysign.

use super::profile::{FusedSite, OracleProfile};
use super::refblas::{daxpy, ddot, dnrm2, dscal};

/// `dqrdc2(x, n, n, p, tol, k, qraux, jpvt, work)` on the column-major `n` by `p` matrix `x`.
/// Returns the rank `k`; `x`, `qraux` and `jpvt` are overwritten as in R.
pub fn dqrdc2<P: OracleProfile>(
    x: &mut [f64],
    n: usize,
    p: usize,
    tol: f64,
    qraux: &mut [f64],
    jpvt: &mut [i32],
) -> usize {
    assert_eq!(x.len(), n * p, "dqrdc2: x is n by p");
    let mut work1 = vec![0.0; p];
    let mut work2 = vec![0.0; p];
    if n > 0 {
        for j in 0..p {
            qraux[j] = dnrm2::<P>(n, &x[j * n..], 1);
            work1[j] = qraux[j];
            work2[j] = qraux[j];
            if work2[j] == 0.0 {
                work2[j] = 1.0;
            }
        }
    }
    // 1-based indices below, as in the Fortran; column l starts at x[(l - 1) * n].
    let at = |i: usize, j: usize| (i - 1) + (j - 1) * n;
    let lup = n.min(p);
    let mut k = p + 1;
    for l in 1..=lup {
        // Cycle negligible columns to the right edge until one with a non-negligible norm is
        // found; `l >= k` stops the cycling.
        while !(l >= k || qraux[l - 1] >= work2[l - 1] * tol) {
            for i in 1..=n {
                let t = x[at(i, l)];
                for j in l + 1..=p {
                    x[at(i, j - 1)] = x[at(i, j)];
                }
                x[at(i, p)] = t;
            }
            let i = jpvt[l - 1];
            let t = qraux[l - 1];
            let tt = work1[l - 1];
            let ttt = work2[l - 1];
            for j in l + 1..=p {
                jpvt[j - 2] = jpvt[j - 1];
                qraux[j - 2] = qraux[j - 1];
                work1[j - 2] = work1[j - 1];
                work2[j - 2] = work2[j - 1];
            }
            jpvt[p - 1] = i;
            qraux[p - 1] = t;
            work1[p - 1] = tt;
            work2[p - 1] = ttt;
            k -= 1;
        }
        if l == n {
            continue;
        }
        // The Householder transformation for column l.
        let len = n - l + 1;
        let ll = at(l, l);
        let mut nrmxl = dnrm2::<P>(len, &x[ll..], 1);
        if nrmxl == 0.0 {
            continue;
        }
        if x[ll] != 0.0 {
            nrmxl = nrmxl.copysign(x[ll]);
        }
        dscal(len, 1.0 / nrmxl, &mut x[ll..], 1);
        x[ll] += 1.0;
        // Apply it to the remaining columns, updating their norms.
        for j in l + 1..=p {
            let lj = at(l, j);
            let (left, right) = x.split_at_mut(lj);
            let v = &left[ll..ll + len];
            let col = &mut right[..len];
            let t = -(ddot::<P>(len, v, 1, col, 1) / v[0]);
            daxpy::<P>(t, v, col);
            if qraux[j - 1] != 0.0 {
                let u = col[0].abs() / qraux[j - 1];
                let tt = P::sub_mul(FusedSite::LinpackQrNorm, 1.0, u, u);
                let t = if tt > 0.0 { tt } else { 0.0 };
                if t.abs() >= 1e-6 {
                    qraux[j - 1] *= t.sqrt();
                } else {
                    qraux[j - 1] = dnrm2::<P>(n - l, &col[1..], 1);
                    work1[j - 1] = qraux[j - 1];
                }
            }
        }
        // Save the transformation.
        qraux[l - 1] = x[ll];
        x[ll] = -nrmxl;
    }
    (k - 1).min(n)
}

/// What `dqrsl` computes, from the decimal digits of its `job` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QrJob {
    pub qy: bool,
    pub qty: bool,
    pub b: bool,
    pub rsd: bool,
    pub xb: bool,
}

impl QrJob {
    /// The flags of `job = abcde`.
    pub fn from_code(job: u32) -> QrJob {
        QrJob {
            qy: job / 10000 != 0,
            qty: !job.is_multiple_of(10000),
            b: (job % 1000) / 100 != 0,
            rsd: (job % 100) / 10 != 0,
            xb: !job.is_multiple_of(10),
        }
    }
}

/// The outputs of one `dqrsl` call. Vectors not requested are left as passed in.
pub struct QrSolve<'a> {
    pub qy: &'a mut [f64],
    pub qty: &'a mut [f64],
    pub b: &'a mut [f64],
    pub rsd: &'a mut [f64],
    pub xb: &'a mut [f64],
}

/// `dqrsl(x, n, n, k, qraux, y, qy, qty, b, rsd, xb, job, info)` on the output of [`dqrdc2`].
/// Returns `info`: 0, or the 1-based index of the first zero diagonal entry of `r` when `b` was
/// requested. `x` is restored on return, as the Fortran restores each diagonal entry it borrows.
pub fn dqrsl<P: OracleProfile>(
    x: &mut [f64],
    n: usize,
    k: usize,
    qraux: &[f64],
    y: &[f64],
    job: QrJob,
    out: QrSolve<'_>,
) -> usize {
    let QrSolve {
        qy,
        qty,
        b,
        rsd,
        xb,
    } = out;
    let mut info = 0;
    let ju = k.min(n.saturating_sub(1));
    let at = |i: usize, j: usize| (i - 1) + (j - 1) * n;
    if n == 1 && k == 1 {
        // Special action when n = 1.
        if job.qy {
            qy[0] = y[0];
        }
        if job.qty {
            qty[0] = y[0];
        }
        if job.xb {
            xb[0] = y[0];
        }
        if job.b {
            if x[0] != 0.0 {
                b[0] = y[0] / x[0];
            } else {
                info = 1;
            }
        }
        if job.rsd {
            rsd[0] = 0.0;
        }
        return info;
    }
    // Applies Householder transformation j to v[j-1..n], borrowing qraux(j) as the diagonal.
    let reflect = |x: &mut [f64], j: usize, v: &mut [f64]| {
        let jj = at(j, j);
        let temp = x[jj];
        x[jj] = qraux[j - 1];
        let len = n - j + 1;
        let h = &x[jj..jj + len];
        let t = -(ddot::<P>(len, h, 1, &v[j - 1..], 1) / h[0]);
        daxpy::<P>(t, h, &mut v[j - 1..n]);
        x[jj] = temp;
    };
    if job.qy {
        qy[..n].copy_from_slice(&y[..n]);
    }
    if job.qty {
        qty[..n].copy_from_slice(&y[..n]);
    }
    if job.qy {
        for jj in 1..=ju {
            let j = ju - jj + 1;
            if qraux[j - 1] != 0.0 {
                reflect(x, j, qy);
            }
        }
    }
    if job.qty {
        for j in 1..=ju {
            if qraux[j - 1] != 0.0 {
                reflect(x, j, qty);
            }
        }
    }
    if job.b {
        b[..k].copy_from_slice(&qty[..k]);
    }
    let kp1 = k + 1;
    if job.xb {
        xb[..k].copy_from_slice(&qty[..k]);
    }
    if job.rsd && k < n {
        rsd[k..n].copy_from_slice(&qty[k..n]);
    }
    if job.xb && kp1 <= n {
        xb[k..n].fill(0.0);
    }
    if job.rsd {
        rsd[..k].fill(0.0);
    }
    if job.b {
        for jj in 1..=k {
            let j = k - jj + 1;
            let d = x[at(j, j)];
            if d == 0.0 {
                info = j;
                break;
            }
            b[j - 1] /= d;
            if j != 1 {
                let t = -b[j - 1];
                let col = &x[at(1, j)..at(1, j) + (j - 1)];
                daxpy::<P>(t, col, &mut b[..j - 1]);
            }
        }
    }
    if job.rsd || job.xb {
        for jj in 1..=ju {
            let j = ju - jj + 1;
            if qraux[j - 1] != 0.0 {
                if job.rsd {
                    reflect(x, j, rsd);
                }
                if job.xb {
                    reflect(x, j, xb);
                }
            }
        }
    }
    info
}

/// The outputs of `dqrls`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dqrls {
    /// The `dqrdc2` output, `n` by `p`.
    pub qr: Vec<f64>,
    /// `p` by `ny`, in pivoted order; entries past the rank are 0.
    pub coefficients: Vec<f64>,
    /// `n` by `ny`.
    pub residuals: Vec<f64>,
    /// `Q**T y`, `n` by `ny`.
    pub effects: Vec<f64>,
    pub rank: usize,
    /// 1-based original column of each pivoted column.
    pub pivot: Vec<i32>,
    pub qraux: Vec<f64>,
}

/// `dqrls(x, n, p, y, ny, tol, b, rsd, qty, k, jpvt, qraux, work)` for the column-major `n` by
/// `p` matrix `x` and `n` by `ny` responses `y`.
pub fn dqrls<P: OracleProfile>(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    ny: usize,
    tol: f64,
) -> Dqrls {
    let mut qr = x.to_vec();
    let mut qraux = vec![0.0; p];
    let columns = i32::try_from(p).expect("dqrls: R's integer p holds at most i32::MAX columns");
    let mut pivot: Vec<i32> = (1..=columns).collect();
    let k = dqrdc2::<P>(&mut qr, n, p, tol, &mut qraux, &mut pivot);
    // `Cdqrls` passes shallow duplicates of `y` as `rsd` and `qty`, and an uninitialized `b`.
    let mut b = vec![0.0; p * ny];
    let mut rsd = y.to_vec();
    let mut qty = y.to_vec();
    if k > 0 {
        let job = QrJob::from_code(1110);
        for jj in 0..ny {
            let col = jj * n..(jj + 1) * n;
            // `rsd` and `xb` are the same array in the Fortran call; `xb` is never requested.
            dqrsl::<P>(
                &mut qr,
                n,
                k,
                &qraux,
                &y[col.clone()],
                job,
                QrSolve {
                    qy: &mut [],
                    qty: &mut qty[col.clone()],
                    b: &mut b[jj * p..(jj + 1) * p],
                    rsd: &mut rsd[col],
                    xb: &mut [],
                },
            );
        }
    } else {
        rsd.copy_from_slice(y);
    }
    for jj in 0..ny {
        b[jj * p + k..(jj + 1) * p].fill(0.0);
    }
    Dqrls {
        qr,
        coefficients: b,
        residuals: rsd,
        effects: qty,
        rank: k,
        pivot,
        qraux,
    }
}

/// `.lm.fit(x, y, tol)`, R's `Cdqrls` with `check = TRUE`, or `lm.fit`'s call with
/// `check = FALSE`. `y` holds `ny = len / n` responses. Errors carry R's message, except the one
/// for more columns than R's integer holds, which no R matrix has.
pub fn lm_fit<P: OracleProfile>(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    tol: f64,
    check: bool,
) -> Result<Dqrls, String> {
    if i32::try_from(p).is_err() {
        return Err(format!("'x' has {p} columns, more than R's integer holds"));
    }
    if n.checked_mul(p) != Some(x.len()) {
        return Err(format!(
            "dimensions of 'x' ({n},{p}) do not match its length ({})",
            x.len()
        ));
    }
    let ny = y.len().checked_div(n).unwrap_or(0);
    if check && n * ny != y.len() {
        return Err(format!(
            "dimensions of 'x' ({n},{p}) and 'y' ({}) do not match",
            y.len()
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("NA/NaN/Inf in 'x'".into());
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err("NA/NaN/Inf in 'y'".into());
    }
    Ok(dqrls::<P>(x, n, p, &y[..n * ny], ny, tol))
}

/// Whether `dqrls` moved any column, `Cdqrls`'s `pivoted`.
pub fn pivoted(pivot: &[i32]) -> bool {
    pivot.iter().enumerate().any(|(i, &v)| v != i as i32 + 1)
}

#[cfg(test)]
mod tests {
    use super::super::profile::Binary64;
    use super::*;

    #[test]
    fn dqrsl_job_digits() {
        let j = QrJob::from_code(1110);
        assert_eq!(
            j,
            QrJob {
                qy: false,
                qty: true,
                b: true,
                rsd: true,
                xb: false
            }
        );
    }

    #[test]
    fn a_zero_column_is_pivoted_out() {
        let x = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let fit = dqrls::<Binary64>(&x, 3, 2, &[1.0, 2.0, 3.0], 1, 1e-7);
        assert_eq!(fit.rank, 1);
        assert_eq!(fit.pivot, vec![1, 2]);
        assert_eq!(fit.coefficients[1], 0.0);
    }

    #[test]
    fn rank_zero_keeps_the_response_as_residuals_and_fits_zero() {
        for n in 0..=3 {
            let y = &[1., 2., 3.][..n];
            let (mut qy, mut qty, mut rsd, mut xb) =
                (vec![9.; n], vec![9.; n], vec![9.; n], vec![9.; n]);
            let info = dqrsl::<Binary64>(
                &mut [],
                n,
                0,
                &[],
                y,
                QrJob::from_code(11111),
                QrSolve {
                    qy: &mut qy,
                    qty: &mut qty,
                    b: &mut [],
                    rsd: &mut rsd,
                    xb: &mut xb,
                },
            );
            assert_eq!(info, 0);
            assert_eq!(qy, y);
            assert_eq!(qty, y);
            assert_eq!(rsd, y);
            assert_eq!(xb, vec![0.; n]);
        }
    }

    #[test]
    fn malformed_design_dimensions_are_rejected_before_qr() {
        for check in [true, false] {
            assert!(lm_fit::<Binary64>(&[], 2, 2, &[1.0, 2.0], 1e-7, check).is_err());
            assert!(lm_fit::<Binary64>(&[], usize::MAX, 2, &[], 1e-7, check).is_err());
        }
    }

    /// With no rows, `x` is empty for any `p`, so only the column count stops a `p` that R's
    /// integer cannot hold; `p as i32` once wrapped it to an empty pivot.
    #[test]
    fn more_columns_than_r_can_count_are_rejected_before_qr() {
        let p = i32::MAX as usize + 1;
        for check in [true, false] {
            assert!(lm_fit::<Binary64>(&[], 0, p, &[], 1e-7, check).is_err());
        }
        let fit = lm_fit::<Binary64>(&[], 0, 3, &[], 1e-7, true).expect("no rows, three columns");
        assert_eq!(fit.pivot, [1, 2, 3]);
    }
}

#[cfg(kani)]
mod proofs;
