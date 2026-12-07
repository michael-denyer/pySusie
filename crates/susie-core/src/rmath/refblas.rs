//! The reference BLAS routines that R's LINPACK QR and `backsolve` call, as the oracle's Ubuntu
//! `libblas3` runs them: level 1 (`ddot`, `daxpy`, `dscal`, `dnrm2`) and `dtrsm` from the left.
//!
//! Derived from: Reference-LAPACK 3.12.0 BLAS/SRC/ddot.f, daxpy.f, dscal.f, dnrm2.f90 and
//! dtrsm.f, the sources of the oracle's
//! `/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0`.
//!
//! The x86_64 Linux oracle's build has no fused multiply-add (no `vfmadd` anywhere in
//! `libblas.so.3.12.0`), so every update is a product rounded, then a sum rounded. The macOS arm64
//! oracle runs R's own `libRblas.0.dylib` (`src/extra/blas/blas.f` and `blas2.f90`, the same
//! routines), whose GNU Fortran fused every update ([`FusedSite::RefBlasUpdate`]). `ddot` unrolls
//! by five, but Fortran adds left to right, so the disassembly is one sequential chain from `+0`
//! in either branch; one loop reproduces both. Strides are positive: no caller passes a negative
//! one.

use super::profile::{FusedSite, OracleProfile};

/// `DDOT(N, DX, INCX, DY, INCY)`: `dtemp = dtemp + dx(i) * dy(i)` from `+0`, in order.
pub fn ddot<P: OracleProfile>(n: usize, dx: &[f64], incx: usize, dy: &[f64], incy: usize) -> f64 {
    let mut dtemp = 0.0;
    for i in 0..n {
        dtemp = P::add_mul(FusedSite::RefBlasUpdate, dtemp, dx[i * incx], dy[i * incy]);
    }
    dtemp
}

/// `DAXPY(N, DA, DX, 1, DY, 1)`: `dy(i) = dy(i) + da * dx(i)`. Returns at once when `da` is 0,
/// which keeps a `-0` in `dy` that the update would turn into `+0`.
pub fn daxpy<P: OracleProfile>(da: f64, dx: &[f64], dy: &mut [f64]) {
    debug_assert_eq!(dx.len(), dy.len());
    if dy.is_empty() || da == 0.0 {
        return;
    }
    for (y, &x) in dy.iter_mut().zip(dx) {
        *y = P::add_mul(FusedSite::RefBlasUpdate, *y, da, x);
    }
}

/// `DSCAL(N, DA, DX, INCX)`: `dx(i) = da * dx(i)`. Returns at once when `da` is 1.
pub fn dscal(n: usize, da: f64, dx: &mut [f64], incx: usize) {
    if n == 0 || da == 1.0 {
        return;
    }
    for i in 0..n {
        dx[i * incx] *= da;
    }
}

// Blue's scaling constants for binary64 (radix 2, minexponent -1021, maxexponent 1024, 53 digits).
/// `tsml = 2**ceiling((minexponent - 1) / 2)`.
const TSML: f64 = f64::from_bits(((1023 - 511) as u64) << 52);
/// `tbig = 2**floor((maxexponent - digits + 1) / 2)`.
const TBIG: f64 = f64::from_bits(((1023 + 486) as u64) << 52);
/// `ssml = 2**(-floor((minexponent - digits) / 2))`.
const SSML: f64 = f64::from_bits(((1023 + 537) as u64) << 52);
/// `sbig = 2**(-ceiling((maxexponent + digits - 1) / 2))`.
const SBIG: f64 = f64::from_bits(((1023 - 538) as u64) << 52);

/// `DNRM2(N, X, INCX)` from `dnrm2.f90`: Blue's algorithm with three accumulators, one for values
/// above `tbig` scaled down by `sbig`, one for values below `tsml` scaled up by `ssml` (kept only
/// until a big value appears), and one for the rest unscaled.
pub fn dnrm2<P: OracleProfile>(n: usize, x: &[f64], incx: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut notbig = true;
    let (mut asml, mut amed, mut abig) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let ax = x[i * incx].abs();
        if ax > TBIG {
            let s = ax * SBIG;
            abig = P::add_mul(FusedSite::RefBlasUpdate, abig, s, s);
            notbig = false;
        } else if ax < TSML {
            if notbig {
                let s = ax * SSML;
                asml = P::add_mul(FusedSite::RefBlasUpdate, asml, s, s);
            }
        } else {
            amed = P::add_mul(FusedSite::RefBlasUpdate, amed, ax, ax);
        }
    }
    let (scl, sumsq);
    // `amed > maxN` cannot hold for a binary64 and `amed /= amed` is the NaN test; both are kept.
    let amed_used = amed > 0.0 || amed > f64::MAX || amed.is_nan();
    if abig > 0.0 {
        if amed_used {
            abig = P::add_mul(FusedSite::RefBlasUpdate, abig, amed * SBIG, SBIG);
        }
        scl = 1.0 / SBIG;
        sumsq = abig;
    } else if asml > 0.0 {
        if amed_used {
            let amed = amed.sqrt();
            let asml = asml.sqrt() / SSML;
            let (ymin, ymax) = if asml > amed {
                (amed, asml)
            } else {
                (asml, amed)
            };
            scl = 1.0;
            let r = ymin / ymax;
            sumsq = ymax * ymax * P::add_mul(FusedSite::RefBlasUpdate, 1.0, r, r);
        } else {
            scl = 1.0 / SSML;
            sumsq = asml;
        }
    } else {
        scl = 1.0;
        sumsq = amed;
    }
    scl * sumsq.sqrt()
}

/// A column-major matrix inside a buffer: element `(i, j)` at `off + i + j * ld`.
#[derive(Clone, Copy, Debug)]
pub struct At {
    pub off: usize,
    pub ld: usize,
}

impl At {
    #[inline(always)]
    pub fn ix(self, i: usize, j: usize) -> usize {
        self.off + i + j * self.ld
    }
}

/// Which triangle of `A` a triangular routine reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uplo {
    Upper,
    Lower,
}

/// `DTRSM('L', UPLO, TRANSA, 'N', M, N, ALPHA, A, LDA, B, LDB)`: `B := alpha * inv(op(A)) * B`
/// for an `m` by `m` triangular `A` with a non-unit diagonal, overwriting the `m` by `n` matrix
/// `B`. `transpose` selects `op(A) = A**T`.
#[allow(clippy::too_many_arguments)]
pub fn dtrsm_left<P: OracleProfile>(
    uplo: Uplo,
    transpose: bool,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    at: At,
    b: &mut [f64],
    bt: At,
) {
    if m == 0 || n == 0 {
        return;
    }
    if alpha == 0.0 {
        for j in 0..n {
            for i in 0..m {
                b[bt.ix(i, j)] = 0.0;
            }
        }
        return;
    }
    let scale = |b: &mut [f64], j: usize| {
        if alpha != 1.0 {
            for i in 0..m {
                b[bt.ix(i, j)] *= alpha;
            }
        }
    };
    match (transpose, uplo) {
        (false, Uplo::Upper) => {
            for j in 0..n {
                scale(b, j);
                for k in (0..m).rev() {
                    if b[bt.ix(k, j)] != 0.0 {
                        b[bt.ix(k, j)] /= a[at.ix(k, k)];
                        let bkj = b[bt.ix(k, j)];
                        for i in 0..k {
                            b[bt.ix(i, j)] = P::sub_mul(
                                FusedSite::RefBlasUpdate,
                                b[bt.ix(i, j)],
                                bkj,
                                a[at.ix(i, k)],
                            );
                        }
                    }
                }
            }
        }
        (false, Uplo::Lower) => {
            for j in 0..n {
                scale(b, j);
                for k in 0..m {
                    if b[bt.ix(k, j)] != 0.0 {
                        b[bt.ix(k, j)] /= a[at.ix(k, k)];
                        let bkj = b[bt.ix(k, j)];
                        for i in k + 1..m {
                            b[bt.ix(i, j)] = P::sub_mul(
                                FusedSite::RefBlasUpdate,
                                b[bt.ix(i, j)],
                                bkj,
                                a[at.ix(i, k)],
                            );
                        }
                    }
                }
            }
        }
        (true, Uplo::Upper) => {
            for j in 0..n {
                for i in 0..m {
                    let mut temp = alpha * b[bt.ix(i, j)];
                    for k in 0..i {
                        temp = P::sub_mul(
                            FusedSite::RefBlasUpdate,
                            temp,
                            a[at.ix(k, i)],
                            b[bt.ix(k, j)],
                        );
                    }
                    temp /= a[at.ix(i, i)];
                    b[bt.ix(i, j)] = temp;
                }
            }
        }
        (true, Uplo::Lower) => {
            for j in 0..n {
                for i in (0..m).rev() {
                    let mut temp = alpha * b[bt.ix(i, j)];
                    for k in i + 1..m {
                        temp = P::sub_mul(
                            FusedSite::RefBlasUpdate,
                            temp,
                            a[at.ix(k, i)],
                            b[bt.ix(k, j)],
                        );
                    }
                    temp /= a[at.ix(i, i)];
                    b[bt.ix(i, j)] = temp;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64;

    #[test]
    fn blue_constants_are_the_powers_of_two_dnrm2_f90_derives() {
        assert_eq!(TSML, 2f64.powi(-511));
        assert_eq!(TBIG, 2f64.powi(486));
        assert_eq!(SSML, 2f64.powi(537));
        assert_eq!(SBIG, 2f64.powi(-538));
    }

    #[test]
    fn daxpy_keeps_negative_zero_when_da_is_zero() {
        let mut y = [-0.0, 1.0];
        daxpy::<Binary64>(0.0, &[5.0, 5.0], &mut y);
        assert_eq!(y[0].to_bits(), (-0.0f64).to_bits());
        daxpy::<Binary64>(1.0, &[0.0, 0.0], &mut y);
        assert_eq!(y[0].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn dnrm2_mid_range_is_the_root_of_the_sequential_sum() {
        let x = [3.0, -4.0, 12.0];
        assert_eq!(dnrm2::<Binary64>(3, &x, 1), 13.0);
        assert_eq!(dnrm2::<Binary64>(0, &x, 1), 0.0);
        assert_eq!(dnrm2::<Binary64>(2, &x, 2), 3.0f64.hypot(12.0));
    }
}
