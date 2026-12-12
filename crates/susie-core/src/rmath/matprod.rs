//! R's `%*%`, `crossprod` and `tcrossprod` for double operands: how R shapes vector operands,
//! which BLAS routine it calls for each shape, and the scan that sends operands holding NaN or
//! Inf to R's own loops instead.
//!
//! Derived from: R 4.5.2 `src/main/array.c` (`do_matprod`, `matprod`, `crossprod`,
//! `symcrossprod`, `tcrossprod`, `symtcrossprod`, `simple_*`, `mayHaveNaNOrInf`), under the
//! default `options(matprod = "default")`.

use super::blas;
use super::mat::{Mat, MatRef};
use super::profile::{FusedSite, OracleProfile};

/// An operand as R sees it: a plain vector, whose shape R infers from the other operand, or a
/// matrix with a `dim` attribute.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    Vector(&'a [f64]),
    Matrix(MatRef<'a>),
    /// A matrix whose [`may_have_nan_or_inf`] result is already known.
    Scanned(Scanned<'a>),
}

impl Operand<'_> {
    fn data(&self) -> &[f64] {
        match self {
            Operand::Vector(v) => v,
            Operand::Matrix(m) | Operand::Scanned(Scanned { m, .. }) => m.data(),
        }
    }

    fn dims(&self) -> Option<(usize, usize)> {
        match self {
            Operand::Vector(_) => None,
            Operand::Matrix(m) | Operand::Scanned(Scanned { m, .. }) => Some((m.nrow(), m.ncol())),
        }
    }

    fn may_have_nan_or_inf(&self) -> bool {
        match self {
            Operand::Scanned(s) => s.may_have_nan_or_inf,
            _ => may_have_nan_or_inf(self.data()),
        }
    }
}

/// A matrix with its [`may_have_nan_or_inf`] result, found once when it was built. A fit that
/// multiplies by the same `X` or `XtX` on every iteration builds one, so R's scan of that
/// operand, which costs as much as a matrix-vector product, runs once per fit instead of once
/// per product. The borrow keeps the data, and so the result, fixed.
#[derive(Clone, Copy, Debug)]
pub struct Scanned<'a> {
    m: MatRef<'a>,
    may_have_nan_or_inf: bool,
}

impl<'a> Scanned<'a> {
    pub fn new(m: MatRef<'a>) -> Scanned<'a> {
        Scanned {
            m,
            may_have_nan_or_inf: may_have_nan_or_inf(m.data()),
        }
    }

    pub fn view(&self) -> MatRef<'a> {
        self.m
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    /// `x %*% y`.
    MatProd,
    /// `crossprod(x, y)`, which is `t(x) %*% y`.
    CrossProd,
    /// `tcrossprod(x, y)`, which is `x %*% t(y)`.
    TCrossProd,
}

/// The loop R runs for one product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// A zero extent: the result is all zeros.
    Zero,
    /// `mayHaveNaNOrInf` fired, so R ran its `simple_*` loop for this product.
    Simple,
    DgemvN,
    DgemvT,
    DgemmNN,
    DgemmTN,
    DgemmNT,
    /// `crossprod(x)` with `y` missing: `DSYRK` upper, then the lower triangle copied from it.
    DsyrkUT,
    /// `tcrossprod(x)` with `y` missing.
    DsyrkUN,
}

#[derive(Debug, PartialEq, Eq)]
pub enum MatprodError {
    /// R's "non-conformable arguments".
    NonConformable,
    /// `%*%` without a right operand, which R reports as a non-numeric argument.
    NotNumeric,
}

impl std::fmt::Display for MatprodError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MatprodError::NonConformable => "non-conformable arguments",
            MatprodError::NotNumeric => "requires numeric/complex matrix/vector arguments",
        })
    }
}

impl std::error::Error for MatprodError {}

/// The dimensions R assigns to `x` and `y` before multiplying, as `(nrx, ncx, nry, ncy)`.
fn resolve_dims(op: Product, x: Operand<'_>, y: Operand<'_>) -> (usize, usize, usize, usize) {
    let (lx, ly) = (x.data().len(), y.data().len());
    match (x.dims(), y.dims()) {
        (None, None) => {
            if op == Product::CrossProd && lx == 1 {
                (1, 1, 1, ly)
            } else if op == Product::MatProd {
                if lx == 1 {
                    (1, 1, 1, ly)
                } else {
                    (1, lx, ly, 1)
                }
            } else {
                (lx, 1, ly, 1)
            }
        }
        (None, Some((nry, ncy))) => {
            let (nrx, ncx) = match op {
                Product::MatProd if lx == nry => (1, nry),
                Product::MatProd if nry == 1 => (lx, 1),
                Product::CrossProd if lx == nry => (nry, 1),
                Product::TCrossProd if lx == ncy => (1, ncy),
                Product::TCrossProd if ncy == 1 => (lx, 1),
                _ => (0, 0),
            };
            (nrx, ncx, nry, ncy)
        }
        (Some((nrx, ncx)), None) => {
            let (nry, ncy) = match op {
                Product::MatProd if ly == ncx => (ncx, 1),
                Product::MatProd if ncx == 1 => (1, ly),
                Product::CrossProd if ly == nrx => (nrx, 1),
                Product::CrossProd if nrx == 1 => (1, ly),
                Product::TCrossProd if nrx == 1 => (1, ly),
                Product::TCrossProd => (ly, 1),
                _ => (0, 0),
            };
            (nrx, ncx, nry, ncy)
        }
        (Some((nrx, ncx)), Some((nry, ncy))) => (nrx, ncx, nry, ncy),
    }
}

/// `mayHaveNaNOrInf`: true whenever `x` holds NaN or Inf, and also when two neighbouring finite
/// values sum past `DBL_MAX`. An odd length tests `x[0]` alone, then pairs from index 1.
pub fn may_have_nan_or_inf(x: &[f64]) -> bool {
    let n = x.len();
    if n & 1 != 0 && !x[0].is_finite() {
        return true;
    }
    x[n & 1..]
        .chunks_exact(2)
        .any(|p| !(p[0] + p[1]).is_finite())
}

/// `sum += x * y` in R's `simple_*` loops, fused or not as `fused` says.
#[inline(always)]
fn simple_update<P: OracleProfile>(sum: f64, x: f64, y: f64, fused: bool) -> f64 {
    let nan = P::NAN_PROPAGATION;
    if fused {
        nan.pick3(sum, x, y, x.mul_add(y, sum))
    } else {
        // R writes `sum + x * y` with the accumulator and the left factor first. LLVM may swap
        // the operands of a commutative operation, so the NaN rule picks instead of codegen.
        let p = nan.pick2(x, y, x * y);
        nan.pick2(sum, p, sum + p)
    }
}

/// The `simple_*` loops. `z[i, k] = sum_j x(i or j) * y(j or k)` with `sum` from `0.0`, laid out
/// per product as `array.c` writes them.
fn simple<P: OracleProfile>(
    op: Product,
    x: &[f64],
    y: &[f64],
    (nrx, ncx, nry, ncy): (usize, usize, usize, usize),
) -> Mat {
    let (rows, cols, inner) = match op {
        Product::MatProd => (nrx, ncy, ncx),
        Product::CrossProd => (ncx, ncy, nrx),
        Product::TCrossProd => (nrx, nry, ncx),
    };
    let fused = P::fuses(FusedSite::SimpleMatprod);
    // Where the build vectorizes simple_crossprod, its first `inner - inner % 8` updates are
    // unfused and the rest take the scalar loop's form.
    let blocked = if op == Product::CrossProd && P::fuses(FusedSite::SimpleCrossprodBlocks) {
        inner - inner % 8
    } else {
        0
    };
    let mut z = Mat::zeros(rows, cols);
    let zd = z.data_mut();
    for i in 0..rows {
        for k in 0..cols {
            let mut sum = 0.0;
            for j in 0..inner {
                let (xv, yv) = match op {
                    Product::MatProd => (x[i + j * nrx], y[j + k * nry]),
                    Product::CrossProd => (x[j + i * nrx], y[j + k * nry]),
                    Product::TCrossProd => (x[i + j * nrx], y[k + j * nry]),
                };
                sum = simple_update::<P>(sum, xv, yv, fused && j >= blocked);
            }
            zd[i + k * rows] = sum;
        }
    }
    z
}

fn alloc_vec_out(rows: usize, cols: usize, fill: impl FnOnce(&mut [f64])) -> Mat {
    let mut z = Mat::zeros(rows, cols);
    fill(z.data_mut());
    z
}

/// Copies the upper triangle of a square matrix onto its lower triangle, as R does after `DSYRK`.
fn mirror_upper(z: &mut Mat) {
    let n = z.nrow();
    let d = z.data_mut();
    for i in 1..n {
        for j in 0..i {
            d[i + n * j] = d[j + n * i];
        }
    }
}

fn mat<'a>(nrow: usize, ncol: usize, data: &'a [f64]) -> MatRef<'a> {
    MatRef::new(nrow, ncol, data).expect("R's dimensions cover the operand")
}

/// The result of one product and the loop R ran for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Computed {
    pub z: Mat,
    pub route: Route,
}

/// `x %*% y`, `crossprod(x, y)` or `tcrossprod(x, y)`. A missing `y` is R's symmetric case,
/// `crossprod(x)` or `tcrossprod(x)`, which `%*%` does not have.
///
/// `threads` bounds the worker threads of the BLAS replicas, which start per call, so pick it
/// with [`blas::threads_for`]. The result does not depend on it.
pub fn product<P: OracleProfile>(
    op: Product,
    x: Operand<'_>,
    y: Option<Operand<'_>>,
    threads: usize,
) -> Result<Computed, MatprodError> {
    let sym = y.is_none() && op != Product::MatProd;
    let y = match y {
        Some(y) => y,
        None if sym => x,
        None => return Err(MatprodError::NotNumeric),
    };
    let d @ (nrx, ncx, nry, ncy) = resolve_dims(op, x, y);
    let conformable = match op {
        Product::MatProd => ncx == nry,
        Product::CrossProd => nrx == nry,
        Product::TCrossProd => ncx == ncy,
    };
    if !conformable {
        return Err(MatprodError::NonConformable);
    }
    let (xd, yd) = (x.data(), y.data());
    let (rows, cols) = match (op, sym) {
        (Product::MatProd, _) => (nrx, ncy),
        (Product::CrossProd, true) => (ncx, ncx),
        (Product::CrossProd, false) => (ncx, ncy),
        (Product::TCrossProd, true) => (nrx, nrx),
        (Product::TCrossProd, false) => (nrx, nry),
    };
    let zero_extent = if sym {
        nrx == 0 || ncx == 0
    } else {
        nrx == 0 || ncx == 0 || nry == 0 || ncy == 0
    };
    if zero_extent {
        return Ok(Computed {
            z: Mat::zeros(rows, cols),
            route: Route::Zero,
        });
    }
    let scan = if sym {
        x.may_have_nan_or_inf()
    } else {
        x.may_have_nan_or_inf() || y.may_have_nan_or_inf()
    };
    if scan {
        return Ok(Computed {
            z: simple::<P>(op, xd, yd, d),
            route: Route::Simple,
        });
    }
    let (z, route) = match (op, sym) {
        (Product::MatProd, _) if ncy == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_n::<P>(mat(nrx, ncx, xd), yd, z, threads);
            }),
            Route::DgemvN,
        ),
        (Product::MatProd, _) if nrx == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_t::<P>(mat(nry, ncy, yd), xd, z, threads);
            }),
            Route::DgemvT,
        ),
        (Product::MatProd, _) => (
            blas::dgemm_nn::<P>(mat(nrx, ncx, xd), mat(nry, ncy, yd), threads),
            Route::DgemmNN,
        ),
        (Product::CrossProd, true) => {
            let mut z = blas::dsyrk_ut::<P>(mat(nrx, ncx, xd), threads);
            mirror_upper(&mut z);
            (z, Route::DsyrkUT)
        }
        (Product::CrossProd, false) if ncy == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_t::<P>(mat(nrx, ncx, xd), yd, z, threads);
            }),
            Route::DgemvT,
        ),
        (Product::CrossProd, false) if ncx == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_t::<P>(mat(nry, ncy, yd), xd, z, threads);
            }),
            Route::DgemvT,
        ),
        (Product::CrossProd, false) => (
            blas::dgemm_tn::<P>(mat(nrx, ncx, xd), mat(nry, ncy, yd), threads),
            Route::DgemmTN,
        ),
        (Product::TCrossProd, true) => {
            let mut z = blas::dsyrk_un::<P>(mat(nrx, ncx, xd), threads);
            mirror_upper(&mut z);
            (z, Route::DsyrkUN)
        }
        (Product::TCrossProd, false) if nry == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_n::<P>(mat(nrx, ncx, xd), yd, z, threads);
            }),
            Route::DgemvN,
        ),
        (Product::TCrossProd, false) if nrx == 1 => (
            alloc_vec_out(rows, cols, |z| {
                blas::dgemv_n::<P>(mat(nry, ncy, yd), xd, z, threads);
            }),
            Route::DgemvN,
        ),
        (Product::TCrossProd, false) => (
            blas::dgemm_nt::<P>(mat(nrx, ncx, xd), mat(nry, ncy, yd), threads),
            Route::DgemmNT,
        ),
    };
    Ok(Computed { z, route })
}

/// `x %*% y`, which is [`product`] with [`Product::MatProd`], without the route.
pub fn matprod<P: OracleProfile>(
    x: Operand<'_>,
    y: Operand<'_>,
    threads: usize,
) -> Result<Mat, MatprodError> {
    product::<P>(Product::MatProd, x, Some(y), threads).map(|c| c.z)
}

/// `crossprod(x, y)`, without the route.
pub fn crossprod<P: OracleProfile>(
    x: Operand<'_>,
    y: Operand<'_>,
    threads: usize,
) -> Result<Mat, MatprodError> {
    product::<P>(Product::CrossProd, x, Some(y), threads).map(|c| c.z)
}

/// `tcrossprod(x, y)`, without the route.
pub fn tcrossprod<P: OracleProfile>(
    x: Operand<'_>,
    y: Operand<'_>,
    threads: usize,
) -> Result<Mat, MatprodError> {
    product::<P>(Product::TCrossProd, x, Some(y), threads).map(|c| c.z)
}

/// One-argument `crossprod(x)` (`t(x) %*% x`), using `DSYRK` on finite operands.
pub fn crossprod_self<P: OracleProfile>(x: MatRef<'_>, threads: usize) -> Mat {
    product::<P>(Product::CrossProd, Operand::Matrix(x), None, threads)
        .expect("one-argument crossprod is always conformable")
        .z
}

/// One-argument `tcrossprod(x)` (`x %*% t(x)`), using `DSYRK` on finite operands.
pub fn tcrossprod_self<P: OracleProfile>(x: MatRef<'_>, threads: usize) -> Mat {
    product::<P>(Product::TCrossProd, Operand::Matrix(x), None, threads)
        .expect("one-argument tcrossprod is always conformable")
        .z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_scan_matches_array_c() {
        assert!(!may_have_nan_or_inf(&[]));
        assert!(may_have_nan_or_inf(&[f64::NAN]));
        assert!(!may_have_nan_or_inf(&[1.0, 2.0, 3.0]));
        assert!(may_have_nan_or_inf(&[1.0, 2.0, f64::INFINITY]));
        assert!(
            may_have_nan_or_inf(&[1e308, 1e308]),
            "finite pairs that overflow trip the scan"
        );
        assert!(
            !may_have_nan_or_inf(&[1e308, 1.0, 1e308]),
            "odd length pairs from index 1"
        );
        assert!(may_have_nan_or_inf(&[f64::NEG_INFINITY, 1.0, 1.0]));
    }

    /// A scanned matrix takes the route, and gives the bits, that the same matrix gives
    /// unscanned: R's loops when it holds NaN or Inf, or finite neighbours whose sum overflows,
    /// and each BLAS replica otherwise.
    #[test]
    fn scanned_operand_routes_like_the_plain_one() {
        use crate::rmath::profile::Host;
        let finite: Vec<f64> = (0..12).map(|i| (f64::from(i) - 5.5) * 0.37).collect();
        let with = |i: usize, j: usize, v: f64| {
            let mut d = finite.clone();
            d[i] = v;
            d[j] = v;
            d
        };
        let (v3, v4) = ([0.5, -1.25, 2.0], [1.0, -2.0, 0.25, 3.5]);
        let w = [0.5, 1.5, -2.5, 0.75, 1.0, -0.5];
        let w = MatRef::new(3, 2, &w).unwrap();
        for (data, finite) in [
            (finite.clone(), true),
            (with(7, 7, f64::NAN), false),
            (with(2, 2, f64::NEG_INFINITY), false),
            (with(4, 5, 1e308), false),
        ] {
            let m = MatRef::new(4, 3, &data).unwrap();
            // `(product, m on the left, the other operand)`; `None` is the one-argument form.
            let cases = [
                (Product::MatProd, true, Some(Operand::Vector(&v3))),
                (Product::MatProd, false, Some(Operand::Vector(&v4))),
                (Product::MatProd, true, Some(Operand::Matrix(w))),
                (Product::CrossProd, true, Some(Operand::Vector(&v4))),
                (Product::TCrossProd, false, Some(Operand::Vector(&v3))),
                (Product::CrossProd, true, None),
                (Product::TCrossProd, true, None),
            ];
            for (op, left, other) in cases {
                let run = |m: Operand<'_>| {
                    let (x, y) = match other {
                        Some(o) if !left => (o, Some(m)),
                        _ => (m, other),
                    };
                    product::<Host>(op, x, y, 1).unwrap()
                };
                let plain = run(Operand::Matrix(m));
                let scanned = run(Operand::Scanned(Scanned::new(m)));
                assert_eq!(scanned.route, plain.route, "{op:?}, finite {finite}");
                assert_eq!(plain.route == Route::Simple, !finite, "{op:?}");
                let bits =
                    |c: &Computed| c.z.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&scanned), bits(&plain), "{op:?}, finite {finite}");
            }
        }
    }
}
