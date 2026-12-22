//! R's numeric kernels, ported in R's operation order so results match the pinned oracle bit for
//! bit. Each kernel takes an [`profile::OracleProfile`] that fixes the `long double` type and the
//! fused multiply-add sites of the R build it reproduces.
//!
//! Derived from: R 4.5.2 `src/main/arithmetic.c` (`NA_real_`, `R_pow_di`) and
//! `src/nmath/mlutils.c` (`R_pow_di` in standalone Rmath).

pub mod arma;
pub mod blas;
pub mod brent;
pub mod cfmt;
pub mod cor;
pub mod cov2cor;
pub mod dnorm;
pub mod fround;
pub mod gamma;
pub mod lapack;
pub mod linpack;
pub mod logsumexp;
pub mod mat;
pub mod matprod;
pub mod ops;
pub mod order;
pub mod pnorm;
pub mod profile;
pub mod profile_aarch64_darwin;
pub mod qnorm;
pub mod random;
pub mod reduce;
pub mod refblas;
pub mod rfast;
pub mod rng;
pub mod sparse;
#[cfg(all(target_arch = "x86_64", not(kani)))]
pub mod x87;

/// R's `NA_real_`: a NaN whose low 32 bits are 1954.
pub const NA_REAL: f64 = f64::from_bits(0x7ff0_0000_0000_07a2);

/// R's `ISNA`: true for NA, false for every other NaN and every number.
pub fn is_na(x: f64) -> bool {
    x.is_nan() && x.to_bits() as u32 == 1954
}

/// R's `R_pow_di(x, n)`: integer power by repeated squaring, inverted for negative `n`.
pub(crate) fn pow_di(mut x: f64, n: i32) -> f64 {
    if x.is_nan() {
        return x;
    }
    let mut xn = 1.0;
    let mut k = n.unsigned_abs();
    if k != 0 {
        loop {
            if k & 1 == 1 {
                xn *= x;
            }
            k >>= 1;
            if k == 0 {
                break;
            }
            x *= x;
        }
        if n < 0 {
            xn = 1.0 / xn;
        }
    }
    xn
}
