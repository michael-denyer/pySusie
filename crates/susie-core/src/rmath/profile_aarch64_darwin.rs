//! The macOS arm64 oracle profile: CRAN's R 4.5.2 for aarch64-apple-darwin20.
//!
//! Original work: the type-level description of an R build; no R source is translated here.
//!
//! The build's C is Apple clang at `-O2`, which contracts `a * b + c` inside one expression, and
//! its Fortran is GNU Fortran 14.2.0 at `-O2 -mcpu=apple-m1`, which contracts across statements
//! too. arm64 has a fused multiply-add instruction, so both compilers emit it wherever they
//! contract. `long double` is binary64 (`.Machine$sizeof.longdouble` is 8), so every `LDOUBLE`
//! accumulator in R's reductions is a plain `double`. `oracle/macos/oracle.lock` pins the build.

use super::profile::{FusedSite, NanPropagation, OracleProfile};

/// R 4.5.2 on macOS arm64 with its reference BLAS.
///
/// The sites are the ones the macOS oracle fuses on the kernels ported so far. Among them:
/// `Brent_fmin`'s four sites, fused in `stats.so` (`do_fmin` holds exactly seven fused ops: one
/// for the init, two each for `tol1` and the stopping test after loop rotation, and the
/// `fmadd`/`fnmadd` pair of the parabola); the log branch of `dnorm4` in `libR.dylib`; the update
/// of reference `dgemv`, `dgemm` and `dsyrk` in `libRblas.0.dylib`; and the `simple_*` loops of
/// `array.c` in `libR.dylib`, where clang 16 vectorizes `simple_crossprod` over blocks of 8 and
/// fuses only the scalar remainder (`do_matprod`: `fmul.2d`, then eight ordered `fadd`, then a
/// remainder loop of `fmadd`). Each [`FusedSite`] variant's doc names the operations of the rest.
pub struct Aarch64Darwin;

impl OracleProfile for Aarch64Darwin {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[
        FusedSite::BrentInit,
        FusedSite::BrentTol1,
        FusedSite::BrentStop,
        FusedSite::BrentParabola,
        FusedSite::DnormLog,
        FusedSite::PnormLogTail,
        FusedSite::RefBlasUpdate,
        FusedSite::LinpackQrNorm,
        FusedSite::QnormPoly,
        FusedSite::GammaFamily,
        FusedSite::RnormScale,
        FusedSite::SparseProduct,
        FusedSite::SimpleMatprod,
        FusedSite::SimpleCrossprodBlocks,
        FusedSite::CovCompleteSum,
        FusedSite::CovEverythingBlocks,
    ];
    const NAN_PROPAGATION: NanPropagation = NanPropagation::SignallingFirst;
    // Measured against the macOS oracle with this refusal off, at 1f6fc908: 2 of 95 mrash-kernels
    // cases match, 26 of 110 mrash and 2 of 36 mrash-rss. PR10 measured 28 of 110 mrash, which the
    // port from before the refusal no longer reaches either. Modelling each Armadillo loop's fused
    // scalar sites reached 17 of 95.
    const ARMADILLO_REFUSAL: Option<&'static str> = Some(
        "mr.ash, mr.ash.rss and unmappable_effects = \"ash\" or \"ash_filter_archived\" on macOS \
         arm64 (the oracle's susieR.so is built locally with Apple clang, whose vectorizer \
         chooses per loop which Armadillo products fuse, and against libc++, not the libstdc++ \
         the port follows for Armadillo's random update order, so the oracle is not stable \
         across toolchains)",
    );
}
