//! Oracle profiles: what a platform's R build does that changes bits.
//!
//! Original work: the type-level description of an R build; no R source is translated here.
//!
//! Two things vary between R builds. One is the type behind C's `LDOUBLE`, which R's reductions
//! accumulate in. The other is where the C and Fortran compilers fused a multiply and an add into
//! one rounding. A kernel takes its profile as a type parameter, so both are fixed at compile
//! time and the per-element code stays monomorphic.

/// The arithmetic of C's `LDOUBLE` as R's sources use it.
///
/// Every operation rounds once to the type's precision, as gcc emits it for a `long double`
/// expression. Operations named `*_f64` take a binary64 operand, which C promotes exactly.
pub trait LongDouble: Copy {
    fn from_f64(x: f64) -> Self;
    /// Rounds to binary64, as the C cast `(double) s` does.
    fn to_f64(self) -> f64;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn add_f64(self, x: f64) -> Self;
    /// `self - x`.
    fn sub_f64(self, x: f64) -> Self;
    /// `x - self`.
    fn f64_sub(x: f64, s: Self) -> Self;
    fn mul_f64(self, x: f64) -> Self;
    fn div_f64(self, x: f64) -> Self;
    /// `x / self`.
    fn f64_div(x: f64, s: Self) -> Self;
    fn is_nan(self) -> bool;
    /// C's `sqrtl(self)`.
    fn sqrt(self) -> Self;
    /// `self > x`, compared in this type's precision.
    fn gt_f64(self, x: f64) -> bool;
    /// `self < x`, compared in this type's precision.
    fn lt_f64(self, x: f64) -> bool;

    /// `s += x[k]` over `xs` in order.
    fn add_slice(self, xs: &[f64]) -> Self {
        xs.iter().fold(self, |s, &x| s.add_f64(x))
    }

    /// `s *= x[k]` over `xs` in order.
    fn mul_slice(self, xs: &[f64]) -> Self {
        xs.iter().fold(self, |s, &x| s.mul_f64(x))
    }

    /// `s += x[k]; out[k] = (double) s` over `xs` in order. Returns the final `s`.
    fn cumsum_slice(self, xs: &[f64], out: &mut [f64]) -> Self {
        let mut s = self;
        for (o, &x) in out.iter_mut().zip(xs) {
            s = s.add_f64(x);
            *o = s.to_f64();
        }
        s
    }

    /// `acc[i] += x[i]` for every `i`, as R's `rowSums` updates its accumulators column by column.
    fn add_elementwise(acc: &mut [Self], xs: &[f64]) {
        for (a, &x) in acc.iter_mut().zip(xs) {
            *a = a.add_f64(x);
        }
    }
}

/// A profile whose `long double` is binary64, which PR10's arm64 profile uses.
impl LongDouble for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn add(self, other: Self) -> Self {
        self + other
    }
    fn mul(self, other: Self) -> Self {
        self * other
    }
    fn add_f64(self, x: f64) -> Self {
        self + x
    }
    fn sub_f64(self, x: f64) -> Self {
        self - x
    }
    fn f64_sub(x: f64, s: Self) -> Self {
        x - s
    }
    fn mul_f64(self, x: f64) -> Self {
        self * x
    }
    fn div_f64(self, x: f64) -> Self {
        self / x
    }
    fn f64_div(x: f64, s: f64) -> f64 {
        x / s
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn gt_f64(self, x: f64) -> bool {
        self > x
    }
    fn lt_f64(self, x: f64) -> bool {
        self < x
    }
}

/// A place in R's compiled code where one build may fuse a multiply and an add and another may not.
///
/// Each site names the C expression it stands for. A kernel evaluates the fused form only when
/// its profile lists the site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedSite {
    /// `v = a + c * (b - a)` in `Brent_fmin` (`optimize.c`).
    BrentInit,
    /// `tol1 = eps * fabs(x) + tol3` in `Brent_fmin`.
    BrentTol1,
    /// `t2 - (b - a) * .5` in `Brent_fmin`'s stopping test.
    BrentStop,
    /// `p = (x - v) * q - (x - w) * r` in `Brent_fmin`, fused on the first product.
    BrentParabola,
    /// `M_LN_SQRT_2PI + 0.5 * x * x` in `dnorm4`'s log branch (`nmath/dnorm.c`).
    DnormLog,
    /// `(-xsq * ldexp(xsq, -1)) - ldexp(del, -1)` in pnorm_both's log tails.
    PnormLogTail,
    /// The `acc + a * b` update inside the reference BLAS: `dgemv`, `dgemm` and `dsyrk`, and the
    /// level 1 routines and `dtrsm` that LINPACK and `backsolve` call (`ddot`'s sum, `daxpy`, the
    /// five sums of squares of `dnrm2.f90`, and `dtrsm`'s `b - x * a`).
    RefBlasUpdate,
    /// `tt = 1 - (|x(l,j)| / qraux(j))**2` in LINPACK's `dqrdc2`, the column-norm downdate.
    LinpackQrNorm,
    /// Every `acc * r + c` step of `qnorm5`'s rational approximations, `r = 0.180625 - q * q`,
    /// the far tail's `... + 2 * log1p(...)` and the final `mu + sigma * val` (`nmath/qnorm.c`).
    QnormPoly,
    /// The products clang fuses in `nmath`'s gamma family: `chebyshev_eval`'s `twox * b1 - b2`,
    /// `lgammacor`'s and `gammafn`'s arguments to it, the leading `(x - 0.5) * log(...)` terms of
    /// `gammafn` and `lgammafn_sign`, the five sums of `lbeta`, and in `dpsifn` the constants
    /// `elim` and `yint` and the reflection `ans + pi * cot(pi x)`.
    GammaFamily,
    /// `mu + sigma * norm_rand()` in `nmath/rnorm.c`.
    RnormScale,
    /// Product updates in CHOLMOD's `sdmult` and `aat`, which Matrix uses for sparse by dense
    /// products and sparse cross-products.
    SparseProduct,
    /// `sum += x * y` in R's `simple_matprod`, `simple_crossprod` and `simple_tcrossprod`
    /// (`array.c`), the loops R uses when an operand may hold NaN or Inf.
    SimpleMatprod,
    /// The body of `simple_crossprod`'s inner loop, vectorized over blocks of 8: the products are
    /// formed apart and added to `sum` one at a time in order, unfused, and only the last
    /// `nrx % 8` updates are fused (as [`FusedSite::SimpleMatprod`] says). clang vectorizes this
    /// loop alone of the three, because its operands are contiguous.
    SimpleCrossprodBlocks,
    /// `sum += (xx[k] - xxm) * (yy[k] - yym)` in `cov.c`'s `cov_complete1`, the loop of
    /// `var(x, na.rm = TRUE)`, which skips the rows `ind[k]` drops.
    CovCompleteSum,
    /// The same sum in `cov.c`'s `cov_na_1`, the loop of `var(x)` without `na.rm`, vectorized
    /// over blocks of 8 as [`FusedSite::SimpleCrossprodBlocks`] is: the first `n - n % 8` squares
    /// are added unfused, in order, and only the last `n % 8` are fused.
    CovEverythingBlocks,
}

/// Which NaN an arithmetic instruction returns when more than one operand is NaN.
///
/// R's `NA_real_` is a signalling NaN and R's `NaN` a quiet one, so the rule decides whether an
/// NA meeting a NaN stays NA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanPropagation {
    /// x86-64 SSE: the first source operand, quietened.
    FirstOperand,
    /// AArch64 with `FPCR.DN` clear: the first signalling NaN in operand order, else the first
    /// quiet one, quietened. A fused multiply-add takes its addend first.
    SignallingFirst,
}

impl NanPropagation {
    /// What `a op b` returns as this rule computes it, when the hardware gave `r`.
    #[inline(always)]
    pub fn pick2(self, a: f64, b: f64, r: f64) -> f64 {
        if !(a.is_nan() && b.is_nan()) {
            return r;
        }
        let pick = match self {
            NanPropagation::FirstOperand => a,
            NanPropagation::SignallingFirst if is_signalling(b) && !is_signalling(a) => b,
            NanPropagation::SignallingFirst => a,
        };
        quieten(pick)
    }

    /// What the fused `addend + a * b` returns, when the hardware gave `r`.
    #[inline(always)]
    pub fn pick3(self, addend: f64, a: f64, b: f64, r: f64) -> f64 {
        let ops = [addend, a, b];
        if ops.iter().filter(|v| v.is_nan()).count() < 2 {
            return r;
        }
        let pick = match self {
            NanPropagation::FirstOperand => ops.into_iter().find(|v| v.is_nan()),
            NanPropagation::SignallingFirst => ops
                .into_iter()
                .find(|&v| is_signalling(v))
                .or_else(|| ops.into_iter().find(|v| v.is_nan())),
        };
        quieten(pick.expect("two operands are NaN"))
    }
}

fn is_signalling(x: f64) -> bool {
    x.is_nan() && x.to_bits() & (1 << 51) == 0
}

fn quieten(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | 1 << 51)
}

/// One pinned R build: its `long double`, its fused sites and its NaN rule.
pub trait OracleProfile {
    type LongDouble: LongDouble;
    /// The sites this build fuses. The order carries no meaning.
    const FUSED_SITES: &'static [FusedSite];
    /// The NaN rule of the processor the build runs on.
    const NAN_PROPAGATION: NanPropagation;
    /// Why `mr.ash`, `mr.ash.rss` and SuSiE-ash, susieR's Armadillo code, have no stable
    /// reference on this build, which the port then refuses them with; `None` where they have.
    const ARMADILLO_REFUSAL: Option<&'static str> = None;

    #[inline(always)]
    fn fuses(site: FusedSite) -> bool {
        let mut i = 0;
        while i < Self::FUSED_SITES.len() {
            if Self::FUSED_SITES[i] as u8 == site as u8 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// `acc + a * b`, fused iff `Self::fuses(site)`.
    #[inline(always)]
    fn add_mul(site: FusedSite, acc: f64, a: f64, b: f64) -> f64 {
        if Self::fuses(site) {
            a.mul_add(b, acc)
        } else {
            acc + a * b
        }
    }

    /// `a * b + c`, fused iff `Self::fuses(site)`.
    #[inline(always)]
    fn mul_add(site: FusedSite, a: f64, b: f64, c: f64) -> f64 {
        if Self::fuses(site) {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }

    /// `acc - a * b`, fused iff `Self::fuses(site)`.
    #[inline(always)]
    fn sub_mul(site: FusedSite, acc: f64, a: f64, b: f64) -> f64 {
        if Self::fuses(site) {
            (-a).mul_add(b, acc)
        } else {
            acc - a * b
        }
    }
}

/// R 4.5.2 on x86_64 Linux built with gcc `-O2` for baseline x86-64: 80-bit x87 `long double`
/// and no fused multiply-add anywhere, because the baseline instruction set has none. It
/// assumes the x87 control word Linux starts processes with (`x87::control_word`, 0x037F).
#[cfg(all(target_arch = "x86_64", target_os = "linux", not(kani)))]
pub struct X86_64Linux;

#[cfg(all(target_arch = "x86_64", target_os = "linux", not(kani)))]
impl OracleProfile for X86_64Linux {
    type LongDouble = super::x87::F80;
    const FUSED_SITES: &'static [FusedSite] = &[];
    const NAN_PROPAGATION: NanPropagation = NanPropagation::FirstOperand;
}

pub use super::profile_aarch64_darwin::Aarch64Darwin;

/// Plain binary64 arithmetic with no fused site and SSE's NaN rule: what the x86_64 Linux oracle
/// does everywhere outside its `long double` reductions.
pub struct Binary64;

impl OracleProfile for Binary64 {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[];
    const NAN_PROPAGATION: NanPropagation = NanPropagation::FirstOperand;
}

/// The profile of the oracle for the platform being compiled for. Only x86_64 Linux and macOS
/// arm64 have one; elsewhere the fits are refused.
#[cfg(all(target_arch = "x86_64", target_os = "linux", not(kani)))]
pub type Host = X86_64Linux;
/// The profile of the oracle for the platform being compiled for. Only x86_64 Linux and macOS
/// arm64 have one; elsewhere the fits are refused.
#[cfg(all(target_arch = "aarch64", target_os = "macos", not(kani)))]
pub type Host = Aarch64Darwin;
