//! R's `gamma`, `lgamma`, `beta`, `lbeta` and `digamma`.
//!
//! Derived from: R 4.5.2 `src/nmath/gamma.c` (`gammafn`), `lgamma.c` (`lgammafn_sign`),
//! `lgammacor.c`, `stirlerr.c`, `chebyshev.c` (`chebyshev_eval`), `beta.c`, `lbeta.c`,
//! `cospi.c` (`sinpi`) and `polygamma.c` (`dpsifn` at `n = 0`, `kode = 1`, `m = 1`, and `digamma`).
//!
//! The x86_64 Linux oracle fuses no multiply-add here, so every step rounds on its own. The macOS
//! arm64 oracle's clang fuses the products that its rule reaches ([`FusedSite::GammaFamily`]): in
//! `a * b + c` and `c + a * b` one product, the left one first, and never across statements. The
//! functions return R's values and raise none of R's warnings.
//!
//! Two places in the C call the C library's `lgamma`, which this file does not reach:
//! `stirlerr` below 5.25, which `gammafn` never passes, and `lbeta` when its smaller argument is
//! below 1e-306, where every argument `lgamma` sees is so small that glibc returns `-log(x)`.

#![allow(clippy::excessive_precision)]

use std::f64::consts::PI;

use super::profile::{FusedSite, OracleProfile};

/// `a * b + c`, fused where the profile fuses this family.
#[inline(always)]
fn mad<P: OracleProfile>(a: f64, b: f64, c: f64) -> f64 {
    P::mul_add(FusedSite::GammaFamily, a, b, c)
}

const M_LN_SQRT_2PI: f64 = 0.918_938_533_204_672_741_780_329_736_406;
const M_LN_SQRT_PID2: f64 = 0.225_791_352_644_727_432_363_097_614_947;
/// `xmax` of `gammafn` and `beta`: above it `gamma` overflows.
const GAMMA_XMAX: f64 = 171.614_478_871_822_98;
const GAMMA_XMIN: f64 = -170.567_497_272_661_2;

/// `chebyshev_eval(x, a, n)` with `n = a.len()`.
fn chebyshev_eval<P: OracleProfile>(x: f64, a: &[f64]) -> f64 {
    if !(-1.1..=1.1).contains(&x) {
        return f64::NAN;
    }
    let twox = x * 2.0;
    let (mut b0, mut b1, mut b2) = (0.0, 0.0, 0.0);
    for &c in a.iter().rev() {
        b2 = b1;
        b1 = b0;
        b0 = mad::<P>(twox, b1, -b2) + c;
    }
    (b0 - b2) * 0.5
}

/// `lgammacor(x)`: the correction term of the log gamma function, for `x >= 10`.
fn lgammacor<P: OracleProfile>(x: f64) -> f64 {
    // nalgm = 5: only the first five coefficients are used.
    const ALGMCS: [f64; 5] = [
        0.166_638_948_045_186_324_720_572_965_082_2,
        -0.138_494_817_606_756_384_073_298_605_913_5e-4,
        0.981_082_564_692_472_942_615_717_154_748_7e-8,
        -0.180_912_947_557_249_419_426_330_626_671_9e-10,
        0.622_109_804_189_260_522_712_601_554_341_6e-13,
    ];
    const XBIG: f64 = 94_906_265.624_251_56;
    if x < 10.0 || x.is_nan() {
        return f64::NAN;
    }
    if x < XBIG {
        let tmp = 10.0 / x;
        return chebyshev_eval::<P>(mad::<P>(tmp * tmp, 2.0, -1.0), &ALGMCS) / x;
    }
    1.0 / (x * 12.0)
}

/// `stirlerr(n)` for `n > 5.25`: `log(n!) - log(sqrt(2 pi n) (n / e)^n)`.
fn stirlerr(n: f64) -> f64 {
    const S: [f64; 17] = [
        0.083_333_333_333_333_333_333,
        0.002_777_777_777_777_777_777_78,
        0.000_793_650_793_650_793_650_793_65,
        0.000_595_238_095_238_095_238_095_238,
        0.000_841_750_841_750_841_750_841_750_8,
        0.001_917_526_917_526_917_526_917_526_2,
        0.006_410_256_410_256_410_256_410_256_1,
        0.029_550_653_594_771_241_830_065_352,
        0.179_644_372_368_830_573_164_938_50,
        1.392_432_216_905_901_116_427_431_5,
        13.402_864_044_168_391_994_478_957,
        156.848_284_626_002_017_306_365_09,
        2_193.103_333_333_333_333_333_333_3,
        36_108.771_253_724_989_357_173_269,
        691_472.268_851_313_067_108_394_98,
        15_238_221.539_407_416_192_283_370,
        382_900_751.391_414_141_414_141_41,
    ];
    // Cutoff table for R's nested `(S0 - (S1 - (... - S_deg / nn) / nn) ...) / n` expansion.
    const CUTOFFS: [(f64, usize); 12] = [
        (15.7e6, 0),
        (6180.0, 1),
        (205.0, 2),
        (86.0, 3),
        (27.0, 4),
        (23.5, 5),
        (12.8, 6),
        (12.3, 7),
        (8.9, 8),
        (7.3, 10),
        (6.6, 12),
        (6.1, 14),
    ];
    // sferr_halves[2 n] for n = 5.5, 6, ..., 15; the table's entries below 5.5 are not needed.
    const SFERR_HALVES: [f64; 20] = [
        0.015_134_973_221_917_378_873_512_55,
        0.013_876_128_823_070_747_998_745_73,
        0.012_810_465_242_920_226_924_249_86,
        0.011_896_709_945_891_770_095_055_72,
        0.011_104_559_758_206_917_326_629_91,
        0.010_411_265_261_972_096_497_478_567,
        0.009_799_416_126_158_803_298_389_475,
        0.009_255_462_182_712_732_917_728_637,
        0.008_768_700_134_139_385_462_952_823,
        0.008_330_563_433_362_871_256_469_318,
        0.007_934_114_564_314_020_547_248_100,
        0.007_573_675_487_951_840_794_972_024,
        0.007_244_554_301_320_383_179_543_912,
        0.006_942_840_107_209_529_865_664_152,
        0.006_665_247_032_707_682_442_354_394,
        0.006_408_994_188_004_207_068_439_631,
        0.006_171_712_263_039_457_647_532_867,
        0.005_951_370_112_758_847_735_624_416,
        0.005_746_216_513_010_115_682_023_589,
        0.005_554_733_551_962_801_371_038_690,
    ];
    debug_assert!(n > 5.25, "stirlerr below 5.25 calls the C library's lgamma");
    if n <= 15.0 {
        let nn = n + n;
        if nn == nn.trunc() {
            return SFERR_HALVES[nn as usize - 11];
        }
    }
    let nn = n * n;
    let deg = CUTOFFS
        .iter()
        .find(|&&(lo, _)| n > lo)
        .map_or(16, |&(_, d)| d);
    let mut acc = S[deg];
    for &c in S[..deg].iter().rev() {
        acc = c - acc / nn;
    }
    acc / n
}

/// `sinpi(x)` as R defines it where the C library has none: exact at multiples of one half.
fn sinpi(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let mut x = x % 2.0;
    if x <= -1.0 {
        x += 2.0;
    } else if x > 1.0 {
        x -= 2.0;
    }
    if x == 0.0 || x == 1.0 {
        return 0.0;
    }
    if x == 0.5 {
        return 1.0;
    }
    if x == -0.5 {
        return -1.0;
    }
    (PI * x).sin()
}

/// C's `(int) x` for the values `gammafn` casts, which are within 10 in size.
fn c_int(x: f64) -> i32 {
    x.trunc() as i32
}

/// R's `gamma(x)`: `gammafn`. NaN at zero and at the negative integers.
pub fn gammafn<P: OracleProfile>(x: f64) -> f64 {
    const GAMCS: [f64; 22] = [
        0.857_119_559_098_933_142_192_006_239_994_2e-2,
        0.441_538_132_484_100_675_719_131_577_165_2e-2,
        0.568_504_368_159_936_337_863_266_458_878_9e-1,
        -0.421_983_539_641_856_050_101_250_018_662_4e-2,
        0.132_680_818_121_246_022_058_400_679_635_2e-2,
        -0.189_302_452_979_888_043_252_394_702_388_6e-3,
        0.360_692_532_744_124_525_657_808_221_722_5e-4,
        -0.605_676_190_446_086_421_848_554_829_036_5e-5,
        0.105_582_954_630_228_334_473_182_350_909_3e-5,
        -0.181_196_736_554_238_404_829_185_589_116_6e-6,
        0.311_772_496_471_532_227_779_025_459_316_9e-7,
        -0.535_421_963_901_968_714_087_408_102_434_7e-8,
        0.919_327_551_985_958_894_688_778_682_594_0e-9,
        -0.157_794_128_028_833_976_176_742_327_395_3e-9,
        0.270_798_062_293_495_454_326_654_043_308_9e-10,
        -0.464_681_865_382_573_014_408_166_105_893_3e-11,
        0.797_335_019_200_741_965_646_076_717_535_9e-12,
        -0.136_807_820_983_091_602_579_949_917_230_9e-12,
        0.234_731_948_656_380_065_723_347_177_168_8e-13,
        -0.402_743_261_494_906_693_276_657_053_469_9e-14,
        0.691_005_174_737_210_091_213_833_697_525_7e-15,
        -0.118_558_450_022_199_290_705_238_712_619_2e-15,
    ];
    const XSML: f64 = 2.247_436_222_559_854_5e-308;
    if x.is_nan() {
        return x;
    }
    if x == 0.0 || (x < 0.0 && x == x.round()) {
        return f64::NAN;
    }
    let mut y = x.abs();
    if y <= 10.0 {
        // Reduce to gamma(1 + y) with 0 <= y < 1.
        let mut n = c_int(x);
        if x < 0.0 {
            n -= 1;
        }
        y = x - f64::from(n);
        n -= 1;
        let mut value = chebyshev_eval::<P>(mad::<P>(y, 2.0, -1.0), &GAMCS) + 0.9375;
        if n == 0 {
            return value;
        }
        if n < 0 {
            if y < XSML {
                return if x > 0.0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            for i in 0..-n {
                value /= x + f64::from(i);
            }
            return value;
        }
        for i in 1..=n {
            value *= y + f64::from(i);
        }
        return value;
    }
    if x > GAMMA_XMAX {
        return f64::INFINITY;
    }
    if x < GAMMA_XMIN {
        return 0.0;
    }
    let value = if y <= 50.0 && y == y.trunc() {
        let mut value = 1.0;
        let mut i = 2.0;
        while i < y {
            value *= i;
            i += 1.0;
        }
        value
    } else {
        // The C tests `2*y == (int)2*y`, where the cast binds to the 2 alone, so the test holds
        // for every y and the correction is always stirlerr's.
        (mad::<P>(y - 0.5, y.ln(), -y) + M_LN_SQRT_2PI + stirlerr(y)).exp()
    };
    if x > 0.0 {
        return value;
    }
    let sinpiy = sinpi(y);
    if sinpiy == 0.0 {
        return f64::INFINITY;
    }
    -PI / (y * sinpiy * value)
}

/// R's `lgamma(x)`: `lgammafn`, the log of the absolute value of the gamma function.
pub fn lgammafn<P: OracleProfile>(x: f64) -> f64 {
    const XMAX: f64 = 2.532_737_276_080_075_8e305;
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 && x == x.trunc() {
        return f64::INFINITY;
    }
    let y = x.abs();
    if y < 1e-306 {
        return -y.ln();
    }
    if y <= 10.0 {
        return gammafn::<P>(x).abs().ln();
    }
    if y > XMAX {
        return f64::INFINITY;
    }
    if x > 0.0 {
        if x > 1e17 {
            return x * (x.ln() - 1.0);
        }
        if x > 4_934_720.0 {
            return mad::<P>(x - 0.5, x.ln(), M_LN_SQRT_2PI) - x;
        }
        return mad::<P>(x - 0.5, x.ln(), M_LN_SQRT_2PI) - x + lgammacor::<P>(x);
    }
    let sinpiy = sinpi(y).abs();
    if sinpiy == 0.0 {
        return f64::NAN;
    }
    mad::<P>(x - 0.5, y.ln(), M_LN_SQRT_PID2) - x - sinpiy.ln() - lgammacor::<P>(y)
}

/// R's `beta(a, b)`.
pub fn beta<P: OracleProfile>(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    if a < 0.0 || b < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return f64::INFINITY;
    }
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    if a + b < GAMMA_XMAX {
        return (1.0 / gammafn::<P>(a + b)) * gammafn::<P>(a) * gammafn::<P>(b);
    }
    lbeta::<P>(a, b).exp()
}

/// R's `lbeta(a, b)`.
pub fn lbeta<P: OracleProfile>(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    let p = if b < a { b } else { a };
    let q = if b > a { b } else { a };
    if p < 0.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::INFINITY;
    }
    if !q.is_finite() {
        return f64::NEG_INFINITY;
    }
    if p >= 10.0 {
        let corr = lgammacor::<P>(p) + lgammacor::<P>(q) - lgammacor::<P>(p + q);
        let head = mad::<P>(q.ln(), -0.5, M_LN_SQRT_2PI) + corr;
        let head = mad::<P>(p - 0.5, (p / (p + q)).ln(), head);
        return mad::<P>(q, (-p / (p + q)).ln_1p(), head);
    }
    if q >= 10.0 {
        let corr = lgammacor::<P>(q) - lgammacor::<P>(p + q);
        let head = mad::<P>(-p, (p + q).ln(), lgammafn::<P>(p) + corr + p);
        return mad::<P>(q - 0.5, (-p / (p + q)).ln_1p(), head);
    }
    if p < 1e-306 {
        // The C library's lgamma(p) + (lgamma(q) - lgamma(p + q)). When q absorbs p the bracket
        // is zero; otherwise q is as small as p, and lgamma of each is its negated log.
        let rest = if p + q == q {
            0.0
        } else {
            -q.ln() - -(p + q).ln()
        };
        return -p.ln() + rest;
    }
    (gammafn::<P>(p) * (gammafn::<P>(q) / gammafn::<P>(p + q))).ln()
}

/// R's `digamma(x)`: `dpsifn(x, 0, 1, 1)`, negated. NaN where `dpsifn` reports an error.
pub fn digamma<P: OracleProfile>(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    match dpsifn0::<P>(x) {
        Some(ans) => -ans,
        None => f64::NAN,
    }
}

/// `dpsifn(x, n = 0, kode = 1, m = 1)`: minus the digamma function, or `None` for `ierr != 0`.
fn dpsifn0<P: OracleProfile>(x: f64) -> Option<f64> {
    // bvalues[2], then bvalues[3..=21] as the loop reads them: Bernoulli numbers B_2, B_4, ...
    const B2: f64 = 1.666_666_666_666_666_67e-1;
    const BVALUES: [f64; 19] = [
        -3.333_333_333_333_333_33e-2,
        2.380_952_380_952_380_95e-2,
        -3.333_333_333_333_333_33e-2,
        7.575_757_575_757_575_76e-2,
        -2.531_135_531_135_531_14e-1,
        1.166_666_666_666_666_67e0,
        -7.092_156_862_745_098_04e0,
        5.497_117_794_486_215_54e1,
        -5.291_242_424_242_424_24e2,
        6.192_123_188_405_797_10e3,
        -8.658_025_311_355_311_36e4,
        1.425_517_166_666_666_67e6,
        -2.729_823_106_781_609_20e7,
        6.015_808_739_006_423_68e8,
        -1.511_631_576_709_215_69e10,
        4.296_146_430_611_666_67e11,
        -1.371_165_520_508_833_28e13,
        4.883_323_189_735_931_67e14,
        -1.929_657_934_194_006_81e16,
    ];
    /// `Rf_d1mach(5)`, `log10(2)`.
    const R1M5: f64 = std::f64::consts::LOG10_2;

    if x <= 0.0 {
        if x == x.round() {
            // ((j + n) % 2) ? +Inf : NaN at j = n = 0.
            return Some(f64::NAN);
        }
        let ans = dpsifn0::<P>(1.0 - x)?;
        // ans + pi * cot(pi x): t1 / t2 * d_n_cot(x, 0) with t1 = pi and t2 = 1.
        let px = x * PI;
        return Some(mad::<P>(PI / 1.0, px.cos() / px.sin(), ans));
    }
    let xln = x.ln();
    let lrg = 1.0 / (2.0 * f64::EPSILON);
    if x * xln > lrg {
        return Some(-xln);
    }
    // nx = min(-i1mach(15), i1mach(16)) = min(1021, 1024); i1mach(14) = 53.
    let nx = 1021.0;
    let wdtol = (f64::EPSILON * 0.5).max(0.5e-18);
    let elim = 2.302 * mad::<P>(nx, R1M5, -3.0);
    let rln = (R1M5 * 53.0).min(18.06);
    let fln = rln.max(3.0) - 3.0;
    let yint = mad::<P>(0.40, fln, 3.50);

    // With mm = 1 the loop of the C runs once: nn = fn = 0.
    let t = xln;
    if t.abs() > elim {
        // Underflow of x is ierr = 2. Overflow sets the answer to zero.
        return if t <= 0.0 { None } else { Some(0.0) };
    }
    if x < wdtol {
        // R_pow_di(x, -1).
        return Some(1.0 / x);
    }
    let xmin = f64::from(yint as i32 + 1);
    let (mut xdmy, mut xdmln, mut xinc) = (x, xln, 0.0);
    if x < xmin {
        xinc = xmin - f64::from(x as i32);
        xdmy = x + xinc;
        xdmln = xdmy.ln();
    }
    let t1 = xdmln + xdmln;
    let t2 = 0.0 + xdmln;
    if t1.abs().max(t2.abs()) > elim {
        return Some(0.0);
    }

    // L10: the asymptotic expansion at xdmy. tss = exp(-fn * xdmln) is 1 at fn = 0.
    let tt = 0.5 / xdmy;
    let tst = wdtol * tt;
    let rxsq = 1.0 / (xdmy * xdmy);
    let ta = 0.5 * rxsq;
    let mut t = ta;
    let mut s = t * B2;
    if s.abs() >= tst {
        let mut tk = 2.0;
        for b in BVALUES {
            t = t * ((tk + 0.0 + 1.0) / (tk + 1.0)) * ((tk + 0.0) / (tk + 2.0)) * rxsq;
            let term = t * b;
            if term.abs() < tst {
                break;
            }
            s += term;
            tk += 2.0;
        }
    }
    s = (s + tt) * 1.0;
    if xinc != 0.0 {
        // L20: the recurrence back from xdmy to x.
        let nx = xinc as i32;
        if nx > 100 {
            return None;
        }
        for i in 1..=nx {
            s += 1.0 / (x + f64::from(nx - i));
        }
    }
    // L30.
    Some(s - xdmln)
}

#[cfg(test)]
mod tests {
    use super::super::profile::Binary64;
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 4.0 * f64::EPSILON * b.abs().max(1.0)
    }

    #[test]
    fn gamma_of_small_integers_is_the_factorial() {
        let mut factorial = 1.0;
        for n in 1..=50 {
            assert_eq!(gammafn::<Binary64>(f64::from(n)), factorial, "gamma({n})");
            factorial *= f64::from(n);
        }
        assert!(close(gammafn::<Binary64>(0.5), PI.sqrt()));
        assert!(close(gammafn::<Binary64>(-0.5), -2.0 * PI.sqrt()));
        assert!(gammafn::<Binary64>(0.0).is_nan() && gammafn::<Binary64>(-3.0).is_nan());
        assert_eq!(gammafn::<Binary64>(172.0), f64::INFINITY);
        assert_eq!(gammafn::<Binary64>(-171.5), 0.0);
    }

    #[test]
    fn gamma_log_and_beta_agree_with_the_gamma_function() {
        assert_eq!(lgammafn::<Binary64>(1.0), 0.0);
        assert_eq!(lgammafn::<Binary64>(2.0), 0.0);
        assert_eq!(lgammafn::<Binary64>(-2.0), f64::INFINITY);
        for x in [0.3, 3.7, 9.99, 10.5, 12.5, 30.0, 170.25] {
            assert!(
                close(lgammafn::<Binary64>(x), gammafn::<Binary64>(x).ln()),
                "lgamma({x})"
            );
        }
        assert!(close(lgammafn::<Binary64>(1e6), 12_815_504.569_147_611));
        assert_eq!(beta::<Binary64>(1.0, 1.0), 1.0);
        assert!(close(beta::<Binary64>(2.0, 3.0), 1.0 / 12.0));
        for (a, b) in [
            (0.5, 0.5),
            (3.0, 12.0),
            (40.0, 0.5),
            (200.0, 0.5),
            (300.0, 250.0),
        ] {
            // The three terms cancel, so the sum is good to their size and not to its own.
            let direct =
                lgammafn::<Binary64>(a) + lgammafn::<Binary64>(b) - lgammafn::<Binary64>(a + b);
            let scale = lgammafn::<Binary64>(a + b).abs().max(1.0);
            assert!((lbeta::<Binary64>(a, b) - direct).abs() <= 8.0 * f64::EPSILON * scale);
            assert_eq!(
                lbeta::<Binary64>(a, b).to_bits(),
                lbeta::<Binary64>(b, a).to_bits()
            );
            // beta() multiplies gamma values below 171.61 and exponentiates lbeta() above.
            let ratio = beta::<Binary64>(a, b) / lbeta::<Binary64>(a, b).exp();
            assert!((ratio - 1.0).abs() < 1e-12, "beta({a}, {b})");
        }
        assert_eq!(lbeta::<Binary64>(0.0, 1.0), f64::INFINITY);
        assert_eq!(lbeta::<Binary64>(1.0, f64::INFINITY), f64::NEG_INFINITY);
    }

    #[test]
    fn gamma_digamma_follows_its_recurrence() {
        // Minus the Euler-Mascheroni constant.
        assert!(close(digamma::<Binary64>(1.0), -0.577_215_664_901_532_9));
        for x in [0.1, 0.9, 2.5, 8.9, 9.0, 40.0, 1e5] {
            assert!(
                close(
                    digamma::<Binary64>(x + 1.0),
                    digamma::<Binary64>(x) + 1.0 / x
                ),
                "digamma({x})"
            );
        }
        // The reflection formula joins the two sides of zero.
        let x = 0.25;
        assert!(close(
            digamma::<Binary64>(1.0 - x) - digamma::<Binary64>(x),
            PI / (PI * x).tan()
        ));
        assert!(digamma::<Binary64>(0.0).is_nan() && digamma::<Binary64>(-4.0).is_nan());
        assert!(close(digamma::<Binary64>(1e-17), -1e17));
    }
}
