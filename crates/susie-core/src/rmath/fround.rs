//! Rounding to decimal digits, `round(x, digits)`.
//!
//! Derived from: R 4.5.2 `src/nmath/fround.c` (`fround`) and `src/main/arithmetic.c`
//! (`R_pow_di`).

use super::pow_di;

/// `log10(2)`, R's `M_LOG10_2`.
const M_LOG10_2: f64 = std::f64::consts::LOG10_2;
/// `DBL_MAX_10_EXP`.
const MAX10E: i32 = 308;
/// `DBL_DIG`.
const DBL_DIG: i32 = 15;

/// C's `logb` for a positive finite number: the exponent of its binary representation.
fn logb(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent != 0 {
        return f64::from(exponent - 1023);
    }
    // A subnormal: the exponent of its leading mantissa bit.
    let mantissa = bits & ((1 << 52) - 1);
    f64::from(-1011 - mantissa.leading_zeros() as i32)
}

/// `round(x, digits)`: of the two numbers with `digits` decimals around `x`, the one closer to
/// it, and on a tie the one whose last digit is even.
pub fn fround(x: f64, digits: f64) -> f64 {
    if x.is_nan() || digits.is_nan() {
        return x + digits;
    }
    if !x.is_finite() || digits > f64::from(MAX10E + DBL_DIG) || x == 0.0 {
        return x;
    }
    if digits < -f64::from(MAX10E) {
        return 0.0;
    }
    if digits == 0.0 {
        return x.round_ties_even();
    }
    let dig = (digits + 0.5).floor() as i32;
    let (sgn, x) = if x < 0.0 { (-1.0, -x) } else { (1.0, x) };
    let l10x = M_LOG10_2 * (0.5 + logb(x));
    if l10x + f64::from(dig) > f64::from(DBL_DIG) {
        return sgn * x;
    }
    let (i10, xd, xu) = if dig <= MAX10E {
        let pow10 = pow_di(10.0, dig);
        let x10 = x * pow10;
        let i10 = x10.floor();
        (i10, i10 / pow10, x10.ceil() / pow10)
    } else {
        let p10 = pow_di(10.0, dig - MAX10E);
        let pow10 = pow_di(10.0, MAX10E);
        let x10 = (x * pow10) * p10;
        let i10 = x10.floor();
        (i10, i10 / pow10 / p10, x10.ceil() / pow10 / p10)
    };
    let (du, dd) = (xu - x, x - xd);
    sgn * if du < dd || (i10 % 2.0 == 1.0 && du == dd) {
        xu
    } else {
        xd
    }
}

#[cfg(test)]
mod tests {
    use super::{fround, logb, pow_di};

    #[test]
    fn fround_rounds_to_the_closer_decimal() {
        assert_eq!(fround(0.707_106_781_186_547_5, 2.0), 0.71);
        assert_eq!(fround(0.585_786_437_626_905, 1.0), 0.6);
        assert_eq!(fround(3.414_213_562_373_095, 1.0), 3.4);
        assert_eq!(fround(-2.345, 1.0), -2.3);
        assert_eq!(fround(1e300, 2.0), 1e300);
        assert_eq!(fround(0.0, 2.0), 0.0);
    }

    /// 0.15 is below 3/20 as a double and 2.5 is exact, so R gives 0.1 and 2.
    #[test]
    fn fround_breaks_ties_as_r_does() {
        assert_eq!(fround(0.15, 1.0), 0.1);
        assert_eq!(fround(2.5, 0.0), 2.0);
        assert_eq!(fround(3.5, 0.0), 4.0);
        assert_eq!(fround(0.5, 0.0), 0.0);
        assert_eq!(fround(1.0 / 3.0 * 5.0, 0.0), 2.0);
    }

    #[test]
    fn fround_helpers_match_c() {
        assert_eq!(logb(1.0), 0.0);
        assert_eq!(logb(0.75), -1.0);
        assert_eq!(logb(1024.5), 10.0);
        assert_eq!(logb(5e-324), -1074.0);
        assert_eq!(pow_di(10.0, 2), 100.0);
        assert_eq!(pow_di(10.0, 0), 1.0);
        assert_eq!(pow_di(2.0, -3), 0.125);
    }
}
