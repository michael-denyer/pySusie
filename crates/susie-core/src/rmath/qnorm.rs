//! R's normal quantile function, `qnorm(p, mean, sd, lower.tail, log.p)`.
//!
//! Derived from: R 4.5.2 `src/nmath/qnorm.c` (`qnorm5`, Wichura's AS 241 with R's extension
//! past `r = 27`) and `src/nmath/dpq.h` (`R_Q_P01_boundaries`, `R_DT_qIv`, `R_DT_CIv`).
//!
//! The x86_64 Linux oracle fuses no multiply-add here, so every step rounds on its own. The macOS
//! arm64 oracle's clang fuses every Horner step, `0.180625 - q * q`, the far tail's
//! `2 * log1p(...)` terms and the final `mu + sigma * val` ([`FusedSite::QnormPoly`]). The
//! function returns R's value and raises none of R's warnings.

#![allow(clippy::excessive_precision)]

use std::f64::consts::SQRT_2;

use super::profile::{FusedSite, OracleProfile};

/// `M_2PI`.
const M_2PI: f64 = std::f64::consts::TAU;

/// The numerator for |q| <= 0.425, highest power first.
const A: [f64; 8] = [
    2509.0809287301226727,
    33430.575583588128105,
    67265.770927008700853,
    45921.953931549871457,
    13731.693765509461125,
    1971.5909503065514427,
    133.14166789178437745,
    3.387132872796366608,
];
/// The denominator for |q| <= 0.425, highest power first.
const B: [f64; 8] = [
    5226.495278852854561,
    28729.085735721942674,
    39307.89580009271061,
    21213.794301586595867,
    5394.1960214247511077,
    687.1870074920579083,
    42.313330701600911252,
    1.0,
];
/// The numerator for r <= 5, highest power first.
const C: [f64; 8] = [
    7.7454501427834140764e-4,
    0.0227238449892691845833,
    0.24178072517745061177,
    1.27045825245236838258,
    3.64784832476320460504,
    5.7694972214606914055,
    4.6303378461565452959,
    1.42343711074968357734,
];
/// The denominator for r <= 5, highest power first.
const D: [f64; 8] = [
    1.05075007164441684324e-9,
    5.475938084995344946e-4,
    0.0151986665636164571966,
    0.14810397642748007459,
    0.68976733498510000455,
    1.6763848301838038494,
    2.05319162663775882187,
    1.0,
];
/// The numerator for r <= 27, highest power first.
const E: [f64; 8] = [
    2.01033439929228813265e-7,
    2.71155556874348757815e-5,
    0.0012426609473880784386,
    0.026532189526576123093,
    0.29656057182850489123,
    1.7848265399172913358,
    5.4637849111641143699,
    6.6579046435011037772,
];
/// The denominator for r <= 27, highest power first.
const F: [f64; 8] = [
    2.04426310338993978564e-15,
    1.4215117583164458887e-7,
    1.8463183175100546818e-5,
    7.868691311456132591e-4,
    0.0148753612908506148525,
    0.13692988092273580531,
    0.59983220655588793769,
    1.0,
];

/// `qnorm5(p, mu, sigma, lower_tail, log_p)`. NaN where R warns and returns NaN: a `p` outside
/// its range, or a negative `sigma`.
pub fn qnorm5<P: OracleProfile>(p: f64, mu: f64, sigma: f64, lower_tail: bool, log_p: bool) -> f64 {
    if p.is_nan() || mu.is_nan() || sigma.is_nan() {
        return p + mu + sigma;
    }
    // R_Q_P01_boundaries(p, -Inf, Inf).
    let (left, right) = (f64::NEG_INFINITY, f64::INFINITY);
    if log_p {
        if p > 0.0 {
            return f64::NAN;
        }
        if p == 0.0 {
            return if lower_tail { right } else { left };
        }
        if p == f64::NEG_INFINITY {
            return if lower_tail { left } else { right };
        }
    } else {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return if lower_tail { left } else { right };
        }
        if p == 1.0 {
            return if lower_tail { right } else { left };
        }
    }
    if sigma < 0.0 {
        return f64::NAN;
    }
    if sigma == 0.0 {
        return mu;
    }

    // R_DT_qIv(p): p as a lower-tail probability.
    let p_ = if log_p {
        if lower_tail { p.exp() } else { -p.exp_m1() }
    } else if lower_tail {
        p
    } else {
        0.5 - p + 0.5
    };
    let q = p_ - 0.5;

    let mad = |a: f64, b: f64, c: f64| P::mul_add(FusedSite::QnormPoly, a, b, c);
    // ((c[0] r + c[1]) r + c[2]) ... in R's order, each step one `acc * r + c`.
    let horner = |c: &[f64; 8], r: f64| c[1..].iter().fold(c[0], |acc, &k| mad(acc, r, k));

    let val = if q.abs() <= 0.425 {
        let r = mad(-q, q, 0.180625);
        q * horner(&A, r) / horner(&B, r)
    } else {
        let lp = if log_p && ((lower_tail && q <= 0.0) || (!lower_tail && q > 0.0)) {
            p
        } else if q > 0.0 {
            // R_DT_CIv(p): 1 - p as a lower-tail probability.
            let complement = if log_p {
                if lower_tail { -p.exp_m1() } else { p.exp() }
            } else if lower_tail {
                0.5 - p + 0.5
            } else {
                p
            };
            complement.ln()
        } else {
            p_.ln()
        };
        // r = sqrt(-log(min(p, 1 - p))).
        let mut r = (-lp).sqrt();
        let val = if r <= 5.0 {
            r += -1.6;
            horner(&C, r) / horner(&D, r)
        } else if r <= 27.0 {
            r += -5.0;
            horner(&E, r) / horner(&F, r)
        } else if r >= 6.4e8 {
            // p is so close to 0 or 1 that the asymptote sqrt(2 s) is exact.
            r * SQRT_2
        } else {
            // Newton steps on the asymptotic expansion; -ldexp(lp, 1) is -2 lp. clang fuses the
            // `2 * log1p(...)` term into the sum before it.
            let s2 = -(lp * 2.0);
            let mut x2 = s2 - (M_2PI * s2).ln();
            if r < 36000.0 {
                x2 = s2 - (M_2PI * x2).ln() - 2.0 / (2.0 + x2);
                if r < 840.0 {
                    let t = (-(1.0 - 1.0 / (4.0 + x2)) / (2.0 + x2)).ln_1p();
                    x2 = mad(2.0, t, s2 - (M_2PI * x2).ln());
                    if r < 109.0 {
                        let t =
                            (-(1.0 - (1.0 - 5.0 / (6.0 + x2)) / (4.0 + x2)) / (2.0 + x2)).ln_1p();
                        x2 = mad(2.0, t, s2 - (M_2PI * x2).ln());
                        if r < 55.0 {
                            let t = (-(1.0
                                - (1.0 - (5.0 - 9.0 / (8.0 + x2)) / (6.0 + x2)) / (4.0 + x2))
                                / (2.0 + x2))
                                .ln_1p();
                            x2 = mad(2.0, t, s2 - (M_2PI * x2).ln());
                        }
                    }
                }
            }
            x2.sqrt()
        };
        if q < 0.0 { -val } else { val }
    };
    mad(sigma, val, mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64 as P;

    #[test]
    fn qnorm_boundaries_and_symmetry() {
        assert_eq!(qnorm5::<P>(0.5, 0.0, 1.0, true, false), 0.0);
        assert_eq!(qnorm5::<P>(0.0, 0.0, 1.0, true, false), f64::NEG_INFINITY);
        assert_eq!(qnorm5::<P>(1.0, 0.0, 1.0, true, false), f64::INFINITY);
        assert_eq!(qnorm5::<P>(0.0, 0.0, 1.0, false, false), f64::INFINITY);
        assert_eq!(qnorm5::<P>(0.0, 0.0, 1.0, true, true), f64::INFINITY);
        assert!(qnorm5::<P>(1.5, 0.0, 1.0, true, false).is_nan());
        assert!(qnorm5::<P>(0.3, 0.0, -1.0, true, false).is_nan());
        assert_eq!(qnorm5::<P>(0.3, 2.0, 0.0, true, false), 2.0);
        for p in [1e-300, 1e-20, 0.001, 0.2, 0.4] {
            let low = qnorm5::<P>(p, 0.0, 1.0, true, false);
            // The upper tail goes through 1 - p, so the two agree only to rounding.
            let high = qnorm5::<P>(p, 0.0, 1.0, false, false);
            assert!((low + high).abs() <= 1e-15 * high, "p = {p}");
            assert!(low < 0.0);
        }
        // The 97.5% point, to the precision of the rational approximation.
        assert!((qnorm5::<P>(0.975, 0.0, 1.0, true, false) - 1.959_963_984_540_054).abs() < 1e-15);
        assert!((qnorm5::<P>(0.975, 1.0, 2.0, true, false) - 4.919_927_969_080_108).abs() < 1e-14);
    }
}
