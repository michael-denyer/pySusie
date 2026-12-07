//! R's normal distribution function, `pnorm(q, mean, sd, lower.tail, log.p)`.
//!
//! Derived from: R 4.5.2 `src/nmath/pnorm.c` (`pnorm5`, `pnorm_both`) and
//! `src/library/stats/src/distn.c` (`math3_2`, which vectorizes it).
//!
//! The macOS arm64 oracle fuses the split-square correction in each log-tail branch.

// The coefficients keep pnorm.c's digits; each parses to the same double as its rounding.
#![allow(clippy::excessive_precision)]

use super::profile::{FusedSite, OracleProfile};
use super::{NA_REAL, is_na};

const A: [f64; 5] = [
    2.2352520354606839287,
    161.02823106855587881,
    1067.6894854603709582,
    18154.981253343561249,
    0.065682337918207449113,
];
const B: [f64; 4] = [
    47.20258190468824187,
    976.09855173777669322,
    10260.932208618978205,
    45507.789335026729956,
];
const C: [f64; 9] = [
    0.39894151208813466764,
    8.8831497943883759412,
    93.506656132177855979,
    597.27027639480026226,
    2494.5375852903726711,
    6848.1904505362823326,
    11602.651437647350124,
    9842.7148383839780218,
    1.0765576773720192317e-8,
];
const D: [f64; 8] = [
    22.266688044328115691,
    235.38790178262499861,
    1519.377599407554805,
    6485.558298266760755,
    18615.571640885098091,
    34900.952721145977266,
    38912.003286093271411,
    19685.429676859990727,
];
const P: [f64; 6] = [
    0.21589853405795699,
    0.1274011611602473639,
    0.022235277870649807,
    0.001421619193227893466,
    2.9112874951168792e-5,
    0.02307344176494017303,
];
const Q: [f64; 5] = [
    1.28426009614491121,
    0.468238212480865118,
    0.0659881378689285515,
    0.00378239633202758244,
    7.29751555083966205e-5,
];

const M_SQRT_32: f64 = 5.656854249492380195206754896838;
const M_1_SQRT_2PI: f64 = 0.398942280401432677939946059934;

/// Which tail `pnorm_both` fills, its `i_tail` of 0 or 1. R's 2, both tails, has no caller in
/// susieR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    Lower,
    Upper,
}

/// `pnorm_both(x, &cum, &ccum, i_tail, log_p)`: `P[X <= x]` and `P[X > x]` for a standard
/// normal `X`. A tail `i_tail` does not ask for is NaN unless the algorithm fills it anyway.
pub fn pnorm_both<P: OracleProfile>(x: f64, tail: Tail, log_p: bool) -> (f64, f64) {
    if x.is_nan() {
        return (x, x);
    }
    let eps = f64::EPSILON * 0.5;
    let lower = tail == Tail::Lower;
    let upper = tail == Tail::Upper;
    let (mut cum, mut ccum) = (f64::NAN, f64::NAN);
    let (d0, d1) = if log_p {
        (f64::NEG_INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };

    // `do_del(X)` followed by `swap_tail`.
    let del_tail = |xx: f64, temp: f64, cum: &mut f64, ccum: &mut f64| {
        let xsq = (xx * 16.0).trunc() * 0.0625;
        let del = (xx - xsq) * (xx + xsq);
        if log_p {
            let exponent = if P::fuses(FusedSite::PnormLogTail) {
                (-xsq).mul_add(xsq * 0.5, -(del * 0.5))
            } else {
                (-xsq * (xsq * 0.5)) - del * 0.5
            };
            *cum = exponent + temp.ln();
            if (lower && x > 0.0) || (upper && x <= 0.0) {
                *ccum = (-(-xsq * (xsq * 0.5)).exp() * (-(del * 0.5)).exp() * temp).ln_1p();
            }
        } else {
            *cum = (-xsq * (xsq * 0.5)).exp() * (-(del * 0.5)).exp() * temp;
            *ccum = 1.0 - *cum;
        }
        if x > 0.0 {
            let t = *cum;
            if lower {
                *cum = *ccum;
            }
            *ccum = t;
        }
    };

    let y = x.abs();
    if y <= 0.67448975 {
        let (xnum, xden) = if y > eps {
            let xsq = x * x;
            let mut xnum = A[4] * xsq;
            let mut xden = xsq;
            for (a, b) in A[..3].iter().zip(&B[..3]) {
                xnum = (xnum + a) * xsq;
                xden = (xden + b) * xsq;
            }
            (xnum, xden)
        } else {
            (0.0, 0.0)
        };
        let temp = x * (xnum + A[3]) / (xden + B[3]);
        if lower {
            cum = 0.5 + temp;
        }
        if upper {
            ccum = 0.5 - temp;
        }
        if log_p {
            if lower {
                cum = cum.ln();
            }
            if upper {
                ccum = ccum.ln();
            }
        }
    } else if y <= M_SQRT_32 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for (c, d) in C[..7].iter().zip(&D[..7]) {
            xnum = (xnum + c) * y;
            xden = (xden + d) * y;
        }
        let temp = (xnum + C[7]) / (xden + D[7]);
        del_tail(y, temp, &mut cum, &mut ccum);
    } else if (log_p && y < 1e170)
        || (lower && -38.4674 < x && x < 8.2924)
        || (upper && -8.2924 < x && x < 38.4674)
    {
        let xsq = 1.0 / (x * x);
        let mut xnum = P[5] * xsq;
        let mut xden = xsq;
        for (p, q) in P[..4].iter().zip(&Q[..4]) {
            xnum = (xnum + p) * xsq;
            xden = (xden + q) * xsq;
        }
        let mut temp = xsq * (xnum + P[4]) / (xden + Q[4]);
        temp = (M_1_SQRT_2PI - temp) / y;
        del_tail(x, temp, &mut cum, &mut ccum);
    } else if x > 0.0 {
        cum = d1;
        ccum = d0;
    } else {
        cum = d0;
        ccum = d1;
    }
    (cum, ccum)
}

/// `pnorm5(x, mu, sigma, lower_tail, log_p)` for one set of arguments.
pub fn pnorm5<P: OracleProfile>(x: f64, mu: f64, sigma: f64, lower_tail: bool, log_p: bool) -> f64 {
    if x.is_nan() || mu.is_nan() || sigma.is_nan() {
        return x + mu + sigma;
    }
    let (d0, d1) = if log_p {
        (f64::NEG_INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };
    let (dt0, dt1) = if lower_tail { (d0, d1) } else { (d1, d0) };
    if !x.is_finite() && mu == x {
        return f64::NAN;
    }
    if sigma <= 0.0 {
        if sigma < 0.0 {
            return f64::NAN;
        }
        return if x < mu { dt0 } else { dt1 };
    }
    let p = (x - mu) / sigma;
    if !p.is_finite() {
        return if x < mu { dt0 } else { dt1 };
    }
    let tail = if lower_tail { Tail::Lower } else { Tail::Upper };
    let (cum, ccum) = pnorm_both::<P>(p, tail, log_p);
    if lower_tail { cum } else { ccum }
}

/// The vectorized `pnorm(q, mean, sd, lower.tail, log.p)`, recycling every argument to the
/// longest. Returns the values and whether R warns "NaNs produced", which it does when a value
/// is NaN and none of its arguments was. An empty argument gives an empty result.
pub fn pnorm<P: OracleProfile>(
    q: &[f64],
    mean: &[f64],
    sd: &[f64],
    lower_tail: bool,
    log_p: bool,
) -> (Vec<f64>, bool) {
    if q.is_empty() || mean.is_empty() || sd.is_empty() {
        return (Vec::new(), false);
    }
    let n = q.len().max(mean.len()).max(sd.len());
    let mut nans = false;
    let out = (0..n)
        .map(|i| {
            let (a, b, c) = (q[i % q.len()], mean[i % mean.len()], sd[i % sd.len()]);
            if is_na(a) || is_na(b) || is_na(c) {
                NA_REAL
            } else if a.is_nan() || b.is_nan() || c.is_nan() {
                f64::NAN
            } else {
                let y = pnorm5::<P>(a, b, c, lower_tail, log_p);
                nans |= y.is_nan();
                y
            }
        })
        .collect();
    (out, nans)
}
