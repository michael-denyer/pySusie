//! The normal density, `dnorm(x, mean, sd, log)`.
//!
//! Derived from: R 4.5.2 `src/nmath/dnorm.c` (`dnorm4`) and `src/library/stats/src/distn.c`
//! (`math3_1`, `if_NA_Math3_set`). `exp` and `log` are the system libm, as in R.

use super::profile::{FusedSite, OracleProfile};
use super::{NA_REAL, is_na};

const M_LN_SQRT_2PI: f64 = 0.918_938_533_204_672_741_780_329_736_406;
const M_1_SQRT_2PI: f64 = 0.398_942_280_401_432_677_939_946_059_934;

/// R's warning when a density evaluates to NaN from non-NaN arguments.
pub const NANS_PRODUCED: &str = "NaNs produced";

fn r_d_0(give_log: bool) -> f64 {
    if give_log { f64::NEG_INFINITY } else { 0.0 }
}

/// `dnorm4(x, mu, sigma, give_log)` for one set of arguments.
pub fn dnorm4<P: OracleProfile>(x: f64, mu: f64, sigma: f64, give_log: bool) -> f64 {
    if x.is_nan() || mu.is_nan() || sigma.is_nan() {
        return x + mu + sigma;
    }
    if sigma < 0.0 {
        return f64::NAN;
    }
    if !sigma.is_finite() {
        return r_d_0(give_log);
    }
    if !x.is_finite() && mu == x {
        return f64::NAN;
    }
    if sigma == 0.0 {
        return if x == mu {
            f64::INFINITY
        } else {
            r_d_0(give_log)
        };
    }
    let x = (x - mu) / sigma;
    if !x.is_finite() {
        return r_d_0(give_log);
    }
    let x = x.abs();
    if x >= 2.0 * f64::MAX.sqrt() {
        return r_d_0(give_log);
    }
    if give_log {
        let q = if P::fuses(FusedSite::DnormLog) {
            (0.5 * x).mul_add(x, M_LN_SQRT_2PI)
        } else {
            M_LN_SQRT_2PI + 0.5 * x * x
        };
        return -(q + sigma.ln());
    }
    if x < 5.0 {
        return M_1_SQRT_2PI * (-0.5 * x * x).exp() / sigma;
    }
    // Past this point exp(-x^2 / 2) underflows to zero even through the subnormals.
    let underflow =
        (-2.0 * std::f64::consts::LN_2 * f64::from(f64::MIN_EXP + 1 - f64::MANTISSA_DIGITS as i32))
            .sqrt();
    if x > underflow {
        return 0.0;
    }
    // Split x = x1 + x2 with |x2| <= 2^-16, so x1 * x1 is exact.
    let x1 = (x * 65536.0).round_ties_even() / 65536.0;
    let x2 = x - x1;
    M_1_SQRT_2PI / sigma * ((-0.5 * x1 * x1).exp() * ((-0.5 * x2 - x1) * x2).exp())
}

/// `dnorm(x, mean, sd, log)` with R's recycling. Returns the densities and, when a density came
/// out NaN from non-NaN arguments, R's warning.
pub fn dnorm<P: OracleProfile>(
    x: &[f64],
    mean: &[f64],
    sd: &[f64],
    log: bool,
) -> (Vec<f64>, Option<&'static str>) {
    if x.is_empty() || mean.is_empty() || sd.is_empty() {
        return (Vec::new(), None);
    }
    let n = x.len().max(mean.len()).max(sd.len());
    let mut nans = false;
    let y = (0..n)
        .map(|i| {
            let (a, b, c) = (x[i % x.len()], mean[i % mean.len()], sd[i % sd.len()]);
            if is_na(a) || is_na(b) || is_na(c) {
                NA_REAL
            } else if a.is_nan() || b.is_nan() || c.is_nan() {
                f64::NAN
            } else {
                let v = dnorm4::<P>(a, b, c, log);
                nans |= v.is_nan();
                v
            }
        })
        .collect();
    (y, nans.then_some(NANS_PRODUCED))
}
