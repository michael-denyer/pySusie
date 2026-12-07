//! R's random variates under its default kinds: `rnorm` by inversion, `rbinom` and `rmultinom`.
//!
//! Derived from: R 4.5.2 `src/nmath/snorm.c` (`norm_rand`, the `INVERSION` case),
//! `src/nmath/rnorm.c`, `src/nmath/rbinom.c`, `src/nmath/rmultinom.c` and
//! `src/library/stats/src/random.c` (`FixupProb`, `do_rmultinom`).
//!
//! Every function draws from the [`MersenneTwister`] it is given, in R's order, so the stream is
//! left where R leaves it. The x86_64 Linux oracle fuses no multiply-add here.
//!
//! `rbinom` keeps its set-up in C statics between calls with the same arguments. The set-up is
//! a function of the arguments alone, so this port recomputes it and holds no state.

use super::profile::{FusedSite, LongDouble, OracleProfile};
use super::qnorm::qnorm5;
use super::rng::MersenneTwister;

/// `BIG` of `norm_rand`, 2^27.
const BIG: f64 = 134_217_728.0;

/// `norm_rand()` under `RNGkind(normal.kind = "Inversion")`: two uniforms give 53 random bits,
/// which `qnorm5` maps to a standard normal.
pub fn norm_rand<P: OracleProfile>(rng: &mut MersenneTwister) -> f64 {
    let u1 = rng.unif_rand();
    // (int)(BIG * u1) truncates a value below 2^27.
    let u1 = f64::from((BIG * u1) as i32) + rng.unif_rand();
    qnorm5::<P>(u1 / BIG, 0.0, 1.0, true, false)
}

/// `rnorm(mu, sigma)`, one draw. NaN, with no draw, where R warns "NAs produced".
pub fn rnorm<P: OracleProfile>(rng: &mut MersenneTwister, mu: f64, sigma: f64) -> f64 {
    if mu.is_nan() || !sigma.is_finite() || sigma < 0.0 {
        return f64::NAN;
    }
    if sigma == 0.0 || !mu.is_finite() {
        return mu;
    }
    let z = norm_rand::<P>(rng);
    P::add_mul(FusedSite::RnormScale, mu, sigma, z)
}

use super::pow_di;

/// `rbinom(nin, pp)`, one draw: Kachitvichyanukul and Schmeiser's BTPE when `n min(p, 1 - p)`
/// is at least 30, and inversion below. NaN, with no draw, where R warns "NAs produced".
///
/// `None` when `nin` is `INT_MAX` or more, where R draws through `qbinom`, which is not ported.
pub fn rbinom(rng: &mut MersenneTwister, nin: f64, pp: f64) -> Option<f64> {
    if !nin.is_finite() {
        return Some(f64::NAN);
    }
    let r = nin.round_ties_even();
    if r != nin {
        return Some(f64::NAN);
    }
    if !pp.is_finite() || r < 0.0 || !(0.0..=1.0).contains(&pp) {
        return Some(f64::NAN);
    }
    if r == 0.0 || pp == 0.0 {
        return Some(0.0);
    }
    if pp == 1.0 {
        return Some(r);
    }
    if r >= f64::from(i32::MAX) {
        return None;
    }
    let n = r as i32;
    let nf = f64::from(n);

    // fmin2(pp, 1 - pp).
    let p = if pp < 1.0 - pp { pp } else { 1.0 - pp };
    let q = 1.0 - p;
    let np = nf * p;
    let r = p / q;
    let g = r * (nf + 1.0);

    let ix = if np < 30.0 {
        // Inversion from the mode at zero.
        let qn = pow_di(q, n);
        'restart: loop {
            let mut ix = 0i32;
            let mut f = qn;
            let mut u = rng.unif_rand();
            loop {
                if u < f {
                    break 'restart ix;
                }
                if ix > 110 {
                    break;
                }
                u -= f;
                ix += 1;
                f *= g / f64::from(ix) - r;
            }
        }
    } else {
        // The set-up of BTPE: a triangle, two parallelograms and two exponential tails.
        let ffm = np + p;
        let m = ffm as i32;
        let fm = f64::from(m);
        let npq = np * q;
        let p1 = f64::from((2.195 * npq.sqrt() - 4.6 * q) as i32) + 0.5;
        let xm = fm + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + fm);
        let al = (ffm - xl) / (ffm - xl * p);
        let xll = al * (1.0 + 0.5 * al);
        let al = (xr - ffm) / (xr * q);
        let xlr = al * (1.0 + 0.5 * al);
        let p2 = p1 * (1.0 + c + c);
        let p3 = p2 + c / xll;
        let p4 = p3 + c / xlr;
        loop {
            let u = rng.unif_rand() * p4;
            let mut v = rng.unif_rand();
            // The triangular region accepts at once.
            if u <= p1 {
                break (xm - p1 * v + u) as i32;
            }
            let ix = if u <= p2 {
                // A parallelogram.
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (xm - x).abs() / p1;
                if v > 1.0 || v <= 0.0 {
                    continue;
                }
                x as i32
            } else if u > p3 {
                // The right tail.
                let ix = (xr - v.ln() / xlr) as i32;
                if ix > n {
                    continue;
                }
                v = v * (u - p3) * xlr;
                ix
            } else {
                // The left tail.
                let ix = (xl + v.ln() / xll) as i32;
                if ix < 0 {
                    continue;
                }
                v = v * (u - p2) * xll;
                ix
            };
            // Whether an evaluation of f(x) is cheap enough to decide by.
            let k = (ix - m).abs();
            let kf = f64::from(k);
            if k <= 20 || kf >= npq / 2.0 - 1.0 {
                let mut f = 1.0;
                if m < ix {
                    for i in m + 1..=ix {
                        f *= g / f64::from(i) - r;
                    }
                } else if m != ix {
                    for i in ix + 1..=m {
                        f /= g / f64::from(i) - r;
                    }
                }
                if v <= f {
                    break ix;
                }
            } else {
                // Squeeze on upper and lower bounds of log(f(x)). `-k * k` is C integer
                // arithmetic on an int no larger than n.
                let amaxp =
                    (kf / npq) * ((kf * (kf / 3.0 + 0.625) + 0.166_666_666_666_6) / npq + 0.5);
                let ynorm = f64::from(k.wrapping_neg().wrapping_mul(k)) / (2.0 * npq);
                let alv = v.ln();
                if alv < ynorm - amaxp {
                    break ix;
                }
                if alv <= ynorm + amaxp {
                    // Stirling's formula to machine accuracy for the final test.
                    let x1 = f64::from(ix + 1);
                    let f1 = fm + 1.0;
                    let z = f64::from(n + 1) - fm;
                    let w = f64::from(n - ix) + 1.0;
                    let z2 = z * z;
                    let x2 = x1 * x1;
                    let f2 = f1 * f1;
                    let w2 = w * w;
                    let bound = xm * (f1 / x1).ln()
                        + (f64::from(n - m) + 0.5) * (z / w).ln()
                        + f64::from(ix - m) * (w * p / (x1 * q)).ln()
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2)
                            / f1
                            / 166_320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2)
                            / z
                            / 166_320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2)
                            / x1
                            / 166_320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2)
                            / w
                            / 166_320.0;
                    if alv <= bound {
                        break ix;
                    }
                }
            }
        }
    };
    // psave > 0.5: the draw was made for 1 - pp.
    Some(f64::from(if pp > 0.5 { n - ix } else { ix }))
}

/// Why `rmultinom` stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultinomError {
    /// `FixupProb`: "NA in probability vector".
    NaProbability,
    /// `FixupProb`: "negative probability".
    NegativeProbability,
    /// `FixupProb`: "no positive probabilities".
    NoPositiveProbability,
    /// The normalized probabilities fail rmultinom.c's sum check. Holds the total's f64 bits.
    InvalidProbabilitySum(u64),
    /// A binomial draw of `INT_MAX` or more trials, which needs `qbinom`.
    TooManyTrials,
    /// `do_rmultinom`: "invalid second argument 'size'".
    InvalidSize,
}

impl std::fmt::Display for MultinomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MultinomError::NaProbability => "NA in probability vector",
            MultinomError::NegativeProbability => "negative probability",
            MultinomError::NoPositiveProbability => "no positive probabilities",
            MultinomError::InvalidProbabilitySum(total) => {
                let total = super::cfmt::format_g(f64::from_bits(*total));
                return write!(f, "rbinom: probability sum should be 1, but is {total}");
            }
            MultinomError::TooManyTrials => "rmultinom with INT_MAX trials is not supported",
            MultinomError::InvalidSize => "invalid second argument 'size'",
        })
    }
}

/// One column of R's `rmultinom(n, size, prob)`: `FixupProb` scales `prob` to sum to one, then
/// `rmultinom` draws each class but the last as a binomial of what is left, with the remaining
/// probability held in C's `long double`. A class of probability zero takes no draw.
pub fn rmultinom<P: OracleProfile>(
    rng: &mut MersenneTwister,
    size: i32,
    prob: &[f64],
) -> Result<Vec<i32>, MultinomError> {
    if size < 0 {
        return Err(MultinomError::InvalidSize);
    }
    // FixupProb: the sum of the positive entries, in binary64.
    let mut sum = 0.0;
    let mut positive = 0;
    for &p in prob {
        if !p.is_finite() {
            return Err(MultinomError::NaProbability);
        }
        if p < 0.0 {
            return Err(MultinomError::NegativeProbability);
        }
        if p > 0.0 {
            positive += 1;
            sum += p;
        }
    }
    if positive == 0 {
        return Err(MultinomError::NoPositiveProbability);
    }
    let prob: Vec<f64> = prob.iter().map(|&p| p / sum).collect();

    let k = prob.len();
    let mut counts = vec![0i32; k];
    let mut p_tot = P::LongDouble::from_f64(0.0).add_slice(&prob);
    if !(0.0..=1e-7).contains(&p_tot.sub_f64(1.0).to_f64().abs()) {
        return Err(MultinomError::InvalidProbabilitySum(
            p_tot.to_f64().to_bits(),
        ));
    }
    let mut n = size;
    if n == 0 {
        return Ok(counts);
    }
    for (class, &p) in prob.iter().enumerate().take(k - 1) {
        if p != 0.0 {
            // (double)(prob[k] / p_tot), the division in long double.
            let pp = P::LongDouble::f64_div(p, p_tot).to_f64();
            counts[class] = if pp < 1.0 {
                rbinom(rng, f64::from(n), pp).ok_or(MultinomError::TooManyTrials)? as i32
            } else {
                n
            };
            n -= counts[class];
        }
        if n <= 0 {
            return Ok(counts);
        }
        p_tot = p_tot.sub_f64(p);
    }
    counts[k - 1] = n;
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_pow_di_matches_repeated_multiplication() {
        assert_eq!(pow_di(0.5, 0), 1.0);
        assert_eq!(pow_di(0.5, 3), 0.125);
        assert_eq!(pow_di(2.0, 10), 1024.0);
    }

    #[test]
    fn random_degenerate_arguments_draw_nothing() {
        use super::super::profile::Binary64;

        let mut rng = MersenneTwister::set_seed(1);
        let before = rng.state();
        assert_eq!(rnorm::<Binary64>(&mut rng, 3.0, 0.0), 3.0);
        assert!(rnorm::<Binary64>(&mut rng, 0.0, -1.0).is_nan());
        assert_eq!(rbinom(&mut rng, 5.0, 0.0), Some(0.0));
        assert_eq!(rbinom(&mut rng, 5.0, 1.0), Some(5.0));
        assert!(rbinom(&mut rng, 2.5, 0.5).is_some_and(f64::is_nan));
        assert_eq!(rbinom(&mut rng, 3e9, 0.5), None);
        for size in [0, 1] {
            let error =
                rmultinom::<super::super::profile::Binary64>(&mut rng, size, &[1e308, 1e308, 0.0])
                    .unwrap_err();
            assert_eq!(
                error.to_string(),
                "rbinom: probability sum should be 1, but is 0"
            );
        }
        assert_eq!(rng.state(), before);
    }

    #[test]
    fn random_binomial_draws_stay_in_range() {
        let mut rng = MersenneTwister::set_seed(7);
        for (n, p) in [
            (1.0, 0.3),
            (10.0, 0.9),
            (200.0, 0.4),
            (5000.0, 0.02),
            (1000.0, 0.97),
        ] {
            for _ in 0..200 {
                let x = rbinom(&mut rng, n, p).expect("below INT_MAX");
                assert!(
                    (0.0..=n).contains(&x) && x == x.trunc(),
                    "rbinom({n}, {p}) = {x}"
                );
            }
        }
    }
}
