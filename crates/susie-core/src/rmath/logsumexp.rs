//! `matrixStats::logSumExp(lx)` with its default arguments, as matrixStats 1.5.0 computes it.
//!
//! Derived from: matrixStats 1.5.0 src/logSumExp.c and src/logSumExp_lowlevel_template.h
//! (`logSumExp_double` with `idxs = NULL`, `narm = FALSE`, `hasna = TRUE`, `by = 0`).
//!
//! The template declares its accumulator `LDOUBLE`, which is `long double` only when
//! `HAVE_LONG_DOUBLE` is defined as the package compiles. In the oracle's `matrixStats.so` it was
//! not: `logSumExp_double` adds with `addsd` and has no x87 instruction, so the sum is a double
//! (`docs/gates/chol-solve-gate.md`). `exp` and `log1p` are the system libm, as there.

use super::NA_REAL;

/// `logSumExp(lx)`: the maximum is the first of its occurrences, every other term adds
/// `exp(x - max)` in index order, and the result is `max + log1p(sum)`.
///
/// For one value it returns that value, a NaN's payload included. For more, any NaN returns
/// `NA_real_`, a maximum of `Inf` returns `Inf` and one of `-Inf` returns `-Inf`.
pub fn log_sum_exp(x: &[f64]) -> f64 {
    let Some(&first) = x.first() else {
        return f64::NEG_INFINITY;
    };
    if x.len() == 1 {
        return first;
    }
    let (mut i_max, mut x_max) = (0, first);
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v.is_nan() {
            return NA_REAL;
        }
        if v > x_max {
            i_max = i;
            x_max = v;
        }
    }
    if x_max.is_nan() {
        return NA_REAL;
    }
    if x_max == f64::INFINITY {
        return f64::INFINITY;
    }
    if x_max == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0;
    for (i, &v) in x.iter().enumerate() {
        if i == i_max {
            continue;
        }
        sum += (v - x_max).exp();
        // "Early LDOUBLE stopping on -Inf/+Inf": every 2^20 terms.
        if i % 1_048_576 == 0 && !sum.is_finite() {
            break;
        }
    }
    x_max + sum.ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::is_na;

    #[test]
    fn the_edges_of_the_c_code() {
        assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
        let payload = f64::from_bits(0x7ff8_0000_0000_1234);
        assert_eq!(log_sum_exp(&[payload]).to_bits(), payload.to_bits());
        assert!(is_na(log_sum_exp(&[f64::NAN, 1.0])));
        assert!(is_na(log_sum_exp(&[f64::INFINITY, f64::NAN])));
        assert_eq!(log_sum_exp(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(log_sum_exp(&[f64::NEG_INFINITY; 3]), f64::NEG_INFINITY);
        assert_eq!(log_sum_exp(&[2.0, 2.0]), 2.0 + 1f64.ln_1p());
    }
}
