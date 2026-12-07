//! R's `cov2cor` from package stats.
//!
//! Derived from: R 4.5.2 src/library/stats/R/cor.R (`cov2cor`), as the oracle prints it.

use super::mat::{Mat, MatRef};

/// R's warning when a diagonal entry is not positive, or is NA.
pub const NON_POSITIVE_DIAGONAL: &str =
    "diag(V) had non-positive or NA entries; the non-finite result may be dubious";

/// R's stop for an argument that is not a square matrix.
pub const NOT_SQUARE: &str = "'V' is not a square numeric matrix";

/// `cov2cor(V)`: `Is * V * rep(Is, each = p)`, so `(Is[i] * V[i, j]) * Is[j]` at `(i, j)`, with
/// `Is = sqrt(1 / diag(V))` where the diagonal is positive and NaN elsewhere, then a unit
/// diagonal. The flag is R's warning, raised when a diagonal entry is not positive or is NA, or
/// an entry of `Is` is not finite.
pub fn cov2cor(v: MatRef<'_>) -> Result<(Mat, bool), &'static str> {
    let p = v.nrow();
    if v.ncol() != p {
        return Err(NOT_SQUARE);
    }
    let mut warned = false;
    let is: Vec<f64> = (0..p)
        .map(|i| {
            let d = v.get(i, i);
            if d > 0.0 {
                let s = (1.0 / d).sqrt();
                warned |= !s.is_finite();
                s
            } else {
                warned = true;
                f64::NAN
            }
        })
        .collect();
    let mut r = Mat::zeros(p, p);
    let rd = r.data_mut();
    for j in 0..p {
        for i in 0..p {
            rd[i + j * p] = if i == j {
                1.0
            } else {
                is[i] * v.get(i, j) * is[j]
            };
        }
    }
    Ok((r, warned))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covariance_becomes_a_correlation() {
        let v = [4.0, 2.0, 2.0, 9.0];
        let (r, warned) = cov2cor(MatRef::new(2, 2, &v).unwrap()).unwrap();
        assert!(!warned);
        let third = (1.0f64 / 9.0).sqrt();
        assert_eq!(r.data(), &[1.0, third * 2.0 * 0.5, 0.5 * 2.0 * third, 1.0]);
    }

    #[test]
    fn a_zero_variance_warns_and_gives_nan_off_the_diagonal() {
        let v = [0.0, 0.0, 0.0, 1.0];
        let (r, warned) = cov2cor(MatRef::new(2, 2, &v).unwrap()).unwrap();
        assert!(warned);
        assert_eq!(r.data()[0], 1.0);
        assert!(r.data()[1].is_nan() && r.data()[2].is_nan());
        assert_eq!(
            cov2cor(MatRef::new(1, 2, &[1.0, 2.0]).unwrap()),
            Err(NOT_SQUARE)
        );
    }
}
