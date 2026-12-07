//! R's Spearman correlation and median in R's operation order.
//!
//! Derived from: R 4.5.2 `src/library/stats/R/cor.R` (`cor`, which ranks both vectors and calls
//! the Pearson kernel), `src/library/stats/src/cov.c` (`cov_na_2`, `MEAN_`, `COV_SDEV`),
//! `src/main/sort.c` (`do_rank`, ties method "average") and `src/library/stats/R/median.R`
//! (`median.default`).

use super::profile::{LongDouble, OracleProfile};
use super::{NA_REAL, reduce};

/// `rank(x)` for a double vector without NaN: ascending ranks from 1, tied values sharing the
/// mean of the ranks they span.
pub fn rank_average(x: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut ranks = vec![0.0; x.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        // `==` ties -0 with 0, as R's comparison does.
        while j + 1 < order.len() && x[order[j + 1]] == x[order[i]] {
            j += 1;
        }
        let shared = (i + j + 2) as f64 / 2.0;
        for &k in &order[i..=j] {
            ranks[k] = shared;
        }
        i = j + 1;
    }
    ranks
}

/// `cor(x, y)` for two double vectors of one length without NaN: `cov_na_2` with `cor` set. NA
/// when either standard deviation is zero, where R also warns.
fn pearson<P: OracleProfile>(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "cor: x and y differ in length");
    if x.len() <= 1 {
        return NA_REAL;
    }
    let n1 = (x.len() - 1) as f64;
    let zero = P::LongDouble::from_f64(0.0);
    let (xm, ym) = (reduce::cov_mean::<P>(x), reduce::cov_mean::<P>(y));
    let deviation = |v: f64, m: f64| P::LongDouble::from_f64(v).sub_f64(m);
    let cov = x
        .iter()
        .zip(y)
        .fold(zero, |s, (&a, &b)| {
            s.add(deviation(a, xm).mul(deviation(b, ym)))
        })
        .div_f64(n1)
        .to_f64();
    let sdev = |v: &[f64], m: f64| {
        v.iter()
            .fold(zero, |s, &a| {
                let d = deviation(a, m);
                s.add(d.mul(d))
            })
            .div_f64(n1)
            .sqrt()
            .to_f64()
    };
    let (sx, sy) = (sdev(x, xm), sdev(y, ym));
    if sx == 0.0 || sy == 0.0 {
        return NA_REAL;
    }
    // CLAMP, which passes a NaN through.
    (cov / (sx * sy)).clamp(-1.0, 1.0)
}

/// `cor(x, y, method = "spearman")` for two double vectors of one length without NaN.
pub fn spearman<P: OracleProfile>(x: &[f64], y: &[f64]) -> f64 {
    pearson::<P>(&rank_average(x), &rank_average(y))
}

/// `median(x)` for a double vector without NaN: the middle order statistic, or R's `mean` of the
/// two middle ones. NA for an empty vector.
pub fn median<P: OracleProfile>(x: &[f64]) -> f64 {
    if x.is_empty() {
        return NA_REAL;
    }
    let mut sorted = x.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len().div_ceil(2);
    if sorted.len() % 2 == 1 {
        sorted[half - 1]
    } else {
        reduce::mean::<P>(&sorted[half - 1..=half], false)
    }
}

#[cfg(test)]
mod tests {
    use super::{median, rank_average};
    use crate::rmath::profile::Binary64;

    #[test]
    fn median_is_the_middle_or_the_mean_of_the_middle_two() {
        assert_eq!(median::<Binary64>(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median::<Binary64>(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median::<Binary64>(&[7.0]), 7.0);
    }

    #[test]
    fn spearman_ranks_share_the_mean_of_tied_positions() {
        assert_eq!(
            rank_average(&[3.0, 1.0, 3.0, 2.0, 3.0]),
            [4.0, 1.0, 4.0, 2.0, 4.0]
        );
        assert_eq!(rank_average(&[0.0, -0.0, 1.0]), [1.5, 1.5, 3.0]);
        assert_eq!(rank_average(&[5.0, 5.0]), [1.5, 1.5]);
        assert!(rank_average(&[]).is_empty());
    }
}
