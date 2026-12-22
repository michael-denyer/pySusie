//! R's `order(x, decreasing = TRUE)` on doubles, which credible sets, the effect orders of
//! `mr.ash` and the eigenvalue order of SuSiE-inf sort by.
//!
//! Derived from: R 4.5.2 `src/library/base/R/sort.R` (`order`, whose default method on doubles is
//! the radix sort).

use std::cmp::Ordering;

/// R's `order(x, decreasing = TRUE)` for doubles: radix order, stable, so ties keep ascending
/// index; `-0` ties with `0`; NA and NaN go last in index order.
pub fn order_decreasing(x: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..x.len()).collect();
    o.sort_by(|&a, &b| match (x[a].is_nan(), x[b].is_nan()) {
        (false, false) => x[b].partial_cmp(&x[a]).unwrap_or(Ordering::Equal),
        (na, nb) => na.cmp(&nb),
    });
    o
}

#[cfg(test)]
mod tests {
    use super::order_decreasing;

    #[test]
    fn order_decreasing_keeps_ties_and_puts_nan_last() {
        assert_eq!(
            order_decreasing(&[1.0, 3.0, f64::NAN, 3.0, 2.0]),
            [1, 3, 4, 0, 2]
        );
        assert_eq!(
            order_decreasing(&[1.0, 3.0, 3.0, f64::NAN, 2.0]),
            [1, 2, 4, 0, 3]
        );
    }
}
