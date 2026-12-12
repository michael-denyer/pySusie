//! mixsqp 0.3-54's `tsvd(X, tol)`: a truncated SVD `X ~ U t(V)` from [`irlba`], doubling the
//! number of singular vectors from 2 until one falls below `tol` or the count reaches
//! `min(dim(X))`, then keeping those above `tol` (at least two) with `sqrt(d)` folded into both
//! factors. `NULL` in R, `None` here, when any `irlba` call warns or stops.
//!
//! Derived from: mixsqp 0.3-54 `R/tsvd.R` (`tsvd`) and `R/misc.R` (`scale.cols`).

use super::irlba::{Stop, irlba};
use crate::data::messages::{Error, unsupported};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::OracleProfile;
use crate::rmath::rng::MersenneTwister;

/// `tsvd`'s value: `U` (`nrow` by rank) and `V` (`ncol` by rank).
#[derive(Clone, Debug, PartialEq)]
pub struct LowRank {
    pub u: Mat,
    pub v: Mat,
}

/// `tsvd(x, tol)`, drawing from `rng` as R does. `Ok(None)` is R's `NULL`: an `irlba` call
/// warned or stopped, and `rng` is where R's stream was when it did. `Err` is
/// [`Error::Unsupported`], a branch R takes that this port does not reproduce:
/// [`Stop::Unported`] from `irlba`, or a NaN singular value, on which `min(out$d) < tol` stops R
/// outside the `tryCatch`.
pub fn tsvd<P: OracleProfile>(
    x: MatRef<'_>,
    tol: f64,
    rng: &mut MersenneTwister,
) -> Result<Option<LowRank>, Error> {
    let r = x.nrow().min(x.ncol());
    let svtol = 0.01 * tol;
    let mut k = 2;
    let out = loop {
        let out = match irlba::<P>(x, k, 1.0, svtol, rng) {
            Ok(out) => out,
            Err(Stop::Unported(what)) => return Err(unsupported(what)),
            Err(_) => return Ok(None),
        };
        if k == r {
            break out;
        }
        if out.d.iter().any(|d| d.is_nan()) {
            return Err(unsupported("tsvd: irlba returned a NaN singular value"));
        }
        // With no NaN, `min(out$d) < tol` holds exactly when some value is below `tol`.
        if out.d.iter().any(|&d| d < tol) {
            break out;
        }
        k = (2 * k).min(r);
    };

    let mut keep: Vec<usize> = (0..out.d.len()).filter(|&j| out.d[j] > tol).collect();
    if keep.len() < 2 {
        keep = vec![0, 1];
    }
    // scale.cols(A, b) = t(t(A) * b): column j of A times b[j], one product per entry.
    let scale = |a: &Mat| {
        let mut s = a.columns(&keep);
        for (c, &j) in keep.iter().enumerate() {
            let b = out.d[j].sqrt();
            for v in s.col_mut(c) {
                *v *= b;
            }
        }
        s
    };
    Ok(Some(LowRank {
        u: scale(&out.u),
        v: scale(&out.v),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64;

    #[test]
    fn a_low_rank_matrix_keeps_its_rank_and_reconstructs() {
        let mut rng = MersenneTwister::set_seed(3);
        let (m, n) = (40, 15);
        let a: Vec<f64> = (0..m * 2).map(|_| rng.unif_rand()).collect();
        let b: Vec<f64> = (0..n * 2).map(|_| rng.unif_rand()).collect();
        let x: Vec<f64> = (0..m * n)
            .map(|idx| {
                let (i, j) = (idx % m, idx / m);
                a[i] * b[j] + a[m + i] * b[n + j]
            })
            .collect();
        let x = Mat::from_vec(m, n, x).expect("m * n");
        let fit = tsvd::<Binary64>(x.as_ref(), 1e-6, &mut rng)
            .expect("ported")
            .expect("low rank");
        assert_eq!((fit.u.ncol(), fit.v.ncol()), (2, 2));
        for i in 0..m {
            for j in 0..n {
                let y = fit.u[(i, 0)] * fit.v[(j, 0)] + fit.u[(i, 1)] * fit.v[(j, 1)];
                assert!((y - x[(i, j)]).abs() < 1e-10, "({i}, {j})");
            }
        }
    }

    #[test]
    fn a_full_rank_matrix_gives_null_when_irlba_warns() {
        let mut rng = MersenneTwister::set_seed(4);
        let x = Mat::from_vec(30, 6, (0..180).map(|_| rng.unif_rand()).collect()).expect("30 * 6");
        assert_eq!(tsvd::<Binary64>(x.as_ref(), 1e-6, &mut rng), Ok(None));
    }
}
