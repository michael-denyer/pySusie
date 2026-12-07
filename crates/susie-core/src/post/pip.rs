//! Posterior inclusion probabilities, `susie_get_pip`.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R:634` (`susie_get_pip`).

use super::{CredibleSets, PostError};
use crate::rmath::mat::MatRef;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

/// `1 - apply(1 - alpha, 2, prod)` over the given rows of `alpha`, in that order, with each
/// row times its slot weight when the fit has them. `prod` runs in R's `long double`.
fn pip_rows<P: OracleProfile>(
    alpha: MatRef<'_>,
    rows: &[usize],
    skip_col: Option<usize>,
    slot_weights: Option<&[f64]>,
) -> Vec<f64> {
    let mut col = vec![0.0; rows.len()];
    (0..alpha.ncol())
        .filter(|&j| Some(j) != skip_col)
        .map(|j| {
            for (c, &l) in col.iter_mut().zip(rows) {
                *c = match slot_weights {
                    Some(sw) => 1.0 - alpha.get(l, j) * sw[l],
                    None => 1.0 - alpha.get(l, j),
                };
            }
            1.0 - reduce::prod::<P>(&col, false)
        })
        .collect()
}

/// `susie_get_pip(alpha)` for a bare matrix: every row, every column.
pub fn pip_from_alpha<P: OracleProfile>(alpha: MatRef<'_>) -> Vec<f64> {
    let rows: Vec<usize> = (0..alpha.nrow()).collect();
    pip_rows::<P>(alpha, &rows, None, None)
}

/// `susie_get_pip(res, prune_by_cs, prior_tol)` for a susie fit. The null column is dropped,
/// effects with `V <= prior_tol` are left out, and with `prune_by_cs` so is every effect outside
/// `sets$cs_index` (all of them when the fit has no `cs_index`). With no effect left every PIP
/// is 0. `slot_weights` is `res$slot_weights`, which scales each effect's alpha. A `V` entry
/// above `prior_tol` past alpha's last row, left after the pruning, stops as R's subscript does.
pub fn susie_get_pip<P: OracleProfile>(
    alpha: MatRef<'_>,
    v: Option<&[f64]>,
    null_index: Option<usize>,
    sets: Option<&CredibleSets>,
    prune_by_cs: bool,
    prior_tol: f64,
    slot_weights: Option<&[f64]>,
) -> Result<Vec<f64>, PostError> {
    let mut include: Vec<usize> = match v {
        Some(v) => (0..v.len()).filter(|&l| v[l] > prior_tol).collect(),
        None => (0..alpha.nrow()).collect(),
    };
    if prune_by_cs {
        let cs_index = sets.and_then(CredibleSets::cs_index).unwrap_or_default();
        include.retain(|l| cs_index.contains(l));
    }
    // res$alpha[include_idx, , drop = FALSE]
    if include.iter().any(|&l| l >= alpha.nrow()) {
        return Err(PostError::SubscriptOutOfBounds);
    }
    if include.is_empty() {
        let p = alpha.ncol() - usize::from(null_index.is_some_and(|j| j < alpha.ncol()));
        return Ok(vec![0.0; p]);
    }
    Ok(pip_rows::<P>(alpha, &include, null_index, slot_weights))
}

#[cfg(all(test, oracle_profile, not(kani)))]
mod tests {
    use super::*;
    use crate::rmath::profile::Host as P;

    /// susieR 2.0.0: `which(res$V > prior_tol)` ranges over `V`, so with a one-row alpha
    /// `V = c(1, 1)` names row 2 and `res$alpha[include_idx, , drop = FALSE]` stops with
    /// "subscript out of bounds", while `V = c(1, 0)` gives `0.5 0.5`.
    #[test]
    fn a_v_entry_past_alphas_rows_stops_as_r_does() {
        let alpha = MatRef::new(1, 2, &[0.5, 0.5]).unwrap();
        let pip = |v: &[f64]| susie_get_pip::<P>(alpha, Some(v), None, None, false, 1e-9, None);
        assert!(matches!(
            pip(&[1.0, 1.0]),
            Err(PostError::SubscriptOutOfBounds)
        ));
        assert_eq!(pip(&[1.0, 0.0]).unwrap(), [0.5, 0.5]);
    }
}
