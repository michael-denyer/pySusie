//! Pairwise ABF colocalization across trait credible sets.
//!
//! Derived from: susieR 2.0.0 `R/susie_post_outcome_configuration.R:902`
//! (`.logdiff`, `combine_abf_pair`, `coloc_pairwise_abf`).

use super::{ColocRow, View, intersect, logsum, nonfinite_lbf, positions, variant_keys};
use crate::data::messages::{Error, stop, unsupported};
use crate::rmath::ops::{r_max, which_max};
use crate::rmath::profile::OracleProfile;

/// `.logdiff(a, b)`: `m + log(exp(a - m) - exp(b - m))` with `m = max(a, b)`. `None` where the
/// difference is negative, where R's `log` returns NaN with a warning.
pub(super) fn logdiff(a: f64, b: f64) -> Option<f64> {
    let m = r_max(&[a, b]);
    let d = (a - m).exp() - (b - m).exp();
    if d < 0.0 { None } else { Some(m + d.ln()) }
}

/// `combine_abf_pair(l1, l2, p1, p2, p12)`: the five coloc posteriors of one pair of sets.
fn combine_abf_pair<P: OracleProfile>(
    l1: &[f64],
    l2: &[f64],
    p1: f64,
    p2: f64,
    p12: f64,
) -> Result<[f64; 5], Error> {
    if l1.iter().chain(l2).any(|v| !v.is_finite()) {
        return Err(nonfinite_lbf());
    }
    let lsum: Vec<f64> = l1.iter().zip(l2).map(|(a, b)| a + b).collect();
    let (s1, s2, s12) = (logsum::<P>(l1), logsum::<P>(l2), logsum::<P>(&lsum));
    let h3 = logdiff(s1 + s2, s12).ok_or_else(|| {
        unsupported(
            "coloc_pairwise where the H3 term is the log of a negative difference, where susieR \
             returns NaN posteriors with the warning \"NaNs produced\"",
        )
    })?;
    let all = [
        0.0,
        p1.ln() + s1,
        p2.ln() + s2,
        p1.ln() + p2.ln() + h3,
        p12.ln() + s12,
    ];
    let total = logsum::<P>(&all);
    Ok(all.map(|h| (h - total).exp()))
}

pub(super) fn coloc_pairwise_abf<P: OracleProfile>(
    views: &[View<'_>],
    p1: f64,
    p2: f64,
    p12: f64,
) -> Result<Vec<ColocRow>, Error> {
    let keys = variant_keys(views)?;
    let mut rows = Vec::new();
    for a in 0..views.len() {
        for b in a + 1..views.len() {
            let (va, vb) = (&views[a], &views[b]);
            if va.cs.is_empty() || vb.cs.is_empty() {
                continue;
            }
            let (keys_a, keys_b) = (keys[a], keys[b]);
            if (!va.alpha_named || !vb.alpha_named) && keys_a.len() != keys_b.len() {
                return Err(stop(format!(
                    "coloc_pairwise: cannot align unnamed variant sets with different lengths for \
                     traits '{}' and '{}'.",
                    va.name, vb.name
                )));
            }
            let keys_a_str: Vec<&str> = keys_a.iter().map(String::as_str).collect();
            let common = intersect(&keys_a_str, keys_b);
            if common.is_empty() {
                return Err(stop(format!(
                    "coloc_pairwise: no overlapping variants between traits '{}' and '{}'.",
                    va.name, vb.name
                )));
            }
            let idx_a = positions(&common, keys_a);
            let idx_b = positions(&common, keys_b);
            let hit_names: Vec<String> = if va.alpha_named || vb.alpha_named {
                common.iter().map(|s| s.to_string()).collect()
            } else {
                idx_a.iter().map(|j| format!("snp_{}", j + 1)).collect()
            };
            for &i in &va.cs {
                if va.alpha_row_is_zero(i)? {
                    continue;
                }
                let row_a = va.lbf_row(i);
                let l1: Vec<f64> = idx_a.iter().map(|&j| row_a[j]).collect();
                for &j in &vb.cs {
                    if vb.alpha_row_is_zero(j)? {
                        continue;
                    }
                    let row_b = vb.lbf_row(j);
                    let l2: Vec<f64> = idx_b.iter().map(|&k| row_b[k]).collect();
                    let pp = combine_abf_pair::<P>(&l1, &l2, p1, p2, p12)?;
                    let hit = |l: &[f64]| {
                        which_max(l)
                            .map(|k| hit_names[k].clone())
                            .expect("every overlapping log Bayes factor is finite")
                    };
                    rows.push(ColocRow {
                        trait1: a,
                        trait2: b,
                        l1: i,
                        l2: j,
                        hit1: hit(&l1),
                        hit2: hit(&l2),
                        pp,
                    });
                }
            }
        }
    }
    Ok(rows)
}
