//! Credible sets, `susie_get_cs`.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R:298` (`susie_get_cs`), `:457`
//! (`extend_cs_by_correlation`), `R/susie_utils.R:2568` (`n_in_CS_x`, `in_CS_x`, `in_CS`), `:108`
//! (`symmetrize_warned`), `:184` (`standardize_X`) and `:202` (`is_symmetric_matrix`), and
//! `R/sufficient_stats_methods.R:570` (`[.scaled_XtX`).

use std::cmp::Ordering;

use super::corr::PreparedCorr;
use super::purity::inverse_or_zero;
use super::{Messages, PostError, hint, warn};
pub use crate::data::credible_sets::{CredibleSet, CredibleSets};
use crate::data::messages::sqrt_warned;
use crate::data::params::NPurity;
use crate::rmath::mat::MatRef;
use crate::rmath::matprod::{Operand, crossprod};
use crate::rmath::ops::standardize_x;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::rng::MersenneTwister;
use crate::rmath::sparse::Csc;

/// The options of `susie_get_cs` other than its data, with susieR's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsOptions {
    pub coverage: f64,
    /// `None` is susieR's `NULL`, which turns the clause off.
    pub min_abs_corr: Option<f64>,
    pub median_abs_corr: Option<f64>,
    pub dedup: bool,
    pub squared: bool,
    pub check_symmetric: bool,
    pub n_purity: NPurity,
    /// `None` is susieR's `NULL`, which leaves the sets as they are. Otherwise each set gains
    /// every variable whose absolute correlation with one of its members exceeds this.
    pub cs_extension_corr: Option<f64>,
}

impl Default for CsOptions {
    fn default() -> Self {
        CsOptions {
            coverage: 0.95,
            min_abs_corr: Some(0.5),
            median_abs_corr: None,
            dedup: true,
            squared: false,
            check_symmetric: true,
            n_purity: NPurity::Auto,
            cs_extension_corr: None,
        }
    }
}

/// Where `susie_get_cs`, `get_purity` and `get_cs_correlation` read correlations. susieR's `X`
/// and `Xcorr` are exclusive, so one value holds either.
#[derive(Clone, Copy, Debug)]
pub enum CsCorr<'a> {
    /// `X`, n by p.
    X(MatRef<'a>),
    /// A sparse `X`, n by p.
    SparseX(&'a Csc<'a>),
    /// `Xcorr`, p by p.
    Xcorr(MatRef<'a>),
    /// The `scaled_XtX` that `get_cs.ss` passes for a sufficient-statistics fit whose `XtX`
    /// diagonal is not all 0 and 1. susieR passes it with `check_symmetric = FALSE`, so it is
    /// never checked for symmetry.
    ScaledXtX(MatRef<'a>),
    /// A covariance-like matrix whose `safe_cov2cor` is the `Xcorr`, as `get_cs.rss_lambda`
    /// passes `safe_cov2cor(data$R)`. Purity reads it as it reads a `scaled_XtX`; extension
    /// reads whole rows of the converted matrix.
    Cov2cor(MatRef<'a>),
    /// An `X` of `nrow` rows and `ncol` columns whose every entry is zero, which is what
    /// `susie_trendfilter` stores as `data$X`. `safe_cor` gives such columns zero correlation
    /// with each other, so the matrix is never formed.
    ZeroX { nrow: usize, ncol: usize },
}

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

/// `in_CS_x(x, coverage)` as the ascending indices of its ones: the fewest top entries of `x`
/// whose running sum, `cumsum(sort(x, decreasing = TRUE))` in R's `long double`, reaches
/// `coverage`, plus one. When no prefix reaches it, every entry. A NaN coverage or running sum
/// makes R's count NA, and `o[1:n]` fails.
pub fn in_cs_x<P: OracleProfile>(x: &[f64], coverage: f64) -> Result<Vec<usize>, PostError> {
    let o = order_decreasing(x);
    // `sort` drops NA and NaN, which `order` puts last.
    let sorted: Vec<f64> = o.iter().map(|&i| x[i]).filter(|v| !v.is_nan()).collect();
    let cum = reduce::cumsum::<P>(&sorted);
    if cum.iter().any(|c| c.is_nan() || coverage.is_nan()) {
        return Err(PostError::NaArgument);
    }
    let below = cum.iter().filter(|&&c| c < coverage).count();
    let mut members: Vec<usize> = o.into_iter().take(below + 1).collect();
    members.sort_unstable();
    Ok(members)
}

fn check_threshold(name: &'static str, v: Option<f64>) -> Result<(), PostError> {
    match v {
        Some(t) if !t.is_finite() || !(0.0..=1.0).contains(&t) => Err(PostError::Threshold(name)),
        _ => Ok(()),
    }
}

struct CandidateSets {
    cs: Vec<Vec<usize>>,
    claimed: Vec<f64>,
    kept: Vec<usize>,
}

/// Computes per-effect credible sets, claimed coverage, and candidate filtering (`V > 1e-9`,
/// null exclusion, optional deduplication).
fn select_candidate_effects<P: OracleProfile>(
    alpha: MatRef<'_>,
    v: Option<&[f64]>,
    null_index: Option<usize>,
    opts: &CsOptions,
) -> Result<CandidateSets, PostError> {
    let (l_count, p) = (alpha.nrow(), alpha.ncol());
    let mut cs = Vec::with_capacity(l_count);
    let mut claimed = Vec::with_capacity(l_count);
    for l in 0..l_count {
        let x: Vec<f64> = (0..p).map(|j| alpha.get(l, j)).collect();
        let members = in_cs_x::<P>(&x, opts.coverage)?;
        let vals: Vec<f64> = members.iter().map(|&j| x[j]).collect();
        claimed.push(reduce::sum::<P>(&vals, false));
        cs.push(members);
    }
    // R's include_idx, with None for NA: `V > 1e-9` is NA for a NaN V, and `& FALSE` is the only
    // step that turns NA into a value.
    let mut include: Vec<Option<bool>> = (0..l_count)
        .map(|l| match v {
            Some(v) if v[l].is_nan() => None,
            Some(v) => Some(v[l] > 1e-9 && !cs[l].is_empty()),
            None => Some(!cs[l].is_empty()),
        })
        .collect();
    if let Some(ni) = null_index {
        for (inc, members) in include.iter_mut().zip(&cs) {
            if members.contains(&ni) {
                *inc = Some(false);
            }
        }
    }
    if opts.dedup {
        for l in 0..l_count {
            if cs[..l].contains(&cs[l]) && include[l].is_some() {
                include[l] = Some(false);
            }
        }
    }
    if include.iter().any(Option::is_none) {
        return Err(PostError::MissingValue);
    }
    let kept = (0..l_count).filter(|&l| include[l] == Some(true)).collect();
    Ok(CandidateSets { cs, claimed, kept })
}

/// Filters candidate effects by purity thresholds (min OR median) and orders the survivors by
/// descending purity.
fn filter_and_order_by_purity(
    candidates: &CandidateSets,
    purity: &[[f64; 3]],
    opts: &CsOptions,
    msgs: &mut Messages,
) -> Vec<CredibleSet> {
    if opts.min_abs_corr.is_some() && opts.median_abs_corr.is_some() {
        hint(
            msgs,
            "Both min_abs_corr and median_abs_corr are set; a credible set is kept if it clears \
             EITHER threshold (OR), which retains more sets than either filter alone.",
        );
    }
    let threshold = |t: f64| if opts.squared { t * t } else { t };
    let pure: Vec<usize> = (0..candidates.kept.len())
        .filter(|&i| {
            let by_min = opts
                .min_abs_corr
                .is_some_and(|t| purity[i][0] >= threshold(t));
            let by_median = opts
                .median_abs_corr
                .is_some_and(|t| purity[i][2] >= threshold(t));
            by_min || by_median || (opts.min_abs_corr.is_none() && opts.median_abs_corr.is_none())
        })
        .collect();
    if pure.is_empty() {
        return Vec::new();
    }
    let col = if opts.min_abs_corr.is_none() && opts.median_abs_corr.is_some() {
        2
    } else {
        0
    };
    let key: Vec<f64> = pure.iter().map(|&i| purity[i][col]).collect();
    order_decreasing(&key)
        .into_iter()
        .map(|k| {
            let i = pure[k];
            let l = candidates.kept[i];
            CredibleSet {
                effect: l,
                variables: candidates.cs[l].clone(),
                coverage: candidates.claimed[l],
                purity: Some(purity[i]),
            }
        })
        .collect()
}

/// `susie_get_cs(res, X, Xcorr, coverage, min_abs_corr, dedup, squared, check_symmetric,
/// n_purity, median_abs_corr)` on a fit's `alpha` (L by p), `V` and null column. `corr` is `None`
/// when susieR's `X` and `Xcorr` are both `NULL`.
///
/// `rng` supplies `sample()` when a set has more than `n_purity` variables and purity reads X;
/// seed it as R's `set.seed` before the call to reproduce R's draws.
pub fn susie_get_cs<P: OracleProfile>(
    alpha: MatRef<'_>,
    v: Option<&[f64]>,
    null_index: Option<usize>,
    corr: Option<CsCorr<'_>>,
    opts: &CsOptions,
    rng: &mut MersenneTwister,
    msgs: &mut Messages,
) -> Result<CredibleSets, PostError> {
    check_threshold("min_abs_corr", opts.min_abs_corr)?;
    check_threshold("median_abs_corr", opts.median_abs_corr)?;
    check_threshold("cs_extension_corr", opts.cs_extension_corr)?;
    if corr.is_none() {
        warn(
            msgs,
            "Neither X nor Xcorr was provided; purity filtering is skipped and min_abs_corr \
             will have no effect. Pass X or Xcorr to enable the purity filter.",
        );
    }
    let prepared = corr
        .map(|c| PreparedCorr::prepare(c, opts.check_symmetric, msgs))
        .transpose()?;

    let (l_count, p) = (alpha.nrow(), alpha.ncol());
    if let Some(v) = v
        && v.len() != l_count
    {
        return Err(PostError::Shape("V must have one entry per row of alpha"));
    }
    if p == 1 && l_count > 1 {
        return Err(PostError::OneVariable);
    }
    let empty = CredibleSets {
        sets: Vec::new(),
        requested_coverage: opts.coverage,
        squared: opts.squared,
    };

    let mut candidates = select_candidate_effects::<P>(alpha, v, null_index, opts)?;
    if candidates.kept.is_empty() {
        return Ok(empty);
    }

    let Some(prepared) = prepared else {
        return Ok(CredibleSets {
            sets: candidates
                .kept
                .iter()
                .map(|&l| CredibleSet {
                    effect: l,
                    variables: candidates.cs[l].clone(),
                    coverage: candidates.claimed[l],
                    purity: None,
                })
                .collect(),
            ..empty
        });
    };
    // Extension comes before purity, and the claimed coverage is summed again over each
    // extended set.
    if let Some(threshold) = opts.cs_extension_corr {
        let extended = extend_cs_by_correlation::<P>(
            candidates
                .kept
                .iter()
                .map(|&l| candidates.cs[l].clone())
                .collect(),
            prepared.as_corr(),
            threshold,
            null_index,
            msgs,
        )?;
        for (&l, members) in candidates.kept.iter().zip(extended) {
            let vals: Vec<f64> = members
                .iter()
                .map(|&j| {
                    (j < p)
                        .then(|| alpha.get(l, j))
                        .ok_or(PostError::SubscriptOutOfBounds)
                })
                .collect::<Result<_, _>>()?;
            candidates.claimed[l] = reduce::sum::<P>(&vals, false);
            candidates.cs[l] = members;
        }
    }
    let mut purity = Vec::with_capacity(candidates.kept.len());
    for &l in &candidates.kept {
        purity.push(prepared.purity::<P>(
            &candidates.cs[l],
            opts.squared,
            opts.n_purity,
            rng,
            msgs,
        )?);
    }

    Ok(CredibleSets {
        sets: filter_and_order_by_purity(&candidates, &purity, opts, msgs),
        ..empty
    })
}

/// `which(colSums(abs(M) > threshold) > 0)` for a matrix given by `entry(row, col)`: the columns
/// with an entry above the threshold. A NaN makes its column's count NA, which `which` drops.
fn columns_above(
    nrow: usize,
    ncol: usize,
    threshold: f64,
    entry: impl Fn(usize, usize) -> f64,
) -> Vec<usize> {
    (0..ncol)
        .filter(|&j| {
            let column = || (0..nrow).map(|i| entry(i, j));
            !column().any(f64::is_nan) && column().any(|v| v.abs() > threshold)
        })
        .collect()
}

/// `extend_cs_by_correlation(cs, X, Xcorr, threshold, null_index)`: each set with every variable
/// whose absolute correlation with one of its members exceeds `threshold`, the null column
/// excepted.
///
/// For the `scaled_XtX` of a sufficient-statistics fit this follows susieR's code and not its
/// intent. `Xcorr[cs, , drop = FALSE]` reaches `[.scaled_XtX`, which hands the |cs| by p block
/// of `XtX` to `safe_cov2cor`. That function assumes a square matrix: it scales by the block's
/// own diagonal, returns the transpose, p by |cs|, and sets a unit diagonal on it. The columns
/// that pass are then positions within the set, which susieR adds as if they were variables.
fn extend_cs_by_correlation<P: OracleProfile>(
    mut sets: Vec<Vec<usize>>,
    corr: CsCorr<'_>,
    threshold: f64,
    null_index: Option<usize>,
    msgs: &mut Messages,
) -> Result<Vec<Vec<usize>>, PostError> {
    let standardized = match corr {
        CsCorr::ZeroX { .. } | CsCorr::SparseX(_) => {
            // The X of a trend-filtering fit is a sparse matrix in susieR.
            hint(
                msgs,
                "LD extension from a sparse X would require densifying the matrix; skipping \
                 extension. Pass Xcorr (or a dense X) to enable it.",
            );
            return Ok(sets);
        }
        CsCorr::X(x) => Some(standardize_x::<P>(x)),
        _ => None,
    };
    for members in &mut sets {
        let m = members.len();
        let in_tight_ld = match corr {
            CsCorr::X(_) => {
                let xs = standardized.as_ref().expect("X was standardized").as_ref();
                if members.iter().any(|&j| j >= xs.ncol()) {
                    return Err(PostError::SubscriptOutOfBounds);
                }
                let n = xs.nrow();
                let mut block = Vec::with_capacity(n * m);
                for &j in members.iter() {
                    block.extend_from_slice(xs.col(j));
                }
                let block = MatRef::new(n, m, &block).expect("n by |cs|");
                let ld = crossprod::<P>(Operand::Matrix(block), Operand::Matrix(xs), 1)
                    .expect("both have n rows");
                columns_above(m, xs.ncol(), threshold, |i, j| ld.as_ref().get(i, j))
            }
            CsCorr::Xcorr(r) => {
                if members.iter().any(|&i| i >= r.nrow()) {
                    return Err(PostError::SubscriptOutOfBounds);
                }
                columns_above(m, r.ncol(), threshold, |i, j| r.get(members[i], j))
            }
            CsCorr::ScaledXtX(xtx) => {
                let p = xtx.ncol();
                if members.iter().any(|&i| i >= xtx.nrow()) {
                    return Err(PostError::SubscriptOutOfBounds);
                }
                // safe_cov2cor(V) on V = XtX[cs, ], whose "diagonal" is V[k, k].
                let k = m.min(p);
                let mut diag: Vec<f64> = (0..k).map(|i| xtx.get(members[i], i)).collect();
                sqrt_warned(&mut diag, msgs);
                let d_inv = inverse_or_zero(&diag);
                // R <- V * d_inv; R <- t(R) * d_inv; diag(R) <- 1. Both products recycle d_inv
                // down the columns, of V and then of its transpose.
                columns_above(p, m, threshold, |j, i| {
                    if i == j {
                        1.0
                    } else {
                        xtx.get(members[i], j) * d_inv[i % k] * d_inv[(j + i * p) % k]
                    }
                })
            }
            CsCorr::Cov2cor(v) => {
                // Rows of safe_cov2cor(V): V[j, i] * d_inv[j] * d_inv[i] off the diagonal.
                if members.iter().any(|&i| i >= v.nrow() || i >= v.ncol()) {
                    return Err(PostError::SubscriptOutOfBounds);
                }
                let diag: Vec<f64> = (0..v.ncol().min(v.nrow())).map(|i| v.get(i, i)).collect();
                let roots: Vec<f64> = diag.iter().map(|d| d.sqrt()).collect();
                let d_inv = inverse_or_zero(&roots);
                columns_above(m, d_inv.len(), threshold, |i, j| {
                    let row = members[i];
                    if row == j {
                        1.0
                    } else {
                        v.get(j, row) * d_inv[j] * d_inv[row]
                    }
                })
            }
            CsCorr::ZeroX { .. } | CsCorr::SparseX(_) => unreachable!("returned above"),
        };
        members.extend(in_tight_ld.into_iter().filter(|&j| Some(j) != null_index));
        members.sort_unstable();
        members.dedup();
    }
    Ok(sets)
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
