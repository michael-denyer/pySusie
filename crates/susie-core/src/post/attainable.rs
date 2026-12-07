//! Credible sets filtered by attainable coverage, and the correlations between credible sets.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R:516` (`susie_get_cs_attainable`) and
//! `:595` (`get_cs_correlation`).

use super::corr::PreparedCorr;
use super::cs::{CredibleSets, CsCorr, CsOptions, susie_get_cs};
use super::{FitView, Messages, PostError};
use crate::data::Message;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::r_max;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::rng::MersenneTwister;
use crate::rmath::sparse::Csc;

/// Where [`get_cs_correlation`] reads correlations: dense `X`, sparse `X`, or precomputed `Xcorr`.
#[derive(Clone, Copy, Debug)]
pub enum CorrMatrix<'a> {
    X(MatRef<'a>),
    SparseX(&'a Csc<'a>),
    Xcorr(MatRef<'a>),
}

impl<'a> From<CorrMatrix<'a>> for CsCorr<'a> {
    fn from(corr: CorrMatrix<'a>) -> Self {
        match corr {
            CorrMatrix::X(x) => CsCorr::X(x),
            CorrMatrix::SparseX(x) => CsCorr::SparseX(x),
            CorrMatrix::Xcorr(m) => CsCorr::Xcorr(m),
        }
    }
}

/// `susie_get_cs_attainable(res, coverage, ethres, ...)`: the credible sets of the effects that
/// pass two tests on their attainable alpha, which is alpha kept only where the effect has the
/// largest alpha of its column. The attainable alpha must sum to more than `coverage`, and its
/// entropy must be below `log(ethres)`. `ethres` defaults to `max(100, 0.1 p)`.
///
/// The sets come from `susie_get_cs` without `X` or `Xcorr`, so they carry no purity, and the
/// call raises that function's warning that purity filtering is skipped. `opts` passes on
/// `dedup` and the thresholds, which are checked and otherwise unused. Its `coverage` is not
/// read.
pub fn cs_attainable<P: OracleProfile>(
    fit: &FitView<'_>,
    coverage: f64,
    ethres: Option<f64>,
    opts: &CsOptions,
    rng: &mut MersenneTwister,
    msgs: &mut Messages,
) -> Result<CredibleSets, PostError> {
    let alpha = fit.alpha;
    let (l_count, p) = (alpha.nrow(), alpha.ncol());
    // max(100, 0.1 * p).
    let ethres = ethres.unwrap_or_else(|| r_max(&[100.0, 0.1 * p as f64]));

    // alpha * (alpha == col_max), with col_max from apply(alpha, 2, max).
    let mut attainable = Mat::zeros(l_count, p);
    for j in 0..p {
        let col_max = r_max(alpha.col(j));
        for l in 0..l_count {
            let a = alpha.get(l, j);
            // NA == x is NA, and alpha * NA is NA.
            let keep = if a.is_nan() || col_max.is_nan() {
                f64::NAN
            } else {
                f64::from(u8::from(a == col_max))
            };
            attainable.data_mut()[l + j * l_count] = a * keep;
        }
    }
    let coverage_attained = reduce::row_sums::<P>(attainable.as_ref(), false);
    // apply(alpha_attainable, 1, cs_entropy) runs on every effect before any is dropped.
    let entropy: Vec<f64> = (0..l_count)
        .map(|l| {
            let y: Vec<f64> = (0..p).map(|j| attainable.as_ref().get(l, j)).collect();
            cs_entropy::<P>(&y)
        })
        .collect::<Result<_, _>>()?;
    if ethres < 0.0 {
        msgs.push(Message::r_warning("NaNs produced"));
    }
    let log_ethres = ethres.ln();
    let keep_effects: Vec<usize> = (0..l_count)
        .filter(|&l| coverage_attained[l] > coverage && entropy[l] < log_ethres)
        .collect();
    if keep_effects.is_empty() {
        return Ok(CredibleSets {
            sets: Vec::new(),
            requested_coverage: coverage,
            squared: opts.squared,
        });
    }

    // res$alpha[keep_effects, , drop = FALSE], and V with it when it has one entry per effect.
    let k = keep_effects.len();
    let mut kept_alpha = Mat::zeros(k, p);
    for j in 0..p {
        for (r, &l) in keep_effects.iter().enumerate() {
            kept_alpha.data_mut()[r + j * k] = alpha.get(l, j);
        }
    }
    let kept_v: Option<Vec<f64>> = fit.v.map(|v| {
        if v.len() == l_count {
            keep_effects.iter().map(|&l| v[l]).collect()
        } else {
            v.to_vec()
        }
    });
    let mut sets = susie_get_cs::<P>(
        kept_alpha.as_ref(),
        kept_v.as_deref(),
        fit.null_index,
        None,
        &CsOptions { coverage, ..*opts },
        rng,
        msgs,
    )?;
    // The sets are named by their row of the filtered alpha; name them by their effect.
    for set in &mut sets.sets {
        set.effect = keep_effects[set.effect];
    }
    Ok(sets)
}

/// The entropy of `y` scaled to sum to one, or infinity when no entry is positive.
fn cs_entropy<P: OracleProfile>(y: &[f64]) -> Result<f64, PostError> {
    if !y.iter().any(|&v| v > 0.0) {
        // any(y > 0) is NA with a NaN and no positive entry, and R's `if (!NA)` stops.
        return if y.iter().any(|v| v.is_nan()) {
            Err(PostError::MissingValue)
        } else {
            Ok(f64::INFINITY)
        };
    }
    let total = reduce::sum::<P>(y, false);
    // y[y > 0] keeps an NA where y is NA.
    let terms: Vec<f64> = y
        .iter()
        .map(|&v| v / total)
        .filter(|&v| v > 0.0 || v.is_nan())
        .map(|v| v * v.ln())
        .collect();
    Ok(-reduce::sum::<P>(&terms, false))
}

/// What `get_cs_correlation` returns.
#[derive(Clone, Debug, PartialEq)]
pub enum CsCorrelation {
    /// `NA`: the fit has no credible set, or one.
    Na,
    /// With `max = TRUE`, the largest absolute correlation between two sets.
    Max(f64),
    /// The correlations between the sets, with the effect each row and column stands for;
    /// susieR names them `L<effect + 1>`.
    Matrix { corr: Mat, effects: Vec<usize> },
}

/// `get_cs_correlation(model, X, Xcorr, max)`: the correlations between the variables that have
/// the largest PIP in each credible set, from `X` by `safe_cor` or read from `Xcorr`. An `Xcorr`
/// that is not symmetric is replaced by `(Xcorr + t(Xcorr)) / 2`, with a warning.
///
/// susieR stops when both `X` and `Xcorr` are given, which [`CsCorr`] cannot express, and when
/// neither is.
pub fn get_cs_correlation<P: OracleProfile>(
    fit: &FitView<'_>,
    corr: Option<CorrMatrix<'_>>,
    max: bool,
    msgs: &mut Messages,
) -> Result<CsCorrelation, PostError> {
    let sets = match fit.sets {
        Some(sets) if sets.sets.len() > 1 => &sets.sets,
        _ => return Ok(CsCorrelation::Na),
    };
    let corr = corr.ok_or(PostError::NoCorrelation)?;
    let prepared = PreparedCorr::prepare(corr.into(), true, msgs)?;
    // cs[which.max(model$pip[cs])]: the first variable with the largest PIP, NaN aside.
    let mut max_pip_idx = Vec::with_capacity(sets.len());
    for set in sets {
        let mut best: Option<(usize, f64)> = None;
        for &j in &set.variables {
            let pip = *fit.pip.get(j).ok_or(PostError::SubscriptOutOfBounds)?;
            if !pip.is_nan() && best.is_none_or(|(_, b)| pip > b) {
                best = Some((j, pip));
            }
        }
        let (j, _) = best.ok_or(PostError::Shape(
            "a credible set has no PIP that is a number",
        ))?;
        max_pip_idx.push(j);
    }
    let cs_corr = prepared.submatrix_cor::<P>(&max_pip_idx, msgs)?;
    if cs_corr.nrow() != sets.len() {
        // A one-row X: X[, idx] drops to a vector, as.matrix() makes it a column, and safe_cor
        // returns a 1 by 1 matrix.
        if !max {
            return Err(PostError::DimnamesLength {
                given: sets.len(),
                extent: cs_corr.nrow(),
            });
        }
        msgs.push(Message::r_warning(
            "no non-missing arguments to max; returning -Inf",
        ));
        return Ok(CsCorrelation::Max(f64::NEG_INFINITY));
    }
    if !max {
        return Ok(CsCorrelation::Matrix {
            corr: cs_corr,
            effects: sets.iter().map(|s| s.effect).collect(),
        });
    }
    // max(abs(cs_corr[upper.tri(cs_corr)])).
    let m: MatRef<'_> = cs_corr.as_ref();
    let upper: Vec<f64> = (0..m.ncol())
        .flat_map(|j| (0..j.min(m.nrow())).map(move |i| (i, j)))
        .map(|(i, j)| m.get(i, j).abs())
        .collect();
    Ok(CsCorrelation::Max(r_max(&upper)))
}
