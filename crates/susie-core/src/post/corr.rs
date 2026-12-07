//! Prepared correlation source for credible-set purity, LD extension, and inter-CS correlations.
//!
//! Derived from: susieR 2.0.0 `R/susie_utils.R:137` (`safe_cov2cor`), `:158` (`safe_cor`),
//! `:2621` (`get_purity`), and `R/susie_get_functions.R:308` (`check_and_symmetrize_xcorr`),
//! `:595` (`get_cs_correlation`).
//!
//! Preparing a [`CsCorr`] once owns the two call-level side effects that previously leaked across
//! `cs.rs`, `purity.rs`, and `attainable.rs`:
//! 1. Checking and symmetrizing an asymmetric `Xcorr` (with susieR's warning).
//! 2. Evaluating `Cov2cor`'s diagonal square-root warning once on the whole matrix before any
//!    per-set block is read.

use super::cs::CsCorr;
use super::purity::{resolve_n_purity, safe_cor, safe_cov2cor};
use super::{Messages, PostError, warn};
use crate::data::Message;
use crate::data::messages::warn_sqrt;
use crate::data::params::NPurity;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::symmetrize;
use crate::rmath::profile::OracleProfile;
use crate::rmath::rng::{self, MersenneTwister};
use crate::rmath::sparse::Csc;
use crate::rmath::{reduce, rfast};

/// A correlation source prepared once for a `susie_get_cs`, `get_purity`, or `get_cs_correlation`
/// call. Holds an owned symmetrized `Xcorr` when symmetry repair was needed.
pub(crate) struct PreparedCorr<'a> {
    source: CsCorr<'a>,
    symmetrized: Option<Mat>,
}

impl<'a> PreparedCorr<'a> {
    /// Prepares `corr` for repeated submatrix/purity/extension queries:
    /// - for `CsCorr::Cov2cor`, emits R's diagonal `sqrt` warning once on the full matrix;
    /// - for `CsCorr::Xcorr` when `check_symmetric` is true, checks symmetry and symmetrizes once
    ///   with susieR's warning.
    pub(crate) fn prepare(
        corr: CsCorr<'a>,
        check_symmetric: bool,
        msgs: &mut Messages,
    ) -> Result<Self, PostError> {
        if let CsCorr::Cov2cor(m) = corr {
            warn_sqrt((0..m.nrow().min(m.ncol())).map(|i| m.get(i, i)), msgs);
        }
        let symmetrized = match corr {
            CsCorr::Xcorr(m) if check_symmetric => check_and_symmetrize_xcorr(m, msgs)?,
            _ => None,
        };
        Ok(Self {
            source: corr,
            symmetrized,
        })
    }

    /// The active correlation source, pointing at the symmetrized copy when `Xcorr` was repaired.
    pub(crate) fn as_corr(&self) -> CsCorr<'_> {
        match (&self.source, &self.symmetrized) {
            (CsCorr::Xcorr(_), Some(sym)) => CsCorr::Xcorr(sym.as_ref()),
            _ => self.source,
        }
    }

    /// Correlation submatrix among the variables in `pos` (for `get_cs_correlation`).
    pub(crate) fn submatrix_cor<P: OracleProfile>(
        &self,
        pos: &[usize],
        msgs: &mut Messages,
    ) -> Result<Mat, PostError> {
        match self.as_corr() {
            CsCorr::X(x) => safe_cor::<P>(columns(x, pos)?.as_ref(), msgs),
            CsCorr::SparseX(x) => safe_cor::<P>(sparse_columns(x, pos)?.as_ref(), msgs),
            CsCorr::Xcorr(m) => Ok(block(m, &pos_checked(m, pos)?)),
            CsCorr::ScaledXtX(m) => {
                Ok(safe_cov2cor(block(m, &pos_checked(m, pos)?).as_ref(), msgs))
            }
            CsCorr::Cov2cor(m) => Ok(safe_cov2cor(
                block(m, &pos_checked(m, pos)?).as_ref(),
                &mut Messages::new(),
            )),
            CsCorr::ZeroX { .. } => Ok(Mat::zeros(pos.len(), pos.len())),
        }
    }

    /// `get_purity(pos, X, Xcorr, squared, n)`: minimum, mean, and median of absolute (or squared)
    /// pairwise correlations among `pos`.
    pub(crate) fn purity<P: OracleProfile>(
        &self,
        pos: &[usize],
        squared: bool,
        n_purity: NPurity,
        rng: &mut MersenneTwister,
        msgs: &mut Messages,
    ) -> Result<[f64; 3], PostError> {
        if pos.len() == 1 {
            return Ok([1.0, 1.0, 1.0]);
        }
        let mut value = match self.as_corr() {
            CsCorr::X(x) => {
                let pos = sample_positions(pos, x.nrow(), n_purity, rng)?;
                let sub = columns(x, &pos)?;
                rfast::upper_tri(safe_cor::<P>(sub.as_ref(), msgs)?.as_ref())
            }
            CsCorr::SparseX(x) => {
                let pos = sample_positions(pos, x.nrow(), n_purity, rng)?;
                let sub = sparse_columns(x, &pos)?;
                rfast::upper_tri(safe_cor::<P>(sub.as_ref(), msgs)?.as_ref())
            }
            CsCorr::ZeroX { nrow } => {
                let kept = sample_positions(pos, nrow, n_purity, rng)?.len();
                vec![0.0; kept * kept.saturating_sub(1) / 2]
            }
            CsCorr::Xcorr(m) => rfast::upper_tri(block(m, &pos_checked(m, pos)?).as_ref()),
            CsCorr::ScaledXtX(m) => {
                let b = block(m, &pos_checked(m, pos)?);
                rfast::upper_tri(safe_cov2cor(b.as_ref(), msgs).as_ref())
            }
            // `prepare()` already emitted the whole-matrix `sqrt` warning on `Cov2cor`.
            CsCorr::Cov2cor(m) => {
                let b = block(m, &pos_checked(m, pos)?);
                rfast::upper_tri(safe_cov2cor(b.as_ref(), &mut Messages::new()).as_ref())
            }
        };
        for v in &mut value {
            *v = v.abs();
            if squared {
                *v *= *v;
            }
        }
        if value.is_empty() {
            msgs.push(Message::r_warning(
                "no non-missing arguments to min; returning Inf",
            ));
            return Err(PostError::PurityNan);
        }
        if value.iter().any(|v| v.is_nan()) {
            return Err(PostError::PurityNan);
        }
        let mut min = f64::INFINITY;
        for &v in &value {
            if v < min {
                min = v;
            }
        }
        let mean = reduce::sum::<P>(&value, false) / value.len() as f64;
        Ok([min, mean, rfast::med(&value)])
    }
}

/// Checks symmetry of `Xcorr` with `Rfast::is.symmetric`, returning `Ok(None)` when already
/// symmetric or `Ok(Some((Xcorr + t(Xcorr)) / 2))` with susieR's warning when not.
fn check_and_symmetrize_xcorr(
    m: MatRef<'_>,
    msgs: &mut Messages,
) -> Result<Option<Mat>, PostError> {
    let symmetric = rfast::is_symmetric(m).ok_or(PostError::Shape(
        "Xcorr has ncol >= nrow + 2, and Rfast::is.symmetric would read past its end",
    ))?;
    if symmetric {
        return Ok(None);
    }
    warn(msgs, "Xcorr is not symmetric; using (Xcorr + t(Xcorr))/2.");
    if m.nrow() != m.ncol() {
        return Err(PostError::NonConformableArrays);
    }
    Ok(Some(symmetrize(m)))
}

/// Caps `pos` at `resolve_n_purity(n_purity, nrow, pos.len())`, subsampling via `rng::sample`
/// when `pos` exceeds the cap.
fn sample_positions(
    pos: &[usize],
    nrow: usize,
    n_purity: NPurity,
    rng: &mut MersenneTwister,
) -> Result<Vec<usize>, PostError> {
    let n = resolve_n_purity(n_purity, nrow, pos.len())?;
    if pos.len() > n {
        Ok(rng::sample(rng, pos, n)?)
    } else {
        Ok(pos.to_vec())
    }
}

fn pos_checked(m: MatRef<'_>, pos: &[usize]) -> Result<Vec<usize>, PostError> {
    if pos.iter().any(|&i| i >= m.nrow() || i >= m.ncol()) {
        return Err(PostError::SubscriptOutOfBounds);
    }
    Ok(pos.to_vec())
}

/// `as.matrix(X[, pos])`. With one row, `X[, pos]` drops to a vector, which `as.matrix` turns
/// into a column.
fn columns(x: MatRef<'_>, pos: &[usize]) -> Result<Mat, PostError> {
    if pos.iter().any(|&j| j >= x.ncol()) {
        return Err(PostError::SubscriptOutOfBounds);
    }
    let mut data = Vec::with_capacity(x.nrow() * pos.len());
    for &j in pos {
        data.extend_from_slice(x.col(j));
    }
    let (r, c) = if x.nrow() == 1 {
        (pos.len(), 1)
    } else {
        (x.nrow(), pos.len())
    };
    Ok(Mat::from_vec(r, c, data).expect("n by |pos|"))
}

/// `as.matrix(X[, pos])` for a sparse `X`, shaped as [`columns`] shapes the dense one.
fn sparse_columns(x: &Csc<'_>, pos: &[usize]) -> Result<Mat, PostError> {
    if pos.iter().any(|&j| j >= x.ncol()) {
        return Err(PostError::SubscriptOutOfBounds);
    }
    let dense = x.dense_cols(pos);
    if x.nrow() == 1 {
        return Ok(Mat::from_vec(pos.len(), 1, dense.into_vec()).expect("|pos| by 1"));
    }
    Ok(dense)
}

/// `m[pos, pos]`.
fn block(m: MatRef<'_>, pos: &[usize]) -> Mat {
    let k = pos.len();
    let mut data = Vec::with_capacity(k * k);
    for &j in pos {
        for &i in pos {
            data.push(m.get(i, j));
        }
    }
    Mat::from_vec(k, k, data).expect("k by k")
}

#[cfg(all(test, oracle_profile, not(kani)))]
mod tests {
    use super::*;
    use crate::post::FitView;
    use crate::post::purity::get_purity;
    use crate::rmath::profile::Host as P;

    #[test]
    fn cov2cor_warns_once_through_prepared_and_direct_get_purity() {
        // Negative diagonal triggers R's "NaNs produced" warning on sqrt(diag).
        let cov = Mat::from_vec(2, 2, vec![-1.0, 0.2, 0.2, 1.0]).unwrap();
        let mut msgs = Messages::new();
        let prepared = PreparedCorr::prepare(CsCorr::Cov2cor(cov.as_ref()), false, &mut msgs)
            .expect("prepare");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].text, "NaNs produced");

        let mut rng = MersenneTwister::set_seed(1);
        let err = prepared.purity::<P>(&[0, 1], false, NPurity::Auto, &mut rng, &mut msgs);
        assert_eq!(err, Err(PostError::PurityNan));
        // Second warning is NOT emitted when reading a block from PreparedCorr.
        assert_eq!(msgs.len(), 1);

        // Direct `get_purity` on `CsCorr::Cov2cor` also emits the warning instead of dropping it.
        let mut direct_msgs = Messages::new();
        let err = get_purity::<P>(
            &[0, 1],
            CsCorr::Cov2cor(cov.as_ref()),
            false,
            NPurity::Auto,
            &mut rng,
            &mut direct_msgs,
        );
        assert_eq!(err, Err(PostError::PurityNan));
        assert_eq!(direct_msgs.len(), 1);
        assert_eq!(direct_msgs[0].text, "NaNs produced");
    }

    #[test]
    fn fit_view_validates_effect_shapes_and_slot_weights() {
        let a = Mat::zeros(2, 3);
        let b = Mat::zeros(1, 3);
        assert!(FitView::from_effects(a.as_ref(), b.as_ref(), a.as_ref()).is_err());
        let mut view = FitView::from_effects(a.as_ref(), a.as_ref(), a.as_ref()).unwrap();
        assert!(view.validate().is_ok());
        view.slot_weights = Some(&[0.5]);
        assert_eq!(
            view.validate(),
            Err(PostError::Shape(
                "slot_weights must have one entry per row of alpha"
            ))
        );
    }
}
