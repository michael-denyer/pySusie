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

    /// The rows that `get_purity` caps a set against with `n_purity`, for the sources that hold
    /// an `X`. The others are never subsampled.
    fn sample_rows(&self) -> Option<usize> {
        match self.source {
            CsCorr::X(x) => Some(x.nrow()),
            CsCorr::SparseX(x) => Some(x.nrow()),
            CsCorr::ZeroX { nrow, .. } => Some(nrow),
            CsCorr::Xcorr(_) | CsCorr::ScaledXtX(_) | CsCorr::Cov2cor(_) => None,
        }
    }

    /// Correlation submatrix among the variables in `pos` (for `get_cs_correlation` and
    /// [`Self::purity`]).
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
            // `prepare()` already emitted the whole-matrix `sqrt` warning on `Cov2cor`.
            CsCorr::Cov2cor(m) => Ok(safe_cov2cor(
                block(m, &pos_checked(m, pos)?).as_ref(),
                &mut Messages::new(),
            )),
            CsCorr::ZeroX { ncol, .. } => {
                cols_checked(ncol, pos)?;
                Ok(Mat::zeros(pos.len(), pos.len()))
            }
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
        let sampled;
        let pos = match self.sample_rows() {
            Some(nrow) => {
                sampled = sample_positions(pos, nrow, n_purity, rng)?;
                &sampled[..]
            }
            None => pos,
        };
        // A zero `X`'s block is all zeros, so only its upper triangle is formed.
        let mut value = if let CsCorr::ZeroX { ncol, .. } = self.source {
            cols_checked(ncol, pos)?;
            vec![0.0; pos.len() * pos.len().saturating_sub(1) / 2]
        } else {
            rfast::upper_tri(self.submatrix_cor::<P>(pos, msgs)?.as_ref())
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

/// The bounds check of `X[, pos]` on an `X` of `ncol` columns.
fn cols_checked(ncol: usize, pos: &[usize]) -> Result<(), PostError> {
    if pos.iter().any(|&j| j >= ncol) {
        return Err(PostError::SubscriptOutOfBounds);
    }
    Ok(())
}

/// `as.matrix(X[, pos])`. With one row, `X[, pos]` drops to a vector, which `as.matrix` turns
/// into a column.
fn columns(x: MatRef<'_>, pos: &[usize]) -> Result<Mat, PostError> {
    cols_checked(x.ncol(), pos)?;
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
    cols_checked(x.ncol(), pos)?;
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
    use crate::rmath::profile::Binary64;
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

    /// One `purity` call as a line: its value bits or error, its messages, and the next draw of
    /// the generator, so a change in draws, warnings or errors shows as a changed line. It runs
    /// under `Binary64`, which every host has, so the recorded bits hold on each of them.
    fn observe(
        corr: CsCorr<'_>,
        check_symmetric: bool,
        pos: &[usize],
        squared: bool,
        n_purity: NPurity,
    ) -> String {
        let mut msgs = Messages::new();
        let prepared = PreparedCorr::prepare(corr, check_symmetric, &mut msgs).expect("prepare");
        let mut rng = MersenneTwister::set_seed(7);
        let out = match prepared.purity::<Binary64>(pos, squared, n_purity, &mut rng, &mut msgs) {
            Ok(v) => format!("{:x?}", v.map(f64::to_bits)),
            Err(e) => format!("{e:?}"),
        };
        let msgs: Vec<_> = msgs
            .iter()
            .map(|m| format!("{:?} {}", m.class, m.text))
            .collect();
        format!("{out} {msgs:?} next={:x}", rng.unif_rand().to_bits())
    }

    #[test]
    fn purity_keeps_values_draws_and_errors_for_every_source() {
        let (n, p) = (5, 6);
        let x_data: Vec<f64> = (0..n * p)
            .map(|i| ((i * 7 + 3) % 11) as f64 - 4.5 + (i % 3) as f64 * 0.25)
            .collect();
        let x = Mat::from_vec(n, p, x_data.clone()).unwrap();
        // Column 3 is constant, so `safe_cor` takes its hand-scaled path.
        let mut const_data = x_data;
        const_data[3 * n..4 * n].fill(2.0);
        let x_const = Mat::from_vec(n, p, const_data.clone()).unwrap();
        const_data[2 * n + 1] = f64::NAN;
        let x_na = Mat::from_vec(n, p, const_data).unwrap();
        let dense_csc = |m: &Mat| {
            let n = m.nrow();
            let colptr: Vec<usize> = (0..=p).map(|j| j * n).collect();
            let rowind: Vec<i32> = (0..p).flat_map(|_| 0..n as i32).collect();
            Csc::new(n, p, colptr, rowind, m.data().to_vec()).unwrap()
        };
        let sx_const = dense_csc(&x_const);
        let sx_na = dense_csc(&x_na);
        let xtx = {
            let mut v = vec![0.0; p * p];
            for i in 0..p {
                for j in 0..p {
                    for r in 0..n {
                        v[j * p + i] += x.col(i)[r] * x.col(j)[r];
                    }
                }
            }
            Mat::from_vec(p, p, v).unwrap()
        };
        let xcorr = safe_cov2cor(xtx.as_ref(), &mut Messages::new());
        let mut xcorr_nan = xcorr.clone();
        xcorr_nan.col_mut(3)[2] = f64::NAN;
        xcorr_nan.col_mut(2)[3] = f64::NAN;
        let mut neg = xtx.clone();
        neg.col_mut(3)[3] *= -1.0;

        let sources: [(&str, CsCorr<'_>, CsCorr<'_>); 6] = [
            ("X", CsCorr::X(x_const.as_ref()), CsCorr::X(x_na.as_ref())),
            (
                "SparseX",
                CsCorr::SparseX(&sx_const),
                CsCorr::SparseX(&sx_na),
            ),
            (
                "ZeroX",
                CsCorr::ZeroX { nrow: n, ncol: p },
                CsCorr::ZeroX { nrow: n, ncol: p },
            ),
            (
                "Xcorr",
                CsCorr::Xcorr(xcorr.as_ref()),
                CsCorr::Xcorr(xcorr_nan.as_ref()),
            ),
            (
                "ScaledXtX",
                CsCorr::ScaledXtX(xtx.as_ref()),
                CsCorr::ScaledXtX(neg.as_ref()),
            ),
            (
                "Cov2cor",
                CsCorr::Cov2cor(xtx.as_ref()),
                CsCorr::Cov2cor(neg.as_ref()),
            ),
        ];
        let pos = [0, 2, 3, 5];
        let mut got = Vec::new();
        for (name, good, bad) in sources {
            let cases = [
                ("all", good, &pos[..], false, NPurity::Auto),
                ("all squared", good, &pos[..], true, NPurity::Value(0.0)),
                ("subsample", good, &pos[..], false, NPurity::Value(2.5)),
                (
                    "subsample squared",
                    good,
                    &pos[..],
                    true,
                    NPurity::Value(3.0),
                ),
                (
                    "NaN n_purity",
                    good,
                    &pos[..],
                    false,
                    NPurity::Value(f64::NAN),
                ),
                ("out of bounds", good, &[0, 2, 9][..], false, NPurity::Auto),
                (
                    "out of bounds subsample",
                    good,
                    &[0, 9, 2, 3][..],
                    false,
                    NPurity::Value(2.0),
                ),
                (
                    "NaN n_purity out of bounds",
                    good,
                    &[0, 9, 2][..],
                    false,
                    NPurity::Value(f64::NAN),
                ),
                (
                    "one variable",
                    good,
                    &[9][..],
                    false,
                    NPurity::Value(f64::NAN),
                ),
                ("bad data", bad, &pos[..], false, NPurity::Auto),
                (
                    "bad data subsample",
                    bad,
                    &pos[..],
                    false,
                    NPurity::Value(3.0),
                ),
            ];
            for (case, corr, pos, squared, n_purity) in cases {
                got.push(format!(
                    "{name} {case}: {}",
                    observe(corr, false, pos, squared, n_purity)
                ));
            }
        }
        // Without a constant column, `safe_cor` takes `Rfast::cora`.
        let sx = dense_csc(&x);
        for (name, corr) in [
            ("X", CsCorr::X(x.as_ref())),
            ("SparseX", CsCorr::SparseX(&sx)),
        ] {
            for (case, n_purity) in [
                ("cora", NPurity::Auto),
                ("cora subsample", NPurity::Value(3.0)),
            ] {
                got.push(format!(
                    "{name} {case}: {}",
                    observe(corr, false, &pos, false, n_purity)
                ));
            }
        }
        // An asymmetric `Xcorr` that `prepare` repairs, so purity must read the repaired copy.
        let mut asym = xcorr.clone();
        asym.col_mut(3)[0] += 0.25;
        for (case, check) in [
            ("asymmetric unchecked", false),
            ("asymmetric repaired", true),
        ] {
            let line = observe(
                CsCorr::Xcorr(asym.as_ref()),
                check,
                &pos,
                false,
                NPurity::Auto,
            );
            got.push(format!("Xcorr {case}: {line}"));
        }
        // One row: R's block is 1 by 1, so its upper triangle is empty.
        let row = Mat::from_vec(1, p, (0..p).map(|j| j as f64).collect()).unwrap();
        let sparse_row = dense_csc(&row);
        for (name, corr) in [
            ("X", CsCorr::X(row.as_ref())),
            ("SparseX", CsCorr::SparseX(&sparse_row)),
        ] {
            for (case, n_purity) in [
                ("one row", NPurity::Auto),
                ("one row subsample", NPurity::Value(2.0)),
            ] {
                got.push(format!(
                    "{name} {case}: {}",
                    observe(corr, false, &pos, false, n_purity)
                ));
            }
        }
        let got = got.join("\n");
        assert_eq!(got, EXPECTED_PURITY.trim());
    }

    /// Recorded from the per-source `purity` this test was written against.
    const EXPECTED_PURITY: &str = "
X all: [0, 3fd7515ef4b926a5, 3fd1ecfef415be73] [] next=3fefa5251ca00000
X all squared: [0, 3fd228b84285ce61, 3fc4155437ad4a65] [] next=3fefa5251ca00000
X subsample: [0, 0, 0] [] next=3fbd9e5ea0000000
X subsample squared: [0, 3fbac71af4e70ddc, 0] [] next=3fb1db0ca6000000
X NaN n_purity: NPurity [] next=3fefa5251ca00000
X out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
X out of bounds subsample: SubscriptOutOfBounds [] next=3fbd9e5ea0000000
X NaN n_purity out of bounds: NPurity [] next=3fefa5251ca00000
X one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
X bad data: PurityNan [] next=3fefa5251ca00000
X bad data subsample: PurityNan [] next=3fb1db0ca6000000
SparseX all: [0, 3fd7515ef4b926a5, 3fd1ecfef415be73] [] next=3fefa5251ca00000
SparseX all squared: [0, 3fd228b84285ce61, 3fc4155437ad4a65] [] next=3fefa5251ca00000
SparseX subsample: [0, 0, 0] [] next=3fbd9e5ea0000000
SparseX subsample squared: [0, 3fbac71af4e70ddc, 0] [] next=3fb1db0ca6000000
SparseX NaN n_purity: NPurity [] next=3fefa5251ca00000
SparseX out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
SparseX out of bounds subsample: SubscriptOutOfBounds [] next=3fbd9e5ea0000000
SparseX NaN n_purity out of bounds: NPurity [] next=3fefa5251ca00000
SparseX one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
SparseX bad data: PurityNan [] next=3fefa5251ca00000
SparseX bad data subsample: PurityNan [] next=3fb1db0ca6000000
ZeroX all: [0, 0, 0] [] next=3fefa5251ca00000
ZeroX all squared: [0, 0, 0] [] next=3fefa5251ca00000
ZeroX subsample: [0, 0, 0] [] next=3fbd9e5ea0000000
ZeroX subsample squared: [0, 0, 0] [] next=3fb1db0ca6000000
ZeroX NaN n_purity: NPurity [] next=3fefa5251ca00000
ZeroX out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
ZeroX out of bounds subsample: SubscriptOutOfBounds [] next=3fbd9e5ea0000000
ZeroX NaN n_purity out of bounds: NPurity [] next=3fefa5251ca00000
ZeroX one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
ZeroX bad data: [0, 0, 0] [] next=3fefa5251ca00000
ZeroX bad data subsample: [0, 0, 0] [] next=3fb1db0ca6000000
Xcorr all: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Xcorr all squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
Xcorr subsample: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Xcorr subsample squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
Xcorr NaN n_purity: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Xcorr out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
Xcorr out of bounds subsample: SubscriptOutOfBounds [] next=3fefa5251ca00000
Xcorr NaN n_purity out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
Xcorr one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
Xcorr bad data: PurityNan [] next=3fefa5251ca00000
Xcorr bad data subsample: PurityNan [] next=3fefa5251ca00000
ScaledXtX all: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
ScaledXtX all squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
ScaledXtX subsample: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
ScaledXtX subsample squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
ScaledXtX NaN n_purity: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
ScaledXtX out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
ScaledXtX out of bounds subsample: SubscriptOutOfBounds [] next=3fefa5251ca00000
ScaledXtX NaN n_purity out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
ScaledXtX one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
ScaledXtX bad data: PurityNan [\"Warning NaNs produced\"] next=3fefa5251ca00000
ScaledXtX bad data subsample: PurityNan [\"Warning NaNs produced\"] next=3fefa5251ca00000
Cov2cor all: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Cov2cor all squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
Cov2cor subsample: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Cov2cor subsample squared: [3f59f6e9cad54cf1, 3fcf4b4952425161, 3fc27bd91b5e26fb] [] next=3fefa5251ca00000
Cov2cor NaN n_purity: [3fa461d4a562593e, 3fd9dfb22af3e219, 3fd837052c4a102f] [] next=3fefa5251ca00000
Cov2cor out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
Cov2cor out of bounds subsample: SubscriptOutOfBounds [] next=3fefa5251ca00000
Cov2cor NaN n_purity out of bounds: SubscriptOutOfBounds [] next=3fefa5251ca00000
Cov2cor one variable: [3ff0000000000000, 3ff0000000000000, 3ff0000000000000] [] next=3fefa5251ca00000
Cov2cor bad data: PurityNan [\"Warning NaNs produced\"] next=3fefa5251ca00000
Cov2cor bad data subsample: PurityNan [\"Warning NaNs produced\"] next=3fefa5251ca00000
X cora: [3fc51c900e3151c6, 3fe2e2f3771f7e53, 3fe30b39f48296cb] [] next=3fefa5251ca00000
X cora subsample: [3fc51c900e3151c6, 3fdce90ff30bac05, 3fe1ecfef415be74] [] next=3fb1db0ca6000000
SparseX cora: [3fc51c900e3151c6, 3fe2e2f3771f7e53, 3fe30b39f48296cb] [] next=3fefa5251ca00000
SparseX cora subsample: [3fc51c900e3151c6, 3fdce90ff30bac05, 3fe1ecfef415be74] [] next=3fb1db0ca6000000
Xcorr asymmetric unchecked: [3fa461d4a562593e, 3fd735078049376f, 3fd48973b54a5d83] [] next=3fefa5251ca00000
Xcorr asymmetric repaired: [3fa461d4a562593e, 3fd88a5cd59e8cc4, 3fd48973b54a5d83] [\"Message WARNING: Xcorr is not symmetric; using (Xcorr + t(Xcorr))/2.\\n\"] next=3fefa5251ca00000
X one row: PurityNan [\"Warning no non-missing arguments to min; returning Inf\"] next=3fefa5251ca00000
X one row subsample: PurityNan [\"Warning no non-missing arguments to min; returning Inf\"] next=3fbd9e5ea0000000
SparseX one row: PurityNan [\"Warning no non-missing arguments to min; returning Inf\"] next=3fefa5251ca00000
SparseX one row subsample: PurityNan [\"Warning no non-missing arguments to min; returning Inf\"] next=3fbd9e5ea0000000
";

    #[test]
    fn zero_x_refuses_positions_past_its_columns_as_an_all_zero_x_does() {
        let (n, p) = (5, 6);
        let zero = Mat::zeros(n, p);
        let zero_x = CsCorr::ZeroX { nrow: n, ncol: p };
        let x = CsCorr::X(zero.as_ref());
        let cases: [(&[usize], NPurity); 4] = [
            (&[0, 2, 3, 5], NPurity::Auto),
            (&[0, 2, 6], NPurity::Auto),
            (&[0, 9, 2, 3], NPurity::Value(2.0)),
            (&[9, 0, 2, 3], NPurity::Value(3.0)),
        ];
        for (pos, n_purity) in cases {
            assert_eq!(
                observe(zero_x, false, pos, false, n_purity),
                observe(x, false, pos, false, n_purity),
                "pos {pos:?}, n_purity {n_purity:?}"
            );
        }
        let mut msgs = Messages::new();
        let prepared = PreparedCorr::prepare(zero_x, false, &mut msgs).unwrap();
        assert_eq!(
            prepared.submatrix_cor::<Binary64>(&[0, 6], &mut msgs),
            Err(PostError::SubscriptOutOfBounds)
        );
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
