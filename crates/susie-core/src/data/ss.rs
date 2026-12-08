//! The sufficient-statistics constructor: what `susie_ss(XtX, Xty, yty, n, ...)` builds before
//! IBSS, and the core that `susie_rss` shares.
//!
//! Derived from: susieR 2.0.0 R/susie_constructors.R:406 (`sufficient_stats_constructor`),
//! R/susie_utils.R:108 (`symmetrize_warned`), :116 (`replace_na_zero_warned`) and :202
//! (`is_symmetric_matrix`, which calls `Rfast::is.symmetric` on a dense matrix), and
//! R/sufficient_stats_methods.R:13 (`configure_data.ss`, the identity for milestone 1).
//!
//! `Rfast::is.symmetric` (Rfast 2.1.5.2, `is_symmetric` in inst/include/Rfast/matrix.hpp) never
//! checks the shape: for `0 <= j < i < ncol` it compares the entries at offsets `j + nrow * i`
//! and `i + nrow * j` of the column-major data with `!=`. On a square matrix that reads mirrored
//! entries and skips the diagonal, so NaN is never symmetric and `0` matches `-0`. On a tall
//! matrix it reads the top square block, and on a wide one it reads entries aliased across
//! columns, past the end of the data when `ncol > nrow + 1`. The oracle confirms the tall and wide
//! readings. Where R then stops, the port stops with it; where R goes on with a non-square `XtX`,
//! or Rfast reads past the end, the port returns [`Error::Invalid`].
//!
//! R keeps several p by p copies of `XtX` (`rbind`, `cbind`, `(1 / csd) * XtX`, `t()`, `/ csd`).
//! This port keeps at most one: the caller's matrix is borrowed until a step changes it, and then
//! copied once, at its final size when a null column will be added. Every later step works in
//! place on that copy.

use std::borrow::Cow;

use super::Constructed;
use super::messages::{self, Error, Message, na_condition, stop};
use super::params::{
    ColMeansInput, CommonOptions, Convergence, ModelInit, Params, ParamsInput, RssParams,
    SsOptions, Supported, Unmappable, default_l,
};
use super::robj::{Dimnames, Matrix, RNum, RNumeric, SampleSize, Vector, pad_both_dimnames};
use super::weights::{may_add_null, normalize_null_weight, normalize_prior_weights};
use crate::rmath::NA_REAL;
use crate::rmath::lapack::eigen_symmetric;
use crate::rmath::mat::MatRef;
use crate::rmath::ops::{col_sums_sq, low_eigen_projection_fraction};
use crate::rmath::profile::OracleProfile;
use crate::rmath::rfast;

/// `X_colmeans` in the data object: R's logical `NA` repeated p times, or doubles. Adding the
/// null column turns the logical `NA`s into double `NA`s.
#[derive(Clone, Debug, PartialEq)]
pub enum ColMeans {
    Na(usize),
    Values(Vector<'static>),
}

/// The predictor matrix of an `ss` data object: R stores one of `XtX` and `X`, and NULL for the
/// other.
#[derive(Clone, Debug, PartialEq)]
pub enum Predictor<'a> {
    /// `XtX`, p by p.
    XtX(Matrix<'a>),
    /// The low-rank factor `X`, B by p, whose crossproduct stands for `XtX`.
    X(Matrix<'a>),
}

impl<'a> Predictor<'a> {
    /// The stored matrix, R's `pm`.
    pub fn matrix(&self) -> &Matrix<'a> {
        match self {
            Predictor::XtX(m) | Predictor::X(m) => m,
        }
    }
}

/// The `data` object of class `ss`.
#[derive(Clone, Debug, PartialEq)]
pub struct SsData<'a> {
    pub predictor: Predictor<'a>,
    /// `attr(pm, "d")`: the diagonal of the final `XtX`, or `colSums(X^2)`.
    pub d: Vector<'static>,
    /// `attr(pm, "scaled:scale")`.
    pub scale: Vector<'static>,
    pub xty: Vector<'static>,
    pub yty: f64,
    pub n: RNum,
    pub p: RNum,
    pub x_colmeans: ColMeans,
    /// `None` is R's logical `NA`.
    pub y_mean: Option<f64>,
}

impl SsData<'_> {
    pub fn into_owned(self) -> SsData<'static> {
        SsData {
            predictor: match self.predictor {
                Predictor::XtX(m) => Predictor::XtX(m.into_owned()),
                Predictor::X(m) => Predictor::X(m.into_owned()),
            },
            ..self
        }
    }
}

/// What the core needs beyond the statistics, resolved by the entry point.
pub(crate) struct CoreOptions<'o> {
    pub common: &'o CommonOptions,
    pub l: f64,
    pub scaled_prior_variance: RNumeric<Vec<f64>>,
    /// Prior weights to use (`common.prior_weights`, or the MAF-subset weights from `susie_rss`).
    pub prior_weights: Option<Vector<'static>>,
    pub max_iter: Option<f64>,
    pub x_colmeans: ColMeansInput,
    pub y_mean: Option<f64>,
    pub check_prior: bool,
    /// The caller's `resolve_model_init()`.
    pub model_init: Option<ModelInit>,
    /// `maf` and `maf_thresh`, which only the `XtX` path of `susie_ss` reads.
    pub maf: Option<(&'o [f64], f64)>,
    /// `r_tol` when `check_input` is set, which only the `XtX` path reads.
    pub check_input: Option<f64>,
    /// `convergence_method`, which `susie_rss` sets to `"pip"` under `R_finite` or `R_mismatch`.
    pub convergence_method: Convergence,
    /// The fields `summary_stats_constructor` appends for `susie_rss`, `None` for `susie_ss`.
    pub rss: Option<RssParams>,
    /// The support check's result for the call's options. `common` is those options, or for
    /// `susie_rss` with a `maf` filter a copy with the prior weights filtered.
    pub supported: Supported,
}

/// `which(maf > maf_thresh)`, 0-based. A missing frequency is not kept.
pub(crate) fn maf_keep(maf: &[f64], thresh: f64) -> Vec<usize> {
    (0..maf.len()).filter(|&i| maf[i] > thresh).collect()
}

/// The refusal of a `maf` filter that keeps fewer variables than the port can go on with. R goes
/// on with a 0 by 0 matrix, or with the scalar that `M[id, id]` drops to, and fails later.
pub(crate) fn maf_keeps_too_few(kept: usize) -> Error {
    Error::Invalid(format!("the maf filter keeps {kept} variables"))
}

/// The refusal of a `maf` filter with an index past `extent`, where R's `M[id, id]` or `M[, id]`
/// stops with a `subscriptOutOfBoundsError` of the same text (checked on the oracle for a
/// `susie_rss` whose `R` lacks its last column).
pub(crate) fn check_subscripts(id: &[usize], extent: usize) -> Result<(), Error> {
    if id.iter().any(|&i| i >= extent) {
        return Err(Error::Invalid("subscript out of bounds".to_string()));
    }
    Ok(())
}

/// `prior_weights[id]` for the `maf` filter. R reads NA past the end of a short
/// `prior_weights` and fails later; the port refuses it here.
pub(crate) fn subset_prior_weights(
    weights: Option<&Vector<'_>>,
    id: &[usize],
) -> Result<Option<Vector<'static>>, Error> {
    match weights {
        Some(w) if id.iter().any(|&i| i >= w.len()) => Err(Error::Invalid(
            "prior_weights is shorter than maf".to_string(),
        )),
        _ => Ok(weights.map(|w| w.subset(id))),
    }
}

/// `is_symmetric_matrix(x)`. For a numeric matrix that is `Rfast::is.symmetric(x)`, in Rfast's
/// loop order, and `None` when that loop reads past the end of a wide matrix before it finds a
/// differing pair, where R's result is undefined. For a logical matrix or one of strings it is
/// base `isSymmetric(x)`, which needs a square matrix and takes two missing values as equal.
pub fn is_symmetric(x: &Matrix<'_>) -> Option<bool> {
    if !x.storage().is_numeric() {
        let (nrow, p, a) = (x.nrow(), x.ncol(), x.data());
        let equal = |u: f64, l: f64| u == l || (u.is_nan() && l.is_nan());
        return Some(
            nrow == p && (1..p).all(|i| (0..i).all(|j| equal(a[j + nrow * i], a[i + nrow * j]))),
        );
    }
    rfast::is_symmetric(x.view())
}

/// Whether every mirrored pair of a square matrix holds the same bits. `is_symmetric` is weaker:
/// it takes `0` and `-0` as equal.
pub(crate) fn bitwise_symmetric(m: MatRef<'_>) -> bool {
    let p = m.ncol();
    m.nrow() == p && (1..p).all(|j| (0..j).all(|i| m.get(i, j).to_bits() == m.get(j, i).to_bits()))
}

/// The refusal of a non-square `XtX` that R does not stop on: R builds a data object around it
/// that no later step can use.
fn not_square(nrow: usize, ncol: usize) -> Error {
    Error::Invalid(format!(
        "XtX is {nrow} by {ncol}; R does not stop on it, and the port needs it square"
    ))
}

/// The capacity a working copy of a p by p matrix needs: room for the null column when one may
/// be added, so padding never reallocates.
pub(crate) fn working_capacity(p: usize, null_weight: f64) -> usize {
    if may_add_null(null_weight) {
        (p + 1) * (p + 1)
    } else {
        p * p
    }
}

/// `(M + t(M)) / 2` for a square matrix: entry `(i, j)` is `(M[i, j] + M[j, i]) / 2`, operands
/// in R's order, and the diagonal `(d + d) / 2`, which overflows as R's does. An owned matrix is
/// updated in place; a borrowed one is copied once, into a buffer of the given capacity.
pub(crate) fn symmetrized(m: Cow<'_, [f64]>, p: usize, capacity: usize) -> Vec<f64> {
    let mut v = match m {
        Cow::Owned(v) => v,
        Cow::Borrowed(b) => {
            let mut v = Vec::with_capacity(capacity.max(b.len()));
            v.extend_from_slice(b);
            v
        }
    };
    for j in 0..p {
        for i in 0..j {
            let (a, b) = (v[i + j * p], v[j + i * p]);
            v[i + j * p] = (a + b) / 2.0;
            v[j + i * p] = (b + a) / 2.0;
        }
        let d = v[j + j * p];
        v[j + j * p] = (d + d) / 2.0;
    }
    v
}

/// `cbind(rbind(M, 0), 0)` in place: column j moves from `j * p` to `j * (p + 1)`, last column
/// first, so no source is overwritten before it is read.
pub(crate) fn pad_null_in_place(buf: &mut Vec<f64>, p: usize) {
    buf.resize((p + 1) * (p + 1), 0.0);
    for j in (0..p).rev() {
        buf.copy_within(j * p..(j + 1) * p, j * (p + 1));
        buf[j * (p + 1) + p] = 0.0;
    }
}

/// `t((1 / csd) * M) / csd` in place: element `(i, j)` becomes `(1 / csd[j]) * M[j, i] / csd[i]`.
/// Mirrored pairs are read before either is written, so the result matches R's even when
/// `M[i, j]` and `M[j, i]` differ, as `0` and `-0` may in a matrix R calls symmetric.
fn standardize_in_place(m: &mut [f64], p: usize, csd: &[f64]) {
    let inv: Vec<f64> = csd.iter().map(|&s| 1.0 / s).collect();
    for j in 0..p {
        for i in 0..j {
            let (a, b) = (m[i + j * p], m[j + i * p]);
            m[i + j * p] = (inv[j] * b) / csd[i];
            m[j + i * p] = (inv[i] * a) / csd[j];
        }
        let d = m[j + j * p];
        m[j + j * p] = (inv[j] * d) / csd[j];
    }
}

fn diag(m: &[f64], p: usize) -> Vec<f64> {
    (0..p).map(|j| m[j + j * p]).collect()
}

/// The Xty checks both paths share: an infinite value stops, missing ones become 0.
fn clean_xty(xty: Vector<'_>, log: &mut Vec<Message>) -> Result<Vector<'static>, Error> {
    if xty.data.iter().any(|v| v.is_infinite()) {
        return Err(stop(messages::XTY_INFINITE));
    }
    let mut xty = xty.into_owned();
    if xty.data.iter().any(|v| v.is_nan()) {
        log.push(messages::na_replaced_warning("Xty"));
        let replaced: Vec<f64> = xty
            .data
            .iter()
            .map(|&v| if v.is_nan() { 0.0 } else { v })
            .collect();
        xty.data = Cow::Owned(replaced);
    }
    Ok(xty)
}

/// `X_colmeans` after a null column is added: recycled to `p`, then 0 for the null column.
fn pad_colmeans(x_colmeans: ColMeansInput, p: usize) -> Result<ColMeansInput, Error> {
    let cm = match x_colmeans {
        ColMeansInput::Na => Vector::new(vec![NA_REAL; p]),
        ColMeansInput::Values(v) if v.len() == 1 => v.repeated(p),
        ColMeansInput::Values(v) if v.len() == p => v,
        ColMeansInput::Values(_) => return Err(stop(messages::COLMEANS_LENGTH_NULL)),
    };
    Ok(ColMeansInput::Values(cm.push_zero()))
}

/// `sqrt(d / (n - 1))` with zeros replaced by 1, the `csd` of both standardizations.
fn column_scale(d: &[f64], nv: f64, log: &mut Vec<Message>) -> Vec<f64> {
    let d: Vec<f64> = d.iter().map(|&v| v / (nv - 1.0)).collect();
    messages::warn_sqrt(d.iter().copied(), log);
    d.iter()
        .map(|&v| {
            let s = v.sqrt();
            if s == 0.0 { 1.0 } else { s }
        })
        .collect()
}

/// Scales `xty` by `csd` and returns the named `scale` vector, shared by `prepare_xtx` and
/// `prepare_x`.
fn scale_xty(
    xty: Vector<'static>,
    csd: Vec<f64>,
    csd_names: Option<Vec<String>>,
) -> (Vector<'static>, Vector<'static>) {
    let scaled: Vec<f64> = xty.data.iter().zip(&csd).map(|(&v, &s)| v / s).collect();
    let xty = Vector {
        data: Cow::Owned(scaled),
        names: xty.names.or_else(|| csd_names.clone()),
    };
    let scale = Vector {
        data: Cow::Owned(csd),
        names: csd_names,
    };
    (xty, scale)
}

/// The predictor after the null column and the standardization, with its attributes.
struct Prepared<'a> {
    predictor: Predictor<'a>,
    d: Vector<'static>,
    scale: Vector<'static>,
    xty: Vector<'static>,
    x_colmeans: ColMeansInput,
    p: usize,
    p_r: RNum,
    prior_weights: Vector<'static>,
    null_weight: Option<f64>,
}

/// The `check_input` block of `sufficient_stats_constructor`: `check_semi_pd(XtX, r_tol)`
/// stops on a negative eigenvalue at or beyond `r_tol`, and `check_projection` warns when `Xty`
/// has weight outside the span of the eigenvectors above `.Machine$double.eps`.
fn check_input<P: OracleProfile>(
    xtx: MatRef<'_>,
    xty: &[f64],
    r_tol: f64,
    log: &mut Vec<Message>,
) -> Result<(), Error> {
    let eigen = eigen_symmetric(xtx).map_err(stop)?;
    if r_tol.is_nan() {
        return Err(na_condition());
    }
    if eigen.values.iter().any(|&v| v < 0.0 && v.abs() >= r_tol) {
        return Err(stop("XtX is not a positive semidefinite matrix."));
    }
    let proj = low_eigen_projection_fraction::<P>(
        &eigen.values,
        eigen.vectors.as_ref(),
        xty,
        f64::EPSILON,
        0.0,
    );
    if proj.evaluable {
        if proj.fraction.is_nan() {
            return Err(na_condition());
        }
        if proj.fraction > f64::EPSILON {
            log.push(Message::warning(
                "Xty does not lie in the space of the non-zero eigenvectors of XtX.",
            ));
        }
    }
    Ok(())
}

/// `standardize`, which unmappable effects force with a hint, just before the standardization.
fn standardizes(c: &CommonOptions, log: &mut Vec<Message>) -> bool {
    if c.unmappable_effects != Unmappable::None && !c.standardize {
        log.push(Message::hint(messages::UNMAPPABLE_SCALES));
        return true;
    }
    c.standardize
}

/// The `XtX` path of `sufficient_stats_constructor`, up to the standardized `XtX`.
fn prepare_xtx<'a, P: OracleProfile>(
    xtx: Matrix<'a>,
    mut xty: Vector<'_>,
    nv: f64,
    opts: &CoreOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<Prepared<'a>, Error> {
    let c = opts.common;
    if xtx.ncol() != xty.len() {
        return Err(stop(messages::xtx_dimension(
            xtx.nrow(),
            xtx.ncol(),
            xty.len(),
        )));
    }

    let (mut nrow, mut ncol, mut data, mut dimnames) = {
        let symmetric = is_symmetric(&xtx).ok_or_else(|| not_square(xtx.nrow(), xtx.ncol()))?;
        let (nrow, ncol, data, dimnames) = xtx.into_parts();
        if symmetric {
            if nrow != ncol {
                return Err(not_square(nrow, ncol));
            }
            (nrow, ncol, data, dimnames)
        } else {
            log.push(messages::not_symmetric_warning("XtX"));
            if nrow != ncol {
                return Err(stop(messages::NON_CONFORMABLE));
            }
            let cap = working_capacity(ncol, c.null_weight);
            (
                nrow,
                ncol,
                Cow::Owned(symmetrized(data, ncol, cap)),
                dimnames,
            )
        }
    };
    let mut prior_weights = opts.prior_weights.clone();
    if let Some((maf, thresh)) = opts.maf {
        if maf.len() != xty.len() {
            return Err(stop(messages::maf_length_ss(xty.len())));
        }
        let id = maf_keep(maf, thresh);
        if id.len() < 2 {
            return Err(maf_keeps_too_few(id.len()));
        }
        check_subscripts(&id, nrow.min(ncol))?;
        let cap = working_capacity(id.len(), c.null_weight);
        let kept = Matrix::from_parts(nrow, ncol, data, dimnames).subset_square(&id, cap);
        (nrow, ncol, data, dimnames) = kept.into_parts();
        xty = xty.subset(&id);
        prior_weights = subset_prior_weights(prior_weights.as_ref(), &id)?;
    }
    if data.iter().any(|v| v.is_nan()) {
        return Err(stop(messages::XTX_HAS_NA));
    }
    if let Some(r_tol) = opts.check_input {
        check_input::<P>(
            MatRef::new(nrow, ncol, &data).expect("the XtX shape"),
            &xty.data,
            r_tol,
            log,
        )?;
    }
    let mut xty = clean_xty(xty, log)?;

    let mut p = ncol;
    let mut p_r = RNum::from_count(p)?;
    let nw = normalize_null_weight(c.null_weight, prior_weights, p)?;
    let mut x_colmeans = opts.x_colmeans.clone();
    if nw.add_null() {
        let mut buf = match data {
            Cow::Owned(v) => v,
            Cow::Borrowed(b) => {
                let mut v = Vec::with_capacity((p + 1) * (p + 1));
                v.extend_from_slice(b);
                v
            }
        };
        pad_null_in_place(&mut buf, p);
        data = Cow::Owned(buf);
        dimnames = pad_both_dimnames(dimnames.as_ref());
        xty = xty.push_zero();
        x_colmeans = pad_colmeans(x_colmeans, p)?;
        p += 1;
        nrow += 1;
        p_r = RNum::Dbl(p as f64);
    }
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights.clone(), p)?;

    let (scale, final_dimnames) = if standardizes(c, log) {
        let csd = column_scale(&diag(&data, p), nv, log);
        let csd_names = dimnames.as_ref().and_then(Dimnames::diag_names);
        // With every csd exactly 1, t((1 / csd) * XtX) / csd is t(XtX), which holds XtX's bits
        // when XtX is bitwise symmetric. Nothing is written then, so a borrowed XtX, such as the
        // R of susie_rss() without n, is not copied.
        let unchanged = csd.iter().all(|&s| s == 1.0)
            && bitwise_symmetric(MatRef::new(p, p, &data).expect("XtX is p by p"));
        if !unchanged {
            standardize_in_place(data.to_mut(), p, &csd);
        }
        let (scaled_xty, scale) = scale_xty(xty, csd, csd_names);
        xty = scaled_xty;
        (scale, dimnames.as_ref().map(Dimnames::transposed))
    } else {
        (Vector::new(vec![1.0; p]), dimnames)
    };
    let d = Vector {
        data: Cow::Owned(diag(&data, p)),
        names: final_dimnames.as_ref().and_then(Dimnames::diag_names),
    };
    Ok(Prepared {
        predictor: Predictor::XtX(Matrix::from_parts(nrow, p, data, final_dimnames)),
        d,
        scale,
        xty,
        x_colmeans,
        p,
        p_r,
        prior_weights,
        null_weight: nw.null_weight,
    })
}

/// The low-rank `X` path of `sufficient_stats_constructor`, up to the standardized `X`.
fn prepare_x<'a, P: OracleProfile>(
    mut x: Matrix<'a>,
    xty: Vector<'_>,
    nv: f64,
    opts: &CoreOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<Prepared<'a>, Error> {
    let c = opts.common;
    if x.ncol() != xty.len() {
        return Err(stop(messages::x_columns_xty(x.ncol(), xty.len())));
    }
    let mut xty = clean_xty(xty, log)?;

    let mut p = x.ncol();
    let mut p_r = RNum::from_count(p)?;
    let nw = normalize_null_weight(c.null_weight, opts.prior_weights.clone(), p)?;
    let mut x_colmeans = opts.x_colmeans.clone();
    if nw.add_null() {
        x = x.cbind_zero();
        xty = xty.push_zero();
        x_colmeans = pad_colmeans(x_colmeans, p)?;
        p += 1;
        p_r = RNum::Dbl(p as f64);
    }
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights.clone(), p)?;

    let colnames = x.colnames().cloned();
    let scale = if standardizes(c, log) {
        let csd = column_scale(&col_sums_sq::<P>(x.view(), false), nv, log);
        let (nrow, ncol, mut data, dimnames) = x.into_parts();
        // t(t(X) / csd)
        for (column, &s) in data.to_mut().chunks_exact_mut(nrow.max(1)).zip(&csd) {
            for v in column {
                *v /= s;
            }
        }
        x = Matrix::from_parts(nrow, ncol, data, dimnames);
        let (scaled_xty, scale) = scale_xty(xty, csd, colnames.clone());
        xty = scaled_xty;
        scale
    } else {
        Vector::new(vec![1.0; p])
    };
    let d = Vector {
        data: Cow::Owned(col_sums_sq::<P>(x.view(), false)),
        names: colnames,
    };
    // colnames(X) <- names(Xty)
    let rows = x.dimnames.take().and_then(|d| d.rows);
    x.dimnames = (rows.is_some() || xty.names.is_some()).then(|| Dimnames {
        rows,
        cols: xty.names.clone(),
    });
    Ok(Prepared {
        predictor: Predictor::X(x),
        d,
        scale,
        xty,
        x_colmeans,
        p,
        p_r,
        prior_weights,
        null_weight: nw.null_weight,
    })
}

/// `sufficient_stats_constructor` from `XtX` or `X` on, shared by `susie_ss` and `susie_rss`.
pub(crate) fn ss_core<'a, P: OracleProfile>(
    predictor: Predictor<'a>,
    xty: Vector<'_>,
    yty: f64,
    n: RNum,
    opts: CoreOptions<'_>,
    log: &mut Vec<Message>,
) -> Result<Constructed<SsData<'a>>, Error> {
    let c = opts.common;
    let nv = checked_n(n)?;
    let prepared = match predictor {
        Predictor::XtX(xtx) => prepare_xtx::<P>(xtx, xty, nv, &opts, log)?,
        Predictor::X(x) => prepare_x::<P>(x, xty, nv, &opts, log)?,
    };
    let (p, p_r) = (prepared.p, prepared.p_r);

    let x_colmeans = match prepared.x_colmeans {
        ColMeansInput::Na => ColMeans::Na(p),
        ColMeansInput::Values(v) if v.len() == 1 => ColMeans::Values(v.repeated(p)),
        ColMeansInput::Values(v) if v.len() == p => ColMeans::Values(v),
        ColMeansInput::Values(v) => {
            return Err(stop(messages::colmeans_length(v.len(), &p_r.r_str())));
        }
    };

    let params = Params::new(
        opts.supported,
        c,
        ParamsInput {
            scaled_prior_variance: opts.scaled_prior_variance,
            null_weight: prepared.null_weight,
            max_iter: opts.max_iter,
            standardize: c.standardize || c.unmappable_effects != Unmappable::None,
            check_prior: Some(opts.check_prior),
            model_init: opts.model_init,
            convergence_method: opts.convergence_method,
            rss: opts.rss,
            ..ParamsInput::from_common(c, opts.l, n, prepared.prior_weights)
        },
        log,
    )?;

    Ok(Constructed {
        data: SsData {
            predictor: prepared.predictor,
            d: prepared.d,
            scale: prepared.scale,
            xty: prepared.xty,
            yty,
            n,
            p: p_r,
            x_colmeans,
            y_mean: opts.y_mean,
        },
        params,
    })
}

/// `if (n <= 1) stop(...)`, with R's error for an NA `n`.
fn checked_n(n: RNum) -> Result<f64, Error> {
    let nv = n.value();
    if nv.is_nan() {
        return Err(na_condition());
    }
    if nv <= 1.0 {
        return Err(stop(messages::N_NOT_ABOVE_ONE));
    }
    Ok(nv)
}

/// `sufficient_stats_constructor(Xty, yty, n, XtX, ...)` as `susie_ss()` calls it.
///
/// `xtx` stays borrowed in the result when it is symmetric, no null column is added and the
/// standardization leaves it unchanged: with `standardize = FALSE`, or when `XtX` is bitwise
/// symmetric with every diagonal entry equal to `n - 1`.
pub fn sufficient_stats_constructor<'a, P: OracleProfile>(
    xtx: Matrix<'a>,
    xty: Vector<'_>,
    yty: f64,
    n: SampleSize,
    opts: &SsOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<SsData<'a>>, Error> {
    let supported = opts.common.check_supported::<P>()?;
    let model_init = opts.common.resolve_model_init(log)?;
    // `susie_ss()`'s default L sees the caller's XtX, before any null column.
    let l = opts.common.l.unwrap_or_else(|| default_l(xtx.ncol()));
    // R compares n with 1 and then tests XtX with `is.double()`, which an integer XtX also
    // fails; the port reads one as doubles.
    let n = n.checked_arithmetic()?;
    if !xtx.storage().is_numeric() {
        return Err(stop(messages::XTX_NOT_NUMERIC));
    }
    ss_core::<P>(
        Predictor::XtX(xtx),
        xty,
        yty,
        n,
        CoreOptions {
            common: &opts.common,
            l,
            scaled_prior_variance: opts.common.scaled_prior_variance.clone(),
            prior_weights: opts.common.prior_weights.clone(),
            max_iter: opts.common.max_iter,
            x_colmeans: opts.x_colmeans.clone(),
            y_mean: opts.y_mean,
            check_prior: opts.check_prior,
            model_init,
            maf: opts.maf.as_deref().map(|maf| (maf, opts.maf_thresh)),
            check_input: opts.check_input.then_some(opts.r_tol),
            convergence_method: opts.common.convergence_method,
            rss: None,
            supported,
        },
        log,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::robj::Storage;

    #[test]
    fn data_padding_in_place_matches_cbind_rbind() {
        let p = 3;
        let mut buf: Vec<f64> = (1..=9).map(f64::from).collect();
        buf.reserve(16 - 9);
        let before = buf.as_ptr();
        pad_null_in_place(&mut buf, p);
        assert_eq!(buf.as_ptr(), before, "padding reallocated");
        let want = [
            1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(buf, want);
    }

    #[test]
    fn data_standardize_reads_both_mirrored_entries() {
        // +0 at (0, 1) and -0 at (1, 0): R reads M[j, i] for (i, j), so the signs swap.
        let mut m = vec![4.0, -0.0, 0.0, 9.0];
        standardize_in_place(&mut m, 2, &[2.0, 3.0]);
        assert_eq!(m[2].to_bits(), (-0.0f64).to_bits());
        assert_eq!(m[1].to_bits(), 0.0f64.to_bits());
        assert_eq!(m[0], (0.5 * 4.0) / 2.0);
        assert_eq!(m[3], ((1.0 / 3.0) * 9.0) / 3.0);
    }

    #[test]
    fn data_symmetry_matches_rfast() {
        let sym = |n, v: Vec<f64>| is_symmetric(&Matrix::new(n, v.len() / n, v, None).unwrap());
        assert_eq!(sym(2, vec![1.0, 0.0, -0.0, 1.0]), Some(true));
        assert_eq!(sym(2, vec![1.0, f64::NAN, f64::NAN, 1.0]), Some(false));
        assert_eq!(sym(2, vec![f64::NAN, 2.0, 2.0, 1.0]), Some(true));
        assert_eq!(sym(2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), Some(false));
        assert_eq!(sym(3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), Some(false));
        // The oracle's answers on non-square shapes: a tall matrix is judged by its top block,
        // a wide one by aliased entries.
        assert_eq!(sym(3, vec![1.0, 0.5, 9.0, 0.5, 1.0, 9.0]), Some(true));
        assert_eq!(sym(3, vec![1.0, 0.5, 9.0, 0.7, 1.0, 9.0]), Some(false));
        assert_eq!(sym(1, vec![1.0, 2.0]), Some(true));
        assert_eq!(sym(2, vec![1.0, 2.0, 2.0, 1.0, 5.0, 6.0]), Some(false));
        // 1 by 3: the last pair reads offset 3 of 3 values.
        assert_eq!(sym(1, vec![1.0, 1.0, 1.0]), None);
    }

    #[test]
    fn data_symmetry_of_a_logical_matrix_is_base_r() {
        let sym = |n, v: Vec<f64>| {
            let m = Matrix::new(n, v.len() / n, v, None).unwrap();
            is_symmetric(&m.with_storage(Storage::Logical))
        };
        assert_eq!(sym(2, vec![1.0, f64::NAN, f64::NAN, 1.0]), Some(true));
        assert_eq!(sym(2, vec![1.0, f64::NAN, 0.0, 1.0]), Some(false));
        assert_eq!(sym(2, vec![1.0, 0.0, 1.0, 1.0]), Some(false));
        assert_eq!(sym(1, vec![1.0, 1.0, 1.0]), Some(false));
    }

    #[test]
    fn data_symmetrize_owned_in_place_and_borrowed_once() {
        let m = vec![1.0, 2.0, 4.0, f64::MAX];
        let before = m.as_ptr();
        let out = symmetrized(Cow::Owned(m), 2, 4);
        assert_eq!(out.as_ptr(), before, "an owned matrix was copied");
        assert_eq!(out[1], 3.0);
        assert_eq!(out[2], 3.0);
        // R's (d + d) / 2 overflows on the diagonal.
        assert_eq!(out[3], f64::INFINITY);
        let borrowed = [1.0, 2.0, 4.0, 1.0];
        let out = symmetrized(Cow::Borrowed(&borrowed), 2, 9);
        assert_eq!(out, [1.0, 3.0, 3.0, 1.0]);
        assert!(out.capacity() >= 9);
    }
}
