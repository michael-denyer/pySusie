//! The summary-statistics constructor: what `susie_rss(z, R, n, ...)` builds before IBSS, for a
//! single correlation matrix `R`.
//!
//! Derived from: susieR 2.0.0 R/susie_constructors.R:689 (`summary_stats_constructor`), :63
//! (`normalize_summary_stats_input`), :106 (`apply_pve_adjustment`), :121
//! (`summary_stats_working_quantities`), and R/susie.R:721 (`susie_rss`, which validates
//! `control` first).
//!
//! The p by p `XtX` that the sufficient-statistics core receives is the one working copy: it is
//! built here at its final size, room for the null column included, and the core updates it in
//! place. Without `n`, `XtX` is `R` itself, borrowed until the core changes it.

use std::borrow::Cow;

use super::finite_reference::{
    FinitePanel, RFiniteDiagnostics, r_finite_diagnostics, resolve_r_finite,
};
use super::messages::{self, Error, Message, na_condition, stop, unsupported};
use super::params::{
    ColMeansInput, Convergence, ModelInit, RFinite, RMismatch, RSS_PRIOR_VARIANCE, ResidualMethod,
    RssOptions, RssParams, Supported, ZMethod, default_l,
};
use super::robj::{Dimnames, Given, Matrix, RNum, RNumeric, SampleSize, Storage, Vector};
use super::ss::{
    CoreOptions, Predictor, SsData, check_subscripts, maf_keep, maf_keeps_too_few, ss_core,
    subset_prior_weights, working_capacity,
};
use super::{CommonOptions, Constructed};
use crate::rmath::blas;
use crate::rmath::lapack::{Eigen, eigen_symmetric};
use crate::rmath::matprod::crossprod_self;
use crate::rmath::ops::{self, SafeCorNa};
use crate::rmath::profile::OracleProfile;
use crate::rmath::qnorm::qnorm5;
use crate::rmath::reduce;

/// The data arguments of `susie_rss`. Exactly one of `r`, `x`, `r_list` and `x_list` must be
/// given, and either `z` or both `bhat` and `shat`; the constructor reports R's error otherwise.
#[derive(Clone, Debug, Default)]
pub struct RssInput<'a> {
    /// `z`, `bhat` and `shat`, which `normalize_summary_stats_input()` tests with
    /// `is.numeric()`. A logical `z` is 0 and 1, which the PVE adjustment computes with.
    pub z: Option<Given<Vector<'a>>>,
    pub bhat: Option<Given<Vector<'a>>>,
    pub shat: Option<Given<Vector<'a>>>,
    pub r: Option<ReferenceMatrix<'a>>,
    /// The factor matrix: a B by p panel whose column correlations stand for `R`.
    pub x: Option<Matrix<'a>>,
    /// `R` as a list of reference panels.
    pub r_list: Option<Vec<Matrix<'a>>>,
    /// `X` as a list of factor matrices.
    pub x_list: Option<Vec<Matrix<'a>>>,
    pub n: Option<SampleSize>,
    pub var_y: Option<f64>,
    /// `attr(R, "eigen")`, which `R_mismatch` reads in place of decomposing `R` again.
    pub r_eigen: Option<Cow<'a, Eigen>>,
}

/// The `data` object `summary_stats_constructor` returns: class `ss`, with fields appended.
#[derive(Clone, Debug, PartialEq)]
pub struct RssData<'a> {
    pub ss: SsData<'a>,
    pub eb_mix_ref: f64,
    pub eb_mix_z_ref: f64,
    /// The z-scores after missing values become 0 and the PVE adjustment.
    pub z_marginal: Vector<'static>,
    /// `R_finite_B`: the reference sample size, infinite for `R_mismatch` without `R_finite`,
    /// and absent when neither is set.
    pub r_finite_b: Option<f64>,
    /// Whether R stores `R_finite_B` as an integer, which it does for `R_finite = TRUE`, where
    /// the size is `nrow(X)`.
    pub r_finite_b_is_integer: bool,
    /// Present with `r_finite_b`, with the names of `Rhat_diag_deviation` when R gives it any.
    pub r_finite_diagnostics: Option<(RFiniteDiagnostics, Option<Vec<String>>)>,
    pub r_mismatch: RMismatch,
    /// `eigen(R)` as `R_mismatch` caches it, before any null column is added.
    pub eigen_r: Option<Eigen>,
}

impl RssData<'_> {
    pub fn into_owned(self) -> RssData<'static> {
        RssData {
            ss: self.ss.into_owned(),
            ..self
        }
    }
}

/// Shape and symmetry are the only parts of a nonnumeric reference used by validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonNumericReference {
    pub nrow: usize,
    pub ncol: usize,
    pub symmetric: bool,
}

/// A supplied reference before the constructor's type checks.
#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceMatrix<'a> {
    Values(Matrix<'a>),
    NonNumeric(NonNumericReference),
}

impl<'a> From<Matrix<'a>> for ReferenceMatrix<'a> {
    fn from(matrix: Matrix<'a>) -> Self {
        Self::Values(matrix)
    }
}

impl ReferenceMatrix<'_> {
    pub(crate) fn nrow(&self) -> usize {
        match self {
            Self::Values(matrix) => matrix.nrow(),
            Self::NonNumeric(meta) => meta.nrow,
        }
    }

    pub(crate) fn ncol(&self) -> usize {
        match self {
            Self::Values(matrix) => matrix.ncol(),
            Self::NonNumeric(meta) => meta.ncol,
        }
    }
}

/// The reference panel as a correlation matrix `R` or a factor matrix `X`.
pub(crate) enum Panel<R, X> {
    R(R),
    X(X),
}

type RawPanel<'a> = Panel<ReferenceMatrix<'a>, Matrix<'a>>;
type NumericPanel<'a> = Panel<Matrix<'a>, Matrix<'a>>;

/// A list of reference panels: `R = list(R1, R2, ...)` or `X = list(X1, X2, ...)`.
#[derive(Clone, Debug)]
pub(crate) enum Panels<'a> {
    R(Vec<Matrix<'a>>),
    X(Vec<Matrix<'a>>),
}

impl<'a> Panels<'a> {
    pub(crate) fn matrices(&self) -> &[Matrix<'a>] {
        match self {
            Panels::R(m) | Panels::X(m) => m,
        }
    }

    /// The row count of each factor matrix, `None` for `R` panels.
    pub(crate) fn x_rows(&self) -> Option<Vec<usize>> {
        match self {
            Panels::X(list) => Some(list.iter().map(Matrix::nrow).collect()),
            Panels::R(_) => None,
        }
    }
}

/// One panel, or a list of them.
enum Reference<'a> {
    One(RawPanel<'a>),
    List(Panels<'a>),
}

impl Reference<'_> {
    /// `ncol(R)`, or `ncol(R[[1]])` for a list, which `susie_rss()`'s default L reads. `None` for
    /// an empty list, where R's `R[[1]]` is out of bounds.
    fn ncol(&self) -> Option<usize> {
        match self {
            Reference::One(Panel::R(m)) => Some(m.ncol()),
            Reference::One(Panel::X(m)) => Some(m.ncol()),
            Reference::List(list) => list.matrices().first().map(Matrix::ncol),
        }
    }
}

/// `max(abs(x))`, or `None` where R's `max` gives NA.
fn max_abs(x: &[f64]) -> Option<f64> {
    if x.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut max = f64::NEG_INFINITY;
    for v in x {
        if v.abs() > max {
            max = v.abs();
        }
    }
    Some(max)
}

/// The single-panel `X` handling of `summary_stats_constructor`: the columns are centered unless
/// their means are already negligible, and a panel with at least as many rows as columns, or one
/// used with `var_y` and `shat`, becomes `safe_cor(X)`.
fn center_or_correlate<'a, P: OracleProfile>(
    x: Matrix<'a>,
    needs_r: bool,
    log: &mut Vec<Message>,
) -> Result<RawPanel<'a>, Error> {
    let x = centered::<P>(x)?;
    let (rows, cols) = (x.nrow(), x.ncol());
    if needs_r && rows < cols {
        log.push(messages::low_rank_needs_r_hint());
    }
    if rows < cols && !needs_r {
        return Ok(Panel::X(x));
    }
    let (r, warned) = ops::safe_cor::<P>(x.view()).map_err(|SafeCorNa| na_condition())?;
    if warned {
        log.push(Message::r_warning("NaNs produced"));
    }
    // The correlation matrix is named by X's columns on both sides.
    let dimnames = x.colnames().map(|names| Dimnames {
        rows: Some(names.clone()),
        cols: Some(names.clone()),
    });
    Ok(Panel::R(
        Matrix::from_parts(cols, cols, Cow::Owned(r.data().to_vec()), dimnames).into(),
    ))
}

/// `X` with its column means subtracted, `t(t(X) - colMeans(X))`, unless they are already
/// negligible next to its largest entry.
pub(crate) fn centered<'a, P: OracleProfile>(x: Matrix<'a>) -> Result<Matrix<'a>, Error> {
    let cm = reduce::col_means::<P>(x.view(), false);
    let (Some(max_cm), Some(max_x)) = (max_abs(&cm), max_abs(x.data())) else {
        return Err(na_condition());
    };
    let (rows, cols, mut data, dimnames) = x.into_parts();
    if max_cm > 1e-10 * max_x {
        for (column, &m) in data.to_mut().chunks_exact_mut(rows.max(1)).zip(&cm) {
            for v in column {
                *v -= m;
            }
        }
    }
    Ok(Matrix::from_parts(rows, cols, data, dimnames))
}

/// `standardize_X(X)`: the columns centered and divided by `sd * sqrt(n)`, so that `X'X` is the
/// correlation matrix. A column whose `sd` is below `.Machine$double.eps` is only centered and
/// divided by `sqrt(n)`.
pub(crate) fn standardize_x<'a, P: OracleProfile>(x: Matrix<'a>) -> Matrix<'a> {
    let dimnames = x.dimnames.clone();
    let out = ops::standardize_x::<P>(x.view());
    let (rows, cols) = (out.nrow(), out.ncol());
    Matrix::from_parts(rows, cols, Cow::Owned(out.into_vec()), dimnames)
}

pub(crate) struct Pve {
    pub(crate) z: Vector<'static>,
    pub(crate) adjustment: Option<Vec<f64>>,
    pub(crate) adjusted: bool,
}

/// `apply_pve_adjustment(z, n, z_method)`. With `1 < n < 2` the adjustment is negative for small
/// `|z|`, and its `sqrt()` warns.
pub(crate) fn apply_pve_adjustment(
    z: Vector<'static>,
    n: Option<RNum>,
    method: ZMethod,
    log: &mut Vec<Message>,
) -> Result<Pve, Error> {
    let unadjusted = |z| {
        Ok(Pve {
            z,
            adjustment: None,
            adjusted: false,
        })
    };
    let Some(n) = n else { return unadjusted(z) };
    let n = n.value();
    if n.is_nan() {
        return Err(na_condition());
    }
    if n <= 1.0 {
        return unadjusted(z);
    }
    if method == ZMethod::Score {
        let ones = vec![1.0; z.len()];
        return Ok(Pve {
            z,
            adjustment: Some(ones),
            adjusted: true,
        });
    }
    let adj: Vec<f64> = z
        .data
        .iter()
        .map(|&v| (n - 1.0) / (v * v + n - 2.0))
        .collect();
    messages::warn_sqrt(adj.iter().copied(), log);
    let scaled = z
        .data
        .iter()
        .zip(&adj)
        .map(|(&v, &a)| a.sqrt() * v)
        .collect();
    Ok(Pve {
        z: Vector {
            data: Cow::Owned(scaled),
            names: z.names,
        },
        adjustment: Some(adj),
        adjusted: true,
    })
}

/// `apply_pve_adjustment(z, n, z_method)$z` for a sample size above 1, which the RSS-lambda
/// constructor and the diagnostics call on plain z-scores.
pub(crate) fn adjusted_z(
    z: Vector<'static>,
    n: f64,
    method: ZMethod,
    log: &mut Vec<Message>,
) -> Result<Vector<'static>, Error> {
    Ok(apply_pve_adjustment(z, Some(RNum::Dbl(n)), method, log)?.z)
}

/// Normalized summary statistics from `normalize_summary_stats_input(z, bhat, shat)`.
pub(crate) struct NormalizedSummaryStats<'a> {
    pub z: Vector<'static>,
    pub bhat: Option<Cow<'a, [f64]>>,
    pub shat: Option<Vec<f64>>,
    /// `names(z)` or `names(bhat)` (not a length-1 `shat`'s repeated name).
    pub variable_names: Option<Vec<String>>,
}

/// `normalize_summary_stats_input(z, bhat, shat)`: the z-scores, and `bhat`/`shat` when given.
/// `z` is named by `bhat`, or else by a length-1 `shat`, whose name `rep()` repeats into
/// `bhat / shat`; `as.numeric()` drops the names of a longer `shat`.
pub(crate) fn normalize_summary_stats_input<'a>(
    z: Option<Vector<'static>>,
    z_numeric: bool,
    bhat: Option<Given<Vector<'a>>>,
    shat: Option<Given<Vector<'a>>>,
) -> Result<NormalizedSummaryStats<'a>, Error> {
    if z.is_some() && (bhat.is_some() || shat.is_some()) {
        return Err(stop(messages::Z_AND_BHAT));
    }
    let out = match (z, bhat, shat) {
        (Some(_), _, _) if !z_numeric => return Err(stop(messages::Z_NOT_NUMERIC)),
        (Some(z), _, _) => {
            let variable_names = z.names.clone();
            NormalizedSummaryStats {
                z,
                bhat: None,
                shat: None,
                variable_names,
            }
        }
        (None, Some(bhat), Some(shat)) => {
            if !bhat.storage.is_numeric() || !shat.storage.is_numeric() {
                return Err(stop(messages::BHAT_SHAT_NOT_NUMERIC));
            }
            let (bhat, shat) = (bhat.value, shat.value);
            let (shat, shat_names) = if shat.len() == 1 {
                let rep = shat.repeated(bhat.len());
                (rep.data.into_owned(), rep.names)
            } else {
                (shat.data.into_owned(), None)
            };
            if bhat.len() != shat.len() {
                return Err(stop(messages::BHAT_SHAT_LENGTHS));
            }
            if bhat.data.iter().chain(&shat).any(|v| v.is_nan()) {
                return Err(stop(messages::BHAT_SHAT_NA));
            }
            if shat.iter().any(|&s| s <= 0.0) {
                return Err(stop(messages::SHAT_NOT_POSITIVE));
            }
            let z = bhat.data.iter().zip(&shat).map(|(&b, &s)| b / s).collect();
            let variable_names = bhat.names;
            let z_names = variable_names.clone().or(shat_names);
            NormalizedSummaryStats {
                z: Vector {
                    data: Cow::Owned(z),
                    names: z_names,
                },
                bhat: Some(bhat.data),
                shat: Some(shat),
                variable_names,
            }
        }
        _ => return Err(stop(messages::NEED_Z_OR_BHAT)),
    };
    if out.z.is_empty() {
        return Err(stop(messages::Z_EMPTY));
    }
    Ok(out)
}

/// What `summary_stats_constructor` resolves before it branches on a list of panels.
pub(crate) struct Prelude<'a> {
    reference: Reference<'a>,
    /// `L`, with `susie_rss()`'s default from the caller's panel.
    pub l: f64,
    /// `max_iter`, 50 when the caller left it out.
    pub max_iter: f64,
    pub model_init: Option<ModelInit>,
    pub z_method: ZMethod,
    /// The z-scores as the caller gave them, which the sub-fits of a list of panels adjust.
    pub z_user: Option<Given<Vector<'a>>>,
    /// The z-scores after the PVE adjustment.
    pub z: Option<Vector<'static>>,
    /// Whether `is.numeric(z)` holds after the PVE adjustment.
    z_numeric: bool,
    adj: Option<Vec<f64>>,
    adjusted: bool,
    pub bhat: Option<Given<Vector<'a>>>,
    pub shat: Option<Given<Vector<'a>>>,
    pub n: Option<SampleSize>,
    pub var_y: Option<f64>,
    r_eigen: Option<Cow<'a, Eigen>>,
    pub eb_mix_z_ref: f64,
    /// The support check's result for the call's options.
    pub supported: Supported,
}

impl<'a> Prelude<'a> {
    /// The list of panels, when the caller gave one.
    pub(crate) fn panels(&self) -> Option<&Panels<'a>> {
        match &self.reference {
            Reference::List(list) => Some(list),
            Reference::One(_) => None,
        }
    }
}

/// The start of `summary_stats_constructor`, up to the PVE adjustment of `z`, which a single
/// panel and a list of panels share.
pub(crate) fn prelude<'a, P: OracleProfile>(
    input: RssInput<'a>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<Prelude<'a>, Error> {
    let c = &opts.common;
    let control = &opts.control;
    control.validate()?;
    let supported = c.check_supported::<P>()?;
    // mixture_reference_p_to_z: qnorm(p / 2, lower.tail = FALSE).
    let eb_mix_z_ref = qnorm5::<P>(control.mixture_reference_p / 2.0, 0.0, 1.0, false, false);
    let RssInput {
        z,
        bhat,
        shat,
        r,
        x,
        r_list,
        x_list,
        n,
        var_y,
        r_eigen,
    } = input;
    let r_given = r.is_some() || r_list.is_some();
    let x_given = x.is_some() || x_list.is_some();
    let reference = match (r, x, r_list, x_list) {
        _ if !r_given && !x_given => return Err(stop(messages::NEED_R_OR_X)),
        _ if r_given && x_given => return Err(stop(messages::R_AND_X)),
        (Some(r), None, None, None) => Reference::One(Panel::R(r)),
        (None, Some(x), None, None) => Reference::One(Panel::X(x)),
        (None, None, Some(list), None) => Reference::List(Panels::R(list)),
        (None, None, None, Some(list)) => Reference::List(Panels::X(list)),
        _ => {
            return Err(Error::Invalid(
                "supply a reference matrix or a list of panels for the same argument only once"
                    .into(),
            ));
        }
    };
    // `susie_rss()`'s default L sees the caller's R or X.
    let l = match c.l {
        Some(l) => l,
        None => default_l(reference.ncol().ok_or_else(|| {
            unsupported(
                "R or X as an empty list (susieR stops by accident with \"subscript out of \
                 bounds\")",
            )
        })?),
    };

    let max_iter = match c.max_iter {
        Some(m) => m,
        None => {
            log.push(messages::rss_max_iter_hint());
            50.0
        }
    };
    let model_init = c.resolve_model_init(log)?;

    // Without n the constructor works at n = 2, which the NIG posterior cannot use.
    if c.estimate_residual_method == ResidualMethod::Nig
        && !n
            .as_ref()
            .and_then(SampleSize::number)
            .is_some_and(|n| n.value().is_finite() && n.value() >= 1.0)
    {
        return Err(stop(messages::nig_rss_needs_n(n.as_ref())));
    }

    let mut z_method = opts.z_method;
    if z_method == ZMethod::Score && bhat.is_some() {
        log.push(messages::score_with_bhat_hint());
        z_method = ZMethod::Wald;
    }
    let z_user = z.clone();
    let (z, z_numeric, adj, adjusted) = match z {
        Some(Given { value: z, storage }) => {
            // apply_pve_adjustment() compares n with 1 first.
            let n = match &n {
                Some(SampleSize::Other(_)) => {
                    return Err(unsupported(messages::N_NOT_NUMBER));
                }
                given => given.as_ref().and_then(SampleSize::arithmetic),
            };
            let wald = z_method == ZMethod::Wald;
            if storage == Storage::Other && wald && n.is_some_and(|n| n.value() > 1.0) {
                return Err(unsupported(messages::Z_NOT_NUMBER));
            }
            let pve = apply_pve_adjustment(z.into_owned(), n, z_method, log)?;
            // The Wald adjustment computes with a logical z; the score method returns z as it
            // is.
            let numeric =
                storage.is_numeric() || (storage == Storage::Logical && pve.adjusted && wald);
            (Some(pve.z), numeric, pve.adjustment, pve.adjusted)
        }
        None => (None, true, None, false),
    };
    Ok(Prelude {
        reference,
        l,
        max_iter,
        model_init,
        z_method,
        z_user,
        z,
        z_numeric,
        adj,
        adjusted,
        bhat,
        shat,
        n,
        var_y,
        r_eigen,
        eb_mix_z_ref,
        supported,
    })
}

/// The hint on estimating `sigma2` and `lambda_bias` together.
pub(crate) fn joint_estimation_hint(opts: &RssOptions, log: &mut Vec<Message>) {
    if opts.r_mismatch != RMismatch::None && opts.common.estimate_residual_variance {
        log.push(Message::hint(
            "Joint estimation of sigma^2 and lambda_bias is weakly identified; sigma^2 and \
             lambda_bias can trade off, especially early in EM. Consider track_fit = TRUE to \
             monitor, or set control = susie_rss_control(mismatch_estimator = \"map\") to \
             penalize lambda_bias.",
        ));
    }
}

/// `summary_stats_constructor(z, R, ...)` as `susie_rss()` calls it, with a single panel: the
/// correlation matrix `R` or the factor matrix `X`. A list of panels goes through
/// `fit::panels`, which runs the single-panel fits this constructor would start with.
pub fn summary_stats_constructor<'a, P: OracleProfile>(
    input: RssInput<'a>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<RssData<'a>>, Error> {
    let prelude = prelude::<P>(input, opts, log)?;
    if prelude.panels().is_some() {
        return Err(unsupported("init_only = TRUE with a list of panels"));
    }
    single_panel::<P>(prelude, opts, log)
}

/// Outputs of the MAF-filtering step of `single_panel`.
struct FilteredPanel<'a> {
    panel: RawPanel<'a>,
    z: Vector<'static>,
    shat: Option<Vec<f64>>,
    adj: Option<Vec<f64>>,
    prior_weights: Option<Vector<'static>>,
    r_eigen: Option<Cow<'a, Eigen>>,
}

/// Applies the optional `maf` filter to the single panel, `z`, `shat`, `adj` and `prior_weights`.
fn apply_maf_filter<'a>(
    panel: RawPanel<'a>,
    z: Vector<'static>,
    shat: Option<Vec<f64>>,
    adj: Option<Vec<f64>>,
    r_eigen: Option<Cow<'a, Eigen>>,
    opts: &RssOptions,
) -> Result<FilteredPanel<'a>, Error> {
    let c = &opts.common;
    let Some(maf) = &opts.maf else {
        return Ok(FilteredPanel {
            panel,
            z,
            shat,
            adj,
            prior_weights: c.prior_weights.clone(),
            r_eigen,
        });
    };
    if maf.len() != z.len() {
        return Err(stop(messages::maf_length_rss(z.len())));
    }
    // R[id, id] drops attr(R, "eigen").
    let id = maf_keep(maf, opts.maf_thresh);
    let panel = match panel {
        Panel::R(_) if id.len() < 2 => return Err(maf_keeps_too_few(id.len())),
        Panel::X(_) if id.is_empty() => return Err(maf_keeps_too_few(0)),
        Panel::R(r) => {
            check_subscripts(&id, r.nrow().min(r.ncol()))?;
            Panel::R(match r {
                ReferenceMatrix::Values(r) => r
                    .subset_square(&id, working_capacity(id.len(), c.null_weight))
                    .into(),
                // The next type check needs only the fact that this is still nonnumeric.
                ReferenceMatrix::NonNumeric(_) => r,
            })
        }
        Panel::X(x) => {
            check_subscripts(&id, x.ncol())?;
            Panel::X(x.subset_cols(&id))
        }
    };
    Ok(FilteredPanel {
        panel,
        z: z.subset(&id),
        shat: shat.map(|s| id.iter().map(|&i| s[i]).collect()),
        adj: adj.map(|a| id.iter().map(|&i| a[i]).collect()),
        prior_weights: subset_prior_weights(c.prior_weights.as_ref(), &id)?,
        r_eigen: None,
    })
}

/// Finite-reference diagnostics and `eigen(R)` for `R_finite` / `R_mismatch`, computed on the
/// standardized single panel before scaling by `n - 1` or padding a null column.
struct MismatchSetup {
    r_finite_b: Option<f64>,
    r_finite_diagnostics: Option<(RFiniteDiagnostics, Option<Vec<String>>)>,
    eigen_r: Option<Eigen>,
}

fn build_mismatch_state<P: OracleProfile>(
    panel: &NumericPanel<'_>,
    r_finite: Option<f64>,
    r_eigen: Option<Cow<'_, Eigen>>,
    n_present: bool,
    p: usize,
    r_mismatch: RMismatch,
) -> Result<MismatchSetup, Error> {
    let r_finite_b = match (r_finite, r_mismatch) {
        (None, RMismatch::None) => None,
        (None, _) => Some(f64::INFINITY),
        (b, _) => b,
    };
    // An R of strings reaches R's arithmetic in the diagnostics, the decomposition or the
    // scaling by n - 1, where susieR fails by accident. Without them, XtX is R itself, and
    // sufficient_stats_constructor() stops on its type.
    if let Panel::R(r) = panel
        && r.storage() == Storage::Other
        && (r_finite_b.is_some() || n_present)
    {
        return Err(unsupported(messages::MATRIX_OF_STRINGS));
    }
    let threads = blas::threads_for(p * p, blas::max_threads());
    let r_finite_diagnostics = r_finite_b.map(|b| match panel {
        Panel::R(r) => {
            let names = r.dimnames.as_ref().and_then(|d| d.diag_names());
            (
                r_finite_diagnostics::<P>(FinitePanel::R(r.view()), b, p, threads),
                names,
            )
        }
        Panel::X(x) => (
            r_finite_diagnostics::<P>(FinitePanel::StandardizedX(x.view()), b, p, threads),
            x.colnames().cloned(),
        ),
    });
    let eigen_r = if r_mismatch == RMismatch::None {
        None
    } else {
        Some(match (panel, r_eigen) {
            (Panel::R(_), Some(given)) if !given.is_square_of_size(p) => {
                return Err(stop("non-conformable arguments"));
            }
            (Panel::R(_), Some(given)) => given.into_owned(),
            (Panel::R(r), None) => eigen_symmetric(r.view()).map_err(stop)?,
            (Panel::X(x), _) => {
                let xtx = crossprod_self::<P>(x.view(), threads);
                eigen_symmetric(xtx.as_ref()).map_err(stop)?
            }
        })
    };
    Ok(MismatchSetup {
        r_finite_b,
        r_finite_diagnostics,
        eigen_r,
    })
}

/// Working predictor inputs produced by `build_working_predictor` for `ss_core`.
struct WorkingPredictor<'a> {
    predictor: Predictor<'a>,
    xty: Vector<'static>,
    yty: f64,
    n: RNum,
    scaled_prior_variance: RNumeric<Vec<f64>>,
}

/// Scales the single panel and `z` into working `ss_core` inputs.
#[allow(clippy::too_many_arguments)]
fn build_working_predictor<'a>(
    panel: NumericPanel<'a>,
    z: &Vector<'static>,
    shat: Option<&[f64]>,
    adj: Option<&[f64]>,
    n: Option<RNum>,
    var_y: Option<f64>,
    c: &CommonOptions,
    log: &mut Vec<Message>,
) -> Result<WorkingPredictor<'a>, Error> {
    let p = z.len();
    let Some(n) = n else {
        log.push(messages::sample_size_hint());
        let scaled_prior_variance = RNumeric::Dbl(vec![RSS_PRIOR_VARIANCE]);
        let predictor = match panel {
            Panel::X(x) => Predictor::X(x),
            Panel::R(r) => Predictor::XtX(r),
        };
        return Ok(WorkingPredictor {
            predictor,
            xty: z.clone(),
            yty: 1.0,
            n: RNum::Dbl(2.0),
            scaled_prior_variance,
        });
    };

    let nm1 = n.value() - 1.0;
    let scaled_prior_variance = c.scaled_prior_variance.clone();
    match panel {
        Panel::X(x) => {
            // With the factor matrix, X'X stands for (n - 1) * R when n is given.
            let (rows, cols, mut data, dimnames) = x.into_parts();
            let root = nm1.sqrt();
            for v in data.to_mut() {
                *v *= root;
            }
            let xty = Vector {
                data: Cow::Owned(z.data.iter().map(|&v| root * v).collect()),
                names: z.names.clone(),
            };
            let x = Matrix::from_parts(rows, cols, data, dimnames);
            Ok(WorkingPredictor {
                predictor: Predictor::X(x),
                xty,
                yty: nm1 * var_y.unwrap_or(1.0),
                n,
                scaled_prior_variance,
            })
        }
        Panel::R(r) => {
            let capacity = working_capacity(r.ncol(), c.null_weight);
            let (rows, cols, rdata, rdimnames) = r.into_parts();
            match (shat, var_y) {
                (Some(shat), Some(var_y)) => {
                    let adj = adj.expect("adjusted whenever n > 1");
                    let xtx_diag: Vec<f64> = adj
                        .iter()
                        .zip(shat)
                        .map(|(&a, &sh)| (var_y * a) / (sh * sh))
                        .collect();
                    // R's sqrt() calls in order: Xty (:144), scale_factors (:145), Xty again
                    // (:147), and the two of t(R * sqrt(XtXdiag)) * sqrt(XtXdiag) (:1101).
                    messages::warn_sqrt(adj.iter().copied(), log);
                    messages::warn_sqrt(xtx_diag.iter().map(|&d| d / nm1), log);
                    messages::warn_sqrt(adj.iter().copied(), log);
                    messages::warn_sqrt(xtx_diag.iter().copied(), log);
                    messages::warn_sqrt(xtx_diag.iter().copied(), log);
                    // A p by q R with q != p gives a q by p XtX, which (XtX + t(XtX)) cannot add.
                    if rows != cols {
                        return Err(stop(messages::NON_CONFORMABLE));
                    }
                    let s: Vec<f64> = xtx_diag.iter().map(|d| d.sqrt()).collect();
                    // t(R * s) * s, then (XtX + t(XtX)) / 2.
                    let b = |i: usize, j: usize| (rdata[j + i * rows] * s[j]) * s[i];
                    let mut buf = Vec::with_capacity(capacity);
                    for j in 0..cols {
                        for i in 0..rows {
                            buf.push((b(i, j) + b(j, i)) / 2.0);
                        }
                    }
                    let xty = Vector {
                        data: Cow::Owned(
                            (0..p)
                                .map(|i| ((z.data[i] * adj[i].sqrt()) * var_y) / shat[i])
                                .collect(),
                        ),
                        names: z.names.clone(),
                    };
                    let xtx = Matrix::from_parts(
                        rows,
                        cols,
                        Cow::Owned(buf),
                        rdimnames.as_ref().map(|d| d.transposed()),
                    );
                    Ok(WorkingPredictor {
                        predictor: Predictor::XtX(xtx),
                        xty,
                        yty: nm1 * var_y,
                        n,
                        scaled_prior_variance,
                    })
                }
                _ => {
                    let mut buf = Vec::with_capacity(capacity);
                    buf.extend(rdata.iter().map(|&v| nm1 * v));
                    let root = nm1.sqrt();
                    let xty = Vector {
                        data: Cow::Owned(z.data.iter().map(|&v| root * v).collect()),
                        names: z.names.clone(),
                    };
                    let xtx = Matrix::from_parts(rows, cols, Cow::Owned(buf), rdimnames);
                    Ok(WorkingPredictor {
                        predictor: Predictor::XtX(xtx),
                        xty,
                        yty: nm1 * var_y.unwrap_or(1.0),
                        n,
                        scaled_prior_variance,
                    })
                }
            }
        }
    }
}

/// The rest of `summary_stats_constructor` for a single panel.
pub(crate) fn single_panel<'a, P: OracleProfile>(
    prelude: Prelude<'a>,
    opts: &RssOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<RssData<'a>>, Error> {
    let c = &opts.common;
    let control = &opts.control;
    let Prelude {
        reference,
        l,
        max_iter,
        model_init,
        z_method,
        z_user: _,
        z,
        z_numeric,
        mut adj,
        adjusted,
        bhat,
        shat,
        n,
        var_y,
        r_eigen,
        eb_mix_z_ref,
        supported,
    } = prelude;
    let Reference::One(panel) = reference else {
        unreachable!("a list of panels does not reach the single-panel constructor")
    };

    // R_finite is resolved on the caller's panel, before a tall X becomes a correlation matrix.
    let finite_is_false = opts.r_finite == Some(RFinite::False);
    let panel_rows = match &panel {
        Panel::X(x) => Some(x.nrow()),
        Panel::R(_) => None,
    };
    let r_finite = resolve_r_finite(opts.r_finite.as_ref(), panel_rows)?;
    joint_estimation_hint(opts, log);
    // attr(R, "eigen") stays on R only while R is the caller's object.
    let r_eigen = r_eigen.filter(|_| matches!(panel, Panel::R(_)));

    let panel = match panel {
        Panel::X(x) if !x.storage().is_numeric() => return Err(stop(messages::X_NOT_NUMERIC)),
        Panel::X(x) => center_or_correlate::<P>(x, var_y.is_some() && shat.is_some(), log)?,
        r => r,
    };

    // The inflated SER likelihoods have no consistent model-level ELBO.
    let convergence_method = if (r_finite.is_some() || opts.r_mismatch != RMismatch::None)
        && c.convergence_method == Convergence::Elbo
    {
        log.push(Message::hint(
            "Switching to PIP-based convergence: R uncertainty inflation modifies per-variant \
             SER likelihoods, which prevents a consistent model-level ELBO.",
        ));
        Convergence::Pip
    } else {
        c.convergence_method
    };

    if c.estimate_residual_variance && !finite_is_false {
        log.push(messages::rss_residual_variance_warning());
    }
    if c.unmappable_effects.is_ash() && (shat.is_none() || var_y.is_none() || n.is_none()) {
        log.push(Message::hint(messages::ASH_STANDARDIZED_SCALE));
    }

    let normalized = normalize_summary_stats_input(z, z_numeric, bhat, shat)?;
    let (z, shat) = (normalized.z, normalized.shat);
    let p = z.len();
    match &panel {
        Panel::R(r) if r.nrow() != p => {
            return Err(stop(messages::r_dimension(r.nrow(), r.ncol(), p)));
        }
        Panel::X(x) if x.ncol() != p => {
            return Err(stop(messages::x_columns(x.ncol(), p)));
        }
        _ => {}
    }
    let n = n.as_ref().map(SampleSize::checked_arithmetic).transpose()?;

    let mut z = Vector {
        data: Cow::Owned(
            z.data
                .iter()
                .map(|&v| if v.is_nan() { 0.0 } else { v })
                .collect(),
        ),
        names: z.names,
    };
    if !adjusted && n.is_some_and(|n| n.value() > 1.0) {
        let again = apply_pve_adjustment(z, n, z_method, log)?;
        z = again.z;
        adj = again.adjustment;
    }

    let FilteredPanel {
        panel,
        z,
        shat,
        adj,
        prior_weights,
        r_eigen,
    } = apply_maf_filter(panel, z, shat, adj, r_eigen, opts)?;
    let p = z.len();

    // standardize_X(X), so that X'X is the correlation matrix.
    let panel = match panel {
        Panel::X(x) => Panel::X(standardize_x::<P>(x)),
        Panel::R(ReferenceMatrix::Values(r)) => Panel::R(r),
        Panel::R(ReferenceMatrix::NonNumeric(_)) => {
            // R first computes with this matrix in the diagnostics, decomposition or n scaling.
            if r_finite.is_some() || opts.r_mismatch != RMismatch::None || n.is_some() {
                return Err(unsupported(messages::MATRIX_OF_STRINGS));
            }
            // Without those operations, sufficient_stats_constructor checks the type of R as XtX.
            log.push(messages::sample_size_hint());
            return Err(stop(messages::XTX_NOT_NUMERIC));
        }
    };

    let mismatch =
        build_mismatch_state::<P>(&panel, r_finite, r_eigen, n.is_some(), p, opts.r_mismatch)?;
    let WorkingPredictor {
        predictor,
        xty,
        yty,
        n,
        scaled_prior_variance,
    } = build_working_predictor(panel, &z, shat.as_deref(), adj.as_deref(), n, var_y, c, log)?;

    // sufficient_stats_constructor()'s type check, which only an R used as XtX unscaled can
    // fail: a logical R without n.
    if let Predictor::XtX(xtx) = &predictor
        && !xtx.storage().is_numeric()
    {
        return Err(stop(messages::XTX_NOT_NUMERIC));
    }
    let built = ss_core::<P>(
        predictor,
        xty,
        yty,
        n,
        CoreOptions {
            common: c,
            l,
            scaled_prior_variance,
            prior_weights,
            max_iter: Some(max_iter),
            x_colmeans: ColMeansInput::Na,
            y_mean: None,
            check_prior: control.check_prior,
            model_init,
            maf: None,
            check_input: control.check_input.then_some(control.r_tol),
            convergence_method,
            rss: Some(RssParams {
                r_mismatch: opts.r_mismatch,
                r_mismatch_method: control.mismatch_estimator,
                eb_mix_ref: control.mixture_reference_p,
                eb_mix_z_ref,
                eig_delta_rel: control.qc_eigen_tol_rel,
                eig_delta_abs: control.qc_eigen_tol_abs,
                artifact_threshold: control.artifact_threshold,
                r_sensitivity_threshold: control.sensitivity_threshold,
            }),
            supported,
        },
        log,
    )?;
    Ok(Constructed {
        data: RssData {
            ss: built.data,
            eb_mix_ref: control.mixture_reference_p,
            eb_mix_z_ref,
            z_marginal: z,
            r_finite_b: mismatch.r_finite_b,
            r_finite_b_is_integer: opts.r_finite == Some(RFinite::True),
            r_finite_diagnostics: mismatch.r_finite_diagnostics,
            r_mismatch: opts.r_mismatch,
            eigen_r: mismatch.eigen_r,
        },
        params: built.params,
    })
}
