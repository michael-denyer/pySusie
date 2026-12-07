//! The individual-data constructor: what `susie(X, y, ...)` builds before IBSS.
//!
//! Derived from: susieR 2.0.0 R/susie_constructors.R:182 (`individual_data_constructor`),
//! R/susie_utils.R:243 (`compute_colstats`) and :225 (`compute_colSds`), and
//! R/individual_data_methods.R:13 (`configure_data.individual`, the identity for milestone 1).
//! A sparse `X` follows the sparse branches of the same functions.

use std::borrow::Cow;

use super::messages::{self, Error, Message, stop};
use super::params::{
    IndividualOptions, Params, ParamsInput, PriorMethodChoice, ResidualMethod, Unmappable,
    default_l,
};
use super::robj::{RNum, Response, Vector};
use super::weights::{may_add_null, normalize_null_weight, normalize_prior_weights};
use super::xmatrix::XMatrix;
use super::{Constructed, column_blocks, columns};
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::sparse::Csc;

/// The `data` object of class `individual`. `x` keeps the caller's data uncopied unless rows are
/// dropped for missing `y` or the null column is added.
#[derive(Clone, Debug, PartialEq)]
pub struct IndividualData<'a> {
    pub x: XMatrix<'a>,
    /// `attr(X, "scaled:center")`.
    pub x_center: Vector<'static>,
    /// `attr(X, "scaled:scale")`.
    pub x_scale: Vector<'static>,
    /// `attr(X, "d")`: the column sums of squares of the centered and scaled `X`.
    pub x_d: Vector<'static>,
    pub y: Response<'a>,
    pub mean_y: f64,
    pub n: RNum,
    pub p: RNum,
}

impl IndividualData<'_> {
    pub fn into_owned(self) -> IndividualData<'static> {
        IndividualData {
            x: self.x.into_owned(),
            y: self.y.into_owned(),
            ..self
        }
    }

    /// `scale_design_matrix(X)`: `sweep(sweep(X, 2, center, "-"), 2, scale, "/")` for a dense `X`.
    /// Returns `None` when `X` is sparse.
    pub fn standardized_dense(&self) -> Option<Mat> {
        let XMatrix::Dense(x) = &self.x else {
            return None;
        };
        let x = x.view();
        let (n, p) = (x.nrow(), x.ncol());
        let (cm, csd) = (&self.x_center.data, &self.x_scale.data);
        let mut std = Vec::with_capacity(n * p);
        for j in 0..p {
            std.extend(x.col(j).iter().map(|&v| (v - cm[j]) / csd[j]));
        }
        Some(Mat::from_vec(n, p, std).expect("n by p"))
    }
}

/// `compute_colstats(X, center, scale)` for a dense matrix without missing values.
///
/// R takes `colMeans(X, na.rm = TRUE)` for the center and `colMeans(X)` in `d`; on a matrix
/// without NaN both run the same long double sum over the same values, so one pass serves both.
/// `compute_colSds(X)` is `matrixStats::colSds(X)`, also computed once though R calls it twice.
/// Shared second half of `compute_colstats` for dense and sparse designs.
fn finalize_colstats(
    n: f64,
    means: &[f64],
    sds: &[f64],
    center: bool,
    scale: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = means.len();
    let cm = if center { means.to_vec() } else { vec![0.0; p] };
    let csd = if scale {
        sds.iter()
            .map(|&s| if s == 0.0 { 1.0 } else { s })
            .collect()
    } else {
        vec![1.0; p]
    };
    let d = (0..p)
        .map(|j| {
            let d = n * (means[j] * means[j]) + (n - 1.0) * (sds[j] * sds[j]);
            (d - n * (cm[j] * cm[j])) / (csd[j] * csd[j])
        })
        .collect();
    (cm, csd, d)
}

fn compute_colstats<P: OracleProfile>(
    x: MatRef<'_>,
    center: bool,
    scale: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.nrow() as f64;
    let means = columns(x, |block| reduce::col_means::<P>(block, false));
    let sds = columns(x, |block| reduce::col_sds(block, false));
    finalize_colstats(n, &means, &sds, center, scale)
}

/// `compute_colstats(X, center, scale)` for a sparse matrix without missing values: Matrix's
/// `colMeans`, which sums in double, and the one-pass `compute_colSds`, computed once though R
/// calls it twice, so each call's "NaNs produced" warning goes to `log`.
pub(crate) fn compute_colstats_sparse(
    x: &Csc<'_>,
    center: bool,
    scale: bool,
    log: &mut Vec<Message>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.nrow() as f64;
    let means = x.col_means();
    let radicands = x.col_sd_radicands();
    // compute_colSds runs for csd when scale is TRUE, and again for d.
    for _ in 0..1 + usize::from(scale) {
        messages::warn_sqrt(radicands.iter().copied(), log);
    }
    let sds: Vec<f64> = radicands.into_iter().map(f64::sqrt).collect();
    finalize_colstats(n, &means, &sds, center, scale)
}

/// `apply(X, 2, var)`, which turns a sparse `X` dense first; here one column at a time, with one
/// column buffer per thread.
fn column_variances<P: OracleProfile>(x: &XMatrix<'_>) -> Vec<f64> {
    match x {
        XMatrix::Dense(m) => columns(m.view(), |block| {
            (0..block.ncol())
                .map(|j| reduce::var::<P>(block.col(j), false))
                .collect()
        }),
        XMatrix::Sparse(s) => column_blocks(s.csc.nrow(), s.csc.ncol(), |cols| {
            let mut col = vec![0.0; s.csc.nrow()];
            cols.map(|j| {
                s.csc.dense_col_into(j, &mut col);
                reduce::var::<P>(&col, false)
            })
            .collect()
        }),
    }
}

/// `individual_data_constructor(X, y, ...)` as `susie()` calls it.
///
/// Messages go to `log` in R's order, including those raised before an error.
pub fn individual_data_constructor<'a, P: OracleProfile>(
    x: impl Into<XMatrix<'a>>,
    y: impl Into<Response<'a>>,
    opts: &IndividualOptions,
    log: &mut Vec<Message>,
) -> Result<Constructed<IndividualData<'a>>, Error> {
    let x = x.into();
    let y = y.into();
    let c = &opts.common;
    let supported = c.check_supported::<P>()?;
    let model_init = c.resolve_model_init(log)?;
    // An integer X fails `is.double()` too; the port reads one as doubles.
    if let XMatrix::Dense(m) = &x
        && !m.storage().is_numeric()
    {
        return Err(stop(messages::X_NOT_DOUBLE));
    }
    if let Response::Column(m) = &y
        && m.ncol() != 1
    {
        return Err(Error::Invalid(format!(
            "y is a {} by {} matrix; the port takes a vector or one column",
            m.nrow(),
            m.ncol()
        )));
    }
    if y.values().len() != x.nrow() {
        return Err(Error::Invalid(format!(
            "y has length {} but X has {} rows",
            y.values().len(),
            x.nrow()
        )));
    }
    // `susie()`'s default L sees the caller's X, before any null column.
    let l = c.l.unwrap_or_else(|| default_l(x.ncol()));

    if x.any_nan() {
        return Err(stop(messages::X_HAS_NA));
    }
    // The hint is for `is.matrix(X)`, which a sparse matrix is not.
    if !x.is_sparse() && x.nrow() >= 2 * x.ncol() {
        log.push(messages::tall_x_hint(x.nrow(), x.ncol()));
    }
    let col_vars = column_variances::<P>(&x);
    let constant: Vec<usize> = col_vars
        .iter()
        .enumerate()
        .filter(|(_, v)| **v == 0.0 || v.is_nan())
        .map(|(j, _)| j + 1)
        .collect();
    if !constant.is_empty() {
        log.push(messages::constant_columns_warning(&constant));
    }

    let (mut x, mut y) = (x, y);
    if y.values().iter().any(|v| v.is_nan()) {
        if !opts.na_rm {
            return Err(stop(messages::Y_HAS_NA));
        }
        let values = y.values();
        let kept: Vec<usize> = (0..values.len()).filter(|&i| !values[i].is_nan()).collect();
        y = y.subset(&kept);
        x = x.subset_rows(&kept, usize::from(may_add_null(c.null_weight)));
    }

    let residual_variance_lowerbound = match c.residual_variance_lowerbound {
        Some(v) => v,
        None => reduce::var::<P>(y.values(), false) / 1e4,
    };
    let mean_y = reduce::mean::<P>(y.values(), false);

    // Unmappable effects are fitted on centered and scaled X, and not with NIG.
    let (mut intercept, mut standardize) = (opts.intercept, c.standardize);
    if c.unmappable_effects != Unmappable::None {
        if !intercept {
            log.push(Message::hint(messages::UNMAPPABLE_CENTERS));
            intercept = true;
        }
        if !standardize {
            log.push(Message::hint(messages::UNMAPPABLE_SCALES));
            standardize = true;
        }
        if c.estimate_residual_method == ResidualMethod::Nig {
            return Err(stop(messages::unmappable_nig(c.unmappable_effects.r_str())));
        }
        // A grid has made the method "fixed_mixture" by now.
        if c.unmappable_effects.is_ash()
            && c.estimate_prior_method == PriorMethodChoice::Em
            && c.prior_variance_grid.is_none()
        {
            return Err(stop(messages::ASH_EM));
        }
    }

    let nw = normalize_null_weight(c.null_weight, c.prior_weights.clone(), x.ncol())?;
    if nw.add_null() {
        x = x.cbind_zero();
    }
    let (n, p) = (x.nrow(), x.ncol());
    let prior_weights = normalize_prior_weights::<P>(nw.prior_weights.clone(), p)?;

    if intercept {
        y = y.map(|v| v - mean_y);
    }

    let (cm, csd, d) = match &x {
        XMatrix::Dense(m) => compute_colstats::<P>(m.view(), intercept, standardize),
        XMatrix::Sparse(s) => compute_colstats_sparse(&s.csc, intercept, standardize, log),
    };
    let colnames = x.colnames().cloned();
    let named = |v: Vec<f64>, has_names: bool| Vector {
        data: Cow::Owned(v),
        names: if has_names { colnames.clone() } else { None },
    };
    let x_center = named(cm, intercept);
    let x_scale = named(csd, standardize);
    let x_d = named(d, true);

    let n_r = RNum::from_count(n)?;
    let params = Params::new(
        supported,
        c,
        ParamsInput {
            null_weight: nw.null_weight,
            residual_variance_lowerbound: Some(residual_variance_lowerbound),
            intercept,
            standardize,
            compute_univariate_zscore: opts.compute_univariate_zscore,
            model_init,
            ..ParamsInput::from_common(c, l, n_r, prior_weights)
        },
        log,
    )?;
    // These refusals come after every stop susieR raises itself (sparse/nan-sd-null-weight,
    // sparse/a-inf-prior-weights).
    if x.is_sparse() {
        refuse_sparse(&x_d.data, n, c.unmappable_effects)?;
    }

    Ok(Constructed {
        data: IndividualData {
            x,
            x_center,
            x_scale,
            x_d,
            y,
            mean_y,
            n: n_r,
            p: RNum::from_count(p)?,
        },
        params,
    })
}

/// What the sparse route refuses, each recorded in `sparse-gaps` or `ash-gaps`. susieR fits "inf"
/// on a sparse X through a dense standardized copy for its SVD, which the sparse route never
/// forms, and stops by accident on "ash". A NaN in
/// `d` comes from a one-pass variance that rounds below 0 on a constant non-zero column, or from
/// `n / (n - 1)` with one row; susieR then stops at "missing value where TRUE/FALSE needed" or,
/// with a fixed residual variance, returns a NaN objective.
fn refuse_sparse(d: &[f64], n: usize, unmappable: Unmappable) -> Result<(), Error> {
    if unmappable == Unmappable::Inf {
        return Err(messages::unsupported(
            "unmappable_effects with a sparse X, which susieR densifies",
        ));
    }
    if unmappable.is_ash() {
        return Err(messages::unsupported(
            "unmappable_effects = \"ash\" with a sparse X (susieR stops by accident with \
             \"argument is not a matrix\")",
        ));
    }
    if d.iter().any(|v| v.is_nan()) {
        let cause = if n == 1 {
            "a sparse X of one row, whose one-pass sd is NaN in every column (susieR fails by \
             accident)"
        } else {
            "a sparse X column whose one-pass sd is NaN (a constant column, on which susieR \
             fails by accident or returns a NaN objective)"
        };
        return Err(messages::unsupported(cause));
    }
    Ok(())
}

#[cfg(all(test, oracle_profile))]
mod tests {
    use super::*;
    use crate::data::SparseMatrix;
    use crate::rmath::profile::Host as P;

    /// The sparse variances run on threads above `PARALLEL_MIN_ELEMENTS`; each column's value must
    /// equal the one the same column gives on the calling thread.
    #[test]
    fn sparse_column_variances_on_threads_equal_one_column_at_a_time() {
        let (n, p) = (1100usize, 1000usize);
        let (mut colptr, mut rows, mut vals) = (vec![0usize], Vec::new(), Vec::new());
        let mut state = 12345u64;
        for j in 0..p {
            for i in 0..n {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if (state >> 33).is_multiple_of(50) || (j == 7 && i % 3 == 0) {
                    rows.push(i as i32);
                    vals.push(((state >> 40) % 7) as f64 * 0.1 + 0.1);
                }
            }
            colptr.push(rows.len());
        }
        let csc = Csc::new(n, p, colptr, rows, vals).expect("valid");
        let mut col = vec![0.0; n];
        let want: Vec<u64> = (0..p)
            .map(|j| {
                csc.dense_col_into(j, &mut col);
                reduce::var::<P>(&col, false).to_bits()
            })
            .collect();
        let x = XMatrix::Sparse(SparseMatrix::new(csc, None).expect("no names"));
        let got: Vec<u64> = column_variances::<P>(&x)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got, want);
    }
}
