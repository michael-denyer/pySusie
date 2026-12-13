//! Reference matrices, panel lists and the RSS transformations of factor matrices.
//!
//! Derived from: susieR 4134b03 `R/susie_constructors.R` (`summary_stats_constructor`)
//! and `R/susie_utils.R` (`standardize_X`).

use std::borrow::Cow;

use crate::data::messages::{self, Error, Message, na_condition};
use crate::data::robj::{Dimnames, Matrix};
use crate::rmath::ops::{self, SafeCorNa};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;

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

pub(crate) type RawPanel<'a> = Panel<ReferenceMatrix<'a>, Matrix<'a>>;
pub(crate) type NumericPanel<'a> = Panel<Matrix<'a>, Matrix<'a>>;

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
pub(crate) enum Reference<'a> {
    One(RawPanel<'a>),
    List(Panels<'a>),
}

impl Reference<'_> {
    /// `ncol(R)`, or `ncol(R[[1]])` for a list, which `susie_rss()`'s default L reads. `None` for
    /// an empty list, where R's `R[[1]]` is out of bounds.
    pub(super) fn ncol(&self) -> Option<usize> {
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
pub(super) fn center_or_correlate<'a, P: OracleProfile>(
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
