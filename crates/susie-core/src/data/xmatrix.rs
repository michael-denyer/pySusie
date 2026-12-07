//! The `X` of individual data: a dense matrix, or a sparse one that is never densified.
//!
//! Original work: the type that lets `susie()` take either form, so every reader of `X` names
//! what it does with a sparse matrix. The sparse arithmetic is in [`crate::rmath::sparse`].

use super::messages::Error;
use super::robj::{Dimnames, Matrix, cbind_zero_dimnames};
use crate::rmath::sparse::Csc;

/// A sparse `X` with its `dimnames`, as a `dgCMatrix` holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseMatrix<'a> {
    pub csc: Csc<'a>,
    pub dimnames: Option<Dimnames>,
}

impl<'a> SparseMatrix<'a> {
    pub fn new(csc: Csc<'a>, dimnames: Option<Dimnames>) -> Result<SparseMatrix<'a>, Error> {
        if let Some(dn) = &dimnames {
            let bad_rows = dn.rows.as_ref().is_some_and(|r| r.len() != csc.nrow());
            let bad_cols = dn.cols.as_ref().is_some_and(|c| c.len() != csc.ncol());
            if bad_rows || bad_cols {
                return Err(Error::Invalid(
                    "dimnames do not match the matrix dimensions".into(),
                ));
            }
        }
        Ok(SparseMatrix { csc, dimnames })
    }
}

/// `X` as `susie()` takes it.
#[derive(Clone, Debug, PartialEq)]
pub enum XMatrix<'a> {
    Dense(Matrix<'a>),
    Sparse(SparseMatrix<'a>),
}

impl<'a> From<Matrix<'a>> for XMatrix<'a> {
    fn from(m: Matrix<'a>) -> XMatrix<'a> {
        XMatrix::Dense(m)
    }
}

impl<'a> From<SparseMatrix<'a>> for XMatrix<'a> {
    fn from(m: SparseMatrix<'a>) -> XMatrix<'a> {
        XMatrix::Sparse(m)
    }
}

impl<'a> XMatrix<'a> {
    pub fn into_owned(self) -> XMatrix<'static> {
        match self {
            Self::Dense(m) => XMatrix::Dense(m.into_owned()),
            Self::Sparse(m) => XMatrix::Sparse(SparseMatrix {
                csc: m.csc.into_owned(),
                dimnames: m.dimnames,
            }),
        }
    }

    pub fn nrow(&self) -> usize {
        match self {
            XMatrix::Dense(m) => m.nrow(),
            XMatrix::Sparse(s) => s.csc.nrow(),
        }
    }

    pub fn ncol(&self) -> usize {
        match self {
            XMatrix::Dense(m) => m.ncol(),
            XMatrix::Sparse(s) => s.csc.ncol(),
        }
    }

    pub fn dimnames(&self) -> Option<&Dimnames> {
        match self {
            XMatrix::Dense(m) => m.dimnames.as_ref(),
            XMatrix::Sparse(s) => s.dimnames.as_ref(),
        }
    }

    pub fn colnames(&self) -> Option<&Vec<String>> {
        self.dimnames()?.cols.as_ref()
    }

    pub fn is_sparse(&self) -> bool {
        matches!(self, XMatrix::Sparse(_))
    }

    /// True when the caller's values are read in place, uncopied.
    pub fn is_borrowed(&self) -> bool {
        match self {
            XMatrix::Dense(m) => m.is_borrowed(),
            XMatrix::Sparse(s) => s.csc.is_borrowed(),
        }
    }

    /// The same matrix, borrowing this one's values.
    pub fn borrowed(&self) -> XMatrix<'_> {
        match self {
            XMatrix::Dense(m) => XMatrix::Dense(
                Matrix::from_parts(m.nrow(), m.ncol(), m.data().into(), m.dimnames.clone())
                    .with_storage(m.storage()),
            ),
            XMatrix::Sparse(s) => XMatrix::Sparse(SparseMatrix {
                csc: s.csc.borrowed(),
                dimnames: s.dimnames.clone(),
            }),
        }
    }

    /// `anyNA(X)`: for a sparse matrix, `anyNA(X@x)`.
    pub(crate) fn any_nan(&self) -> bool {
        match self {
            XMatrix::Dense(m) => m.data().iter().any(|v| v.is_nan()),
            XMatrix::Sparse(s) => s.csc.values().iter().any(|v| v.is_nan()),
        }
    }

    /// `X[rows, , drop = FALSE]`, leaving room for one more column when `spare_cols` is 1.
    pub(crate) fn subset_rows(&self, rows: &[usize], spare_cols: usize) -> XMatrix<'static> {
        match self {
            XMatrix::Dense(m) => XMatrix::Dense(m.subset_rows(rows, spare_cols)),
            XMatrix::Sparse(s) => XMatrix::Sparse(SparseMatrix {
                csc: s.csc.subset_rows(rows),
                dimnames: s.dimnames.as_ref().map(|dn| Dimnames {
                    rows: dn
                        .rows
                        .as_ref()
                        .map(|r| rows.iter().map(|&i| r[i].clone()).collect()),
                    cols: dn.cols.clone(),
                }),
            }),
        }
    }

    /// `cbind(X, 0)`.
    pub(crate) fn cbind_zero(self) -> XMatrix<'a> {
        match self {
            XMatrix::Dense(m) => XMatrix::Dense(m.cbind_zero()),
            XMatrix::Sparse(s) => XMatrix::Sparse(SparseMatrix {
                dimnames: cbind_zero_dimnames(s.dimnames.as_ref()),
                csc: s.csc.cbind_zero(),
            }),
        }
    }
}
