//! Compressed sparse column matrices and the Matrix package's arithmetic on them, in its order of
//! operations.
//!
//! Derived from: Matrix 1.7-4 src/matmult.c and src/sparse.c (`R_sparse_matmult`,
//! `R_sparse_marginsum`, `Csparse_colsum`), its bundled CHOLMOD `cholmod_sdmult.c` and
//! `t_cholmod_aat_worker.c` for sparse products, and susieR 4134b03 `R/susie_utils.R:214-233`
//! (`apply_nonzeros`, `compute_colSds`). The order of operations rests on the call graph and
//! the instructions of the oracle's `Matrix.so`
//! (double-precision SSE only, no x87 and no fused multiply-add in these loops) and on the
//! sparse oracle fixtures. The macOS arm64 oracle's clang fuses the product updates of
//! `rd_cholmod_sdmult_worker` and `rd_cholmod_aat_worker`
//! ([`FusedSite::SparseProduct`]).
//!
//! - `X %*% B` (`cholmod_sdmult`, no transpose): each output column starts at `+0`, and the
//!   columns of `X` add `x[k] * B[j]` into row `i[k]` in column order, stored entries in order.
//! - `crossprod(y, X)` (`cholmod_sdmult`, transposed): each column of `X` sums `x[k] * y[i[k]]`
//!   in a double that starts at `+0`.
//! - `colSums(X)` sums the stored entries of each column in a double from `+0`, and `colMeans(X)`
//!   divides that sum by `nrow(X)`. Dense `colMeans` sums in long double; this one does not.
//!
//! Explicit zeros take part as stored, as they do in Matrix.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::rmath::blas::for_each_chunk;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::{FusedSite, OracleProfile};

/// Why slots do not form a compressed sparse column matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CscError {
    /// The column pointers do not start at 0, decrease, or do not end at the number of entries.
    Pointers(String),
    /// A row index lies outside the rows.
    RowIndex { col: usize, row: i64 },
    /// Two entries of a column share a row.
    Duplicate { col: usize, row: i64 },
    /// The row indices of a column are not in increasing order.
    Unsorted { col: usize },
}

impl std::fmt::Display for CscError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CscError::Pointers(why) => write!(f, "the column pointers {why}"),
            CscError::RowIndex { col, row } => {
                write!(
                    f,
                    "column {} has row index {row}, outside the rows",
                    col + 1
                )
            }
            CscError::Duplicate { col, row } => {
                write!(f, "column {} holds row index {row} twice", col + 1)
            }
            CscError::Unsorted { col } => {
                write!(
                    f,
                    "the row indices of column {} are not increasing",
                    col + 1
                )
            }
        }
    }
}

/// Why slots do not form a compressed sparse row matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsrError {
    /// The CSR slots fail as the CSC slots of the transpose, where a column is a row.
    Rows(CscError),
    /// The CSC slots built from valid CSR slots fail.
    Csc(CscError),
}

impl std::fmt::Display for CsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Reported in the CSR's own terms: a "column" of the transpose is a row.
        match self {
            CsrError::Rows(CscError::Duplicate { col, row }) => {
                write!(f, "row {} holds column index {row} twice", col + 1)
            }
            CsrError::Rows(CscError::RowIndex { col, row }) => {
                write!(
                    f,
                    "row {} has column index {row}, outside the columns",
                    col + 1
                )
            }
            CsrError::Rows(CscError::Pointers(why)) => {
                // Swaps the words, so "2 row indices" and "describe 3 rows" read as the CSR's.
                let why = why
                    .replace("columns", "\0")
                    .replace("row", "column")
                    .replace('\0', "rows");
                write!(f, "the row pointers {why}")
            }
            CsrError::Rows(other) | CsrError::Csc(other) => other.fmt(f),
        }
    }
}

fn validate_pointers(
    nrow: usize,
    ncol: usize,
    p: &[usize],
    rowind_len: usize,
    values_len: usize,
) -> Result<(), CscError> {
    if p.len().checked_sub(1) != Some(ncol) {
        return Err(CscError::Pointers(format!(
            "have length {} for {} columns",
            p.len(),
            ncol
        )));
    }
    if p[0] != 0 {
        return Err(CscError::Pointers("do not start at 0".into()));
    }
    if p.windows(2).any(|w| w[0] > w[1]) {
        return Err(CscError::Pointers("decrease".into()));
    }
    let n_entries = p[ncol];
    if rowind_len != n_entries || values_len != n_entries {
        return Err(CscError::Pointers(format!(
            "end at {n_entries}, but there are {} row indices and {} values",
            rowind_len, values_len
        )));
    }
    if nrow > i32::MAX as usize {
        return Err(CscError::Pointers(format!(
            "describe {} rows, more than an R integer holds",
            nrow
        )));
    }
    Ok(())
}

/// An `nrow` by `ncol` matrix in compressed sparse column form: column `j` holds the entries
/// `colptr[j]..colptr[j + 1]` of `rowind` (0-based rows, strictly increasing) and `values`.
#[derive(Clone, Debug, PartialEq)]
pub struct Csc<'a> {
    nrow: usize,
    ncol: usize,
    colptr: Cow<'a, [usize]>,
    rowind: Cow<'a, [i32]>,
    values: Cow<'a, [f64]>,
}

impl<'a> Csc<'a> {
    /// Checks the slots as Matrix's validity method does for a `dgCMatrix`.
    pub fn new(
        nrow: usize,
        ncol: usize,
        colptr: impl Into<Cow<'a, [usize]>>,
        rowind: impl Into<Cow<'a, [i32]>>,
        values: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Csc<'a>, CscError> {
        let colptr = colptr.into();
        let rowind = rowind.into();
        let values = values.into();
        validate_pointers(nrow, ncol, &colptr, rowind.len(), values.len())?;
        let x = Csc {
            nrow,
            ncol,
            colptr,
            rowind,
            values,
        };
        x.validate_rows()?;
        Ok(x)
    }

    /// [`Csc::new`] after sorting each column's entries by row. Sorting moves entries and adds
    /// nothing, so the matrix is the one the slots describe. Two entries of one row still fail.
    pub fn sorted(
        nrow: usize,
        ncol: usize,
        colptr: Vec<usize>,
        mut rowind: Vec<i32>,
        mut values: Vec<f64>,
    ) -> Result<Csc<'static>, CscError> {
        validate_pointers(nrow, ncol, &colptr, rowind.len(), values.len())?;
        for j in 0..ncol {
            let (a, b) = (colptr[j], colptr[j + 1]);
            if rowind[a..b].windows(2).any(|w| w[0] > w[1]) {
                let mut pairs: Vec<(i32, f64)> = rowind[a..b]
                    .iter()
                    .copied()
                    .zip(values[a..b].iter().copied())
                    .collect();
                pairs.sort_by_key(|&(r, _)| r);
                for (k, (r, v)) in pairs.into_iter().enumerate() {
                    rowind[a + k] = r;
                    values[a + k] = v;
                }
            }
        }
        let x = Csc {
            nrow,
            ncol,
            colptr: Cow::Owned(colptr),
            rowind: Cow::Owned(rowind),
            values: Cow::Owned(values),
        };
        x.validate_rows()?;
        Ok(x)
    }

    /// The CSC form of an `nrow` by `ncol` CSR matrix: a counting sort of the entries by column,
    /// so each column's rows come out in increasing order. Two entries of one position still
    /// fail.
    pub fn from_csr(
        nrow: usize,
        ncol: usize,
        indptr: &[usize],
        indices: &[i32],
        data: &[f64],
    ) -> Result<Csc<'static>, CsrError> {
        // The row pointers have the shape of CSC column pointers of the transpose.
        let rows = Csc::new(ncol, nrow, indptr, indices, data).or_else(|e| match e {
            CscError::Unsorted { .. } => {
                Csc::sorted(ncol, nrow, indptr.to_vec(), indices.to_vec(), data.to_vec())
            }
            other => Err(other),
        });
        let rows = rows.map_err(CsrError::Rows)?;
        let nnz = rows.nnz();
        let mut colptr = vec![0usize; ncol + 1];
        for &c in rows.rowind() {
            colptr[c as usize + 1] += 1;
        }
        for j in 0..ncol {
            colptr[j + 1] += colptr[j];
        }
        let mut next = colptr.clone();
        let mut rowind = vec![0i32; nnz];
        let mut values = vec![0.0; nnz];
        for i in 0..nrow {
            let (cs, vs) = rows.col(i);
            for (&c, &v) in cs.iter().zip(vs) {
                let k = next[c as usize];
                rowind[k] = i as i32;
                values[k] = v;
                next[c as usize] += 1;
            }
        }
        Csc::new(nrow, ncol, colptr, rowind, values).map_err(CsrError::Csc)
    }

    fn validate_rows(&self) -> Result<(), CscError> {
        for j in 0..self.ncol {
            let (rows, _) = self.col(j);
            for (k, &r) in rows.iter().enumerate() {
                if r < 0 || r as usize >= self.nrow {
                    return Err(CscError::RowIndex {
                        col: j,
                        row: i64::from(r),
                    });
                }
                if k > 0 && r <= rows[k - 1] {
                    return Err(if r == rows[k - 1] {
                        CscError::Duplicate {
                            col: j,
                            row: i64::from(r),
                        }
                    } else {
                        CscError::Unsorted { col: j }
                    });
                }
            }
        }
        Ok(())
    }

    pub fn nrow(&self) -> usize {
        self.nrow
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    /// The number of stored entries, explicit zeros included.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn colptr(&self) -> &[usize] {
        &self.colptr
    }

    pub fn rowind(&self) -> &[i32] {
        &self.rowind
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn is_borrowed(&self) -> bool {
        matches!(self.values, Cow::Borrowed(_))
    }

    /// The row indices and values of column `j`.
    pub fn col(&self, j: usize) -> (&[i32], &[f64]) {
        let (a, b) = (self.colptr[j], self.colptr[j + 1]);
        (&self.rowind[a..b], &self.values[a..b])
    }

    /// Matrix's sparse symmetry test, ignoring dimnames and explicit zero entries.
    pub fn is_symmetric(&self) -> bool {
        self.nrow == self.ncol
            && (0..self.ncol).all(|j| {
                let (indices, values) = self.col(j);
                indices.iter().zip(values).all(|(&i, &value)| {
                    let (mirror_indices, mirror_values) = self.col(i as usize);
                    let opposite = mirror_indices
                        .binary_search(&(j as i32))
                        .map_or(0.0, |k| mirror_values[k]);
                    value == opposite || (value.is_nan() && opposite.is_nan())
                })
            })
    }

    /// Column `j` written into `out`, which has one element per row.
    pub fn dense_col_into(&self, j: usize, out: &mut [f64]) {
        out.fill(0.0);
        let (rows, vals) = self.col(j);
        for (&r, &v) in rows.iter().zip(vals) {
            out[r as usize] = v;
        }
    }

    /// The columns `cols` as a dense `nrow` by `cols.len()` matrix, as `as.matrix(X[, cols])`.
    pub fn dense_cols(&self, cols: &[usize]) -> Mat {
        let n = self.nrow;
        let mut out = Mat::zeros(n, cols.len());
        for (k, &j) in cols.iter().enumerate() {
            self.dense_col_into(j, &mut out.data_mut()[k * n..(k + 1) * n]);
        }
        out
    }

    /// The rows `rows`, which increase, as `X[rows, , drop = FALSE]`.
    pub fn subset_rows(&self, rows: &[usize]) -> Csc<'static> {
        let mut new_index = vec![-1i32; self.nrow];
        for (k, &r) in rows.iter().enumerate() {
            new_index[r] = k as i32;
        }
        let mut colptr = Vec::with_capacity(self.ncol + 1);
        colptr.push(0);
        let mut rowind = Vec::new();
        let mut values = Vec::new();
        for j in 0..self.ncol {
            let (rs, vs) = self.col(j);
            for (&r, &v) in rs.iter().zip(vs) {
                let k = new_index[r as usize];
                if k >= 0 {
                    rowind.push(k);
                    values.push(v);
                }
            }
            colptr.push(rowind.len());
        }
        Csc::sorted(rows.len(), self.ncol, colptr, rowind, values)
            .expect("a row subset of a valid matrix is valid")
    }

    /// `cbind(X, 0)`: one more column, with no entries. Only the column pointers are copied;
    /// the row indices and values stay where they are.
    pub fn cbind_zero(self) -> Csc<'a> {
        let mut colptr = self.colptr.into_owned();
        colptr.push(*colptr.last().expect("at least one pointer"));
        Csc {
            nrow: self.nrow,
            ncol: self.ncol + 1,
            colptr: Cow::Owned(colptr),
            rowind: self.rowind,
            values: self.values,
        }
    }

    /// The same matrix, borrowing this one's slots.
    pub fn borrowed(&self) -> Csc<'_> {
        Csc {
            nrow: self.nrow,
            ncol: self.ncol,
            colptr: Cow::Borrowed(&self.colptr),
            rowind: Cow::Borrowed(&self.rowind),
            values: Cow::Borrowed(&self.values),
        }
    }

    pub fn into_owned(self) -> Csc<'static> {
        Csc {
            nrow: self.nrow,
            ncol: self.ncol,
            colptr: Cow::Owned(self.colptr.into_owned()),
            rowind: Cow::Owned(self.rowind.into_owned()),
            values: Cow::Owned(self.values.into_owned()),
        }
    }

    /// `X %*% b` for a vector `b` of length `ncol`: `cholmod_sdmult` without transpose.
    pub fn xb<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        assert_eq!(b.len(), self.ncol, "b has one entry per column");
        let mut y = vec![0.0; self.nrow];
        self.add_xb::<P>(b, &mut y);
        y
    }

    fn add_xb<P: OracleProfile>(&self, b: &[f64], y: &mut [f64]) {
        for (j, &bj) in b.iter().enumerate() {
            let (rows, vals) = self.col(j);
            for (&r, &v) in rows.iter().zip(vals) {
                y[r as usize] = P::add_mul(FusedSite::SparseProduct, y[r as usize], v, bj);
            }
        }
    }

    /// `X %*% B` for an `ncol` by `k` matrix `B`, column by column of `B` as `cholmod_sdmult`
    /// computes it. Columns of the result are independent, so they may run on threads.
    pub fn xm<P: OracleProfile>(&self, m: MatRef<'_>, threads: usize) -> Mat {
        assert_eq!(m.nrow(), self.ncol, "B has one row per column of X");
        let (n, k) = (self.nrow, m.ncol());
        let mut out = Mat::zeros(n, k);
        if n == 0 {
            return out;
        }
        for_each_chunk(out.data_mut(), n, threads, |first, chunk| {
            for (c, col) in chunk.chunks_mut(n).enumerate() {
                self.add_xb::<P>(m.col(first + c), col);
            }
        });
        out
    }

    /// `crossprod(y, X)`, one entry per column: `cholmod_sdmult` transposed. Columns are
    /// independent, so they may run on threads.
    pub fn xty<P: OracleProfile>(&self, y: &[f64], threads: usize) -> Vec<f64> {
        assert_eq!(y.len(), self.nrow, "y has one entry per row");
        let col = |j: usize| {
            let (rows, vals) = self.col(j);
            let mut s = 0.0;
            for (&r, &v) in rows.iter().zip(vals) {
                s = P::add_mul(FusedSite::SparseProduct, s, v, y[r as usize]);
            }
            s
        };
        let mut out = vec![0.0; self.ncol];
        for_each_chunk(&mut out, 1, threads, |first, chunk| {
            for (c, o) in chunk.iter_mut().enumerate() {
                *o = col(first + c);
            }
        });
        out
    }

    /// `crossprod(X)` via Matrix's `cholmod_aat`. Only stored entries contribute. The first
    /// product in each cell is assigned directly, and later rows update it in row order.
    pub fn crossprod_self<P: OracleProfile>(&self) -> Option<Mat> {
        let p = self.ncol;
        let len = p.checked_mul(p)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;
        data.resize(len, 0.0);
        let mut seen = Vec::new();
        seen.try_reserve_exact(len).ok()?;
        seen.resize(len, false);
        let mut rows = BTreeMap::<_, Vec<_>>::new();
        for j in 0..p {
            let (indices, values) = self.col(j);
            for (&i, &value) in indices.iter().zip(values) {
                rows.entry(i).or_default().push((j, value));
            }
        }
        for entries in rows.into_values() {
            for (k, &(j, xj)) in entries.iter().enumerate() {
                for &(i, xi) in &entries[..=k] {
                    let offset = i + j * p;
                    if seen[offset] {
                        data[offset] = P::add_mul(FusedSite::SparseProduct, data[offset], xi, xj);
                    } else {
                        data[offset] = xi * xj;
                        seen[offset] = true;
                    }
                }
            }
        }
        for j in 0..p {
            for i in 0..j {
                data[j + i * p] = data[i + j * p];
            }
        }
        Mat::from_vec(p, p, data)
    }

    /// `colSums(X)`.
    pub fn col_sums(&self) -> Vec<f64> {
        self.col_sums_of(|v| v)
    }

    fn col_sums_of(&self, f: impl Fn(f64) -> f64) -> Vec<f64> {
        (0..self.ncol)
            .map(|j| {
                let mut s = 0.0;
                for &v in self.col(j).1 {
                    s += f(v);
                }
                s
            })
            .collect()
    }

    /// `colMeans(X)`, with or without `na.rm`: X holds no missing value when it is called.
    pub fn col_means(&self) -> Vec<f64> {
        let n = self.nrow as f64;
        self.col_sums().into_iter().map(|s| s / n).collect()
    }

    /// What susieR's `compute_colSds(X)` takes the square root of for a sparse `X`:
    /// `d * n / (n - 1)` with `d = colMeans(Y) - colMeans(X)^2` and `Y` the squared entries. The
    /// one-pass formula can round to a small negative `d` on a column of one value.
    pub fn col_sd_radicands(&self) -> Vec<f64> {
        let n = self.nrow as f64;
        let means = self.col_means();
        // apply_nonzeros(X, u^2) keeps every stored entry, and R's u^2 is u * u.
        let mean_sq = self.col_sums_of(|v| v * v).into_iter().map(|s| s / n);
        mean_sq
            .zip(means)
            .map(|(m2, m)| (m2 - m * m) * n / (n - 1.0))
            .collect()
    }

    /// susieR's `compute_colSds(X)` for a sparse `X`, the square roots of
    /// [`Csc::col_sd_radicands`]: NaN where one is negative.
    pub fn col_sds(&self) -> Vec<f64> {
        self.col_sd_radicands().into_iter().map(f64::sqrt).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Csc<'static> {
        // [[1, 0, 4], [0, 0, 5], [2, 3, 0]]
        Csc::new(
            3,
            3,
            vec![0, 2, 3, 5],
            vec![0, 2, 2, 0, 1],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap()
    }

    #[test]
    fn sparse_products_and_sums_on_a_small_matrix() {
        use super::super::profile::Binary64;

        let x = example();
        assert_eq!(
            x.xb::<Binary64>(&[1.0, 10.0, 100.0]),
            vec![401.0, 500.0, 32.0]
        );
        assert_eq!(
            x.xty::<Binary64>(&[1.0, 10.0, 100.0], 1),
            vec![201.0, 300.0, 54.0]
        );
        assert_eq!(x.col_sums(), vec![3.0, 3.0, 9.0]);
        assert_eq!(x.col_means(), vec![1.0, 1.0, 3.0]);
        let m = Mat::from_vec(3, 2, vec![1.0, 10.0, 100.0, 1.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            x.xm::<Binary64>(m.as_ref(), 2).data(),
            &[401.0, 500.0, 32.0, 1.0, 0.0, 2.0]
        );
        assert_eq!(
            x.dense_cols(&[2, 0]).data(),
            &[4.0, 5.0, 0.0, 1.0, 0.0, 2.0]
        );
    }

    #[test]
    fn sparse_products_of_a_matrix_without_rows_run_on_threads() {
        use super::super::profile::Binary64;

        let x = Csc::new(0, 3, vec![0, 0, 0, 0], vec![], vec![]).unwrap();
        let m = Mat::from_vec(3, 2, vec![1.0; 6]).unwrap();
        for threads in 1..=3 {
            let out = x.xm::<Binary64>(m.as_ref(), threads);
            assert_eq!((out.nrow(), out.ncol()), (0, 2));
            assert_eq!(x.xty::<Binary64>(&[], threads), vec![0.0; 3]);
        }
    }

    #[test]
    fn sparse_slots_are_checked_as_matrix_checks_them() {
        let bad = |p: Vec<usize>, i: Vec<i32>| Csc::new(3, 2, p, i, vec![1.0; 2]).unwrap_err();
        assert!(matches!(
            bad(vec![0, 2, 2], vec![1, 0]),
            CscError::Unsorted { col: 0 }
        ));
        assert!(matches!(
            bad(vec![0, 2, 2], vec![1, 1]),
            CscError::Duplicate { col: 0, row: 1 }
        ));
        assert!(matches!(
            bad(vec![0, 1, 2], vec![0, 3]),
            CscError::RowIndex { col: 1, row: 3 }
        ));
        assert!(matches!(
            bad(vec![1, 1, 2], vec![0, 1]),
            CscError::Pointers(_)
        ));
        let sorted = Csc::sorted(3, 2, vec![0, 2, 2], vec![2, 0], vec![5.0, 7.0]).unwrap();
        assert_eq!(sorted.col(0), (&[0, 2][..], &[7.0, 5.0][..]));
        assert!(matches!(
            Csc::sorted(3, 2, vec![0, 2, 2], vec![1, 1], vec![5.0, 7.0]),
            Err(CscError::Duplicate { .. })
        ));
    }

    #[test]
    fn csr_slots_become_the_csc_matrix_they_describe() {
        // example() by rows, with the first row's columns out of order.
        let x = Csc::from_csr(
            3,
            3,
            &[0, 2, 3, 5],
            &[2, 0, 2, 0, 1],
            &[4.0, 1.0, 5.0, 2.0, 3.0],
        )
        .unwrap();
        assert_eq!(x, example());
        assert!(!x.is_borrowed());
        let empty = Csc::from_csr(2, 0, &[0, 0, 0], &[], &[]).unwrap();
        assert_eq!((empty.nrow(), empty.ncol(), empty.nnz()), (2, 0, 0));
    }

    #[test]
    fn csr_errors_name_rows_and_columns() {
        let bad = |nrow: usize, ncol: usize, p: &[usize], i: &[i32]| {
            let x = vec![1.0; i.len()];
            Csc::from_csr(nrow, ncol, p, i, &x).unwrap_err().to_string()
        };
        assert_eq!(
            bad(2, 3, &[0, 2, 2], &[1, 1]),
            "row 1 holds column index 1 twice"
        );
        assert_eq!(
            bad(2, 3, &[0, 1, 2], &[0, 3]),
            "row 2 has column index 3, outside the columns"
        );
        assert_eq!(bad(2, 3, &[0, 2, 1], &[0]), "the row pointers decrease");
        assert_eq!(
            bad(3, 3, &[0, 1, 2], &[0, 1]),
            "the row pointers have length 3 for 3 rows"
        );
        assert_eq!(
            bad(2, 3, &[1, 1, 2], &[0, 1]),
            "the row pointers do not start at 0"
        );
        assert_eq!(
            bad(2, 3, &[0, 1, 1], &[0, 1]),
            "the row pointers end at 1, but there are 2 column indices and 2 values"
        );
        let wide = i32::MAX as usize + 1;
        assert_eq!(
            bad(1, wide, &[0, 0], &[]),
            format!("the row pointers describe {wide} columns, more than an R integer holds")
        );
        // A failure of the CSC slots keeps the CSC terms.
        assert_eq!(
            CsrError::Csc(CscError::Pointers("decrease".into())).to_string(),
            "the column pointers decrease"
        );
    }

    #[test]
    fn sparse_row_subset_and_null_column() {
        let x = example().subset_rows(&[0, 2]).cbind_zero();
        assert_eq!((x.nrow(), x.ncol()), (2, 4));
        assert_eq!(
            x.dense_cols(&[0, 1, 2, 3]).data(),
            &[1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn sparse_one_pass_sd_rounds_below_zero_on_a_constant_column() {
        // compute_colSds on 200 entries of 0.1 gives d = -8.67e-18 on the oracle, so NaN.
        let n = 200;
        let x = Csc::new(
            n,
            1,
            vec![0, n],
            (0..n as i32).collect::<Vec<_>>(),
            vec![0.1; n],
        )
        .unwrap();
        assert!(x.col_sds()[0].is_nan());
    }
}
