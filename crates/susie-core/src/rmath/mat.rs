//! Column-major matrices in R's layout: element `(i, j)` sits at `i + j * nrow`.
//!
//! Original work: a container for R's column-major layout; no R source is translated here.

use std::ops::{Index, IndexMut};

/// A borrowed column-major matrix.
#[derive(Clone, Copy, Debug)]
pub struct MatRef<'a> {
    nrow: usize,
    ncol: usize,
    data: &'a [f64],
}

impl<'a> MatRef<'a> {
    /// Returns `None` when `data.len() != nrow * ncol`.
    pub fn new(nrow: usize, ncol: usize, data: &'a [f64]) -> Option<MatRef<'a>> {
        (nrow.checked_mul(ncol)? == data.len()).then_some(MatRef { nrow, ncol, data })
    }

    pub fn nrow(&self) -> usize {
        self.nrow
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn data(&self) -> &'a [f64] {
        self.data
    }

    pub fn col(&self, j: usize) -> &'a [f64] {
        &self.data[j * self.nrow..(j + 1) * self.nrow]
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i + j * self.nrow]
    }

    /// `t(self)`: the `ncol` by `nrow` transpose.
    pub fn transpose(&self) -> Mat {
        let mut out = Mat::zeros(self.ncol, self.nrow);
        let d = out.data_mut();
        for j in 0..self.ncol {
            for i in 0..self.nrow {
                d[j + i * self.ncol] = self.data[i + j * self.nrow];
            }
        }
        out
    }

    /// `self[, keep]`: the columns named by `keep`, in order.
    pub fn columns(&self, keep: &[usize]) -> Mat {
        let mut out = Mat::zeros(self.nrow, keep.len());
        for (dst, &src) in keep.iter().enumerate() {
            out.col_mut(dst).copy_from_slice(self.col(src));
        }
        out
    }
}

/// An owned column-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    nrow: usize,
    ncol: usize,
    data: Vec<f64>,
}

impl Mat {
    pub fn zeros(nrow: usize, ncol: usize) -> Mat {
        Mat {
            nrow,
            ncol,
            data: vec![0.0; nrow.checked_mul(ncol).expect("matrix dimensions overflow")],
        }
    }

    /// Returns `None` when `data.len() != nrow * ncol`.
    pub fn from_vec(nrow: usize, ncol: usize, data: Vec<f64>) -> Option<Mat> {
        (nrow.checked_mul(ncol)? == data.len()).then_some(Mat { nrow, ncol, data })
    }

    pub fn nrow(&self) -> usize {
        self.nrow
    }

    pub fn ncol(&self) -> usize {
        self.ncol
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.nrow..(j + 1) * self.nrow]
    }

    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.data[j * self.nrow..(j + 1) * self.nrow]
    }

    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    pub fn as_ref(&self) -> MatRef<'_> {
        MatRef {
            nrow: self.nrow,
            ncol: self.ncol,
            data: &self.data,
        }
    }

    pub fn transpose(&self) -> Mat {
        self.as_ref().transpose()
    }

    pub fn columns(&self, keep: &[usize]) -> Mat {
        self.as_ref().columns(keep)
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = f64;

    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[i + j * self.nrow]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[i + j * self.nrow]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "matrix dimensions overflow")]
    fn zeros_rejects_dimensions_that_wrap_to_zero() {
        Mat::zeros(usize::MAX / 2 + 1, 2);
    }

    #[test]
    fn transpose_and_columns_match_column_major_layout() {
        let m = Mat::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose();
        assert_eq!((t.nrow(), t.ncol()), (3, 2));
        assert_eq!(t.data(), &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        let sub = m.columns(&[2, 0]);
        assert_eq!((sub.nrow(), sub.ncol()), (2, 2));
        assert_eq!(sub.data(), &[5.0, 6.0, 1.0, 2.0]);
    }
}
