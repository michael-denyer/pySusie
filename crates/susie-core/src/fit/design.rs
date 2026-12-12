//! Products with the standardized design matrix, computed from the unstandardized `X` and its
//! `scaled:center` and `scaled:scale` attributes.
//!
//! Derived from: susieR 4134b03 `R/sparse_multiplication.R` (`compute_Xb`, `compute_Xty`,
//! `compute_MXt`), for an ordinary dense matrix, a sparse one and a trend-filtering matrix, and
//! `R/susie_trendfilter_utils.R` (`compute_tf_Xb`, `compute_tf_Xty`).

use crate::data::individual::compute_colstats_sparse;
use crate::data::messages::warn_sqrt;
use crate::data::trend::TrendFilterData;
use crate::data::{IndividualData, Message, XMatrix};
use crate::rmath::blas;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::matprod::{Operand, Scanned, crossprod, matprod, tcrossprod};
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::sparse::Csc;

/// What `X` is: a matrix held in memory, a sparse matrix, whose products are the Matrix
/// package's, or the trend-filtering basis of an order, whose products are running sums.
#[derive(Clone, Copy, Debug)]
enum Basis<'a> {
    Dense(Scanned<'a>),
    Sparse(&'a Csc<'a>),
    Trend { order: u32 },
}

/// `data$X` with the attributes the products read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Design<'a> {
    x: Basis<'a>,
    /// `attr(X, "scaled:center")`.
    cm: &'a [f64],
    /// `attr(X, "scaled:scale")`.
    csd: &'a [f64],
    threads: usize,
}

fn matrix(nrow: usize, ncol: usize, data: &[f64]) -> Operand<'_> {
    Operand::Matrix(MatRef::new(nrow, ncol, data).expect("the dimensions cover the data"))
}

impl<'a> Design<'a> {
    pub(crate) fn new(data: &'a IndividualData<'a>) -> Design<'a> {
        let max = blas::max_threads();
        let (x, work) = match &data.x {
            XMatrix::Dense(m) => (Basis::Dense(Scanned::new(m.view())), m.nrow() * m.ncol()),
            XMatrix::Sparse(s) => (Basis::Sparse(&s.csc), s.csc.nnz()),
        };
        Design {
            x,
            cm: &data.x_center.data,
            csd: &data.x_scale.data,
            threads: blas::threads_for(work, max),
        }
    }

    pub(crate) fn trend(data: &'a TrendFilterData) -> Design<'a> {
        Design {
            x: Basis::Trend { order: data.order },
            cm: &data.x_center,
            csd: &data.x_scale,
            threads: 1,
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// `compute_Xb(X, b)`: the standardized `X` times `b`, as
    /// `tcrossprod(X, t(b / csd)) - sum(cm * b / csd)`.
    pub(crate) fn xb<P: OracleProfile>(&self, b: &[f64]) -> Vec<f64> {
        let scaled: Vec<f64> = b.iter().zip(self.csd).map(|(&b, &s)| b / s).collect();
        let xb = match self.x {
            Basis::Dense(x) => tcrossprod::<P>(
                Operand::Scanned(x),
                matrix(1, scaled.len(), &scaled),
                self.threads,
            )
            .expect("b has one entry per column of X")
            .into_vec(),
            // A sparse `X %*% b` runs over the columns in order into each row, so it stays on
            // one thread.
            Basis::Sparse(x) => x.xb::<P>(&scaled),
            Basis::Trend { order } => tf_xb::<P>(order, scaled),
        };
        let terms: Vec<f64> = (0..b.len())
            .map(|j| self.cm[j] * b[j] / self.csd[j])
            .collect();
        let center = reduce::sum::<P>(&terms, false);
        xb.iter().map(|&v| v - center).collect()
    }

    /// `compute_Xty(X, y)`: the standardized `X` transposed times `y`, as
    /// `t(crossprod(y, X) / csd) - cm / csd * sum(y)`.
    pub(crate) fn xty<P: OracleProfile>(&self, y: &[f64]) -> Vec<f64> {
        let ytx = match self.x {
            Basis::Dense(x) => {
                crossprod::<P>(Operand::Vector(y), Operand::Scanned(x), self.threads)
                    .expect("y has one entry per row of X")
                    .into_vec()
            }
            Basis::Sparse(x) => x.xty::<P>(y, self.threads),
            Basis::Trend { order } => tf_xty::<P>(order, y.to_vec()),
        };
        let sum_y = reduce::sum::<P>(y, false);
        ytx.iter()
            .zip(self.cm.iter().zip(self.csd))
            .map(|(&v, (&cm, &csd))| v / csd - cm / csd * sum_y)
            .collect()
    }

    /// `compute_MXt(M, X)`: an L by p `M` times the standardized `X` transposed, L by n, as
    /// `t(X %*% (t(M) / csd)) - drop(M %*% (cm / csd))`.
    ///
    /// For a trend-filtering matrix it is `compute_Xb` of each row of `M`.
    pub(crate) fn mxt<P: OracleProfile>(&self, m: MatRef<'_>) -> Mat {
        let (l, p) = (m.nrow(), m.ncol());
        if let Basis::Trend { .. } = self.x {
            let mut out = Mat::zeros(l, p);
            for k in 0..l {
                let row: Vec<f64> = (0..p).map(|j| m.get(k, j)).collect();
                for (i, v) in self.xb::<P>(&row).into_iter().enumerate() {
                    out.data_mut()[k + i * l] = v;
                }
            }
            return out;
        }
        let mut scaled = vec![0.0; p * l];
        for k in 0..l {
            for j in 0..p {
                scaled[j + k * p] = m.get(k, j) / self.csd[j];
            }
        }
        let scaled = MatRef::new(p, l, &scaled).expect("p by L");
        let xm = match self.x {
            Basis::Dense(x) => {
                matprod::<P>(Operand::Scanned(x), Operand::Matrix(scaled), self.threads)
                    .expect("M has one column per column of X")
            }
            Basis::Sparse(x) => x.xm::<P>(scaled, self.threads),
            Basis::Trend { .. } => unreachable!("returned above"),
        };
        let ratio: Vec<f64> = self.cm.iter().zip(self.csd).map(|(&c, &s)| c / s).collect();
        let center = matprod::<P>(Operand::Matrix(m), Operand::Vector(&ratio), self.threads)
            .expect("M has one column per column of X");
        let n = xm.nrow();
        let mut out = Mat::zeros(l, n);
        let o = out.data_mut();
        for i in 0..n {
            for k in 0..l {
                o[k + i * l] = xm.data()[i + k * n] - center.data()[k];
            }
        }
        out
    }
}

/// What the `sparse-kernels` slice records of one sparse matrix: Matrix's `colSums` and
/// `colMeans`, susieR's `compute_colSds` and `compute_colstats`, and `compute_Xb`, `compute_Xty`
/// and `compute_MXt` with the attributes `compute_colstats` gives, as the fit computes them.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseKernels {
    pub col_sums: Vec<f64>,
    pub col_means: Vec<f64>,
    pub col_sds: Vec<f64>,
    pub cm: Vec<f64>,
    pub csd: Vec<f64>,
    pub d: Vec<f64>,
    pub xb: Vec<f64>,
    pub xty: Vec<f64>,
    pub mxt: Mat,
}

/// The kernels of the sparse gate on `x`, with `b` of length p, `y` of length n and an L by p
/// `m`, in the order the oracle's `sparse_kernels_case()` calls them. Warnings go to `log`.
pub fn sparse_kernels<P: OracleProfile>(
    x: &Csc<'_>,
    center: bool,
    scale: bool,
    b: &[f64],
    y: &[f64],
    m: MatRef<'_>,
    log: &mut Vec<Message>,
) -> SparseKernels {
    let (cm, csd, d) = compute_colstats_sparse(x, center, scale, log);
    let col_sd_radicands = x.col_sd_radicands();
    warn_sqrt(col_sd_radicands.iter().copied(), log);
    let x = x.borrowed();
    let design = Design {
        x: Basis::Sparse(&x),
        cm: &cm,
        csd: &csd,
        threads: blas::max_threads(),
    };
    SparseKernels {
        col_sums: x.col_sums(),
        col_means: x.col_means(),
        col_sds: col_sd_radicands.into_iter().map(f64::sqrt).collect(),
        xb: design.xb::<P>(b),
        xty: design.xty::<P>(y),
        mxt: design.mxt::<P>(m),
        cm,
        csd,
        d,
    }
}

/// `compute_tf_Xb(order, b)`: the unscaled basis times `b`, as `order + 1` reversed running sums.
fn tf_xb<P: OracleProfile>(order: u32, mut b: Vec<f64>) -> Vec<f64> {
    for _ in 0..=order {
        b.reverse();
        b = reduce::cumsum::<P>(&b).iter().map(|v| -v).collect();
        b.reverse();
    }
    b
}

/// `compute_tf_Xty(order, y)`: the unscaled basis transposed times `y`, as `order + 1` running
/// sums.
fn tf_xty<P: OracleProfile>(order: u32, mut y: Vec<f64>) -> Vec<f64> {
    for _ in 0..=order {
        y = reduce::cumsum::<P>(&y).iter().map(|v| -v).collect();
    }
    y
}
