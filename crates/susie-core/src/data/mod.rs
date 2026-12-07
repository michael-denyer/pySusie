//! The data constructors: what `susie`, `susie_ss` and `susie_rss` build before IBSS, as the
//! `list(data, params)` that `init_only = TRUE` returns in susieR 2.0.0.
//!
//! Original work: module wiring, the constructors' shared result type and a column-block map
//! that runs per-column kernels on threads. Columns are independent outputs, so splitting them
//! across threads leaves every result's operation sequence unchanged.

pub mod credible_sets;
pub mod finite_reference;
pub mod individual;
pub mod messages;
pub mod options;
pub mod params;
pub mod robj;
pub mod rss;
pub mod slot_prior;
pub mod ss;
pub mod trend;
pub mod warm_start;
pub(crate) mod weights;
pub mod xmatrix;

pub use individual::{IndividualData, individual_data_constructor};
pub use messages::{Class, Error, Message};
pub use params::{
    ColMeansInput, CommonOptions, IndividualOptions, ModelInit, Params, RssControl, RssOptions,
    SsOptions,
};
pub use robj::{
    Dimnames, Given, Matrix, RArg, RNum, RNumeric, RScalar, RVector, Response, SampleSize, Storage,
    Vector, match_arg,
};
pub use rss::{NonNumericReference, ReferenceMatrix, RssData, RssInput, summary_stats_constructor};
pub use slot_prior::{SlotFamily, SlotPrior, SlotSchedule};
pub use ss::{ColMeans, Predictor, SsData, sufficient_stats_constructor};
pub use trend::{TrendFilterData, trend_filter_constructor};
pub use xmatrix::{SparseMatrix, XMatrix};

use crate::rmath::mat::MatRef;

/// A constructor's result: the `data` and `params` objects.
#[derive(Clone, Debug, PartialEq)]
pub struct Constructed<D> {
    pub data: D,
    pub params: Params,
}

/// Matrices smaller than this many elements run on the calling thread.
const PARALLEL_MIN_ELEMENTS: usize = 1 << 20;

/// Applies `f` to blocks of whole columns of `x` and concatenates the per-column results in
/// column order. `f` must return one value per column of the block it receives.
pub(crate) fn columns<T, F>(x: MatRef<'_>, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(MatRef<'_>) -> Vec<T> + Sync,
{
    let (n, p) = (x.nrow(), x.ncol());
    let data = x.data();
    column_blocks(n, p, |cols| {
        let block = MatRef::new(n, cols.len(), &data[cols.start * n..cols.end * n])
            .expect("block lies inside the matrix");
        f(block)
    })
}

/// Applies `f` to ranges of whole columns of an `n` by `p` matrix, on threads when it is large
/// enough, and concatenates the per-column results in column order. `f` must return one value
/// per column of the range it receives.
pub(crate) fn column_blocks<T, F>(n: usize, p: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(std::ops::Range<usize>) -> Vec<T> + Sync,
{
    let threads = crate::rmath::blas::max_threads();
    if threads == 1 || n * p < PARALLEL_MIN_ELEMENTS || p < 2 {
        return f(0..p);
    }
    let per = p.div_ceil(threads.min(p));
    let blocks: Vec<Vec<T>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..p)
            .step_by(per)
            .map(|start| {
                let cols = start..(start + per).min(p);
                let f = &f;
                scope.spawn(move || f(cols))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("column worker panicked"))
            .collect()
    });
    let out: Vec<T> = blocks.into_iter().flatten().collect();
    debug_assert_eq!(out.len(), p);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_column_blocks_keep_column_order_on_threads() {
        let (n, p) = (1024, 1100);
        assert!(n * p >= PARALLEL_MIN_ELEMENTS);
        let data: Vec<f64> = (0..n * p).map(|k| k as f64).collect();
        let x = MatRef::new(n, p, &data).unwrap();
        let per_col = |block: MatRef<'_>| -> Vec<(f64, usize)> {
            (0..block.ncol())
                .map(|j| (block.col(j)[0], block.nrow()))
                .collect()
        };
        let got = columns(x, per_col);
        assert_eq!(got, per_col(x));
        assert_eq!(got.len(), p);
    }
}
