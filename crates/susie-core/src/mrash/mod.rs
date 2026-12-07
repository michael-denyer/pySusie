//! `mr.ash` and `mr.ash.rss`, susieR's adaptive shrinkage regressions, and their helpers:
//! `coef` and `predict` for a `mr.ash` fit, `get.full.posterior`, `univar.order`,
//! `absolute.order` and `path.order`.
//!
//! Derived from: susieR 2.0.0 `R/mr.ash.R` (`mr.ash`, `coef.mr.ash`, `predict.mr.ash`,
//! `get.full.posterior`, `var.n`, `set_default_tolerance`), `R/mr.ash.rss.R` (`mr.ash.rss`) and
//! `R/univariate_regression.R` (`remove_covariate`, `univar.order`, `absolute.order`,
//! `path.order`); R 4.5.2 `src/library/base/R/solve.R` (`solve.default`, which reaches LAPACK
//! `dgesv`).
//!
//! The compiled loops are in [`caisa`] and [`rss`], Armadillo's arithmetic in [`arma`] and its
//! random generator in [`rng`].
//!
//! Indices are 0-based here: the update order, and the orderings the three `*.order` functions
//! return. Names are not carried: susieR copies the column names of `X` onto `w`, the scaling
//! attributes and, with `standardize`, `beta`.

pub mod arma;
pub mod caisa;
mod fit;
mod order;
mod posterior;
pub mod rng;
pub mod rss;

#[cfg(test)]
mod tests;

pub(crate) use fit::scale_default_sa2_grid;
pub use fit::{MrAshData, MrAshFit, MrAshOptions, OrderUsed, UpdateOrder, check_arguments, mr_ash};
pub use order::{absolute_order, path_order, univar_order};
pub use posterior::{
    FullPosterior, PosteriorParts, coef, get_full_posterior, get_full_posterior_with_messages,
    predict,
};
pub use rss::{MrAshRssOptions, fit_rss as mr_ash_rss};

pub use crate::data::messages::refuse_unstable_armadillo;
use crate::data::messages::{Error, stop};
use crate::rmath::blas;
use crate::rmath::matprod::MatprodError;

/// cpp11's conversion of an R number to a C++ `int`: a whole number of magnitude at most
/// `INT_MAX`, and R's own error for anything else, NaN included. R's NA, which cpp11 passes on
/// as `INT_MIN`, has no `f64` here apart from NaN.
pub fn cpp11_int(x: f64) -> Result<i32, Error> {
    if x.fract() == 0.0 && x.abs() <= f64::from(i32::MAX) {
        Ok(x as i32)
    } else {
        Err(stop("Expected single integer value"))
    }
}

fn threads(work: usize) -> usize {
    blas::threads_for(work, blas::max_threads())
}

fn non_conformable(e: MatprodError) -> Error {
    stop(e.to_string())
}
