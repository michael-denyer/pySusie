//! The summary-data diagnostics: `estimate_s_rss` and the conditional distribution table of
//! `kriging_rss`.
//!
//! Derived from: susieR 4134b03 `R/susie_rss_utils.R` (the shared opening of `estimate_s_rss` and
//! `kriging_rss`) and `R/susie_utils.R` (`warn_R_not_psd`).

pub mod estimate_s;
pub mod irlba;
pub mod kriging;
mod mixsqp;
pub mod tsvd;

use std::borrow::Cow;

use crate::data::messages::{Error, Message, na_condition, sample_size_hint, stop};
use crate::data::params::ZMethod;
use crate::data::robj::Vector;
use crate::data::rss::adjusted_z;
use crate::rmath::blas;
use crate::rmath::lapack::{Eigen, eigen_symmetric};
use crate::rmath::mat::MatRef;

/// The LD matrix `R` and, when the caller has one, the decomposition R keeps as
/// `attr(R, "eigen")`. The functions here use a given decomposition as it is, as susieR does,
/// and compute `eigen(R, symmetric = TRUE)` otherwise.
#[derive(Clone, Copy, Debug)]
pub struct Ld<'a> {
    pub r: MatRef<'a>,
    pub eigen: Option<&'a Eigen>,
}

/// `warn_R_not_psd()`.
fn not_psd_warning() -> Message {
    Message::warning(
        "The matrix R is not positive semidefinite. Negative eigenvalues are set to zero.",
    )
}

/// A decomposition as `estimate_s_rss` and `kriging_rss` use it: `attr(R, "eigen")` as it was
/// given or computed, and its eigenvalues with those below `r_tol` set to 0.
pub(crate) struct Spectrum<'a> {
    pub attached: Cow<'a, Eigen>,
    pub values: Vec<f64>,
}

impl Spectrum<'_> {
    pub(crate) fn vectors(&self) -> MatRef<'_> {
        self.attached.vectors.as_ref()
    }
}

/// What `estimate_s_rss` and `kriging_rss` both do first: missing z-scores become 0, the
/// decomposition is taken or computed, a negative eigenvalue below `-r_tol` warns, and the
/// eigenvalues below `r_tol` become 0.
fn prepare<'a>(
    z: &[f64],
    ld: Ld<'a>,
    r_tol: f64,
    log: &mut Vec<Message>,
) -> Result<(Vec<f64>, Spectrum<'a>), Error> {
    let z: Vec<f64> = z
        .iter()
        .map(|&v| if v.is_nan() { 0.0 } else { v })
        .collect();
    let attached = match ld.eigen {
        Some(given) => Cow::Borrowed(given),
        None => Cow::Owned(eigen_symmetric(ld.r).map_err(stop)?),
    };
    // R's `crossprod(eigenld$vectors, z)` stops on a z or a decomposition of another size.
    let p = z.len();
    if !attached.is_square_of_size(p) {
        return Err(stop("non-conformable arguments"));
    }
    if attached.values.iter().any(|v| v.is_nan()) || r_tol.is_nan() {
        return Err(na_condition());
    }
    if attached.values.iter().any(|&v| v < -r_tol) {
        log.push(not_psd_warning());
    }
    let values = attached
        .values
        .iter()
        .map(|&v| if v < r_tol { 0.0 } else { v })
        .collect();
    Ok((z, Spectrum { attached, values }))
}

/// What both functions do with `n`: without it, the sample-size hint; with it, the check they
/// make on it, then `z <- apply_pve_adjustment(z, n)$z`.
fn pve_adjust(z: Vec<f64>, n: Option<f64>, log: &mut Vec<Message>) -> Result<Vec<f64>, Error> {
    let Some(n) = n else {
        log.push(sample_size_hint());
        return Ok(z);
    };
    if n.is_nan() {
        return Err(na_condition());
    }
    if n <= 1.0 {
        return Err(stop("n must be greater than 1"));
    }
    let z = adjusted_z(Vector::new(z), n, ZMethod::Wald, log)?;
    Ok(z.data.into_owned())
}

/// The thread count for products with a p by p matrix.
fn threads(p: usize) -> usize {
    blas::threads_for(p * p, blas::max_threads())
}
