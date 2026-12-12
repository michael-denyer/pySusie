//! Reference LAPACK 3.12.0 `dsyevr`, `dgesdd`, `dpstrf`, `dpotrf`, `dpotri`, `dgesv`, `dpotrs`,
//! `dpocon` and `dgelsd`, compiled from the Fortran under `fortran/`.
//!
//! R's `eigen(symmetric = TRUE)` calls `dsyevr`, its `svd` calls `dgesdd`, `chol(pivot = TRUE)`
//! calls `dpstrf`, `chol` calls `dpotrf`, `chol2inv` calls `dpotri` and `solve` calls `dgesv`,
//! `dlange` and `dgecon`. The eigen, svd, chol/solve, and potrf gates showed that the vendored
//! sources give R's bits on the pinned oracle (`docs/gates/eigen-gate.md`,
//! `docs/gates/svd-gate.md`, `docs/gates/chol-solve-gate.md`, `docs/gates/potrf-gate.md`). The
//! crate holds no arithmetic of its own: it calls the Fortran exactly as R does.
//!
//! [`armadillo`] calls `dpotrf`, `dpotrs`, `dgetrs`, `dgelsd` and their condition estimates as
//! Armadillo's `chol()` and `solve()` do for mixsqp; through it, susie-core's mixsqp tests give
//! the oracle's bits on every iteration of every captured likelihood matrix.

// The foreign LAPACK calls are the point of this crate.
#![allow(unsafe_code)]

use std::ffi::c_int;
use std::fmt;

pub mod armadillo;
mod chol;
mod eigen;
mod potrf;
mod solve;
mod svd;
mod svd_o;

pub use chol::{Pstrf, dpstrf_upper};
pub use eigen::{Eigen, dsyevr_all};
pub use potrf::{dpotrf_upper, dpotri_upper};
pub use solve::{GesvError, Lu, dgesv, rcond_one};
pub use svd::{Svd, dgesdd_s};
pub use svd_o::dgesdd_o_square;

/// Why a LAPACK entry point returned no decomposition or solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `a` does not hold `rows * cols` values.
    Shape {
        rows: usize,
        cols: usize,
        len: usize,
    },
    /// A dimension is 0, or it or the workspace it needs does not fit LAPACK's 32-bit integers.
    Order(usize),
    /// `a` holds a NaN or an infinity.
    NotFinite,
    /// The routine returned this non-zero `INFO`.
    Info { routine: &'static str, code: i32 },
}

impl Error {
    pub(crate) fn info(routine: &'static str, code: i32) -> Error {
        Error::Info { routine, code }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape { rows, cols, len } => {
                write!(f, "a has {len} values for {rows} by {cols}")
            }
            Error::Order(n) => write!(f, "order {n} is not a valid LAPACK dimension"),
            Error::NotFinite => write!(f, "infinite or missing values in 'x'"),
            // R's La_rs and La_svd: error(_("error code %d from Lapack routine '%s'"), ...).
            Error::Info { routine, code } => {
                write!(f, "error code {code} from Lapack routine '{routine}'")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Checks that `d` is a positive LAPACK 32-bit `INTEGER`.
pub(crate) fn checked_dim(d: usize) -> Result<c_int, Error> {
    match c_int::try_from(d) {
        Ok(v) if v > 0 => Ok(v),
        _ => Err(Error::Order(d)),
    }
}

/// Checks `rows * cols == len` and that both dimensions fit positive 32-bit `INTEGER`s.
pub(crate) fn checked_rect(rows: usize, cols: usize, len: usize) -> Result<(c_int, c_int), Error> {
    if rows.checked_mul(cols) != Some(len) {
        return Err(Error::Shape { rows, cols, len });
    }
    Ok((checked_dim(rows)?, checked_dim(cols)?))
}

/// Checks `n * n == len` and that `n` fits a positive 32-bit `INTEGER`.
pub(crate) fn checked_square(n: usize, len: usize) -> Result<c_int, Error> {
    checked_rect(n, n, len).map(|(order, _)| order)
}

/// Converts a queried `f64` LAPACK workspace size (`lwork = (int) tmp`) with overflow checking.
pub(crate) fn checked_lwork(queried: f64, order: usize) -> Result<(usize, c_int), Error> {
    if !queried.is_finite() || queried < 1.0 || queried > f64::from(c_int::MAX) {
        return Err(Error::Order(order));
    }
    let lwork = queried as c_int;
    Ok((lwork as usize, lwork))
}

/// Converts a queried `c_int` LAPACK integer workspace size with bounds checking.
pub(crate) fn checked_iwork(queried: c_int, order: usize) -> Result<(usize, c_int), Error> {
    if queried < 1 {
        return Err(Error::Order(order));
    }
    Ok((queried as usize, queried))
}
