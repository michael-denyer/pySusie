//! Reference sample size and static finite-LD diagnostics shared by RSS constructors.
//!
//! Derived from: susieR 4134b03 `R/rss_mismatch.R` (`resolve_R_finite`,
//! `compute_R_finite_diagnostics`).

use super::messages::{Error, stop};
use super::params::RFinite;
use crate::rmath::mat::MatRef;
use crate::rmath::matprod::tcrossprod_self;
use crate::rmath::ops::{col_sums_sq, r_max, sum_product};
use crate::rmath::profile::OracleProfile;

fn check_positive_b(values: &[f64]) -> Result<(), Error> {
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(stop(
            "R_finite must be NULL, FALSE, TRUE, or positive numeric value(s).",
        ));
    }
    Ok(())
}

const R_FINITE_TRUE_REQUIRES_X: &str = "R_finite = TRUE requires X input. When using precomputed \
    R, provide the reference sample size explicitly.";

/// `resolve_R_finite(R_finite, X)` for a single panel: the reference sample size `B`, or `None`
/// when `R_finite` is `NULL` or `FALSE`. `panel_rows` is `nrow(X)` when the panel is a factor
/// matrix.
pub fn resolve_r_finite(
    r_finite: Option<&RFinite>,
    panel_rows: Option<usize>,
) -> Result<Option<f64>, Error> {
    match r_finite {
        None | Some(RFinite::False) => Ok(None),
        Some(RFinite::True) => match panel_rows {
            Some(rows) => Ok(Some(rows as f64)),
            None => Err(stop(R_FINITE_TRUE_REQUIRES_X)),
        },
        Some(RFinite::B(values)) => {
            check_positive_b(values)?;
            match values[..] {
                [b] => Ok(Some(b)),
                _ => Err(stop(
                    "R_finite must be NULL, FALSE, TRUE, or a single positive number.",
                )),
            }
        }
    }
}

/// `resolve_R_finite(R_finite, panels, is_multi_panel = TRUE)`: one reference size per panel.
/// `rows` holds the row count of each factor matrix, `None` for `R` panels.
pub fn resolve_r_finite_panels(
    r_finite: Option<&RFinite>,
    k: usize,
    rows: Option<Vec<usize>>,
) -> Result<Option<Vec<f64>>, Error> {
    match r_finite {
        None | Some(RFinite::False) => Ok(None),
        Some(RFinite::True) => match rows {
            Some(rows) => Ok(Some(rows.iter().map(|&r| r as f64).collect())),
            None => Err(stop(R_FINITE_TRUE_REQUIRES_X)),
        },
        Some(RFinite::B(values)) => {
            check_positive_b(values)?;
            match values.len() {
                1 => Ok(Some(vec![values[0]; k])),
                n if n == k => Ok(Some(values.clone())),
                _ => Err(stop(
                    "For multi-panel input, R_finite must be FALSE, TRUE, a single positive \
                     number, or one positive number per panel.",
                )),
            }
        }
    }
}

/// What `compute_R_finite_diagnostics` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct RFiniteDiagnostics {
    pub b: f64,
    pub p: usize,
    pub r_frob_sq_debiased: f64,
    pub effective_rank: f64,
    pub r_over_b: f64,
    /// `abs(diag(R) - 1)`, or `abs(colSums(X^2) - 1)` for the standardized factor matrix.
    pub rhat_diag_deviation: Vec<f64>,
}

/// The panel matrix [`r_finite_diagnostics`] inspects.
#[derive(Clone, Copy, Debug)]
pub enum FinitePanel<'a> {
    R(MatRef<'a>),
    StandardizedX(MatRef<'a>),
}

/// `compute_R_finite_diagnostics(X, R, B, p, x_is_standardized = TRUE)`.
pub fn r_finite_diagnostics<P: OracleProfile>(
    panel: FinitePanel<'_>,
    b: f64,
    p: usize,
    threads: usize,
) -> RFiniteDiagnostics {
    let (frob_sq, diag) = match panel {
        FinitePanel::StandardizedX(x) => {
            // A <- tcrossprod(X); sum(A * A); colSums(X^2).
            let a = tcrossprod_self::<P>(x, threads);
            let diag = col_sums_sq::<P>(x, false);
            (sum_product::<P>(a.data(), a.data()), diag)
        }
        FinitePanel::R(r) => {
            let diag = (0..r.nrow().min(r.ncol())).map(|k| r.get(k, k)).collect();
            (sum_product::<P>(r.data(), r.data()), diag)
        }
    };
    let p2 = (p as f64) * (p as f64);
    let debiased = if b.is_infinite() {
        frob_sq
    } else {
        (b * frob_sq - p2) / (b + 1.0)
    };
    let effective_rank = p2 / r_max(&[debiased, 1.0]);
    RFiniteDiagnostics {
        b,
        p,
        r_frob_sq_debiased: debiased,
        effective_rank,
        r_over_b: effective_rank / b,
        rhat_diag_deviation: diag.iter().map(|d| (d - 1.0).abs()).collect(),
    }
}
