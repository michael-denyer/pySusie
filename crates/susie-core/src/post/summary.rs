//! `summary.susie`: the PIP of every variable with its credible set, and one row per set.
//!
//! Derived from: susieR 2.0.0 `R/summary.susie.R` (`summary.susie`). `print.summary.susie` is
//! not ported; callers format the values themselves.

use super::{FitView, PostError};
use crate::rmath::NA_REAL;
use crate::rmath::order::order_decreasing;

/// One row of `summary(fit)$vars`.
#[derive(Clone, Debug, PartialEq)]
pub struct SummaryVariable {
    pub variable: usize,
    pub variable_prob: f64,
    /// The effect of the last credible set that holds the variable, or `None` (susieR's -1).
    pub cs: Option<usize>,
}

/// One row of `summary(fit)$cs`.
#[derive(Clone, Debug, PartialEq)]
pub struct SummaryCs {
    pub effect: usize,
    /// `lbf[effect] / log(10)`.
    pub log10bf: f64,
    /// The squared mean absolute correlation.
    pub avg_r2: f64,
    /// The squared minimum absolute correlation.
    pub min_r2: f64,
    pub variables: Vec<usize>,
}

/// `summary(fit)`. `vars` is in variable order without credible sets, else by decreasing PIP.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub vars: Vec<SummaryVariable>,
    pub cs: Option<Vec<SummaryCs>>,
}

/// `summary.susie(object)`.
pub fn summary(fit: &FitView<'_>) -> Result<Summary, PostError> {
    let sets = fit.sets.ok_or(PostError::NoSets)?;
    let mut vars: Vec<SummaryVariable> = fit
        .pip
        .iter()
        .enumerate()
        .filter(|&(j, _)| Some(j) != fit.null_index)
        .map(|(j, &prob)| SummaryVariable {
            variable: j,
            variable_prob: prob,
            cs: None,
        })
        .collect();
    if sets.sets.is_empty() {
        return Ok(Summary { vars, cs: None });
    }
    let ln10 = 10f64.ln();
    let mut rows = Vec::with_capacity(sets.sets.len());
    for set in &sets.sets {
        // Sets without purity have no `cs_index`, and assigning `NULL[[i]]` fails; squared purity
        // has no `mean.abs.corr`, and assigning its NULL fails the same way below.
        let purity = set.purity.ok_or(PostError::ReplacementLengthZero)?;
        for v in vars
            .iter_mut()
            .filter(|v| set.variables.contains(&v.variable))
        {
            v.cs = Some(set.effect);
        }
        if sets.squared {
            return Err(PostError::ReplacementLengthZero);
        }
        rows.push(SummaryCs {
            effect: set.effect,
            log10bf: fit.lbf.get(set.effect).copied().unwrap_or(NA_REAL) / ln10,
            avg_r2: purity[1] * purity[1],
            min_r2: purity[0] * purity[0],
            variables: set.variables.clone(),
        });
    }
    let probs: Vec<f64> = vars.iter().map(|v| v.variable_prob).collect();
    let vars = order_decreasing(&probs)
        .into_iter()
        .map(|i| vars[i].clone())
        .collect();
    Ok(Summary {
        vars,
        cs: Some(rows),
    })
}
