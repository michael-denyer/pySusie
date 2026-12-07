//! `summary()` of a `susie_post_outcome_configuration` object and the text its `print()` writes.
//!
//! Derived from: susieR 2.0.0 `R/susie_post_outcome_configuration.R:1102`
//! (`summary.susie_post_outcome_configuration`), `:1153` (`.summarise_susiex`), `:1230`
//! (`.summarise_coloc`), `:1280` (`print.summary.susie_post_outcome_configuration`) and `:1345`
//! (`.print_susiex_table`, `.print_coloc_table`, `.print_aligned`).
//!
//! The print's colours are crayon's 16-colour escapes, which susieR uses whenever colour is on.

use std::collections::{HashMap, HashSet};

use super::{
    ColocRow, OutcomeConfiguration, OutcomeTables, RArg, SusiexTuple, config_active, unit_interval,
};
use crate::data::messages::{Error, stop};

/// The columns `.summarise_susiex` adds, which a trait's column may not take.
pub const SUSIEX_RESERVED: [&str; 3] = ["tuple", "top_pattern", "top_prob"];
/// The coloc hypotheses, as the verdict column names them.
pub const COLOC_LABELS: [&str; 5] = [
    "H0 no signal",
    "H1 trait1-only",
    "H2 trait2-only",
    "H3 distinct",
    "H4 shared",
];

/// The summary's `color`: `TRUE`, `FALSE` or `"auto"`, which is crayon's `has_color()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    Auto,
    On,
    Off,
}

/// The arguments of `summary()` after `object`, as R receives them.
#[derive(Clone, Debug, PartialEq)]
pub struct SummaryArgs {
    pub prob_thresh: RArg,
    pub ambiguous_lower: RArg,
    pub signal_only: RArg,
    pub color: RArg,
}

impl Default for SummaryArgs {
    fn default() -> Self {
        SummaryArgs {
            prob_thresh: RArg::number(0.8),
            ambiguous_lower: RArg::number(0.5),
            signal_only: RArg::flag(true),
            color: RArg::string("auto"),
        }
    }
}

/// One row of the summary's SuSiEx table.
#[derive(Clone, Debug, PartialEq)]
pub struct SusiexRow {
    /// `(1,2)`: each trait's effect, from 1.
    pub tuple: String,
    /// Each trait's marginal probability, in the order of the table's trait columns.
    pub probs: Vec<f64>,
    /// The most probable configuration as one digit per trait, trait 1 first.
    pub top_pattern: String,
    pub top_prob: f64,
}

/// The summary's SuSiEx table.
#[derive(Clone, Debug, PartialEq)]
pub struct SusiexTable {
    /// The trait columns: the trait names, with `trait_` before a reserved one and
    /// `make.unique()` over the result.
    pub columns: Vec<String>,
    pub rows: Vec<SusiexRow>,
}

/// One row of the summary's coloc table: the row of the analysis, its verdict and the
/// verdict's posterior.
#[derive(Clone, Debug, PartialEq)]
pub struct ColocVerdict {
    /// A missing row comes from subsetting on an NA verdict with `signal_only`.
    pub row: Option<ColocRow>,
    /// The hypothesis with the largest posterior, first on ties; `None` where R's `max.col`
    /// returns NA, on a row holding NaN.
    pub verdict: Option<usize>,
    pub top_pp: f64,
}

/// The method-specific summary table and counts of an [`OutcomeSummary`].
#[derive(Clone, Debug, PartialEq)]
pub enum OutcomeSummaryTable {
    Susiex {
        table: Option<SusiexTable>,
        n_total: usize,
        n_kept: usize,
    },
    Coloc {
        rows: Option<Vec<ColocVerdict>>,
        n_total: usize,
        n_kept: usize,
    },
}

/// A `summary.susie_post_outcome_configuration` object.
#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeSummary {
    pub trait_names: Vec<String>,
    pub table: OutcomeSummaryTable,
    pub prob_thresh: f64,
    pub ambiguous_lower: f64,
    pub signal_only: bool,
    pub color: Color,
}

impl OutcomeSummary {
    /// `(table, n_total, n_kept)` for SuSiEx, or `(None, 0, 0)` for pairwise coloc.
    pub fn susiex_parts(&self) -> (Option<&SusiexTable>, usize, usize) {
        match &self.table {
            OutcomeSummaryTable::Susiex {
                table,
                n_total,
                n_kept,
            } => (table.as_ref(), *n_total, *n_kept),
            OutcomeSummaryTable::Coloc { .. } => (None, 0, 0),
        }
    }

    /// `(rows, n_total, n_kept)` for pairwise coloc, or `(None, 0, 0)` for SuSiEx.
    pub fn coloc_parts(&self) -> (Option<&[ColocVerdict]>, usize, usize) {
        match &self.table {
            OutcomeSummaryTable::Coloc {
                rows,
                n_total,
                n_kept,
            } => (rows.as_deref(), *n_total, *n_kept),
            OutcomeSummaryTable::Susiex { .. } => (None, 0, 0),
        }
    }
}

/// `summary(object, prob_thresh, ambiguous_lower, signal_only, color)`. Its `prob_thresh` is its
/// own and does not read the threshold the analysis ran with.
pub fn summary(x: &OutcomeConfiguration, args: &SummaryArgs) -> Result<OutcomeSummary, Error> {
    let prob_thresh = unit_interval("prob_thresh", &args.prob_thresh)?;
    let ambiguous_lower = match args.ambiguous_lower.finite_scalar() {
        Some(v) if v >= 0.0 && v <= prob_thresh => v,
        _ => {
            return Err(stop(
                "`ambiguous_lower` must be a single numeric in [0, prob_thresh].",
            ));
        }
    };
    let signal_only = args
        .signal_only
        .scalar_flag()
        .ok_or_else(|| stop("`signal_only` must be a single logical (TRUE or FALSE)."))?;
    let color = match &args.color {
        RArg::Logical(v) if *v == [Some(true)] => Color::On,
        RArg::Logical(v) if *v == [Some(false)] => Color::Off,
        RArg::Character(v) if v.len() == 1 && v[0].as_deref() == Some("auto") => Color::Auto,
        _ => return Err(stop("`color` must be one of TRUE, FALSE, or \"auto\".")),
    };
    let table = match &x.tables {
        OutcomeTables::Susiex(tuples) => {
            let table = summarise_susiex(tuples, &x.trait_names, signal_only, prob_thresh);
            let n_kept = table.as_ref().map_or(0, |t| t.rows.len());
            OutcomeSummaryTable::Susiex {
                table,
                n_total: tuples.len(),
                n_kept,
            }
        }
        OutcomeTables::Coloc(rows) => {
            let summarised = summarise_coloc(rows, signal_only);
            let n_kept = summarised.as_ref().map_or(0, Vec::len);
            OutcomeSummaryTable::Coloc {
                rows: summarised,
                n_total: rows.len(),
                n_kept,
            }
        }
    };
    Ok(OutcomeSummary {
        trait_names: x.trait_names.clone(),
        table,
        prob_thresh,
        ambiguous_lower,
        signal_only,
        color,
    })
}

/// R's `make.unique(names)` with `sep = "."`.
fn make_unique(names: Vec<String>) -> Vec<String> {
    let mut taken: HashSet<String> = names.iter().cloned().collect();
    let mut seen = HashSet::new();
    let mut counters: HashMap<String, usize> = HashMap::new();
    names
        .into_iter()
        .map(|name| {
            if seen.insert(name.clone()) {
                return name;
            }
            let counter = counters.entry(name.clone()).or_insert(1);
            let mut candidate = format!("{name}.{counter}");
            while taken.contains(&candidate) {
                *counter += 1;
                candidate = format!("{name}.{counter}");
            }
            *counter += 1;
            taken.insert(candidate.clone());
            candidate
        })
        .collect()
}

/// `which.max(x)` over finite probabilities.
fn first_max(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

fn summarise_susiex(
    tuples: &[SusiexTuple],
    trait_names: &[String],
    signal_only: bool,
    prob_thresh: f64,
) -> Option<SusiexTable> {
    if tuples.is_empty() {
        return None;
    }
    // unique(): a trait's column takes the first trait of its name.
    let mut seen = HashSet::new();
    let traits: Vec<usize> = (0..trait_names.len())
        .filter(|&t| seen.insert(trait_names[t].as_str()))
        .collect();
    let columns = make_unique(
        traits
            .iter()
            .map(|&t| {
                let name = &trait_names[t];
                if SUSIEX_RESERVED.contains(&name.as_str()) {
                    format!("trait_{name}")
                } else {
                    name.clone()
                }
            })
            .collect(),
    );
    let rows: Vec<SusiexRow> = tuples
        .iter()
        .filter(|tup| {
            !signal_only
                || tup
                    .marginal_prob
                    .iter()
                    .any(|&p| p.is_finite() && p >= prob_thresh)
        })
        .filter(|tup| !tup.config_prob.is_empty() && tup.config_prob.iter().all(|p| p.is_finite()))
        .map(|tup| {
            let top = first_max(&tup.config_prob);
            let n = tup.cs_indices.len();
            let indices: Vec<String> = tup.cs_indices.iter().map(|l| (l + 1).to_string()).collect();
            SusiexRow {
                tuple: format!("({})", indices.join(",")),
                probs: traits.iter().map(|&t| tup.marginal_prob[t]).collect(),
                top_pattern: (0..n)
                    .map(|t| if config_active(top, t) { '1' } else { '0' })
                    .collect(),
                top_prob: tup.config_prob[top],
            }
        })
        .collect();
    (!rows.is_empty()).then_some(SusiexTable { columns, rows })
}

/// `max.col(m, ties.method = "first")` on one row: `None` when it holds NaN.
fn max_col_first(row: &[f64; 5]) -> Option<usize> {
    (!row.iter().any(|v| v.is_nan())).then(|| first_max(row))
}

fn summarise_coloc(rows: &[ColocRow], signal_only: bool) -> Option<Vec<ColocVerdict>> {
    let verdicts: Vec<ColocVerdict> = rows
        .iter()
        .map(|row| {
            let mut pp = row.pp;
            // A row with no finite posterior is unscoreable and reads as H0.
            if !pp.iter().any(|v| v.is_finite()) {
                pp = [1.0, 0.0, 0.0, 0.0, 0.0];
            }
            let verdict = max_col_first(&pp);
            ColocVerdict {
                row: (!signal_only || verdict.is_some()).then(|| row.clone()),
                verdict,
                top_pp: verdict.map_or(crate::rmath::NA_REAL, |v| pp[v]),
            }
        })
        .filter(|v| !signal_only || v.verdict != Some(0))
        .collect();
    (!verdicts.is_empty()).then_some(verdicts)
}

/// crayon's styles, as open and close escapes.
#[derive(Clone, Copy)]
enum Style {
    Bold,
    Silver,
    Green,
    Yellow,
    Blue,
    Magenta,
    Cyan,
}

impl Style {
    fn codes(self) -> (&'static str, &'static str) {
        match self {
            Style::Bold => ("\x1b[1m", "\x1b[22m"),
            Style::Silver => ("\x1b[90m", "\x1b[39m"),
            Style::Green => ("\x1b[32m", "\x1b[39m"),
            Style::Yellow => ("\x1b[33m", "\x1b[39m"),
            Style::Blue => ("\x1b[34m", "\x1b[39m"),
            Style::Magenta => ("\x1b[35m", "\x1b[39m"),
            Style::Cyan => ("\x1b[36m", "\x1b[39m"),
        }
    }
}

/// `paint(s, style)`: the string in the styles, innermost last, when colour is on.
fn paint(s: &str, styles: &[Style], color: bool) -> String {
    if !color {
        return s.to_string();
    }
    // lint-allow(iter-reductions): nests crayon's escape strings; nothing is added up.
    styles.iter().rev().fold(s.to_string(), |inner, style| {
        let (open, close) = style.codes();
        format!("{open}{inner}{close}")
    })
}

/// `sprintf("%.3f", p)`, or `"  NA"` for NA and NaN.
fn fixed3(p: f64) -> String {
    if p.is_nan() {
        "  NA".to_string()
    } else {
        format!("{p:.3}")
    }
}

/// `nchar()` of a cell once its escapes are gone.
pub(super) fn visible_width(s: &str) -> usize {
    let mut width = 0;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            let mut params = 0;
            while chars.next_if(|c| c.is_ascii_digit() || *c == ';').is_some() {
                params += 1;
            }
            if chars.next_if_eq(&'m').is_some() {
                continue;
            }
            // Not an escape `gsub("\033\\[[0-9;]*m", ...)` removes: count what it leaves.
            width += 2 + params;
            continue;
        }
        width += 1;
    }
    width
}

/// `.print_aligned(hdr, rows)`.
fn print_aligned(out: &mut String, header: &[String], rows: &[Vec<String>]) {
    let line = |out: &mut String, cells: &[String], widths: &[usize]| {
        let padded: Vec<String> = cells
            .iter()
            .zip(widths)
            .map(|(c, &w)| format!("{c}{}", " ".repeat(w.saturating_sub(visible_width(c)))))
            .collect();
        out.push_str("  ");
        out.push_str(&padded.join("  "));
        out.push('\n');
    };
    let widths: Vec<usize> = (0..header.len())
        .map(|k| {
            let body = rows.iter().map(|r| visible_width(&r[k])).max().unwrap_or(0);
            visible_width(&header[k]).max(body)
        })
        .collect();
    line(out, header, &widths);
    let rules: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    out.push_str("  ");
    out.push_str(&rules.join("  "));
    out.push('\n');
    for r in rows {
        line(out, r, &widths);
    }
}

impl OutcomeSummary {
    /// What `print()` writes, with colour on or off. Under [`Color::Auto`] the caller decides
    /// whether its output takes colour, where R asks crayon's `has_color()`.
    pub fn print(&self, color: bool) -> String {
        let mut out = String::new();
        let bold = |s: &str| paint(s, &[Style::Bold], color);
        let silver = |s: &str| paint(s, &[Style::Silver], color);
        match &self.table {
            OutcomeSummaryTable::Susiex {
                table: Some(table),
                n_total,
                n_kept,
            } => {
                out.push('\n');
                out.push_str(&bold("SuSiEx: per-trait marginal P(active) per CS tuple"));
                out.push('\n');
                out.push_str(&silver(&format!(
                    "  prob_thresh = {:.2}, ambiguous = [{:.2}, {:.2})",
                    self.prob_thresh, self.ambiguous_lower, self.prob_thresh
                )));
                out.push_str("\n\n");
                self.print_susiex_table(&mut out, table, color);
                if self.signal_only && *n_total > *n_kept {
                    out.push_str(&silver(&format!(
                        "  ({}/{} CS tuples hidden -- no trait above prob_thresh; pass signal_only = \
                         FALSE to show)",
                        n_total - n_kept,
                        n_total
                    )));
                    out.push('\n');
                }
            }
            OutcomeSummaryTable::Coloc {
                rows: Some(rows),
                n_total,
                n_kept,
            } => {
                out.push('\n');
                out.push_str(&bold(
                    "Coloc pairwise: dominant hypothesis per (trait, trait', l1, l2)",
                ));
                out.push('\n');
                out.push_str(&silver(
                    "  H0 no signal | H1 trait1-only | H2 trait2-only | H3 distinct | H4 shared",
                ));
                out.push_str("\n\n");
                self.print_coloc_table(&mut out, rows, color);
                if self.signal_only && *n_total > *n_kept {
                    out.push_str(&silver(&format!(
                        "  ({}/{} pairs hidden -- H0 dominant; pass signal_only = FALSE to show)",
                        n_total - n_kept,
                        n_total
                    )));
                    out.push('\n');
                }
            }
            OutcomeSummaryTable::Susiex { table: None, .. }
            | OutcomeSummaryTable::Coloc { rows: None, .. } => {
                out.push_str("susie_post_outcome_configuration: no signals to report");
                if self.signal_only {
                    out.push_str(" (signal_only = TRUE)");
                }
                out.push('\n');
            }
        }
        out
    }

    fn print_susiex_table(&self, out: &mut String, table: &SusiexTable, color: bool) {
        let prob = |p: f64| {
            let s = fixed3(p);
            let style: &[Style] = if p.is_nan() {
                &[Style::Silver]
            } else if p >= self.prob_thresh {
                &[Style::Bold, Style::Green]
            } else if p >= self.ambiguous_lower {
                &[Style::Yellow]
            } else {
                &[Style::Silver]
            };
            paint(&s, style, color)
        };
        // setdiff(colnames(df), reserved): a renamed column is no longer reserved.
        let mut header = vec!["CS tuple".to_string()];
        header.extend(table.columns.iter().cloned());
        header.push("top pattern".to_string());
        header.push("top P".to_string());
        let rows: Vec<Vec<String>> = table
            .rows
            .iter()
            .map(|r| {
                let mut cells = vec![r.tuple.clone()];
                cells.extend(r.probs.iter().map(|&p| prob(p)));
                cells.push(paint(&r.top_pattern, &[Style::Cyan], color));
                cells.push(format!("{:.3}", r.top_prob));
                cells
            })
            .collect();
        print_aligned(out, &header, &rows);
    }

    fn print_coloc_table(&self, out: &mut String, rows: &[ColocVerdict], color: bool) {
        let header: Vec<String> = [
            "trait1", "trait2", "l1", "l2", "hit1", "hit2", "PP.H0", "PP.H1", "PP.H2", "PP.H3",
            "PP.H4", "verdict",
        ]
        .map(String::from)
        .to_vec();
        let cells: Vec<Vec<String>> = rows
            .iter()
            .map(|v| {
                let Some(r) = &v.row else {
                    let mut cells = vec!["NA".to_owned(); 6];
                    cells.extend((0..5).map(|_| paint("  NA", &[Style::Silver], color)));
                    cells.push("NA".to_owned());
                    return cells;
                };
                // The print takes max.col of the posteriors as they are, before any H0 fix.
                let top = max_col_first(&r.pp);
                let mut cells = vec![
                    self.trait_names[r.trait1].clone(),
                    self.trait_names[r.trait2].clone(),
                    (r.l1 + 1).to_string(),
                    (r.l2 + 1).to_string(),
                    r.hit1.clone(),
                    r.hit2.clone(),
                ];
                cells.extend(r.pp.iter().enumerate().map(|(k, &p)| {
                    let s = fixed3(p);
                    if p.is_nan() {
                        paint(&s, &[Style::Silver], color)
                    } else if top == Some(k) {
                        paint(&s, &[Style::Bold], color)
                    } else {
                        s
                    }
                }));
                cells.push(match v.verdict {
                    None => "NA".to_string(),
                    Some(h) => {
                        let style: &[Style] = match h {
                            0 => &[Style::Silver],
                            1 | 2 => &[Style::Blue],
                            3 => &[Style::Magenta],
                            _ => &[Style::Bold, Style::Green],
                        };
                        paint(COLOC_LABELS[h], style, color)
                    }
                });
                cells
            })
            .collect();
        print_aligned(out, &header, &cells);
    }
}
