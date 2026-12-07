//! `susie_post_outcome_configuration` on susie fits: the SuSiEx configuration probabilities of
//! every tuple of credible sets, one set from each trait, and the pairwise coloc posteriors of
//! every pair of sets across every pair of traits.
//!
//! Derived from: susieR 2.0.0 `R/susie_post_outcome_configuration.R:162`
//! (`susie_post_outcome_configuration`), `:265` (`normalise_to_views` and the view helpers),
//! `:383` (`view_cs_indices`), `:425` (`enumerate_cs_tuples`), `:442` (`.view_variant_keys`,
//! `.susiex_config_logbf`, `susiex_configurations`, `.organize_susiex_output`) and `:902`
//! (`.logsum`, `.logdiff`, `combine_abf_pair`, `coloc_pairwise_abf`).
//!
//! Multi-output fits (`mvsusie`, `mfsusie`) come from other packages. The port has no such fit,
//! so it never takes their branches: `by = "outcome"` on susie fits is `by = "fit"` with the
//! credible sets paired by effect.

mod coloc;
pub mod summary;
mod susiex;

use std::collections::{HashMap, HashSet};

use super::Messages;
use crate::data::messages::{Class, Error, Message, stop, unsupported};
pub use crate::data::robj::RArg;
use crate::data::robj::match_choice;
use crate::rmath::mat::MatRef;
use crate::rmath::ops::r_max;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use coloc::coloc_pairwise_abf;
use susiex::susiex_configurations;

/// susieR's safety ceiling on the number of traits of the SuSiEx enumeration.
pub const MAX_TRAITS: usize = 20;

/// Which analysis to run, susieR's `method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Susiex,
    ColocPairwise,
}

impl Method {
    pub const CHOICES: [&'static str; 2] = ["susiex", "coloc_pairwise"];

    pub fn r_str(self) -> &'static str {
        Method::CHOICES[self as usize]
    }
}

/// How fits become trait views, susieR's `by`. On susie fits both give one view per fit; under
/// `Outcome` the SuSiEx tuples pair the sets of the same effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    Fit,
    Outcome,
}

impl By {
    pub const CHOICES: [&'static str; 2] = ["fit", "outcome"];
}

/// The arguments of `susie_post_outcome_configuration` after `input`, as R receives them.
#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeArgs {
    pub by: RArg,
    pub outcome_names: RArg,
    pub method: RArg,
    pub prob_thresh: RArg,
    pub single_effect_lfsr_cutoff: RArg,
    pub cs_only: RArg,
    pub p1: RArg,
    pub p2: RArg,
    pub p12: RArg,
}

impl Default for OutcomeArgs {
    fn default() -> Self {
        OutcomeArgs {
            by: RArg::Null,
            outcome_names: RArg::Null,
            method: RArg::Null,
            prob_thresh: RArg::number(0.8),
            single_effect_lfsr_cutoff: RArg::number(0.05),
            cs_only: RArg::flag(true),
            p1: RArg::number(1e-4),
            p2: RArg::number(1e-4),
            p12: RArg::number(5e-6),
        }
    }
}

/// The fields of one susie fit the analysis reads, borrowed in R's layout.
#[derive(Clone, Copy, Debug)]
pub struct TraitFit<'a> {
    /// `fit$alpha`, L by J; `None` when it is NULL.
    pub alpha: Option<MatRef<'a>>,
    /// `fit$lbf_variable`, L by J; `None` when it is NULL.
    pub lbf_variable: Option<MatRef<'a>>,
    /// `colnames(fit$alpha)`.
    pub alpha_names: Option<&'a [String]>,
    /// `colnames(fit$lbf_variable)`.
    pub lbf_names: Option<&'a [String]>,
    /// The effect of each set of `fit$sets$cs`, from 0, in the order of the list; `None` when
    /// the fit has no `sets$cs`. susieR reads it from the list's names, `L1`, `L2`, ...
    pub cs: Option<&'a [usize]>,
}

/// One element of `input`.
#[derive(Clone, Copy, Debug)]
pub enum Element<'a> {
    Fit(TraitFit<'a>),
    /// An element whose class is not `susie`, such as an `mr.ash` fit or a matrix.
    NotAFit,
}

/// One trait view: a fit with its name.
#[derive(Clone, Debug)]
pub(super) struct View<'a> {
    pub(super) name: String,
    pub(super) alpha: MatRef<'a>,
    pub(super) lbf: MatRef<'a>,
    pub(super) alpha_named: bool,
    pub(super) keys: Vec<String>,
    /// Whether `alpha` and `lbf` carry different column names, which `.view_variant_keys`
    /// stops on when an analysis first reads the keys.
    pub(super) names_differ: bool,
    pub(super) cs: Vec<usize>,
}

/// One tuple of credible sets, one set from each trait, and its SuSiEx probabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct SusiexTuple {
    /// The effect of each trait's set, from 0.
    pub cs_indices: Vec<usize>,
    /// The log Bayes factor of the configuration where only that trait is active.
    pub logbf_trait: Vec<f64>,
    /// The probability of each of the 2^N configurations, in `expand.grid` order: trait n is
    /// active in configuration m when bit n of m is set.
    pub config_prob: Vec<f64>,
    /// The probability that each trait is active.
    pub marginal_prob: Vec<f64>,
    /// `marginal_prob >= prob_thresh`.
    pub active: Vec<bool>,
}

impl SusiexTuple {
    /// `L1`, `L2`, ...: susieR's label of each trait's set.
    pub fn cs_labels(&self) -> Vec<String> {
        self.cs_indices
            .iter()
            .map(|l| format!("L{}", l + 1))
            .collect()
    }
}

/// Whether trait `n` is active in configuration `m`, the cell of `expand.grid`'s table.
pub fn config_active(m: usize, n: usize) -> bool {
    (m >> n) & 1 == 1
}

/// One row of the pairwise coloc table.
#[derive(Clone, Debug, PartialEq)]
pub struct ColocRow {
    /// The two traits, by position in `trait_names`.
    pub trait1: usize,
    pub trait2: usize,
    /// The effect of each set, from 0.
    pub l1: usize,
    pub l2: usize,
    /// The variant of the largest log Bayes factor in each set's effect.
    pub hit1: String,
    pub hit2: String,
    /// `PP.H0` to `PP.H4`.
    pub pp: [f64; 5],
}

/// The tables of one call, by method.
#[derive(Clone, Debug, PartialEq)]
pub enum OutcomeTables {
    /// `$susiex`, named `config_1`, `config_2`, ... in order.
    Susiex(Vec<SusiexTuple>),
    /// `$coloc_pairwise`.
    Coloc(Vec<ColocRow>),
}

/// A `susie_post_outcome_configuration` object.
#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeConfiguration {
    pub trait_names: Vec<String>,
    pub tables: OutcomeTables,
    pub prob_thresh: f64,
    pub single_effect_lfsr_cutoff: f64,
    pub method: Method,
}

fn unit_interval(name: &str, arg: &RArg) -> Result<f64, Error> {
    match arg.finite_scalar() {
        Some(v) if (0.0..=1.0).contains(&v) => Ok(v),
        _ => Err(stop(format!(
            "`{name}` must be a single numeric in [0, 1]."
        ))),
    }
}

fn open_unit_interval(name: &str, arg: &RArg) -> Result<f64, Error> {
    match arg.finite_scalar() {
        Some(v) if v > 0.0 && v < 1.0 => Ok(v),
        _ => Err(stop(format!(
            "`{name}` must be a single numeric in (0, 1)."
        ))),
    }
}

/// `susie_post_outcome_configuration(input, ...)` on a list of fits, with the list's names
/// (`None` or `""` where an element has none). A single fit is a list of one. Returns `None`
/// where susieR returns NULL, after its message.
pub fn susie_post_outcome_configuration<P: OracleProfile>(
    input: &[(Option<String>, Element<'_>)],
    args: &OutcomeArgs,
    msgs: &mut Messages,
) -> Result<Option<OutcomeConfiguration>, Error> {
    let by = [By::Fit, By::Outcome][match_choice(&args.by, &By::CHOICES)?];
    let method =
        [Method::Susiex, Method::ColocPairwise][match_choice(&args.method, &Method::CHOICES)?];
    let prob_thresh = unit_interval("prob_thresh", &args.prob_thresh)?;
    let lfsr_cutoff = unit_interval("single_effect_lfsr_cutoff", &args.single_effect_lfsr_cutoff)?;
    let cs_only = args
        .cs_only
        .scalar_flag()
        .ok_or_else(|| stop("`cs_only` must be a single logical (TRUE or FALSE)."))?;
    let p1 = open_unit_interval("p1", &args.p1)?;
    let p2 = open_unit_interval("p2", &args.p2)?;
    let p12 = open_unit_interval("p12", &args.p12)?;

    let mut views = normalise_to_views(input)?;
    if !matches!(args.outcome_names, RArg::Null) {
        let names = match &args.outcome_names {
            RArg::Character(v) if v.len() == views.len() => v
                .iter()
                .map(|s| s.clone().filter(|s| !s.is_empty()))
                .collect::<Option<Vec<String>>>(),
            _ => None,
        }
        .ok_or_else(|| {
            stop(
                "`outcome_names` must be a non-empty character vector with length equal to the \
                 number of trait views.",
            )
        })?;
        for (view, name) in views.iter_mut().zip(names) {
            view.name = name;
        }
    }
    let Some(views) = filter_views_for_posthoc(views, cs_only, msgs) else {
        return Ok(None);
    };
    let trait_names = views.iter().map(|v| v.name.clone()).collect();
    let tables = match method {
        Method::Susiex => {
            OutcomeTables::Susiex(susiex_configurations::<P>(&views, by, prob_thresh)?)
        }
        Method::ColocPairwise => {
            OutcomeTables::Coloc(coloc_pairwise_abf::<P>(&views, p1, p2, p12)?)
        }
    };
    Ok(Some(OutcomeConfiguration {
        trait_names,
        tables,
        prob_thresh,
        single_effect_lfsr_cutoff: lfsr_cutoff,
        method,
    }))
}

fn normalise_to_views<'a>(input: &[(Option<String>, Element<'a>)]) -> Result<Vec<View<'a>>, Error> {
    if input.is_empty() {
        return Err(stop(
            "`input` must be a SuSiE-class fit or a non-empty list of fits.",
        ));
    }
    if let Some(k) = input
        .iter()
        .position(|(_, e)| matches!(e, Element::NotAFit))
    {
        return Err(stop(format!(
            "Element {} of `input` is not a SuSiE-class fit (`susie`, `mvsusie`, or `mfsusie`).",
            k + 1
        )));
    }
    input
        .iter()
        .enumerate()
        .map(|(k, (name, element))| {
            let Element::Fit(fit) = element else {
                unreachable!("checked above")
            };
            let name = match name {
                Some(n) if !n.is_empty() => n.clone(),
                _ => format!("trait_{}", k + 1),
            };
            make_view(name, fit)
        })
        .collect()
}

fn make_view<'a>(name: String, fit: &TraitFit<'a>) -> Result<View<'a>, Error> {
    let (Some(alpha), Some(lbf)) = (fit.alpha, fit.lbf_variable) else {
        return Err(stop(format!(
            "Trait '{name}': both `$alpha` and `$lbf_variable` (or per-outcome lbf row) must be \
             non-null."
        )));
    };
    if (alpha.nrow(), alpha.ncol()) != (lbf.nrow(), lbf.ncol()) {
        return Err(stop(format!(
            "Trait '{name}': `alpha` and `lbf` must have identical shape; got {}x{} vs {}x{}.",
            alpha.nrow(),
            alpha.ncol(),
            lbf.nrow(),
            lbf.ncol()
        )));
    }
    // view_cs_indices(view, cs_only = TRUE), which every later step reads.
    let cs = fit
        .cs
        .map(|cs| cs.iter().copied().filter(|&l| l < alpha.nrow()).collect())
        .unwrap_or_default();
    // .view_variant_keys: the names of lbf, else of alpha, else .variant_1, .variant_2, ...
    let keys = match fit.lbf_names.or(fit.alpha_names) {
        Some(k) => k.to_vec(),
        None => (1..=lbf.ncol()).map(|j| format!(".variant_{j}")).collect(),
    };
    let names_differ = matches!((fit.alpha_names, fit.lbf_names), (Some(a), Some(l)) if a != l);
    Ok(View {
        name,
        alpha,
        lbf,
        alpha_named: fit.alpha_names.is_some() || fit.lbf_names.is_some(),
        keys,
        names_differ,
        cs,
    })
}

impl View<'_> {
    pub(super) fn lbf_row(&self, l: usize) -> Vec<f64> {
        (0..self.lbf.ncol()).map(|j| self.lbf.get(l, j)).collect()
    }

    /// `all(alpha_row == 0)`. A row whose only entries other than 0 are NaN makes R's `if` stop
    /// by accident on its NA, which the port refuses.
    pub(super) fn alpha_row_is_zero(&self, l: usize) -> Result<bool, Error> {
        let row = (0..self.alpha.ncol()).map(|j| self.alpha.get(l, j));
        if row.clone().any(|v| !v.is_nan() && v != 0.0) {
            return Ok(false);
        }
        if row.clone().any(f64::is_nan) {
            return Err(unsupported(
                "an alpha row of a credible set that holds NaN and no value other than 0, where \
                 susieR stops with \"missing value where TRUE/FALSE needed\"",
            ));
        }
        Ok(true)
    }
}

/// `.view_variant_keys` of every view, which stops on the first whose `alpha` and `lbf` carry
/// different column names.
pub(super) fn variant_keys<'v>(views: &'v [View<'_>]) -> Result<Vec<&'v [String]>, Error> {
    views
        .iter()
        .map(|v| {
            if v.names_differ {
                Err(stop(format!(
                    "Trait '{}': column names of `alpha` and `lbf` must match for variant-level \
                     post-hoc scoring.",
                    v.name
                )))
            } else if v.keys.len() != v.lbf.ncol() {
                Err(stop(format!(
                    "Trait '{}': variant names must have one entry per column of lbf.",
                    v.name
                )))
            } else {
                Ok(v.keys.as_slice())
            }
        })
        .collect()
}

fn filter_views_for_posthoc<'a>(
    views: Vec<View<'a>>,
    cs_only: bool,
    msgs: &mut Messages,
) -> Option<Vec<View<'a>>> {
    let views = if cs_only {
        let (kept, skipped): (Vec<View<'a>>, Vec<View<'a>>) =
            views.into_iter().partition(|v| !v.cs.is_empty());
        if !skipped.is_empty() {
            let names: Vec<&str> = skipped.iter().map(|v| v.name.as_str()).collect();
            msgs.push(Message::r_warning(format!(
                "Skipping trait view(s) with no credible sets for post-hoc analysis: {}",
                names.join(", ")
            )));
        }
        kept
    } else {
        views
    };
    if views.len() < 2 {
        msgs.push(Message {
            class: Class::Message,
            text: format!(
                "Fewer than two trait views {}for post-hoc outcome configuration analysis; \
                 returning NULL.\n",
                if cs_only { "with credible sets " } else { "" }
            ),
        });
        return None;
    }
    Some(views)
}

/// `intersect(x, y)`: the distinct elements of `x` that are in `y`, in the order of `x`.
pub(super) fn intersect<'s>(x: &[&'s str], y: &[String]) -> Vec<&'s str> {
    let in_y: HashSet<&str> = y.iter().map(String::as_str).collect();
    let mut seen = HashSet::new();
    x.iter()
        .copied()
        .filter(|s| in_y.contains(s) && seen.insert(*s))
        .collect()
}

/// `match(x, table)` for elements known to be in `table`: the first position of each.
pub(super) fn positions(x: &[&str], table: &[String]) -> Vec<usize> {
    let mut first: HashMap<&str, usize> = HashMap::with_capacity(table.len());
    for (j, s) in table.iter().enumerate() {
        first.entry(s.as_str()).or_insert(j);
    }
    x.iter().map(|s| first[s]).collect()
}

/// `.logsum(x)`: `m + log(sum(exp(x - m)))` with `m = max(x)`.
pub(super) fn logsum<P: OracleProfile>(x: &[f64]) -> f64 {
    let m = r_max(x);
    let shifted: Vec<f64> = x.iter().map(|&v| (v - m).exp()).collect();
    m + reduce::sum::<P>(&shifted, false).ln()
}

/// The log Bayes factors of a credible set's effect that an analysis reads. With NaN or an
/// infinity among them susieR returns NaN probabilities, or stops by accident in
/// `data.frame()` when `which.max` finds no hit (`oracle/probes/outcome-refusals.R`), so the port
/// refuses.
pub(super) fn nonfinite_lbf() -> Error {
    unsupported(
        "log Bayes factors of a credible set's effect that hold NaN or an infinity, where susieR \
         returns NaN probabilities or fails in data.frame()",
    )
}

#[cfg(test)]
mod tests;
