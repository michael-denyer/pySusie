//! Runs a `susie()`, `susie_ss()`, `susie_rss()`, `susie_ser()`, `susie_auto()`,
//! `susie_trendfilter()` or `susie_init_coef()` golden case through the Rust port and encodes the
//! result as the oracle encodes R's `susie` object (`oracle/R/golden.R`), for `parity` to compare.
//!
//! Only the golden case's `case_id`, `call`, `seed` and `inputs` are read, plus whether it has
//! trace records, which says the oracle traced it. The output, the messages and the trace come
//! from the port alone.

use std::path::Path;

use parity::{Case, CompareOptions, Node, Value, bisect, compare_cases, load_case};
use susie_core::data::messages::{Error, Message};
use susie_core::data::params::{Convergence, IndividualOptions, PriorMethodChoice, ResidualMethod};
use susie_core::fit::{
    AutoOptions, FitContext, Passes, SerDataInput, SerOptions, SerTrace, SusieFit, susie,
    susie_auto, susie_init_coef_numeric, susie_rss, susie_rss_panel_stage1, susie_ser, susie_ss,
    susie_trendfilter, trend_filter_options,
};
use susie_core::rmath::profile::OracleProfile;
use susie_core::rmath::rng::MersenneTwister;
use susie_core::rss_lambda::susie_rss_lambda;

mod encode;
mod m2b;
mod m3;
mod mrash;
mod outcome;
mod sparse;

use crate::support::ctor_golden::{
    self, Inputs, case_dirs, error_node, message, read_options, response, rss_inputs, ss_inputs,
    vector, x_matrix,
};
use encode::{
    fit_node, i32n, i32s, init_coef_node, matrix_node, opt_strs, trace_records, unnamed_list,
};

/// `susie()`'s `match.arg()` calls, in R's order, on the string options the case passes.
pub fn match_args(inputs: &Node) -> Result<(), Error> {
    let arg = |name: &str| match inputs.get(name).map(|n| &n.value) {
        Some(Value::Str { values, .. }) => values[0].clone(),
        _ => None,
    };
    if let Some(s) = arg("estimate_residual_method") {
        ResidualMethod::from_r_str(&s)?;
    }
    if let Some(s) = arg("convergence_method") {
        Convergence::from_r_str(&s)?;
    }
    // resolve_mixture_prior() matches the method only when the call gives no grid.
    if let Some(s) = arg("estimate_prior_method")
        && inputs.get("prior_variance_grid").is_none()
    {
        PriorMethodChoice::from_r_str(&s)?;
    }
    Ok(())
}

/// What the port made of one case.
pub struct Run {
    pub output: Node,
    pub messages: Vec<Message>,
    pub trace: Vec<SerTrace>,
    /// The port's error when it refused the case for a reason R does not have.
    pub refused: Option<Error>,
}

impl Run {
    pub(super) fn ok(output: Node) -> Self {
        Run {
            output,
            messages: Vec::new(),
            trace: Vec::new(),
            refused: None,
        }
    }

    pub(super) fn from_error(e: &Error, messages: Vec<Message>) -> Self {
        Run {
            output: error_node(e),
            messages,
            trace: Vec::new(),
            refused: (!matches!(e, Error::Stop(_))).then(|| e.clone()),
        }
    }

    pub(super) fn from_result(result: Result<Node, Error>, messages: Vec<Message>) -> Self {
        match result {
            Ok(output) => Run {
                output,
                messages,
                trace: Vec::new(),
                refused: None,
            },
            Err(e) => Self::from_error(&e, messages),
        }
    }

    pub(super) fn from_fit(
        result: Result<SusieFit, Error>,
        messages: Vec<Message>,
        trace: Vec<SerTrace>,
    ) -> Self {
        match result {
            Ok(fit) => Run {
                output: fit_node(&fit),
                messages,
                trace,
                refused: None,
            },
            Err(e) => Run {
                output: error_node(&e),
                messages,
                trace,
                refused: (!matches!(e, Error::Stop(_))).then_some(e),
            },
        }
    }
}

/// Entries that produce a `SusieFit` and support `fit_with` / `run_passes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitEntry {
    Susie,
    SusieSs,
    SusieRss,
    SusieAuto,
    SusieTrendfilter,
    SusieRssLambda,
    SusieSer,
    /// `panel_stage1_case(...)`: the joint fit of a list of panels.
    PanelStage1,
    /// `susie()` on a sparse `X`, through the oracle's helper.
    SusieSparse,
    /// `susie_auto()` on a sparse `X`, through the oracle's helper.
    SusieAutoSparse,
}

/// The fitting function a case calls, from the text of its call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Susie,
    SusieSs,
    SusieRss,
    SusieAuto,
    SusieTrendfilter,
    SusieInitCoef,
    SusieRssLambda,
    SusieSer,
    /// `panel_stage1_case(...)`: the joint fit of a list of panels.
    PanelStage1,
    /// `eigen(x, symmetric = TRUE)`.
    Eigen,
    EstimateS,
    /// `kriging_rss(...)$conditional_dist`, which the oracle calls through a helper.
    Kriging,
    /// A milestone 3 call that returns no fit: a kernel of R, or a getter on a fit.
    M3(m3::Call),
    /// A call of PR9k: `mr.ash`, `mr.ash.rss`, their helpers and their compiled kernels.
    MrAsh(mrash::Call),
    /// A call of PR9f: `susie_post_outcome_configuration`, its summary and its print.
    Outcome(outcome::Call),
    /// `susie()` and `susie_auto()` on a sparse `X`, through the oracle's helpers.
    SusieSparse,
    SusieAutoSparse,
    /// The kernels of the PR9g gate.
    SparseKernels,
}

impl Entry {
    /// Returns the fit-producing entry when this call runs `fit_with`, or `None` otherwise.
    pub fn as_fit(self) -> Option<FitEntry> {
        Some(match self {
            Entry::Susie => FitEntry::Susie,
            Entry::SusieSs => FitEntry::SusieSs,
            Entry::SusieRss => FitEntry::SusieRss,
            Entry::SusieAuto => FitEntry::SusieAuto,
            Entry::SusieTrendfilter => FitEntry::SusieTrendfilter,
            Entry::SusieRssLambda => FitEntry::SusieRssLambda,
            Entry::SusieSer => FitEntry::SusieSer,
            Entry::PanelStage1 => FitEntry::PanelStage1,
            Entry::SusieSparse => FitEntry::SusieSparse,
            Entry::SusieAutoSparse => FitEntry::SusieAutoSparse,
            Entry::SusieInitCoef
            | Entry::Eigen
            | Entry::EstimateS
            | Entry::Kriging
            | Entry::M3(_)
            | Entry::MrAsh(_)
            | Entry::Outcome(_)
            | Entry::SparseKernels => return None,
        })
    }

    /// Resolves a call string without panicking on calls the harness does not handle.
    pub fn try_of_call(call: &str) -> Option<Entry> {
        let name = call.split('(').next()?;
        Some(match name {
            "susie" => Entry::Susie,
            "susie_ss" => Entry::SusieSs,
            "susie_rss" => Entry::SusieRss,
            "susie_auto" => Entry::SusieAuto,
            "susie_trendfilter" => Entry::SusieTrendfilter,
            "susie_init_coef" => Entry::SusieInitCoef,
            "susie_rss_lambda" => Entry::SusieRssLambda,
            "susie_ser" => Entry::SusieSer,
            "panel_stage1_case" => Entry::PanelStage1,
            "eigen" => Entry::Eigen,
            "estimate_s_rss" => Entry::EstimateS,
            "kriging_conditional_dist" => Entry::Kriging,
            "susie_sparse_case" => Entry::SusieSparse,
            "susie_auto_sparse_case" => Entry::SusieAutoSparse,
            "sparse_kernels_case" => Entry::SparseKernels,
            other => m3::Call::of_name(other)
                .map(Entry::M3)
                .or_else(|| mrash::Call::of_name(other).map(Entry::MrAsh))
                .or_else(|| outcome::Call::of_name(other).map(Entry::Outcome))?,
        })
    }

    pub fn of_call(call: &str) -> Entry {
        let name = call.split('(').next().expect("a call has a function name");
        Self::try_of_call(call).unwrap_or_else(|| panic!("no fitting function named {name}"))
    }
}

/// Infers the fit entry from input arguments (`X`+`y` -> `Susie`, `XtX` -> `SusieSs`, else `SusieRss`).
pub(super) fn infer_fit_entry(inp: &Inputs<'_>) -> FitEntry {
    if inp.peek("X").is_some() && inp.peek("y").is_some() {
        FitEntry::Susie
    } else if inp.peek("XtX").is_some() {
        FitEntry::SusieSs
    } else {
        FitEntry::SusieRss
    }
}

/// Whether the case passes `init_only = TRUE`, so that R returns the constructed objects.
fn is_init_only(inputs: &Node) -> bool {
    matches!(
        inputs.get("init_only").map(|n| &n.value),
        Some(Value::Lgl { data, .. }) if data[..] == [1]
    )
}

/// `susie()`'s options.
fn individual_options(inp: &mut Inputs<'_>, opts: &mut IndividualOptions) {
    read_options(opts, |o| o.read(inp));
}

/// A count given as an R number, such as `L_init = 3`.
fn count(inp: &mut Inputs<'_>, name: &str) -> Option<usize> {
    inp.f64(name).map(|v| {
        assert!(v >= 0.0 && v.fract() == 0.0, "{name} = {v} is not a count");
        v as usize
    })
}

/// Runs a `susie_init_coef()` case, which fits nothing.
fn run_init_coef(inputs: &Node) -> Run {
    let mut inp = Inputs::new(inputs);
    let index: Vec<Option<usize>> = match &inp.take("coef_index").expect("coef_index").value {
        Value::F64 { data, .. } => data.iter().map(|&v| Some(v as usize)).collect(),
        Value::I32 { data, .. } => data.iter().map(|&v| Some(v as usize)).collect(),
        other => panic!("coef_index is {}", other.kind()),
    };
    let value = vector(inp.take("coef_value").expect("coef_value"));
    let p = inp.f64("p").expect("p");
    inp.done();
    let mut messages = Vec::new();
    let result =
        susie_init_coef_numeric(&index, &value.data, p, &mut messages).map(|i| init_coef_node(&i));
    Run::from_result(result, messages)
}

/// Runs the fit `entry` names on the arguments left in `inp`, which must all be the fit's.
pub fn fit_with<P: OracleProfile>(
    entry: FitEntry,
    mut inp: Inputs<'_>,
    ctx: &mut FitContext<'_>,
) -> Result<SusieFit, Error> {
    match entry {
        FitEntry::Susie | FitEntry::SusieSparse => {
            let x = if entry == FitEntry::SusieSparse {
                sparse::x_input(&mut inp)?
            } else {
                x_matrix(inp.take("X").expect("X")).into()
            };
            let y = response(inp.take("y").expect("y"));
            let mut opts = IndividualOptions::default();
            individual_options(&mut inp, &mut opts);
            inp.done();
            susie::<P>(x, y, &opts, ctx)
        }
        FitEntry::SusieAuto | FitEntry::SusieAutoSparse => {
            let x = if entry == FitEntry::SusieAutoSparse {
                sparse::x_input(&mut inp)?
            } else {
                x_matrix(inp.take("X").expect("X")).into()
            };
            let y = vector(inp.take("y").expect("y"));
            // susie_auto()'s own arguments, read before the ones it passes on.
            let defaults = AutoOptions::default();
            let auto = AutoOptions {
                l_init: count(&mut inp, "L_init").unwrap_or(defaults.l_init),
                l_max: inp.f64("L_max").unwrap_or(defaults.l_max),
                init_tol: inp.nullable_scalar("init_tol").unwrap_or(defaults.init_tol),
                standardize: inp.lgl("standardize").unwrap_or(defaults.standardize),
                intercept: inp.lgl("intercept").unwrap_or(defaults.intercept),
                max_iter: inp.f64("max_iter").unwrap_or(defaults.max_iter),
                tol: inp.nullable_scalar("tol").unwrap_or(defaults.tol),
            };
            let mut passed = IndividualOptions::default();
            individual_options(&mut inp, &mut passed);
            inp.done();
            susie_auto::<P>(&x, &y, &auto, &passed, ctx)
        }
        FitEntry::SusieTrendfilter => {
            let y = vector(inp.take("y").expect("y"));
            let order = count(&mut inp, "order").unwrap_or(0) as u32;
            let use_mad = inp.lgl("use_mad").unwrap_or(true);
            let mut opts = trend_filter_options();
            individual_options(&mut inp, &mut opts);
            inp.done();
            susie_trendfilter::<P>(&y, order, use_mad, &opts, ctx)
        }
        FitEntry::SusieRssLambda => {
            let (z, r, x, n, opts) = m2b::rss_lambda_inputs(&mut inp);
            inp.done();
            susie_rss_lambda::<P>(z, r, None, x, n, &opts, ctx)
        }
        FitEntry::SusieSer => {
            let mut opts = SerOptions::default();
            opts.read(&mut inp)?;
            let input = SerDataInput {
                z: inp
                    .take("z")
                    .filter(|n| !matches!(n.value, Value::Null))
                    .map(vector)
                    .map(Into::into),
                bhat: inp
                    .take("bhat")
                    .filter(|n| !matches!(n.value, Value::Null))
                    .map(vector)
                    .map(Into::into),
                shat: inp
                    .take("shat")
                    .filter(|n| !matches!(n.value, Value::Null))
                    .map(vector)
                    .map(Into::into),
                n: inp.nullable_scalar("n").flatten(),
                var_y: inp.nullable_scalar("var_y").flatten(),
            };
            inp.done();
            susie_ser::<P>(input, &opts, ctx)
        }
        FitEntry::SusieSs => {
            let (xtx, xty, yty, n, opts) = ss_inputs(&mut inp);
            inp.done();
            susie_ss::<P>(xtx, xty, yty, n.into(), &opts, ctx)
        }
        FitEntry::SusieRss => {
            let (input, opts) = rss_inputs(&mut inp);
            opts.and_then(|opts| {
                inp.done();
                susie_rss::<P>(input, &opts, ctx)
            })
        }
        FitEntry::PanelStage1 => {
            let (input, opts) = rss_inputs(&mut inp);
            opts.and_then(|opts| {
                inp.done();
                susie_rss_panel_stage1::<P>(input, &opts, ctx)
            })
        }
    }
}

/// Shared execution path for `run` and `run_passes` on fit-producing entries.
fn execute_fit<P: OracleProfile>(
    entry: FitEntry,
    inputs: &Node,
    seed: Option<i64>,
    messages: &mut Vec<Message>,
    trace: Option<&mut Vec<SerTrace>>,
    passes: Option<&mut Passes>,
) -> Result<SusieFit, Error> {
    if entry != FitEntry::SusieSer {
        match_args(inputs)?;
    }
    let mut rng = MersenneTwister::set_seed(seed.expect("the case has a seed") as i32);
    let mut ctx = FitContext {
        rng: &mut rng,
        log: messages,
        trace,
        passes,
    };
    fit_with::<P>(entry, Inputs::new(inputs), &mut ctx)
}

/// Runs the case's call on its inputs, with R's random stream seeded as the oracle seeds it
/// immediately before the call.
pub fn run<P: OracleProfile>(entry: Entry, inputs: &Node, seed: Option<i64>) -> Run {
    let fit_entry = match entry.as_fit() {
        Some(fit_entry) => fit_entry,
        None => {
            return match entry {
                Entry::SusieInitCoef => run_init_coef(inputs),
                Entry::M3(call) => m3::run::<P>(call, inputs, seed),
                Entry::MrAsh(call) => mrash::run::<P>(call, inputs),
                Entry::Outcome(call) => outcome::run::<P>(call, inputs, seed),
                Entry::SparseKernels => sparse::run_kernels::<P>(inputs),
                other => m2b::run_plain::<P>(other, inputs, seed),
            };
        }
    };
    if is_init_only(inputs) {
        let ctor = match fit_entry {
            FitEntry::Susie => ctor_golden::Entry::Individual,
            FitEntry::SusieSs => ctor_golden::Entry::Ss,
            FitEntry::SusieRss => ctor_golden::Entry::Rss,
            other => panic!("{other:?} has no init_only"),
        };
        let (output, messages, refused) = ctor_golden::run::<P>(ctor, inputs);
        return Run {
            output,
            messages,
            trace: Vec::new(),
            refused,
        };
    }
    let mut messages = Vec::new();
    let mut trace = Vec::new();
    let result = execute_fit::<P>(
        fit_entry,
        inputs,
        seed,
        &mut messages,
        Some(&mut trace),
        None,
    );
    Run::from_fit(result, messages, trace)
}

/// `catch_unwind` with the panic hook silenced, so a case's panic prints nothing while the
/// caller's own assertions still print their reason.
#[allow(dead_code)]
pub fn quietly<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(hook);
    result
}

/// Runs `fit_with` with `Passes` recorded for entries that `run` sends straight to `fit_with`.
/// Returns `None` for non-fit entries and `init_only = TRUE` cases.
#[allow(dead_code)]
pub fn run_passes<P: OracleProfile>(
    entry: Entry,
    inputs: &Node,
    seed: Option<i64>,
) -> Option<(Passes, bool)> {
    let fit_entry = entry.as_fit()?;
    if is_init_only(inputs) {
        return None;
    }
    let mut messages = Vec::new();
    let mut passes = Passes::default();
    let result = execute_fit::<P>(
        fit_entry,
        inputs,
        seed,
        &mut messages,
        None,
        Some(&mut passes),
    );
    Some((passes, result.is_ok()))
}

/// Mutable access to an `f64` leaf under `case.output` (`None` for the root leaf itself, or a
/// `/`-delimited path of named list fields).
pub fn output_f64<'c>(case: &'c mut Case, path: Option<&str>) -> &'c mut Vec<f64> {
    let mut node = &mut case.output;
    if let Some(path) = path {
        for segment in path.split('/') {
            node = node
                .get_mut(segment)
                .unwrap_or_else(|| panic!("no output field {segment} in {path}"));
        }
    }
    node.as_f64s_mut()
        .unwrap_or_else(|| panic!("{} is not doubles", path.unwrap_or("output")))
}

/// The actual case for a golden case: the golden case's identity and inputs, with the port's
/// output, messages and, when the oracle traced the case, trace.
pub fn actual_case<P: OracleProfile>(golden: &Case) -> (Case, Option<Error>) {
    let run = run::<P>(Entry::of_call(&golden.call), &golden.inputs, golden.seed);
    let trace = if golden.trace.is_empty() {
        Vec::new()
    } else {
        trace_records(&run.trace)
    };
    let case = Case {
        case_id: golden.case_id.clone(),
        call: golden.call.clone(),
        seed: golden.seed,
        oracle: serde_json::json!({ "producer": "susie-core" }),
        inputs: golden.inputs.clone(),
        output: run.output,
        messages: run.messages.iter().map(message).collect(),
        trace,
    };
    (case, run.refused)
}

/// What one slice's cases came to.
pub struct SliceResult {
    pub cases: usize,
    pub trace_records: usize,
    /// `case: why`, for each case that did not match.
    pub failures: Vec<String>,
    /// `case: option`, for each case the port refused as unsupported.
    pub refused: Vec<String>,
    /// The largest absolute difference of each tier C field, as `(case, field, difference)`.
    pub tier_c: Vec<(String, &'static str, f64)>,
    /// The tier C cases held to a documented bound above the tolerance.
    pub tier_c_exceptions: Vec<String>,
}

/// Whether `actual` matches `golden` as a lane judges it: tier C fields within their bounds and
/// everything else bit for bit.
#[allow(dead_code)] // only the m2b tests call it
pub fn matches_with_tiers(golden: &Case, actual: Case) -> bool {
    compare_cases(golden, &actual, &tier_options()).passed
}

fn tier_options() -> CompareOptions {
    CompareOptions {
        kriging_loglr: true,
        ..CompareOptions::default()
    }
}

fn check_case<P: OracleProfile>(golden: &Case, result: &mut SliceResult) {
    let (actual, refused) = actual_case::<P>(golden);
    result.trace_records += golden.trace.len();
    match refused {
        Some(Error::Unsupported(option)) => {
            result.refused.push(format!("{}: {option}", golden.case_id));
            return;
        }
        Some(e) => {
            result
                .failures
                .push(format!("{}: refused: {e}", golden.case_id));
            return;
        }
        None => {}
    }
    let options = tier_options();
    let report = compare_cases(golden, &actual, &options);
    if let Some(loglr) = &report.loglr {
        result
            .tier_c
            .push((golden.case_id.clone(), "logLR", loglr.max_abs_diff));
        if loglr.used_exception() {
            result.tier_c_exceptions.push(golden.case_id.clone());
        }
    }
    if report.passed {
        return;
    }
    let first = match bisect(golden, &actual, &options) {
        Some(d) => format!(
            "first diverging trace record {} (iter {}, l {}): {} {:?}: {:?}",
            d.record, d.iter, d.l, d.first.path, d.first.index, d.first.detail
        ),
        None => report
            .mismatches
            .first()
            .map(|m| format!("first {} {:?}: {:?}", m.path, m.index, m.detail))
            .unwrap_or_default(),
    };
    let fields: Vec<String> = report
        .fields
        .iter()
        .filter(|f| f.mismatches > 0)
        .take(12)
        .map(|f| format!("{} ({}, max ulp {:?})", f.path, f.mismatches, f.max_ulp))
        .collect();
    result.failures.push(format!(
        "{}: {first}; fields: {}",
        golden.case_id,
        fields.join(", ")
    ));
}

/// Compares every case of `base/slice` with the port's run of it, prints the count and, when
/// `SUSIE_IBSS_REPORT` names a directory, writes `<slice>.json` there.
pub fn check_slice<P: OracleProfile>(base: &Path, slice: &str) -> SliceResult {
    let dirs = case_dirs(&base.join(slice));
    assert!(
        !dirs.is_empty(),
        "{slice} under {} holds no cases",
        base.display()
    );
    let mut result = SliceResult {
        cases: dirs.len(),
        trace_records: 0,
        failures: Vec::new(),
        refused: Vec::new(),
        tier_c: Vec::new(),
        tier_c_exceptions: Vec::new(),
    };
    for dir in &dirs {
        let golden = load_case(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        check_case::<P>(&golden, &mut result);
    }
    println!(
        "{slice}: {} of {} cases match, {} refused, {} fail, {} trace records compared",
        result.cases - result.failures.len() - result.refused.len(),
        result.cases,
        result.refused.len(),
        result.failures.len(),
        result.trace_records,
    );
    for line in result.failures.iter().chain(&result.refused) {
        println!("  {line}");
    }
    let tier_c_worst = result.tier_c.iter().map(|t| t.2).fold(0.0, f64::max);
    if !result.tier_c.is_empty() {
        let within = result
            .tier_c
            .iter()
            .filter(|t| !result.tier_c_exceptions.contains(&t.0))
            .map(|t| t.2)
            .fold(0.0, f64::max);
        println!(
            "{slice}: tier C fields in {} cases; {} within tolerance, largest absolute \
             difference {within:e}; documented exceptions {:?}, largest {tier_c_worst:e}",
            result.tier_c.len(),
            result.tier_c.len() - result.tier_c_exceptions.len(),
            result.tier_c_exceptions,
        );
    }
    if let Some(dir) = std::env::var_os("SUSIE_IBSS_REPORT") {
        let report = serde_json::json!({
            "slice": slice,
            "cases": result.cases,
            "matched": result.cases - result.failures.len() - result.refused.len(),
            "refused": result.refused,
            "failed": result.failures,
            "trace_records_compared": result.trace_records,
            "tier_c_cases": result.tier_c.len(),
            "tier_c_largest_abs_diff": tier_c_worst,
            "tier_c_documented_exceptions": result.tier_c_exceptions,
            "tier_c": result.tier_c.iter().map(|(case, field, diff)| {
                serde_json::json!({"case": case, "field": field, "max_abs_diff": diff})
            }).collect::<Vec<_>>(),
        });
        let path = Path::new(&dir).join(format!("{slice}.json"));
        std::fs::write(&path, format!("{report:#}\n"))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    result
}
