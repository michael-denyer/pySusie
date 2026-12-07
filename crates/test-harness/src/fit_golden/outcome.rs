//! Runs the calls of PR9f: `susie_post_outcome_configuration` on fitted objects the case passes
//! in, the oracle's `outcome_case`, which fits each trait first, and its
//! `outcome_summary_case`, the summary and the lines its print writes. The result is encoded as
//! `oracle/R/golden.R` encodes R's objects.

use parity::{List, Node, R_NA_INT, Value};
use susie_core::data::messages::{Error, Message};
use susie_core::fit::{FitContext, SusieFit};
use susie_core::post::outcome::summary::{Color, OutcomeSummary, SummaryArgs, summary};
use susie_core::post::outcome::{
    ColocRow, Element, OutcomeArgs, OutcomeConfiguration, OutcomeTables, RArg, SusiexTuple,
    TraitFit, config_active, susie_post_outcome_configuration,
};
use susie_core::rmath::NA_REAL;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::OracleProfile;
use susie_core::rmath::rng::MersenneTwister;

use super::{FitEntry, Run, fit_with, infer_fit_entry, match_args};
use crate::support::ctor_golden::{
    Inputs, f64n, f64s, list, node_r_arg, null, strings, with_attrs,
};

/// A call of PR9f.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// `susie_post_outcome_configuration(input, ...)` on fitted objects.
    Outcome,
    /// `outcome_case(traits, ...)`: a fit per trait, then the analysis.
    OutcomeCase,
    /// `outcome_summary_case(input, ..., summary_args)`.
    Summary,
}

impl Call {
    pub fn of_name(name: &str) -> Option<Call> {
        Some(match name {
            "susie_post_outcome_configuration" => Call::Outcome,
            "outcome_case" => Call::OutcomeCase,
            "outcome_summary_case" => Call::Summary,
            _ => return None,
        })
    }
}

fn rarg(node: Option<&Node>, default: RArg) -> RArg {
    node.map_or(default, node_r_arg)
}

fn outcome_args(inp: &mut Inputs<'_>) -> OutcomeArgs {
    let d = OutcomeArgs::default();
    OutcomeArgs {
        by: rarg(inp.take("by"), d.by),
        outcome_names: rarg(inp.take("outcome_names"), d.outcome_names),
        method: rarg(inp.take("method"), d.method),
        prob_thresh: rarg(inp.take("prob_thresh"), d.prob_thresh),
        single_effect_lfsr_cutoff: rarg(
            inp.take("single_effect_lfsr_cutoff"),
            d.single_effect_lfsr_cutoff,
        ),
        cs_only: rarg(inp.take("cs_only"), d.cs_only),
        p1: rarg(inp.take("p1"), d.p1),
        p2: rarg(inp.take("p2"), d.p2),
        p12: rarg(inp.take("p12"), d.p12),
    }
}

fn summary_args(node: Option<&Node>) -> SummaryArgs {
    let d = SummaryArgs::default();
    let Some(node) = node else { return d };
    let mut inp = Inputs::new(node);
    let args = SummaryArgs {
        prob_thresh: rarg(inp.take("prob_thresh"), d.prob_thresh),
        ambiguous_lower: rarg(inp.take("ambiguous_lower"), d.ambiguous_lower),
        signal_only: rarg(inp.take("signal_only"), d.signal_only),
        color: rarg(inp.take("color"), d.color),
    };
    inp.done();
    args
}

fn class_of(node: &Node) -> Vec<String> {
    match node.attr("class").map(|c| &c.value) {
        Some(Value::Str { values, .. }) => values.iter().flatten().cloned().collect(),
        _ => Vec::new(),
    }
}

/// The fields of one fitted object of the case's inputs, owned where R keeps them as names.
struct FitNode<'n> {
    alpha: Option<MatRef<'n>>,
    lbf: Option<MatRef<'n>>,
    alpha_names: Option<Vec<String>>,
    lbf_names: Option<Vec<String>>,
    cs: Option<Vec<usize>>,
}

fn matrix(node: Option<&Node>) -> (Option<MatRef<'_>>, Option<Vec<String>>) {
    let Some(node) = node else {
        return (None, None);
    };
    let Value::F64 { shape, data } = &node.value else {
        panic!("a fit's alpha or lbf_variable is not doubles")
    };
    assert_eq!(shape.len(), 2, "a fit's alpha or lbf_variable is a matrix");
    let names = node.attr("dimnames").and_then(|d| match &d.value {
        Value::List(l) => match &l.items[1].value {
            Value::Str { values, .. } => {
                Some(values.iter().map(|s| s.clone().expect("a name")).collect())
            }
            _ => None,
        },
        _ => None,
    });
    (MatRef::new(shape[0], shape[1], data), names)
}

/// `fit$sets$cs`: the effect of each set, read from the list's names `L1`, `L2`, ...
fn cs_effects(fit: &Node) -> Option<Vec<usize>> {
    let cs = fit.get("sets")?.get("cs")?;
    let Value::List(list) = &cs.value else {
        return None;
    };
    let names = list.names.as_ref()?;
    Some(
        names
            .iter()
            .map(|n| {
                let n = n.as_deref().expect("a set name");
                let l: usize = n
                    .strip_prefix('L')
                    .and_then(|d| d.parse().ok())
                    .expect("L<effect>");
                l - 1
            })
            .collect(),
    )
}

fn fit_node(node: &Node) -> Option<FitNode<'_>> {
    if !class_of(node).iter().any(|c| c == "susie") {
        return None;
    }
    let (alpha, alpha_names) = matrix(node.get("alpha"));
    let (lbf, lbf_names) = matrix(node.get("lbf_variable"));
    Some(FitNode {
        alpha,
        lbf,
        alpha_names,
        lbf_names,
        cs: cs_effects(node),
    })
}

impl FitNode<'_> {
    fn element(&self) -> Element<'_> {
        Element::Fit(TraitFit {
            alpha: self.alpha,
            lbf_variable: self.lbf,
            alpha_names: self.alpha_names.as_deref(),
            lbf_names: self.lbf_names.as_deref(),
            cs: self.cs.as_deref(),
        })
    }
}

/// `input` as `normalise_to_views` reads it: a single fit, or a list of elements with names.
fn input_elements(input: &Node) -> Vec<(Option<String>, Option<FitNode<'_>>)> {
    if let Some(fit) = fit_node(input) {
        return vec![(None, Some(fit))];
    }
    let Value::List(list) = &input.value else {
        panic!("input is neither a fit nor a list")
    };
    let names = list
        .names
        .clone()
        .unwrap_or_else(|| vec![None; list.items.len()]);
    names
        .into_iter()
        .zip(&list.items)
        .map(|(n, item)| (n, fit_node(item)))
        .collect()
}

fn trait_fit<'a>(fit: &'a SusieFit, cs: &'a [usize]) -> Element<'a> {
    let names = fit.variable_names.as_deref();
    Element::Fit(TraitFit {
        alpha: Some(fit.alpha.as_ref()),
        lbf_variable: Some(fit.lbf_variable.as_ref()),
        alpha_names: names,
        lbf_names: names,
        cs: Some(cs),
    })
}

/// Fits each trait of `traits` on one random stream, as the oracle's `outcome_case` does.
fn fit_traits<P: OracleProfile>(
    traits: &Node,
    seed: i64,
    messages: &mut Vec<Message>,
) -> Result<(Vec<Option<String>>, Vec<SusieFit>), Error> {
    let Value::List(list) = &traits.value else {
        panic!("traits is not a list")
    };
    let names = list
        .names
        .clone()
        .unwrap_or_else(|| vec![None; list.items.len()]);
    let mut rng = MersenneTwister::set_seed(seed as i32);
    let mut fits = Vec::with_capacity(list.items.len());
    for node in &list.items {
        match_args(node)?;
        let mut inp = Inputs::new(node);
        let entry = match inp.str("fit_fn").as_deref() {
            Some("susie_rss_lambda") => FitEntry::SusieRssLambda,
            Some(other) => panic!("fit_fn {other} is not one the harness runs"),
            None => infer_fit_entry(&inp),
        };
        let mut ctx = FitContext {
            rng: &mut rng,
            log: messages,
            trace: None,
            passes: None,
        };
        fits.push(fit_with::<P>(entry, inp, &mut ctx)?);
    }
    Ok((names, fits))
}

pub fn run<P: OracleProfile>(call: Call, inputs: &Node, seed: Option<i64>) -> Run {
    let mut inp = Inputs::new(inputs);
    let mut messages: Vec<Message> = Vec::new();
    let input_node = inp.take("input");
    let traits_node = inp.take("traits");
    let summary_node = inp.take("summary_args");
    let args = outcome_args(&mut inp);
    inp.done();

    let fitted;
    let (owned_nodes, cs_lists);
    let elements: Vec<(Option<String>, Element<'_>)> = match call {
        Call::OutcomeCase => {
            let traits = traits_node.expect("outcome_case has traits");
            let seed = seed.expect("the case has a seed");
            fitted = match fit_traits::<P>(traits, seed, &mut messages) {
                Ok(f) => f,
                Err(e) => return Run::from_error(&e, messages),
            };
            cs_lists = fitted
                .1
                .iter()
                .map(|f| {
                    f.credible_sets()
                        .iter()
                        .map(|s| s.effect)
                        .collect::<Vec<usize>>()
                })
                .collect::<Vec<_>>();
            fitted
                .0
                .iter()
                .cloned()
                .zip(fitted.1.iter().zip(&cs_lists))
                .map(|(n, (f, cs))| (n, trait_fit(f, cs)))
                .collect()
        }
        Call::Outcome | Call::Summary => {
            owned_nodes = input_elements(input_node.expect("the case has an input"));
            owned_nodes
                .iter()
                .map(|(n, f)| {
                    (
                        n.clone(),
                        f.as_ref().map_or(Element::NotAFit, FitNode::element),
                    )
                })
                .collect()
        }
    };
    let mut raised = Vec::new();
    let result = susie_post_outcome_configuration::<P>(&elements, &args, &mut raised);
    messages.extend(raised);
    let result = match result {
        Ok(r) => r,
        Err(e) => return Run::from_error(&e, messages),
    };
    let output = if call == Call::Summary {
        let x = result.expect("a summary case has a result");
        match summary(&x, &summary_args(summary_node)) {
            Ok(s) => list(vec![
                ("summary", summary_node_of(&s)),
                ("print", print_lines(&s)),
            ]),
            Err(e) => return Run::from_error(&e, messages),
        }
    } else {
        result.as_ref().map_or_else(null, result_node)
    };
    Run::from_result(Ok(output), messages)
}

// --- encoding ------------------------------------------------------------------------------------

fn i32v(data: Vec<i32>) -> Node {
    Node::i32_vec(data)
}

fn lglv(data: &[bool]) -> Node {
    Node::lgl_bools(data.iter().copied())
}

fn opt_strings(values: Vec<Option<String>>) -> Node {
    Node::str_vec(values)
}

fn named(node: Node, names: &[String]) -> Node {
    node.with_names(names.iter().cloned())
}

fn columns(cols: Vec<(String, Node)>) -> Node {
    Node::named_list(cols)
}

/// A data.frame as `rbind` or `[` leave it: integer row names 1..n, then the class.
fn data_frame(cols: Vec<(String, Node)>, rows: usize) -> Node {
    Node::data_frame(cols, rows)
}

fn top_attrs(node: Node, x: &OutcomeConfiguration) -> Node {
    with_attrs(
        node,
        vec![
            ("prob_thresh", f64n(x.prob_thresh)),
            (
                "single_effect_lfsr_cutoff",
                f64n(x.single_effect_lfsr_cutoff),
            ),
            ("method", strings(&[x.method.r_str().to_string()])),
            (
                "class",
                strings(&[
                    "susie_post_outcome_configuration".to_string(),
                    "list".to_string(),
                ]),
            ),
        ],
    )
}

fn result_node(x: &OutcomeConfiguration) -> Node {
    let body = match &x.tables {
        OutcomeTables::Susiex(tuples) => {
            let items: Vec<Node> = tuples
                .iter()
                .map(|t| tuple_node(t, &x.trait_names))
                .collect();
            let names = (!items.is_empty()).then(|| {
                (1..=items.len())
                    .map(|k| Some(format!("config_{k}")))
                    .collect()
            });
            ("susiex", Node::new(Value::List(List { names, items })))
        }
        OutcomeTables::Coloc(rows) => (
            "coloc_pairwise",
            coloc_node(
                &rows.iter().map(Some).collect::<Vec<_>>(),
                &x.trait_names,
                None,
            ),
        ),
    };
    top_attrs(list(vec![body]), x)
}

fn tuple_node(t: &SusiexTuple, traits: &[String]) -> Node {
    let n = traits.len();
    let n_configs = t.config_prob.len();
    let config_column = |trait_: usize| {
        i32v(
            (0..n_configs)
                .map(|m| i32::from(config_active(m, trait_)))
                .collect(),
        )
    };
    // as.data.frame(configs), then config_probability$config_prob, which replaces a trait column
    // of that name.
    let mut prob_cols: Vec<(String, Node)> = (0..n)
        .map(|k| (traits[k].clone(), config_column(k)))
        .collect();
    let prob = f64s(&t.config_prob);
    match prob_cols.iter_mut().find(|(name, _)| name == "config_prob") {
        Some(col) => col.1 = prob,
        None => prob_cols.push(("config_prob".to_string(), prob)),
    }
    let labels = t.cs_labels();
    let summary = with_attrs(
        columns(vec![
            ("cs_indices".to_string(), strings(&labels)),
            ("logBF_outcome".to_string(), f64s(&t.logbf_trait)),
            ("posthoc_prob".to_string(), f64s(&t.marginal_prob)),
            ("active".to_string(), lglv(&t.active)),
        ]),
        vec![
            ("class", strings(&["data.frame".to_string()])),
            ("row.names", strings(traits)),
        ],
    );
    let mut configs = Vec::with_capacity(n_configs * n);
    for k in 0..n {
        configs.extend((0..n_configs).map(|m| i32::from(config_active(m, k))));
    }
    let dimnames = Node::new(Value::List(List {
        names: None,
        items: vec![
            null(),
            strings(&(1..=n).map(|k| format!("trait_{k}")).collect::<Vec<_>>()),
        ],
    }));
    let configs = with_attrs(
        Node::new(Value::I32 {
            shape: vec![n_configs, n],
            data: configs,
        }),
        vec![("dimnames", dimnames)],
    );
    let indices: Vec<i32> = t.cs_indices.iter().map(|&l| l as i32 + 1).collect();
    let raw = list(vec![
        ("cs_indices", named(i32v(indices), traits)),
        ("cs_labels", named(strings(&labels), traits)),
        ("logBF_trait", named(f64s(&t.logbf_trait), traits)),
        ("configs", configs),
        ("config_prob", f64s(&t.config_prob)),
        ("marginal_prob", named(f64s(&t.marginal_prob), traits)),
        ("active", named(lglv(&t.active), traits)),
    ]);
    with_attrs(
        list(vec![
            ("config_probability", data_frame(prob_cols, n_configs)),
            ("config_summary", summary),
        ]),
        vec![("raw", raw)],
    )
}

/// The coloc table, with the summary's `verdict` and `top_pp` columns when `verdicts` is given.
fn coloc_node(
    rows: &[Option<&ColocRow>],
    traits: &[String],
    verdicts: Option<(&[Option<usize>], &[f64])>,
) -> Node {
    let names = |field: fn(&ColocRow) -> &str| {
        opt_strings(
            rows.iter()
                .map(|r| r.map(|r| field(r).to_owned()))
                .collect(),
        )
    };
    let trait_names = |field: fn(&ColocRow) -> usize| {
        opt_strings(
            rows.iter()
                .map(|r| r.map(|r| traits[field(r)].clone()))
                .collect(),
        )
    };
    let indices = |field: fn(&ColocRow) -> usize| {
        i32v(
            rows.iter()
                .map(|r| r.map_or(R_NA_INT, |r| field(r) as i32 + 1))
                .collect(),
        )
    };
    let mut cols = vec![
        ("trait1".to_owned(), trait_names(|r| r.trait1)),
        ("trait2".to_owned(), trait_names(|r| r.trait2)),
        ("l1".to_owned(), indices(|r| r.l1)),
        ("l2".to_owned(), indices(|r| r.l2)),
        ("hit1".to_owned(), names(|r| &r.hit1)),
        ("hit2".to_owned(), names(|r| &r.hit2)),
    ];
    for h in 0..5 {
        cols.push((
            format!("PP.H{h}"),
            f64s(
                &rows
                    .iter()
                    .map(|r| r.map_or(NA_REAL, |r| r.pp[h]))
                    .collect::<Vec<_>>(),
            ),
        ));
    }
    if let Some((verdict, top_pp)) = verdicts {
        let labels = verdict
            .iter()
            .map(|v| v.map(|h| susie_core::post::outcome::summary::COLOC_LABELS[h].to_string()))
            .collect();
        cols.push(("verdict".to_string(), opt_strings(labels)));
        cols.push(("top_pp".to_string(), f64s(top_pp)));
    }
    if rows.is_empty() {
        // The empty data.frame() of coloc_pairwise_abf: the class, then no row names.
        return with_attrs(
            columns(cols),
            vec![
                ("class", strings(&["data.frame".to_string()])),
                ("row.names", i32v(Vec::new())),
            ],
        );
    }
    data_frame(cols, rows.len())
}

fn count(n: usize) -> Node {
    i32v(vec![n as i32])
}

fn summary_node_of(s: &OutcomeSummary) -> Node {
    let (susiex_table, susiex_n_total, susiex_n_kept) = s.susiex_parts();
    let (coloc_rows, coloc_n_total, coloc_n_kept) = s.coloc_parts();
    let susiex = susiex_table.map_or_else(null, |t| {
        let mut cols = vec![(
            "tuple".to_string(),
            strings(&t.rows.iter().map(|r| r.tuple.clone()).collect::<Vec<_>>()),
        )];
        for (k, name) in t.columns.iter().enumerate() {
            cols.push((
                name.clone(),
                f64s(&t.rows.iter().map(|r| r.probs[k]).collect::<Vec<_>>()),
            ));
        }
        cols.push((
            "top_pattern".to_string(),
            strings(
                &t.rows
                    .iter()
                    .map(|r| r.top_pattern.clone())
                    .collect::<Vec<_>>(),
            ),
        ));
        cols.push((
            "top_prob".to_string(),
            f64s(&t.rows.iter().map(|r| r.top_prob).collect::<Vec<_>>()),
        ));
        data_frame(cols, t.rows.len())
    });
    let coloc = coloc_rows.map_or_else(null, |v| {
        let rows: Vec<_> = v.iter().map(|r| r.row.as_ref()).collect();
        let verdicts: Vec<Option<usize>> = v.iter().map(|r| r.verdict).collect();
        let top: Vec<f64> = v.iter().map(|r| r.top_pp).collect();
        coloc_node(&rows, &s.trait_names, Some((&verdicts, &top)))
    });
    let color = match s.color {
        Color::Auto => strings(&["auto".to_string()]),
        Color::On => lglv(&[true]),
        Color::Off => lglv(&[false]),
    };
    with_attrs(
        list(vec![
            ("susiex", susiex),
            ("susiex_n_total", count(susiex_n_total)),
            ("susiex_n_kept", count(susiex_n_kept)),
            ("coloc_pairwise", coloc),
            ("coloc_n_total", count(coloc_n_total)),
            ("coloc_n_kept", count(coloc_n_kept)),
            ("prob_thresh", f64n(s.prob_thresh)),
            ("ambiguous_lower", f64n(s.ambiguous_lower)),
            ("signal_only", lglv(&[s.signal_only])),
            ("color", color),
        ]),
        vec![(
            "class",
            strings(&[
                "summary.susie_post_outcome_configuration".to_string(),
                "list".to_string(),
            ]),
        )],
    )
}

/// `capture.output(print(s))`: the lines print writes. The oracle's `has_color()` is false, so
/// `"auto"` prints without colour.
fn print_lines(s: &OutcomeSummary) -> Node {
    let text = s.print(s.color == Color::On);
    let lines: Vec<String> = text
        .strip_suffix('\n')
        .unwrap_or(&text)
        .split('\n')
        .map(String::from)
        .collect();
    strings(&lines)
}
