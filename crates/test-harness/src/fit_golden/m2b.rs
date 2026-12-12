//! Runs the milestone 2b calls that return no `susie` object: `eigen()`, `estimate_s_rss()` and
//! the `conditional_dist` table of `kriging_rss()`. Also decodes the arguments of
//! `susie_rss_lambda()`.

use parity::{Node, Value};
use susie_core::data::messages::{Error, Message};
use susie_core::data::{Matrix, RNum, Vector};
use susie_core::diag::Ld;
use susie_core::diag::estimate_s::estimate_s_rss_from_r;
use susie_core::diag::kriging::{ConditionalDist, kriging_rss};
use susie_core::fit::mismatch::{BfAttenuation, MismatchFit, SerModel, TraceRow};
use susie_core::rmath::lapack::{Eigen, eigen_symmetric};
use susie_core::rmath::mat::{Mat, MatRef};
use susie_core::rmath::profile::OracleProfile;
use susie_core::rmath::rng::MersenneTwister;
use susie_core::rss_lambda::{PanelArg, RssLambdaOptions};

use super::{Entry, Run, i32n, i32s, matrix_node, opt_strs, unnamed_list};
use crate::post_common::render_sets;
use crate::support::ctor_golden::{
    Inputs, classed, eigen_attr, f64n, f64s, lgl, list, matrix_with, num, read_options, rnum,
    string, strings, vector, vector_node, with_attrs,
};

fn square(m: &Mat) -> Node {
    Node::f64_matrix(m.nrow(), m.ncol(), m.data().to_vec())
}

/// `eigen()`'s result: `values` and `vectors`, of class `eigen`.
fn eigen_node(e: &Eigen) -> Node {
    classed(
        vec![("values", f64s(&e.values)), ("vectors", square(&e.vectors))],
        "eigen",
    )
}

/// A matrix argument that may carry `attr(R, "eigen")`.
struct LdInput<'n> {
    r: Matrix<'n>,
    eigen: Option<Eigen>,
}

fn ld_input(node: &Node) -> LdInput<'_> {
    LdInput {
        r: matrix_with(node, &["dimnames", "eigen"]),
        eigen: eigen_attr(node),
    }
}

impl LdInput<'_> {
    fn ld(&self) -> Ld<'_> {
        Ld {
            r: self.r.view(),
            eigen: self.eigen.as_ref(),
        }
    }
}

/// The `conditional_dist` data frame. Its row names are `names(z)` when `z` has names.
fn conditional_dist_node(d: &ConditionalDist, names: Option<&Vec<String>>) -> Node {
    let cols = vec![
        ("z", f64s(&d.z)),
        ("condmean", f64s(&d.condmean)),
        ("condvar", f64s(&d.condvar)),
        ("z_std_diff", f64s(&d.z_std_diff)),
        ("logLR", f64s(&d.log_lr)),
    ];
    // data.frame() sets the class before the row names.
    let row_names = match names {
        None => i32s((1..=d.z.len() as i32).collect()),
        Some(names) => strings(names),
    };
    with_attrs(
        list(cols),
        vec![("class", string("data.frame")), ("row.names", row_names)],
    )
}

/// Runs an `eigen()`, `estimate_s_rss()` or `kriging_conditional_dist()` case. Only kriging draws
/// from R's random stream, seeded with the case's `seed`.
pub fn run_plain<P: OracleProfile>(entry: Entry, inputs: &Node, seed: Option<i64>) -> Run {
    let mut inp = Inputs::new(inputs);
    let mut messages: Vec<Message> = Vec::new();
    let result = match entry {
        Entry::Eigen => {
            let x = inp.take("x").expect("x");
            assert_eq!(inp.lgl("symmetric"), Some(true), "symmetric = TRUE");
            inp.done();
            let Value::F64 { shape, data } = &x.value else {
                panic!("x is not doubles")
            };
            let x = MatRef::new(shape[0], shape[1], data).expect("a matrix");
            eigen_symmetric(x)
                .map_err(Error::Stop)
                .map(|e| eigen_node(&e))
        }
        Entry::EstimateS => {
            let z = vector(inp.take("z").expect("z"));
            let r = ld_input(inp.take("R").expect("R"));
            let n = inp.take("n").map(|n| rnum(n).value());
            let r_tol = inp.f64("r_tol").unwrap_or(1e-8);
            let method = inp.str("method").unwrap_or_else(|| "null-mle".into());
            inp.done();
            estimate_s_rss_from_r::<P>(&z.data, r.ld(), n, r_tol, &method, &mut messages).map(f64n)
        }
        Entry::Kriging => {
            let z = vector(inp.take("z").expect("z"));
            let r = ld_input(inp.take("R").expect("R"));
            let n = inp.take("n").map(|n| rnum(n).value());
            let r_tol = inp.f64("r_tol").unwrap_or(1e-8);
            let s = inp.f64("s");
            inp.done();
            let mut rng = MersenneTwister::set_seed(seed.expect("the case has a seed") as i32);
            kriging_rss::<P>(&z.data, r.ld(), n, r_tol, s, &mut rng, &mut messages)
                .map(|d| conditional_dist_node(&d, z.names.as_ref()))
        }
        other => unreachable!("{other:?} returns a fit"),
    };
    Run::from_result(result, messages)
}

/// An `R` or `X` argument: a list, such as a list of panels or a data frame, or one matrix.
fn panel_arg(node: &Node) -> PanelArg<'_> {
    match &node.value {
        Value::List(_) => PanelArg::List,
        _ => PanelArg::Matrix(matrix_with(node, &["dimnames"])),
    }
}

/// The arguments of a `susie_rss_lambda()` call.
#[allow(clippy::type_complexity)]
pub fn rss_lambda_inputs<'n>(
    inp: &mut Inputs<'n>,
) -> (
    Option<Vector<'n>>,
    Option<PanelArg<'n>>,
    Option<PanelArg<'n>>,
    Option<RNum>,
    RssLambdaOptions,
) {
    let z = inp
        .take("z")
        .filter(|n| !matches!(n.value, Value::Null))
        .map(vector);
    let r = inp.take("R").map(panel_arg);
    let x = inp.take("X").map(panel_arg);
    let n = inp.take("n").map(rnum);
    let mut opts = RssLambdaOptions::default();
    read_options(&mut opts, |o| o.read(inp));
    (z, r, x, n, opts)
}

// --- R_finite and R_mismatch --------------------------------------------------------------------

const R_NA_INT: i32 = i32::MIN;

fn named(node: Node, names: &[String]) -> Node {
    with_attrs(node, vec![("names", strings(names))])
}

fn lgl_or_na(value: Option<bool>) -> Node {
    Node::new(Value::Lgl {
        shape: vec![1],
        data: vec![value.map_or(R_NA_INT, i32::from)],
    })
}

/// `R_finite_B`, an integer when it came from `nrow(X)`.
fn reference_size(m: &MismatchFit) -> Node {
    match m.b {
        susie_core::data::RNum::Int(n) => i32n(n),
        susie_core::data::RNum::Dbl(x) => f64n(x),
    }
}

pub(super) fn init_node(m: &MismatchFit) -> Option<Node> {
    m.init.as_ref().map(|i| {
        let i = &i.record;
        list(vec![
            ("method", string("ser")),
            ("ld_coherence", f64n(i.ld_coherence)),
            ("lambda_bias", f64n(i.lambda_bias)),
            ("Q_art", f64n(i.q_art)),
            ("artifact_flag", lgl_or_na(i.artifact_flag)),
        ])
    })
}

/// `R_mismatch_trace`: one unnamed list per row.
pub(super) fn trace_node(m: &MismatchFit) -> Option<Node> {
    let rows = m.trace.as_ref()?;
    let region = m.region.as_ref().expect("a traced fit has its region");
    let row = |r: &TraceRow| {
        list(vec![
            ("sweep", i32n(r.sweep)),
            (
                "phase",
                string(if r.init_ser { "init_ser" } else { "sweep" }),
            ),
            ("R_mismatch", string(m.mode.r_str())),
            ("R_mismatch_method", string(region.method.r_str())),
            ("lambda_bias", f64n(r.lambda_bias)),
            ("B_corrected", f64n(r.b_corrected)),
            ("B", reference_size(m)),
            ("sigma2", f64n(r.sigma2)),
            ("n_effects", i32n(r.n_effects)),
            ("n_nonzero_lbf", i32n(r.n_nonzero_lbf)),
            ("mean_r2", f64n(r.mean_r2)),
            ("median_r2", f64n(r.median_r2)),
            ("max_r2", f64n(r.max_r2)),
            ("mean_s", f64n(r.mean_s)),
            ("median_s", f64n(r.median_s)),
            ("max_s", f64n(r.max_s)),
            ("cor_r2_s", f64n(r.cor_r2_s)),
            ("Q_art", f64n(r.q_art)),
            ("artifact_flag", lgl(r.artifact_flag)),
            ("low_eigen_count", i32n(r.low_eigen_count)),
        ])
    };
    Some(unnamed_list(rows.iter().map(row).collect()))
}

fn row_matrix(values: &[f64], names: Option<&Vec<String>>) -> Node {
    let m = Mat::from_vec(1, values.len(), values.to_vec()).expect("one row");
    matrix_node(&m, names)
}

fn ser_model_node(s: &SerModel) -> Node {
    let names = s.variable_names.as_ref();
    let pip_node = match names {
        Some(n) => named(f64s(&s.alpha), n),
        None => f64s(&s.alpha),
    };
    let mut fields = vec![
        ("alpha", row_matrix(&s.alpha, names)),
        ("mu", row_matrix(&s.mu, names)),
        ("mu2", row_matrix(&s.mu2, names)),
        ("lbf", f64n(s.lbf)),
        ("lbf_variable", row_matrix(&s.lbf_variable, names)),
        ("V", f64n(s.v)),
        ("KL", f64n(s.kl)),
        ("sigma2", f64n(s.sigma2)),
        ("pi", vector_node(&s.pi)),
        ("null_index", num(s.null_index)),
        ("niter", i32n(1)),
        ("converged", lgl_or_na(None)),
        ("pip", pip_node),
        ("z", vector_node(&s.z)),
    ];
    if let Some(sets) = &s.sets {
        fields.push(("sets", render_sets(sets)));
    }
    with_attrs(
        list(fields),
        vec![("class", strings(&["susie".to_string(), "list".to_string()]))],
    )
}

fn opt_i32s(values: &[Option<i32>]) -> Node {
    i32s(values.iter().map(|v| v.unwrap_or(R_NA_INT)).collect())
}

fn labels(values: &[Option<&'static str>]) -> Node {
    opt_strs(values.iter().map(|v| v.map(str::to_string)).collect())
}

fn bf_node(b: &BfAttenuation, set_names: &[String]) -> Node {
    let by_set = |node: Node| {
        if set_names.is_empty() {
            node
        } else {
            named(node, set_names)
        }
    };
    list(vec![
        ("variant_max", f64s(&b.variant_max)),
        ("variant_component", opt_i32s(&b.variant_component)),
        ("variant_label", labels(&b.variant_label)),
        ("cs_max", by_set(f64s(&b.cs_max))),
        ("cs_weighted", by_set(f64s(&b.cs_weighted))),
        ("cs_label", by_set(labels(&b.cs_label))),
        ("cs_top_variable", by_set(opt_i32s(&b.cs_top_variable))),
        ("cs_top_attenuation", by_set(f64s(&b.cs_top_attenuation))),
        ("threshold", f64n(b.threshold)),
    ])
}

/// `fit$R_finite_diagnostics`, in the order `ibss_finalize` and `susie_rss` build it.
pub fn diagnostics_node(m: &MismatchFit) -> Node {
    let deviation = match &m.base_names {
        Some(names) => named(f64s(&m.base.rhat_diag_deviation), names),
        None => f64s(&m.base.rhat_diag_deviation),
    };
    let mut fields = vec![
        ("B", reference_size(m)),
        ("p", i32n(m.base.p as i32)),
        ("R_frob_sq_debiased", f64n(m.base.r_frob_sq_debiased)),
        ("effective_rank", f64n(m.base.effective_rank)),
        ("r_over_B", f64n(m.base.r_over_b)),
        ("Rhat_diag_deviation", deviation),
    ];
    if let Some(l) = m.lambda {
        fields.push(("lambda_bias", f64n(l.lambda_bias)));
        fields.push(("B_corrected", f64n(l.b_corrected)));
    }
    fields.push(("R_mismatch", string(m.mode.r_str())));
    if let Some(penalty) = &m.per_variable_penalty {
        fields.push(("per_variable_penalty", f64s(penalty)));
    }
    if let Some(r) = &m.region {
        fields.extend([
            ("Q_art", f64n(r.q_art)),
            ("artifact_flag", lgl(r.artifact_flag)),
            ("artifact_evaluable", lgl(r.artifact_evaluable)),
            ("low_eigen_count", i32n(r.low_eigen_count as i32)),
            ("low_eigen_fraction", f64n(r.low_eigen_fraction)),
            ("eig_delta", f64n(r.eig_delta)),
            ("mode_label", string(r.mode_label())),
            ("R_mismatch_method", string(r.method.r_str())),
        ]);
    }
    if let Some(trace) = trace_node(m) {
        fields.push(("R_mismatch_trace", trace));
    }
    if let Some(init) = init_node(m) {
        fields.push(("R_mismatch_init", init));
    }
    if let Some(ser) = &m.ser_model {
        fields.push(("ser_model", ser_model_node(ser)));
    }
    if let Some(b) = &m.bf_attenuation {
        fields.push(("bf_attenuation", bf_node(b, &m.set_names)));
        fields.push(("R_sensitivity_flag", lgl(b.flag)));
    }
    fields.push(("R_reliability_flag", lgl(m.r_reliability_flag)));
    // susie_rss adds SER_fallback after susie_workhorse; a single-panel fit of a list of
    // panels has none.
    if m.ser_fallback {
        fields.push(("SER_fallback", lgl(m.r_reliability_flag)));
    }
    list(fields)
}
