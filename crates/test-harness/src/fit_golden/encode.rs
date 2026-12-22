//! Encodes `SusieFit`, `Track`, `SerTrace`, and `ModelInit` values into [`parity::Node`] trees.

use parity::{Node, R_NA_INT, TraceRecord};
use susie_core::data::params::ModelInit;
use susie_core::fit::track::{CsSensitivity, Track, TrackDiagnosis};
use susie_core::fit::{Part, RValue, SerTrace, SusieFit};
use susie_core::rmath::mat::Mat;

use crate::post_common::render_sets;
use crate::support::ctor_golden::{
    classed, f64n, f64s, lgl, list, null, num, string, strings, with_attrs,
};

use super::m2b;

pub(super) fn i32n(x: i32) -> Node {
    Node::i32_scalar(x)
}

/// An L by p matrix, with `colnames` when the fit has variable names.
pub(super) fn matrix_node(m: &Mat, colnames: Option<&Vec<String>>) -> Node {
    let node = Node::f64_matrix(m.nrow(), m.ncol(), m.data().to_vec());
    match colnames {
        Some(names) => {
            let dimnames = Node::unnamed_list(vec![null(), strings(names)]);
            with_attrs(node, vec![("dimnames", dimnames)])
        }
        None => node,
    }
}

/// An R list without names.
pub(super) fn unnamed_list(items: Vec<Node>) -> Node {
    Node::unnamed_list(items)
}

pub(super) fn i32s(data: Vec<i32>) -> Node {
    Node::i32_vec(data)
}

/// An integer vector with `NA` for each `None`.
fn opt_i32s(data: Vec<Option<i32>>) -> Node {
    i32s(data.into_iter().map(|x| x.unwrap_or(R_NA_INT)).collect())
}

pub(super) fn opt_strs(values: Vec<Option<String>>) -> Node {
    Node::str_vec(values)
}

/// A data frame with automatic row names, as `attributes()` expands them.
pub(super) fn data_frame(cols: Vec<(&str, Node)>, rows: usize) -> Node {
    Node::data_frame(
        cols.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        rows,
    )
}

/// One data frame column: `field` of every row.
fn column<R, T>(rows: &[R], field: impl Fn(&R) -> T) -> Vec<T> {
    rows.iter().map(field).collect()
}

/// A logical column, `None` for NA.
fn lgls(values: Vec<Option<bool>>) -> Node {
    Node::lgl_opt_vec(values)
}

/// `trace$diagnosis`: the sweeps of the `R_mismatch` trace and the fit's last values.
fn diagnosis_node(d: &TrackDiagnosis) -> Node {
    let iteration = d.iteration.as_ref().map_or_else(null, |rows| {
        data_frame(
            vec![
                ("iteration", i32s(column(rows, |r| r.iteration))),
                ("lambda_bias", f64s(&column(rows, |r| r.lambda_bias))),
                ("B_effective", f64s(&column(rows, |r| r.b_effective))),
                ("B", f64s(&column(rows, |r| r.b))),
                ("sigma2", f64s(&column(rows, |r| r.sigma2))),
                ("mean_r2", f64s(&column(rows, |r| r.mean_r2))),
                ("median_r2", f64s(&column(rows, |r| r.median_r2))),
                ("max_r2", f64s(&column(rows, |r| r.max_r2))),
                ("mean_s", f64s(&column(rows, |r| r.mean_s))),
                ("median_s", f64s(&column(rows, |r| r.median_s))),
                ("max_s", f64s(&column(rows, |r| r.max_s))),
                ("cor_r2_s", f64s(&column(rows, |r| r.cor_r2_s))),
                ("Q_art", f64s(&column(rows, |r| r.q_art))),
                (
                    "artifact_flag",
                    lgls(column(rows, |r| Some(r.artifact_flag))),
                ),
                (
                    "low_eigen_count",
                    f64s(&column(rows, |r| r.low_eigen_count)),
                ),
            ],
            rows.len(),
        )
    });
    let f = &d.last;
    let last = data_frame(
        vec![
            ("lambda_bias", f64n(f.lambda_bias)),
            ("B_effective", f64n(f.b_effective)),
            ("B", f64n(f.b)),
            ("Q_art", f64n(f.q_art)),
            ("artifact_flag", lgls(vec![f.artifact_flag])),
            ("R_sensitivity_flag", lgls(vec![f.r_sensitivity_flag])),
            ("R_reliability_flag", lgls(vec![f.r_reliability_flag])),
            ("low_eigen_count", f64n(f.low_eigen_count)),
        ],
        1,
    );
    list(vec![("iteration", iteration), ("final", last)])
}

/// `trace$cs_sensitivity`: one row per credible set.
fn cs_sensitivity_node(rows: &[CsSensitivity]) -> Node {
    data_frame(
        vec![
            ("cs", opt_strs(column(rows, |r| Some(r.cs.clone())))),
            ("effect", i32s(column(rows, |r| r.effect))),
            ("cs_size", i32s(column(rows, |r| r.cs_size))),
            (
                "cs_max_bf_attenuation",
                f64s(&column(rows, |r| r.cs_max_bf_attenuation)),
            ),
            (
                "cs_weighted_bf_attenuation",
                f64s(&column(rows, |r| r.cs_weighted_bf_attenuation)),
            ),
            (
                "cs_sensitivity_label",
                opt_strs(column(rows, |r| r.cs_sensitivity_label.clone())),
            ),
            ("is_sensitive", lgls(column(rows, |r| Some(r.is_sensitive)))),
            ("threshold", f64s(&column(rows, |r| r.threshold))),
            (
                "top_sensitive_variable",
                i32s(column(rows, |r| {
                    r.top_sensitive_variable.unwrap_or(i32::MIN)
                })),
            ),
            (
                "top_sensitive_variable_name",
                opt_strs(column(rows, |r| r.top_sensitive_variable_name.clone())),
            ),
            (
                "top_sensitive_variable_attenuation",
                f64s(&column(rows, |r| r.top_sensitive_variable_attenuation)),
            ),
        ],
        rows.len(),
    )
}

/// `fit$trace`: the `susie_track` of `track_fit = TRUE`.
fn track_node(t: &Track) -> Node {
    let (a, e, it) = (&t.alpha, &t.effect, &t.iteration);
    let alpha = data_frame(
        vec![
            ("iteration", opt_i32s(column(a, |r| r.iteration))),
            ("effect", i32s(column(a, |r| r.effect))),
            ("variable", i32s(column(a, |r| r.variable))),
            (
                "variable_name",
                opt_strs(column(a, |r| r.variable_name.clone())),
            ),
            ("alpha", f64s(&column(a, |r| r.alpha))),
        ],
        a.len(),
    );
    let effect = data_frame(
        vec![
            ("iteration", opt_i32s(column(e, |r| r.iteration))),
            ("effect", i32s(column(e, |r| r.effect))),
            ("V", f64s(&column(e, |r| r.v))),
            ("sigma2", f64s(&column(e, |r| r.sigma2))),
            ("lambda_bias", f64s(&column(e, |r| r.lambda_bias))),
            ("effect_lbf", f64s(&column(e, |r| r.effect_lbf))),
            ("top_variable", i32s(column(e, |r| r.top_variable))),
            (
                "top_variable_name",
                opt_strs(column(e, |r| r.top_variable_name.clone())),
            ),
            ("top_alpha", f64s(&column(e, |r| r.top_alpha))),
            ("top_lbf", f64s(&column(e, |r| r.top_lbf))),
            ("max_lbf_variable", f64s(&column(e, |r| r.max_lbf_variable))),
            (
                "kept_effect",
                Node::lgl_vec(column(e, |r| i32::from(r.kept_effect))),
            ),
            (
                "n_alpha_above_background",
                f64s(&column(e, |r| r.n_alpha_above_background)),
            ),
            (
                "alpha_mass_above_background",
                f64s(&column(e, |r| r.alpha_mass_above_background)),
            ),
        ]
        .into_iter()
        // A fit with a slot prior tracks each effect's slot weight in one more column.
        .chain(e.first().and_then(|r| r.slot_weight).map(|_| {
            let weights = column(e, |r| r.slot_weight.expect("every row has it"));
            ("slot_weight", f64s(&weights))
        }))
        // A SuSiE-inf fit tracks tau2 in one more.
        .chain(e.first().and_then(|r| r.tau2).map(|_| {
            (
                "tau2",
                f64s(&column(e, |r| r.tau2.expect("every row has it"))),
            )
        }))
        .collect(),
        e.len(),
    );
    let iteration = data_frame(
        vec![
            ("iteration", opt_i32s(column(it, |r| r.iteration))),
            ("sigma2", f64s(&column(it, |r| r.sigma2))),
            ("lambda_bias", f64s(&column(it, |r| r.lambda_bias))),
            ("max_alpha", f64s(&column(it, |r| r.max_alpha))),
            ("n_effects_kept", i32s(column(it, |r| r.n_effects_kept))),
            (
                "n_effects_alpha_gt_half",
                i32s(column(it, |r| r.n_effects_alpha_gt_half)),
            ),
            ("max_pip", f64s(&column(it, |r| r.max_pip))),
            ("n_pip_gt_0.1", i32s(column(it, |r| r.n_pip_gt_0_1))),
            ("n_alpha_entries", i32s(column(it, |r| r.n_alpha_entries))),
        ],
        it.len(),
    );
    let meta = list(vec![
        ("p", i32n(t.meta.p)),
        ("L", i32n(t.meta.l)),
        ("niter", i32n(t.meta.niter.unwrap_or(R_NA_INT))),
        ("min_max_alpha", f64n(t.meta.min_max_alpha)),
        ("min_alpha", f64n(t.meta.min_alpha)),
        (
            "variable_names",
            t.meta.variable_names.as_deref().map_or_else(null, strings),
        ),
        ("alpha_is_thresholded", lgl(true)),
    ]);
    let class = Node::strs(["susie_track", "list"]);
    with_attrs(
        list(vec![
            ("alpha", alpha),
            ("effect", effect),
            ("iteration", iteration),
            (
                "diagnosis",
                t.diagnosis.as_ref().map_or_else(null, diagnosis_node),
            ),
            (
                "cs_sensitivity",
                t.cs_sensitivity
                    .as_deref()
                    .map_or_else(null, cs_sensitivity_node),
            ),
            ("meta", meta),
        ]),
        vec![("class", class)],
    )
}

pub(super) fn fit_node(fit: &SusieFit) -> Node {
    let names = fit.variable_names.as_ref();
    let values = fit
        .r_fields()
        .into_iter()
        .map(|f| (f.name, r_node(f.value, names)))
        .collect();
    classed(values, "susie")
}

/// One field of the fit as the oracle encodes it. `names` are the variable names the matrices
/// with variables carry as column names.
fn r_node(value: RValue<'_>, names: Option<&Vec<String>>) -> Node {
    match value {
        RValue::Doubles(v) => f64s(v),
        RValue::Double(x) => f64n(x),
        RValue::Matrix(m) => matrix_node(m, None),
        RValue::VariableMatrix(m) => matrix_node(m, names),
        RValue::Column(v) => {
            let column = Mat::from_vec(v.len(), 1, v.to_vec()).expect("p by 1");
            matrix_node(&column, None)
        }
        RValue::Named(v, names) => {
            let attrs = names.map_or_else(Vec::new, |n| vec![("names", strings(n))]);
            with_attrs(f64s(v), attrs)
        }
        RValue::Number(n) => num(n),
        RValue::Integer(i) => i32n(i),
        RValue::Logical(b) => lgl(b),
        RValue::String(s) => string(s),
        RValue::Null => null(),
        RValue::Part(part) => match part {
            Part::LbfGrid(grids) => {
                unnamed_list(grids.iter().map(|g| matrix_node(g, None)).collect())
            }
            Part::Sets(sets) => render_sets(sets),
            Part::Trace(track) => track_node(track),
            Part::Diagnostics(m) => list(
                m.diagnostics_fields()
                    .into_iter()
                    .map(|f| (f.name, r_node(f.value, None)))
                    .collect(),
            ),
            Part::MismatchInit(m) => m2b::init_node(m),
            Part::MismatchTrace(m) => m2b::trace_node(m),
            Part::SerModel(s) => m2b::ser_model_node(s),
            Part::BfAttenuation(m) => m2b::bf_node(m),
            Part::SinglePanelFits(fits) => unnamed_list(
                fits.iter()
                    .map(|f| f.as_ref().map_or_else(null, fit_node))
                    .collect(),
            ),
        },
    }
}

/// The oracle's trace hook numbers iterations across the whole call: its counter steps at every
/// update of effect 1, so the fits inside one call (greedy rounds, refinement candidates, the
/// stages of `susie_auto` and the MAD start of `susie_trendfilter`) continue one count.
pub(super) fn trace_records(trace: &[SerTrace]) -> Vec<TraceRecord> {
    let mut iter = 0;
    trace
        .iter()
        .map(|t| {
            if t.l == 1 {
                iter += 1;
            }
            TraceRecord {
                iter,
                l: t.l,
                fields: list(vec![
                    ("alpha", f64s(&t.alpha)),
                    ("mu", f64s(&t.mu)),
                    ("mu2", f64s(&t.mu2)),
                    ("V", f64n(t.v)),
                    ("lbf", f64n(t.lbf)),
                    ("KL", f64n(t.kl)),
                    ("sigma2", f64n(t.sigma2)),
                ]),
            }
        })
        .collect()
}

/// `susie_init_coef()`'s result: a list of three matrices of class `c("susie", "list")`.
pub(super) fn init_coef_node(init: &ModelInit) -> Node {
    with_attrs(
        list(vec![
            ("alpha", matrix_node(&init.alpha, None)),
            ("mu", matrix_node(&init.mu, None)),
            ("mu2", matrix_node(&init.mu2, None)),
        ]),
        vec![("class", Node::strs(["susie", "list"]))],
    )
}
