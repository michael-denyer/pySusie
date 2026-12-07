//! Encodes `susie-core` constructor data and params into [`parity::Node`] trees.

use parity::{Node, R_NA_INT};
use susie_core::data::messages::Error;
use susie_core::data::params::{NPurity, Params};
use susie_core::data::{
    ColMeans, Constructed, Dimnames, IndividualData, Matrix, Predictor, RNum, RNumeric, Response,
    RssData, SlotFamily, SlotPrior, SsData, Vector, XMatrix,
};

pub fn null() -> Node {
    Node::null()
}

pub fn f64s(data: &[f64]) -> Node {
    Node::f64_vec(data.to_vec())
}

pub fn f64n(x: f64) -> Node {
    Node::f64_scalar(x)
}

fn opt_f64(x: Option<f64>) -> Node {
    x.map_or_else(null, f64n)
}

fn opt_f64s(x: Option<&[f64]>) -> Node {
    x.map_or_else(null, f64s)
}

pub fn lgl(x: bool) -> Node {
    Node::lgl_scalar(x)
}

fn lgl_na(len: usize) -> Node {
    Node::lgl_vec(vec![R_NA_INT; len])
}

pub fn string(s: &str) -> Node {
    Node::str_scalar(s)
}

pub fn strings(v: &[String]) -> Node {
    Node::strs(v.iter().cloned())
}

pub fn num(x: RNum) -> Node {
    match x {
        RNum::Int(v) => Node::i32_scalar(v),
        RNum::Dbl(v) => f64n(v),
    }
}

pub fn with_attrs(node: Node, attrs: Vec<(&str, Node)>) -> Node {
    if attrs.is_empty() {
        node
    } else {
        node.with_attrs(attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
}

pub fn list(fields: Vec<(&str, Node)>) -> Node {
    Node::named_list(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

pub fn classed(fields: Vec<(&str, Node)>, class: &str) -> Node {
    with_attrs(list(fields), vec![("class", string(class))])
}

pub fn vector_node(v: &Vector<'_>) -> Node {
    let attrs = match &v.names {
        Some(names) => vec![("names", strings(names))],
        None => vec![],
    };
    with_attrs(f64s(&v.data), attrs)
}

fn dimnames_node(dn: &Dimnames) -> Node {
    let part = |p: &Option<Vec<String>>| p.as_deref().map_or_else(null, strings);
    Node::unnamed_list(vec![part(&dn.rows), part(&dn.cols)])
}

fn matrix_node(m: &Matrix<'_>, extra: Vec<(&str, Node)>) -> Node {
    let node = Node::f64_matrix(m.nrow(), m.ncol(), m.data().to_vec());
    let mut attrs = Vec::new();
    if let Some(dn) = &m.dimnames {
        attrs.push(("dimnames", dimnames_node(dn)));
    }
    attrs.extend(extra);
    with_attrs(node, attrs)
}

/// A `slot_prior` object as its constructor returns it.
pub fn slot_prior_node(p: &SlotPrior) -> Node {
    let init = opt_f64s(p.c_hat_init.as_deref());
    let skip = f64n(p.skip_threshold_multiplier);
    let (fields, class) = match p.family {
        SlotFamily::BetaBinom {
            a_beta,
            b_beta,
            ab_was_default,
        } => (
            vec![
                ("a_beta", f64n(a_beta)),
                ("b_beta", f64n(b_beta)),
                ("ab_was_default", lgl(ab_was_default)),
                ("update_schedule", string("sequential")),
                ("c_hat_init", init),
                ("skip_threshold_multiplier", skip),
            ],
            "slot_prior_betabinom",
        ),
        SlotFamily::Poisson {
            c,
            nu,
            nu_was_default,
            update_schedule,
        } => (
            vec![
                ("C", f64n(c)),
                ("nu", f64n(nu)),
                ("nu_was_default", lgl(nu_was_default)),
                ("update_schedule", string(update_schedule.r_str())),
                ("c_hat_init", init),
                ("skip_threshold_multiplier", skip),
            ],
            "slot_prior_poisson",
        ),
    };
    let class = Node::strs([class, "slot_prior"]);
    with_attrs(list(fields), vec![("class", class)])
}

fn params_node(p: &Params) -> Node {
    let mut fields = vec![
        ("L", f64n(p.l)),
        ("scaled_prior_variance", f64s(&p.scaled_prior_variance)),
        (
            "residual_variance",
            p.residual_variance
                .as_ref()
                .map_or_else(null, |rv| match rv {
                    RNumeric::Dbl(v) => f64s(v),
                    RNumeric::Other(text) => panic!("residual_variance is {text}"),
                }),
        ),
        ("prior_weights", vector_node(&p.prior_weights)),
        ("null_weight", opt_f64(p.null_weight)),
        (
            "estimate_residual_variance",
            lgl(p.estimate_residual_variance),
        ),
        (
            "estimate_residual_method",
            string(p.estimate_residual_method.r_str()),
        ),
        ("estimate_prior_variance", lgl(p.estimate_prior_variance)),
        ("estimate_prior_method", string(p.prior.method().r_str())),
        ("prior_variance_grid", opt_f64s(p.prior.grid())),
        ("mixture_weights", opt_f64s(p.prior.weights())),
        ("unmappable_effects", string(p.unmappable_effects.r_str())),
        ("check_null_threshold", f64n(p.check_null_threshold)),
        ("prior_tol", f64n(p.convergence.prior_tol)),
        (
            "residual_variance_upperbound",
            f64n(p.residual_variance_upperbound),
        ),
        ("model_init", null()),
        ("coverage", f64n(p.coverage)),
        ("min_abs_corr", opt_f64(p.min_abs_corr)),
        ("median_abs_corr", opt_f64(p.median_abs_corr)),
        (
            "compute_univariate_zscore",
            lgl(p.compute_univariate_zscore),
        ),
        ("max_iter", opt_f64(p.max_iter)),
        ("tol", f64n(p.convergence.tol)),
        ("convergence_method", string(p.convergence.method.r_str())),
        ("verbose", lgl(p.verbose)),
        ("track_fit", lgl(p.track_fit)),
        (
            "residual_variance_lowerbound",
            opt_f64(p.residual_variance_lowerbound),
        ),
        ("refine", lgl(p.refine)),
        (
            "n_purity",
            match p.n_purity {
                NPurity::Auto => string("auto"),
                NPurity::Value(v) => f64n(v),
            },
        ),
        (
            "cs_extension_corr",
            p.cs_extension_corr.map_or_else(null, f64n),
        ),
        ("n", num(p.n)),
        ("use_NIG", lgl(p.use_nig())),
        ("intercept", lgl(p.intercept)),
        ("standardize", lgl(p.standardize)),
    ];
    if let Some(cp) = p.check_prior {
        fields.push(("check_prior", lgl(cp)));
    }
    fields.extend([
        (
            "slot_prior",
            p.slot_prior.as_ref().map_or_else(null, slot_prior_node),
        ),
        ("L_greedy", null()),
        ("greedy_lbf_cutoff", f64n(p.greedy_lbf_cutoff)),
    ]);
    if let Some(r) = &p.rss {
        fields.extend([
            ("R_mismatch", string(r.r_mismatch.r_str())),
            ("R_mismatch_method", string(r.r_mismatch_method.r_str())),
            ("eb_mix_ref", f64n(r.eb_mix_ref)),
            ("eb_mix_z_ref", f64n(r.eb_mix_z_ref)),
            ("eig_delta_rel", f64n(r.eig_delta_rel)),
            ("eig_delta_abs", f64n(r.eig_delta_abs)),
            ("artifact_threshold", f64n(r.artifact_threshold)),
            ("R_sensitivity_threshold", f64n(r.r_sensitivity_threshold)),
        ]);
    }
    list(fields)
}

pub(super) fn individual_node(d: &IndividualData<'_>) -> Node {
    // The golden format holds no S4 object, so no case records the data of a sparse X.
    let XMatrix::Dense(dense) = &d.x else {
        panic!("init_only on a sparse X has no golden form")
    };
    let x = matrix_node(
        dense,
        vec![
            ("scaled:center", vector_node(&d.x_center)),
            ("scaled:scale", vector_node(&d.x_scale)),
            ("d", vector_node(&d.x_d)),
        ],
    );
    classed(
        vec![
            ("X", x),
            (
                "y",
                match &d.y {
                    Response::Vector(v) => vector_node(v),
                    Response::Column(m) => matrix_node(m, Vec::new()),
                },
            ),
            ("mean_y", f64n(d.mean_y)),
            ("n", num(d.n)),
            ("p", num(d.p)),
        ],
        "individual",
    )
}

pub(super) fn ss_fields(d: &SsData<'_>) -> Vec<(&'static str, Node)> {
    let pm = matrix_node(
        d.predictor.matrix(),
        vec![
            ("d", vector_node(&d.d)),
            ("scaled:scale", vector_node(&d.scale)),
        ],
    );
    let (xtx, x) = match d.predictor {
        Predictor::XtX(_) => (pm, null()),
        Predictor::X(_) => (null(), pm),
    };
    vec![
        ("XtX", xtx),
        ("X", x),
        ("Xty", vector_node(&d.xty)),
        ("yty", f64n(d.yty)),
        ("n", num(d.n)),
        ("p", num(d.p)),
        (
            "X_colmeans",
            match &d.x_colmeans {
                ColMeans::Na(len) => lgl_na(*len),
                ColMeans::Values(v) => vector_node(v),
            },
        ),
        ("y_mean", d.y_mean.map_or_else(|| lgl_na(1), f64n)),
    ]
}

pub(super) fn rss_node(d: &RssData<'_>) -> Node {
    let mut fields = ss_fields(&d.ss);
    fields.extend([
        ("eb_mix_ref", f64n(d.eb_mix_ref)),
        ("eb_mix_z_ref", f64n(d.eb_mix_z_ref)),
        ("z_marginal", vector_node(&d.z_marginal)),
    ]);
    classed(fields, "ss")
}

pub fn error_node(e: &Error) -> Node {
    let text = match e {
        Error::Stop(text) => text.clone(),
        other => format!("not an R error: {other}"),
    };
    let class = Node::strs(["simpleError", "error", "condition"]);
    with_attrs(
        list(vec![("message", string(&text))]),
        vec![("class", class)],
    )
}

pub(super) fn constructed<D>(
    result: &Result<Constructed<D>, Error>,
    data: impl Fn(&D) -> Node,
) -> Node {
    match result {
        Ok(c) => list(vec![
            ("data", data(&c.data)),
            ("params", params_node(&c.params)),
        ]),
        Err(e) => error_node(e),
    }
}
