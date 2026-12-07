//! The univariate helpers against the x86_64 Linux oracle: `univariate_regression`, `calc_z`,
//! `compute_marginal_bhat_shat`, `compute_suff_stat` and `is_symmetric_matrix`.
//!
//! - `tests/fixtures/univariate` holds cases copied from the locked `univariate` slice, and
//!   `tests/fixtures/univariate-extra` the branches that slice never reaches
//!   (`oracle/univariate/cases/extra.json`).
//! - `tests/fixtures/univariate-kernels` holds the intermediates of `.lm.fit`, `chol`,
//!   `chol2inv`, `backsolve`, `calc_stderr` and `Rfast::colVars` (`oracle/univariate/dump.R`),
//!   so a whole-function mismatch can be traced to the first kernel that differs.
//! - With `--include-ignored`, the whole locked slice, as `oracle/univariate/lanes.sh` runs it.
#![cfg(all(oracle_profile, not(kani)))]

use std::path::{Path, PathBuf};

use parity::{Case, CompareOptions, List, Node, Value, compare_cases, compare_nodes, load_case};
use susie_core::data::messages::{Error, Message};
use susie_core::rmath::lapack::{backsolve, chol, chol2inv};
use susie_core::rmath::linpack::{lm_fit, pivoted};
use susie_core::rmath::mat::{Mat, MatRef};
use susie_core::rmath::matprod::{Operand, Product, product};
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::rfast::col_vars;
use susie_core::stats::suff_stat::compute_suff_stat;
use susie_core::stats::univariate::{
    Method, Outcome, UnivariateOptions, calc_stderr, calc_z, calc_z_matrix,
    compute_marginal_bhat_shat, is_symmetric_matrix, univariate_regression,
};
use susie_test_harness::support::ctor_golden::{
    case_dirs, error_node, f64n, f64s, lgl, list, message, repo_root, string,
};

// --- decoding inputs --------------------------------------------------------------------------

fn input<'n>(inputs: &'n Node, name: &str) -> Option<&'n Node> {
    inputs.get(name)
}

fn shape_data(node: &Node) -> (&[usize], &[f64]) {
    match &node.value {
        Value::F64 { shape, data } => (shape, data),
        other => panic!("expected doubles, got {}", other.kind()),
    }
}

/// Every attribute name of `node`, which the decoder checks against what it may ignore.
fn attr_names(node: &Node) -> Vec<String> {
    node.attrs
        .as_ref()
        .map(|a| a.names.iter().flatten().flatten().cloned().collect())
        .unwrap_or_default()
}

/// `dimnames` holding two `NULL`s, as `data_small`'s matrices carry it.
fn null_dimnames(node: &Node) -> bool {
    match node.attr("dimnames").map(|d| &d.value) {
        None => true,
        Some(Value::List(l)) => l.items.iter().all(|i| matches!(i.value, Value::Null)),
        Some(_) => false,
    }
}

/// A double matrix. `ignorable` names the attributes that cannot change the function's result,
/// such as the `scaled:*` attributes of a `scale()`d `X`.
fn matrix<'n>(node: &'n Node, ignorable: &[&str]) -> MatRef<'n> {
    for a in attr_names(node) {
        assert!(
            ignorable.contains(&a.as_str()) || (a == "dimnames" && null_dimnames(node)),
            "unhandled attribute {a}"
        );
    }
    let (shape, data) = shape_data(node);
    let [nrow, ncol] = shape[..] else {
        panic!("expected a matrix, got shape {shape:?}")
    };
    MatRef::new(nrow, ncol, data).expect("shape covers the data")
}

const X_ATTRS: &[&str] = &["scaled:center", "scaled:scale"];

fn outcome<'n>(node: &'n Node, ignorable: &[&str]) -> Outcome<'n> {
    let (shape, data) = shape_data(node);
    if shape.len() == 2 {
        Outcome::Matrix(matrix(node, ignorable))
    } else {
        assert!(
            attr_names(node).is_empty(),
            "unhandled attributes on a vector"
        );
        Outcome::Vector(data)
    }
}

fn scalar_lgl(node: &Node) -> bool {
    match &node.value {
        Value::Lgl { data, .. } if data.len() == 1 => data[0] == 1,
        other => panic!("expected one logical, got {}", other.kind()),
    }
}

fn scalar_f64(node: &Node) -> f64 {
    let (_, d) = shape_data(node);
    assert_eq!(d.len(), 1);
    d[0]
}

fn scalar_str(node: &Node) -> String {
    match &node.value {
        Value::Str { values, .. } if values.len() == 1 => values[0].clone().expect("non-NA"),
        other => panic!("expected one string, got {}", other.kind()),
    }
}

/// The function a case calls, from its call text.
fn function_of(call: &str) -> &str {
    call.split('(').next().expect("call text")
}

/// Panics on an input the decoder does not read, so an ignored argument fails the run.
fn check_inputs(inputs: &Node, known: &[&str]) {
    let Value::List(l) = &inputs.value else {
        panic!("inputs is not a list")
    };
    for n in l.names.iter().flatten().flatten() {
        assert!(
            known.contains(&n.as_str()),
            "input the decoder does not handle: {n}"
        );
    }
}

// --- encoding results -------------------------------------------------------------------------

fn i32n(x: i32) -> Node {
    Node::i32_scalar(x)
}

fn i32s(data: Vec<i32>) -> Node {
    Node::i32_vec(data)
}

fn mat_node(m: &Mat) -> Node {
    Node::f64_matrix(m.nrow(), m.ncol(), m.data().to_vec())
}

fn shaped(data: Vec<f64>, shape: Vec<usize>) -> Node {
    Node::new(Value::F64 { shape, data })
}

/// What the port made of one case: the output node, the messages, and the port's own refusal.
fn run(golden: &Case) -> (Node, Vec<Message>, Option<Error>) {
    let inp = &golden.inputs;
    let mut log = Vec::new();
    let flag = |name: &str, default: bool| input(inp, name).map_or(default, scalar_lgl);
    let result: Result<Node, Error> = match function_of(&golden.call) {
        "univariate_regression" => {
            check_inputs(
                inp,
                &[
                    "X",
                    "y",
                    "Z",
                    "center",
                    "scale",
                    "return_residuals",
                    "method",
                ],
            );
            let x = matrix(input(inp, "X").expect("X"), X_ATTRS);
            let ynode = input(inp, "y").expect("y");
            let y = outcome(ynode, &[]);
            let method = match input(inp, "method") {
                Some(m) => Method::from_r_str(&scalar_str(m)),
                None => Ok(Method::LmFit),
            };
            method.and_then(|method| {
                let opts = UnivariateOptions {
                    z: input(inp, "Z").map(|z| matrix(z, &[])),
                    center: flag("center", true),
                    scale: flag("scale", false),
                    return_residuals: flag("return_residuals", false),
                    method,
                };
                univariate_regression::<P>(x, y, &opts, &mut log).map(|u| {
                    let mut fields = vec![
                        ("betahat", f64s(&u.betahat)),
                        ("sebetahat", f64s(&u.sebetahat)),
                    ];
                    if let Some(r) = u.residuals {
                        // `.lm.fit` keeps y's shape in its residuals.
                        let shape = match y {
                            Outcome::Matrix(m) if m.nrow() == r.len() => vec![r.len(), 1],
                            _ => vec![r.len()],
                        };
                        fields.push(("residuals", shaped(r, shape)));
                    }
                    list(fields)
                })
            })
        }
        "calc_z" => {
            check_inputs(inp, &["X", "Y", "center", "scale"]);
            let x = matrix(input(inp, "X").expect("X"), X_ATTRS);
            let (center, scale) = (flag("center", false), flag("scale", false));
            match outcome(input(inp, "Y").expect("Y"), &["dimnames"]) {
                Outcome::Vector(y) => calc_z::<P>(x, y, center, scale, &mut log).map(|z| f64s(&z)),
                Outcome::Matrix(y) => {
                    calc_z_matrix::<P>(x, y, center, scale, &mut log).map(|z| mat_node(&z))
                }
            }
        }
        "compute_marginal_bhat_shat" => {
            check_inputs(inp, &["X", "Y", "predictor_weights", "sigma2"]);
            let x = matrix(input(inp, "X").expect("X"), X_ATTRS);
            let y = outcome(input(inp, "Y").expect("Y"), &[]);
            let w = input(inp, "predictor_weights").map(|w| shape_data(w).1);
            let s2 = input(inp, "sigma2").map(scalar_f64);
            compute_marginal_bhat_shat::<P>(x, y, w, s2, &mut log).map(|m| {
                list(vec![
                    ("Bhat", mat_node(&m.bhat)),
                    ("Shat", mat_node(&m.shat)),
                ])
            })
        }
        "compute_suff_stat" => {
            check_inputs(inp, &["X", "y", "standardize"]);
            let x = matrix(input(inp, "X").expect("X"), X_ATTRS);
            let y = outcome(input(inp, "y").expect("y"), &[]);
            compute_suff_stat::<P>(x, y, flag("standardize", false)).map(|s| {
                list(vec![
                    ("XtX", mat_node(&s.xtx)),
                    ("Xty", f64s(&s.xty)),
                    ("yty", f64n(s.yty)),
                    ("n", i32n(s.n)),
                    ("y_mean", f64n(s.y_mean)),
                    ("X_colmeans", f64s(&s.x_colmeans)),
                ])
            })
        }
        "susieR:::is_symmetric_matrix" => {
            check_inputs(inp, &["x"]);
            let x = matrix(input(inp, "x").expect("x"), &[]);
            Ok(lgl(
                is_symmetric_matrix(x).expect("a square matrix stays in bounds")
            ))
        }
        other => panic!("no decoder for {other}"),
    };
    match result {
        Ok(node) => (node, log, None),
        Err(Error::Stop(text)) => (error_node(&Error::Stop(text)), log, None),
        Err(e) => (error_node(&e), log, Some(e)),
    }
}

fn actual_case(golden: &Case) -> (Case, Option<Error>) {
    let (output, messages, refused) = run(golden);
    let case = Case {
        case_id: golden.case_id.clone(),
        call: golden.call.clone(),
        seed: golden.seed,
        oracle: serde_json::json!({ "producer": "susie-core" }),
        inputs: golden.inputs.clone(),
        output,
        messages: messages.iter().map(message).collect(),
        trace: Vec::new(),
    };
    (case, refused)
}

// --- running slices ---------------------------------------------------------------------------

struct SliceResult {
    cases: usize,
    failures: Vec<String>,
}

fn check_dir(dir: &Path, slice: &str) -> SliceResult {
    let dirs = case_dirs(dir);
    assert!(!dirs.is_empty(), "{} holds no cases", dir.display());
    let mut failures = Vec::new();
    for d in &dirs {
        let golden = load_case(d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
        let (actual, refused) = actual_case(&golden);
        if let Some(e) = refused {
            failures.push(format!("{}: refused: {e}", golden.case_id));
            continue;
        }
        let report = compare_cases(&golden, &actual, &CompareOptions::default());
        if !report.passed {
            let first = report
                .mismatches
                .first()
                .map(|m| format!("{} {:?}: {:?}", m.path, m.index, m.detail))
                .unwrap_or_default();
            let fields: Vec<String> = report
                .fields
                .iter()
                .filter(|f| f.mismatches > 0)
                .map(|f| format!("{} ({}, max ulp {:?})", f.path, f.mismatches, f.max_ulp))
                .collect();
            failures.push(format!(
                "{}: first {first}; fields: {}",
                golden.case_id,
                fields.join(", ")
            ));
        }
    }
    println!(
        "{slice}: {} of {} cases match",
        dirs.len() - failures.len(),
        dirs.len()
    );
    for f in &failures {
        println!("  {f}");
    }
    SliceResult {
        cases: dirs.len(),
        failures,
    }
}

fn fixtures(slice: &str) -> PathBuf {
    repo_root().join("tests/fixtures").join(slice)
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn univariate_fixtures_match_the_oracle() {
    let mut failures = Vec::new();
    for slice in ["univariate", "univariate-extra"] {
        failures.extend(check_dir(&fixtures(slice), slice).failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the locked univariate slice; run oracle/univariate/lanes.sh"]
fn univariate_corpus_matches_the_oracle() {
    let dir: PathBuf = std::env::var_os("SUSIE_UNI_CORPUS")
        .expect("SUSIE_UNI_CORPUS names the univariate slice directory")
        .into();
    let result = check_dir(&dir, "univariate");
    if let Some(out) = std::env::var_os("SUSIE_UNI_REPORT") {
        let report = serde_json::json!({
            "slice": "univariate",
            "cases": result.cases,
            "matched": result.cases - result.failures.len(),
            "failed": result.failures,
        });
        let path = Path::new(&out).join("univariate.json");
        std::fs::write(&path, format!("{report:#}\n"))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
    assert!(result.failures.is_empty(), "{}", result.failures.join("\n"));
}

/// A one-bit change in one output leaf must fail the comparison, so a pass means something.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn univariate_a_flipped_output_bit_fails() {
    let golden = load_case(&fixtures("univariate").join("sim-uni")).expect("fixture");
    let (mut actual, refused) = actual_case(&golden);
    assert!(refused.is_none());
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed);
    let Value::List(out) = &mut actual.output.value else {
        panic!("the output is a list")
    };
    let Value::F64 { data, .. } = &mut out.items[1].value else {
        panic!("sebetahat is doubles")
    };
    data[17] = f64::from_bits(data[17].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed);
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].path, "output/sebetahat");
}

// --- kernels ----------------------------------------------------------------------------------

/// A kernel's value, or the R error text it raised.
fn value_or_error(r: Result<Node, String>) -> Node {
    r.unwrap_or_else(|e| string(&e))
}

fn lmfit_output(inputs: &Node) -> Node {
    let xnode = input(inputs, "x").expect("x");
    let ynode = input(inputs, "y").expect("y");
    let (xs, x) = shape_data(xnode);
    let (ys, y) = shape_data(ynode);
    let (n, p) = (xs[0], xs[1]);
    let fit = lm_fit::<P>(x, n, p, y, 1e-7, true).expect("finite inputs");
    let ny = y.len() / n;
    // `qr`, `residuals` and `effects` are shallow duplicates of x and y and keep their attributes.
    let like = |data: Vec<f64>, shape: &[usize], of: &Node| Node {
        value: Value::F64 {
            shape: shape.to_vec(),
            data,
        },
        attrs: of.attrs.clone(),
    };
    let coef_shape = if ny > 1 { vec![p, ny] } else { vec![p] };
    let fit_node = list(vec![
        ("qr", like(fit.qr.clone(), xs, xnode)),
        ("coefficients", shaped(fit.coefficients.clone(), coef_shape)),
        ("residuals", like(fit.residuals.clone(), ys, ynode)),
        ("effects", like(fit.effects.clone(), ys, ynode)),
        ("rank", i32n(fit.rank as i32)),
        ("pivot", i32s(fit.pivot.clone())),
        ("qraux", f64s(&fit.qraux)),
        ("tol", f64n(1e-7)),
        ("pivoted", lgl(pivoted(&fit.pivot))),
    ]);
    let mut fields = vec![("fit", fit_node)];
    if p == 2 {
        let xm = MatRef::new(n, p, x).expect("n by 2");
        let xtx = product::<P>(Product::CrossProd, Operand::Matrix(xm), None, 1)
            .expect("conformable")
            .z;
        let r = chol(xtx.as_ref());
        let inv = r
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|r| chol2inv(r.as_ref()));
        let stderr = calc_stderr::<P>(xm, &fit.residuals, &mut Vec::new()).map(|s| f64s(&s));
        fields.extend([
            ("crossprod", mat_node(&xtx)),
            ("chol", value_or_error(r.map(|m| mat_node(&m)))),
            ("chol2inv", value_or_error(inv.map(|m| mat_node(&m)))),
            ("calc_stderr", value_or_error(stderr)),
        ]);
    }
    list(fields)
}

fn chol_output(inputs: &Node) -> Node {
    let a = matrix(input(inputs, "a").expect("a"), &[]);
    let (_, b) = shape_data(input(inputs, "b").expect("b"));
    let r = chol(a).expect("positive definite");
    let k = r.nrow();
    let mut rt = vec![0.0; k * k];
    for j in 0..k {
        for i in 0..k {
            rt[j + i * k] = r.data()[i + j * k];
        }
    }
    let rt = MatRef::new(k, k, &rt).expect("k by k");
    let forward = backsolve::<P>(rt, b, false, false).expect("non-singular");
    let back = backsolve::<P>(r.as_ref(), &forward, true, false).expect("non-singular");
    list(vec![
        ("chol", mat_node(&r)),
        (
            "chol2inv",
            mat_node(&chol2inv(r.as_ref()).expect("non-singular")),
        ),
        ("forward", f64s(&forward)),
        ("back", f64s(&back)),
    ])
}

fn chol_errors_output(inputs: &Node) -> Node {
    let err = |name: &str, f: &dyn Fn(MatRef<'_>) -> Result<Mat, String>| {
        let m = matrix(input(inputs, name).expect("input"), &[]);
        (name.to_string(), value_or_error(f(m).map(|m| mat_node(&m))))
    };
    let items = [
        err("notpd", &chol),
        err("zero", &chol),
        err("nan", &chol),
        err("singular_r", &chol2inv),
    ];
    Node::new(Value::List(List {
        names: Some(items.iter().map(|(n, _)| Some(n.clone())).collect()),
        items: items.into_iter().map(|(_, v)| v).collect(),
    }))
}

fn colvars_output(inputs: &Node) -> Node {
    let m = matrix(input(inputs, "m").expect("m"), &[]);
    list(vec![("colVars", f64s(&col_vars(m)))])
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn univariate_kernels_match_the_oracle() {
    let dirs = case_dirs(&fixtures("univariate-kernels"));
    assert!(!dirs.is_empty());
    let options = CompareOptions::default();
    let mut failures = Vec::new();
    for d in &dirs {
        let golden = load_case(d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
        let id = golden.case_id.as_str();
        let actual = if id.starts_with("lmfit-") {
            lmfit_output(&golden.inputs)
        } else if id == "chol-errors" {
            chol_errors_output(&golden.inputs)
        } else if id.starts_with("chol-") {
            chol_output(&golden.inputs)
        } else if id.starts_with("colvars-") {
            colvars_output(&golden.inputs)
        } else {
            panic!("no kernel for {id}")
        };
        let report = compare_nodes(&golden.output, &actual, "output", &options);
        if !report.passed {
            failures.push(format!(
                "{id}: {:?}",
                report
                    .mismatches
                    .iter()
                    .take(4)
                    .map(|m| format!("{} {:?}: {:?}", m.path, m.index, m.detail))
                    .collect::<Vec<_>>()
            ));
        }
    }
    println!(
        "univariate-kernels: {} of {} cases match",
        dirs.len() - failures.len(),
        dirs.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
