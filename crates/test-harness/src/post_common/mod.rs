//! Shared driver for PR5's oracle cases (`oracle/post/gen_post.R`): reads golden nodes into Rust
//! inputs, renders Rust results in R's shapes, and compares them with `parity::compare_nodes`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use parity::{Case, CompareOptions, Node, Value, compare_nodes, load_case};
use susie_core::data::Class;
use susie_core::post::cs::CredibleSets;
use susie_core::post::summary::Summary;
use susie_core::post::{Messages, PostError};
use susie_core::rmath::mat::Mat;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Committed fixtures: `<repo>/tests/fixtures/post/post-<slice>`, loaded one case at a time.
pub fn fixture_cases(slice: &str) -> impl Iterator<Item = Case> + use<> {
    load_slice(&repo_root().join("tests/fixtures/post"), slice)
}

/// The generated corpus, written by `oracle/post/gen.sh full`: `$SUSIE_POST_CORPUS` at run time
/// or at build time (cargo's `[env]`, which `oracle/post/test-linux.sh` sets), else
/// `<repo>/corpus/post`.
pub fn corpus_cases(slice: &str) -> impl Iterator<Item = Case> + use<> {
    let base = std::env::var_os("SUSIE_POST_CORPUS")
        .map(PathBuf::from)
        .or_else(|| option_env!("SUSIE_POST_CORPUS").map(PathBuf::from))
        .unwrap_or_else(|| repo_root().join("corpus/post"));
    load_slice(&base, slice)
}

/// Loads lazily: the corpus holds over a gigabyte of fits, more than one test container's memory.
fn load_slice(base: &Path, slice: &str) -> impl Iterator<Item = Case> + use<> {
    let dir = base.join(format!("post-{slice}"));
    let mut dirs: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{} is missing ({e}); run oracle/post/gen.sh", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "{} holds no cases", dir.display());
    dirs.into_iter()
        .map(|d| load_case(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())))
}

// ---- reading golden nodes ----------------------------------------------------------------

pub fn field<'a>(n: &'a Node, name: &str) -> &'a Node {
    n.get(name).unwrap_or_else(|| panic!("no field {name}"))
}

pub fn opt_field<'a>(n: &'a Node, name: &str) -> Option<&'a Node> {
    n.get(name).filter(|v| !is_null(v))
}

pub fn is_null(n: &Node) -> bool {
    matches!(n.value, Value::Null)
}

pub fn f64s(n: &Node) -> &[f64] {
    match &n.value {
        Value::F64 { data, .. } => data,
        other => panic!("expected f64, found {}", other.kind()),
    }
}

pub fn f64_1(n: &Node) -> f64 {
    let d = f64s(n);
    assert_eq!(d.len(), 1, "expected one f64");
    d[0]
}

/// An integer stored as R integer or double.
pub fn int_1(n: &Node) -> i64 {
    match &n.value {
        Value::I32 { data, .. } | Value::Lgl { data, .. } => i64::from(data[0]),
        Value::F64 { data, .. } => data[0] as i64,
        other => panic!("expected a number, found {}", other.kind()),
    }
}

pub fn lgl_1(n: &Node) -> bool {
    match &n.value {
        Value::Lgl { data, .. } => data[0] == 1,
        other => panic!("expected lgl, found {}", other.kind()),
    }
}

pub fn str_1(n: &Node) -> &str {
    match &n.value {
        Value::Str { values, .. } => values[0].as_deref().expect("a string, not NA"),
        other => panic!("expected str, found {}", other.kind()),
    }
}

pub fn strs(n: &Node) -> Vec<String> {
    match &n.value {
        Value::Str { values, .. } => values
            .iter()
            .map(|v| v.clone().unwrap_or_default())
            .collect(),
        other => panic!("expected str, found {}", other.kind()),
    }
}

pub fn shape(n: &Node) -> &[usize] {
    n.value.shape().expect("a leaf")
}

/// A vector or matrix leaf as a column-major matrix; a vector is one column.
pub fn mat(n: &Node) -> Mat {
    let (r, c) = match shape(n) {
        [r] => (*r, 1),
        [r, c] => (*r, *c),
        s => panic!("expected a vector or matrix, found shape {s:?}"),
    };
    Mat::from_vec(r, c, f64s(n).to_vec()).expect("shape matches data")
}

/// A square matrix, stored whole or, when large, as `list(n, index, block)`. The block holds every
/// variable of any set at the coverages the calls use, so R's purity reads stay inside it. The
/// rest is filled with +Inf, whose pairs compare equal, so `check_symmetric` passes outside the
/// block as it did for R's full matrix. A read outside the block puts an Inf into a purity triple
/// and fails to match if the set is kept, but not if both sides drop the set.
pub fn square(n: &Node) -> Option<Mat> {
    if is_null(n) {
        return None;
    }
    if let Value::List(_) = &n.value {
        let size = int_1(field(n, "n")) as usize;
        let index: Vec<usize> = match &field(n, "index").value {
            Value::I32 { data, .. } => data.iter().map(|&i| i as usize - 1).collect(),
            other => panic!("index must be integer, found {}", other.kind()),
        };
        let block = mat(field(n, "block"));
        let mut m = Mat::from_vec(size, size, vec![f64::INFINITY; size * size]).unwrap();
        let k = index.len();
        let d = m.data_mut();
        for (b, &j) in index.iter().enumerate() {
            for (a, &i) in index.iter().enumerate() {
                d[i + j * size] = block.data()[a + b * k];
            }
        }
        return Some(m);
    }
    Some(mat(n))
}

// ---- building actual nodes ---------------------------------------------------------------

pub fn null() -> Node {
    Node::null()
}

pub fn f64v(data: Vec<f64>) -> Node {
    Node::f64_vec(data)
}

pub fn f64m(nrow: usize, ncol: usize, data: Vec<f64>) -> Node {
    Node::f64_matrix(nrow, ncol, data)
}

pub fn i32v(data: Vec<i32>) -> Node {
    Node::i32_vec(data)
}

pub fn lglv(data: Vec<bool>) -> Node {
    Node::lgl_bools(data)
}

pub fn strv(values: Vec<String>) -> Node {
    Node::strs(values)
}

pub fn list(names: Vec<String>, items: Vec<Node>) -> Node {
    Node::named_list(names.into_iter().zip(items).collect())
}

pub fn named(pairs: Vec<(&str, Node)>) -> Node {
    Node::named_list(pairs.into_iter().map(|(n, i)| (n.to_owned(), i)).collect())
}

pub fn with_attrs(n: Node, pairs: Vec<(&str, Node)>) -> Node {
    n.with_attrs(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn data_frame(cols: Vec<(&str, Node)>, row_names: Node) -> Node {
    Node::data_frame_with_row_names(
        cols.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        row_names,
    )
}

fn effect_names(sets: &CredibleSets) -> Vec<String> {
    sets.sets
        .iter()
        .map(|s| format!("L{}", s.effect + 1))
        .collect()
}

fn one_based(v: &[usize]) -> Vec<i32> {
    v.iter().map(|&i| i as i32 + 1).collect()
}

/// `susie_get_cs`'s return value.
pub fn render_sets(sets: &CredibleSets) -> Node {
    let req = ("requested_coverage", f64v(vec![sets.requested_coverage]));
    if sets.sets.is_empty() {
        return named(vec![("cs", null()), ("coverage", null()), req]);
    }
    let cs = list(
        effect_names(sets),
        sets.sets
            .iter()
            .map(|s| i32v(one_based(&s.variables)))
            .collect(),
    );
    let coverage = f64v(sets.sets.iter().map(|s| s.coverage).collect());
    if sets.sets[0].purity.is_none() {
        return named(vec![("cs", cs), ("coverage", coverage), req]);
    }
    let cols = if sets.squared {
        ["min.sq.corr", "mean.sq.corr", "median.sq.corr"]
    } else {
        ["min.abs.corr", "mean.abs.corr", "median.abs.corr"]
    };
    let purity = data_frame(
        (0..3)
            .map(|k| {
                (
                    cols[k],
                    f64v(sets.sets.iter().map(|s| s.purity.unwrap()[k]).collect()),
                )
            })
            .collect(),
        strv(effect_names(sets)),
    );
    let cs_index = i32v(sets.sets.iter().map(|s| s.effect as i32 + 1).collect());
    named(vec![
        ("cs", cs),
        ("purity", purity),
        ("cs_index", cs_index),
        ("coverage", coverage),
        req,
    ])
}

/// `summary.susie`'s return value.
pub fn render_summary(s: &Summary) -> Node {
    let vars = data_frame(
        vec![
            (
                "variable",
                f64v(s.vars.iter().map(|v| v.variable as f64 + 1.0).collect()),
            ),
            (
                "variable_prob",
                f64v(s.vars.iter().map(|v| v.variable_prob).collect()),
            ),
            (
                "cs",
                f64v(
                    s.vars
                        .iter()
                        .map(|v| v.cs.map_or(-1.0, |e| e as f64 + 1.0))
                        .collect(),
                ),
            ),
        ],
        i32v(s.vars.iter().map(|v| v.variable as i32 + 1).collect()),
    );
    let cs = match &s.cs {
        None => null(),
        Some(rows) => data_frame(
            vec![
                (
                    "cs",
                    i32v(rows.iter().map(|r| r.effect as i32 + 1).collect()),
                ),
                ("cs_log10bf", f64v(rows.iter().map(|r| r.log10bf).collect())),
                ("cs_avg_r2", f64v(rows.iter().map(|r| r.avg_r2).collect())),
                ("cs_min_r2", f64v(rows.iter().map(|r| r.min_r2).collect())),
                (
                    "variable",
                    strv(
                        rows.iter()
                            .map(|r| {
                                one_based(&r.variables)
                                    .iter()
                                    .map(i32::to_string)
                                    .collect::<Vec<_>>()
                                    .join(",")
                            })
                            .collect(),
                    ),
                ),
            ],
            i32v((1..=rows.len() as i32).collect()),
        ),
    };
    with_attrs(
        named(vec![("vars", vars), ("cs", cs)]),
        vec![("class", strv(vec!["summary.susie".into(), "list".into()]))],
    )
}

// ---- comparing -----------------------------------------------------------------------------

/// What one Rust call produced: the value (NULL on error), the error text and the messages.
pub struct Outcome {
    pub value: Node,
    pub error: Option<String>,
    pub messages: Messages,
}

impl Outcome {
    pub fn from_result<T>(
        r: Result<T, PostError>,
        msgs: Messages,
        render: impl Fn(T) -> Node,
    ) -> Outcome {
        match r {
            Ok(v) => Outcome {
                value: render(v),
                error: None,
                messages: msgs,
            },
            Err(e) => Outcome {
                value: null(),
                error: Some(e.to_string()),
                messages: msgs,
            },
        }
    }

    pub fn ok(value: Node, msgs: Messages) -> Outcome {
        Outcome {
            value,
            error: None,
            messages: msgs,
        }
    }
}

/// Match counts per group, and the first failures.
#[derive(Default)]
pub struct Tally {
    groups: BTreeMap<String, (usize, usize)>,
    failures: Vec<String>,
    mismatches: usize,
    departures: Vec<String>,
}

impl Tally {
    fn record(&mut self, group: &str, ok: bool, what: impl FnOnce() -> String) {
        let e = self.groups.entry(group.to_owned()).or_default();
        e.0 += 1;
        if ok {
            e.1 += 1;
        } else {
            self.mismatches += 1;
            if self.failures.len() < 30 {
                self.failures.push(what());
            }
        }
    }

    /// Compares a node against its golden counterpart.
    pub fn node(&mut self, group: &str, label: &str, golden: &Node, actual: &Node) {
        let report = compare_nodes(golden, actual, label, &CompareOptions::default());
        self.record(group, report.passed, || {
            let first = report
                .mismatches
                .iter()
                .take(3)
                .map(|m| format!("{} [{:?}] {:?}", m.path, m.index, m.detail))
                .collect::<Vec<_>>()
                .join("; ");
            format!("{label}: {first}")
        });
    }

    /// Compares a call's value, error text and messages with the golden call entry.
    pub fn call(&mut self, group: &str, label: &str, golden: &Node, actual: &Outcome) {
        let report = compare_nodes(
            field(golden, "value"),
            &actual.value,
            label,
            &CompareOptions::default(),
        );
        let want_error = opt_field(golden, "error").map(|e| str_1(e).to_owned());
        let msgs = field(golden, "messages");
        let want: Vec<(String, String)> = strs(field(msgs, "class"))
            .into_iter()
            .zip(strs(field(msgs, "text")))
            .collect();
        let got: Vec<(String, String)> = actual
            .messages
            .iter()
            .map(|m| {
                let class = match m.class {
                    Class::Message => "message",
                    Class::Warning => "warning",
                };
                (class.to_owned(), m.text.clone())
            })
            .collect();
        let ok = report.passed && want_error == actual.error && want == got;
        self.record(group, ok, || {
            let first = report
                .mismatches
                .iter()
                .take(3)
                .map(|m| format!("{} [{:?}] {:?}", m.path, m.index, m.detail))
                .collect::<Vec<_>>()
                .join("; ");
            format!(
                "{label}: value [{first}] error {:?} vs {:?}, messages {:?} vs {:?}",
                actual.error, want_error, got, want
            )
        });
    }

    pub fn departure(&mut self, label: &str) {
        self.departures.push(label.to_owned());
    }

    pub fn finish(self, what: &str) {
        println!("{what}:");
        for (g, (n, ok)) in &self.groups {
            println!("  {g}: {ok}/{n} bit-identical");
        }
        for d in &self.departures {
            println!("  departure, not compared: {d}");
        }
        let total: usize = self.groups.values().map(|v| v.0).sum::<usize>();
        assert!(total > 0, "{what}: nothing was checked");
        assert!(
            self.mismatches == 0,
            "{what}: {} mismatches\n{}",
            self.mismatches,
            self.failures.join("\n")
        );
    }
}
