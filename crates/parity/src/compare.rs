use serde::Serialize;

use crate::kriging::{LogLrComparison, compare_loglr};
use crate::node::{Case, F64Class, List, Message, Node, Value, classify, same_f64, ulp_distance};
use crate::verbose::is_verbose_progress;

/// Knobs for a comparison. The defaults compare everything.
#[derive(Clone)]
pub struct CompareOptions {
    /// Messages whose text starts with any of these are dropped from both sides before comparing.
    pub ignore_message_prefixes: Vec<String>,
    /// Drop susieR's `verbose = TRUE` progress lines, which embed memory use or the oracle's
    /// `<memory> GB` mask of it, from both sides before comparing. See [`is_verbose_progress`].
    pub ignore_verbose_progress: bool,
    /// Compare `trace` records. Turn off when the actual run was not traced.
    pub compare_trace: bool,
    /// Apply the shared tier C bound to kriging output/logLR. Off for bit-flip controls.
    pub kriging_loglr: bool,
    /// Detailed mismatches kept per leaf path. Counts are always complete.
    pub max_details_per_field: usize,
}

impl Default for CompareOptions {
    fn default() -> Self {
        CompareOptions {
            ignore_message_prefixes: Vec::new(),
            ignore_verbose_progress: false,
            compare_trace: true,
            kriging_loglr: false,
            max_details_per_field: 10,
        }
    }
}

/// One difference. `path` names the node, as in `output/sets/cs/L1` or `output/pip@names`,
/// `index` is the 0-based column-major element index inside a leaf, and `subscript` is the same
/// element as a 1-based R subscript, one entry per dimension, such as `[3, 2]` for `alpha[3, 2]`.
/// For `messages`, both count only the messages left after dropping.
#[derive(Clone, Debug, Serialize)]
pub struct Mismatch {
    pub path: String,
    pub index: Option<usize>,
    pub subscript: Option<Vec<usize>>,
    pub detail: Detail,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "what", rename_all = "snake_case")]
pub enum Detail {
    Kind {
        golden: String,
        actual: String,
    },
    Shape {
        golden: Vec<usize>,
        actual: Vec<usize>,
    },
    Length {
        golden: usize,
        actual: usize,
    },
    F64 {
        golden_bits: String,
        actual_bits: String,
        golden_class: F64Class,
        actual_class: F64Class,
        ulp: Option<u64>,
    },
    Int {
        golden: i32,
        actual: i32,
    },
    Str {
        golden: Option<String>,
        actual: Option<String>,
    },
    Names {
        golden: Option<Vec<Option<String>>>,
        actual: Option<Vec<Option<String>>>,
    },
    Attrs {
        golden: bool,
        actual: bool,
    },
    /// Attribute names that appear more than once on a side. R never repeats one, so this fails
    /// even when both sides repeat the same name.
    DuplicateAttrs {
        golden: Vec<Option<String>>,
        actual: Vec<Option<String>>,
    },
    Message {
        golden: Option<Message>,
        actual: Option<Message>,
    },
    TraceKey {
        golden: (u32, u32),
        actual: (u32, u32),
    },
    Field {
        golden: String,
        actual: String,
    },
}

/// Mismatch count per leaf path, with the largest ULP distance between two numbers there.
#[derive(Clone, Debug, Serialize)]
pub struct FieldSummary {
    pub path: String,
    pub mismatches: usize,
    pub max_ulp: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub case_id: String,
    pub passed: bool,
    pub fields: Vec<FieldSummary>,
    pub mismatches: Vec<Mismatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loglr: Option<LogLrComparison>,
    pub messages_dropped: DroppedMessages,
}

/// How many messages each side lost to `ignore_message_prefixes` and `ignore_verbose_progress`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DroppedMessages {
    pub golden: usize,
    pub actual: usize,
}

/// The first trace record that differs, and its first mismatch.
#[derive(Clone, Debug, Serialize)]
pub struct Divergence {
    pub record: usize,
    pub iter: u32,
    pub l: u32,
    pub first: Mismatch,
}

/// Compares a whole case: case id, call, seed, inputs, output, messages and, by default, trace.
pub fn compare_cases(golden: &Case, actual: &Case, options: &CompareOptions) -> Report {
    let mut cmp = Comparer::new(options);
    if options.kriging_loglr {
        cmp.loglr = compare_loglr(golden, actual);
    }
    if golden.case_id != actual.case_id {
        cmp.push(
            "case_id",
            None,
            Detail::Field {
                golden: golden.case_id.clone(),
                actual: actual.case_id.clone(),
            },
        );
    }
    if golden.call != actual.call {
        cmp.push(
            "call",
            None,
            Detail::Field {
                golden: golden.call.clone(),
                actual: actual.call.clone(),
            },
        );
    }
    if golden.seed != actual.seed {
        cmp.push(
            "seed",
            None,
            Detail::Field {
                golden: format!("{:?}", golden.seed),
                actual: format!("{:?}", actual.seed),
            },
        );
    }
    cmp.node(&golden.inputs, &actual.inputs, "inputs");
    cmp.node(&golden.output, &actual.output, "output");
    cmp.messages(&golden.messages, &actual.messages);
    if options.compare_trace {
        cmp.trace(golden, actual);
    }
    cmp.into_report(&golden.case_id)
}

/// Every mismatch between two nodes, reported under `path`.
pub fn compare_nodes(golden: &Node, actual: &Node, path: &str, options: &CompareOptions) -> Report {
    let mut cmp = Comparer::new(options);
    cmp.node(golden, actual, path);
    cmp.into_report(path)
}

/// Walks both traces in order and returns the first record that differs.
pub fn bisect(golden: &Case, actual: &Case, options: &CompareOptions) -> Option<Divergence> {
    // At least one detail per field, so a record with any mismatch yields its first one.
    let options = CompareOptions {
        max_details_per_field: options.max_details_per_field.max(1),
        ..options.clone()
    };
    for (i, (g, a)) in golden.trace.iter().zip(&actual.trace).enumerate() {
        let path = format!("trace[{i}]");
        let mut cmp = Comparer::new(&options);
        if (g.iter, g.l) != (a.iter, a.l) {
            cmp.push(
                &path,
                None,
                Detail::TraceKey {
                    golden: (g.iter, g.l),
                    actual: (a.iter, a.l),
                },
            );
        }
        cmp.node(&g.fields, &a.fields, &format!("{path}/fields"));
        if let Some(first) = cmp.details.into_iter().next() {
            return Some(Divergence {
                record: i,
                iter: g.iter,
                l: g.l,
                first,
            });
        }
    }
    let (g, a) = (golden.trace.len(), actual.trace.len());
    (g != a).then(|| {
        let shorter = g.min(a);
        let record = golden
            .trace
            .get(shorter)
            .or_else(|| actual.trace.get(shorter));
        Divergence {
            record: shorter,
            iter: record.map_or(0, |r| r.iter),
            l: record.map_or(0, |r| r.l),
            first: Mismatch {
                path: "trace".into(),
                index: None,
                subscript: None,
                detail: Detail::Length {
                    golden: g,
                    actual: a,
                },
            },
        }
    })
}

struct Comparer<'a> {
    options: &'a CompareOptions,
    details: Vec<Mismatch>,
    fields: Vec<FieldSummary>,
    loglr: Option<LogLrComparison>,
    dropped: DroppedMessages,
}

impl<'a> Comparer<'a> {
    fn new(options: &'a CompareOptions) -> Self {
        Comparer {
            options,
            details: Vec::new(),
            fields: Vec::new(),
            loglr: None,
            dropped: DroppedMessages::default(),
        }
    }

    fn into_report(self, case_id: &str) -> Report {
        Report {
            case_id: case_id.to_string(),
            passed: self.fields.is_empty(),
            fields: self.fields,
            mismatches: self.details,
            loglr: self.loglr,
            messages_dropped: self.dropped,
        }
    }

    // `at` is an element's index and the shape it indexes, when the mismatch is one element.
    fn push(&mut self, path: &str, at: Option<(usize, &[usize])>, detail: Detail) {
        let ulp = match &detail {
            Detail::F64 { ulp, .. } => *ulp,
            _ => None,
        };
        let summary = match self.fields.iter_mut().rev().find(|f| f.path == path) {
            Some(summary) => summary,
            None => {
                self.fields.push(FieldSummary {
                    path: path.to_string(),
                    mismatches: 0,
                    max_ulp: None,
                });
                self.fields.last_mut().expect("just pushed")
            }
        };
        summary.mismatches += 1;
        summary.max_ulp = summary.max_ulp.max(ulp);
        if summary.mismatches <= self.options.max_details_per_field {
            self.details.push(Mismatch {
                path: path.to_string(),
                index: at.map(|(i, _)| i),
                subscript: at.and_then(|(i, shape)| subscript(i, shape)),
                detail,
            });
        }
    }

    fn node(&mut self, golden: &Node, actual: &Node, path: &str) {
        self.value(&golden.value, &actual.value, path);
        let duplicates = |node: &Node| {
            node.attrs
                .as_ref()
                .map_or_else(Vec::new, List::duplicate_names)
        };
        let (g, a) = (duplicates(golden), duplicates(actual));
        if !g.is_empty() || !a.is_empty() {
            self.push(
                path,
                None,
                Detail::DuplicateAttrs {
                    golden: g,
                    actual: a,
                },
            );
        }
        match (&golden.attrs, &actual.attrs) {
            (None, None) => {}
            // Attributes form a set keyed by name, as in R's `identical()`.
            (Some(g), Some(a)) => self.list(&by_name(g), &by_name(a), &format!("{path}@"), true),
            (g, a) => self.push(
                path,
                None,
                Detail::Attrs {
                    golden: g.is_some(),
                    actual: a.is_some(),
                },
            ),
        }
    }

    fn value(&mut self, golden: &Value, actual: &Value, path: &str) {
        if golden.kind() != actual.kind() {
            self.push(
                path,
                None,
                Detail::Kind {
                    golden: golden.kind().into(),
                    actual: actual.kind().into(),
                },
            );
            return;
        }
        if let (Some(gs), Some(as_)) = (golden.shape(), actual.shape())
            && gs != as_
        {
            self.push(
                path,
                None,
                Detail::Shape {
                    golden: gs.to_vec(),
                    actual: as_.to_vec(),
                },
            );
            return;
        }
        if let (Some(g), Some(a)) = (element_count(golden), element_count(actual))
            && g != a
        {
            self.push(
                path,
                None,
                Detail::Length {
                    golden: g,
                    actual: a,
                },
            );
            return;
        }
        // An in-memory value whose data does not fill its shape gets no subscripts.
        let shape = golden
            .shape()
            .filter(|s| shape_len(s) == element_count(golden))
            .unwrap_or_default();
        match (golden, actual) {
            (Value::F64 { data: g, .. }, Value::F64 { data: a, .. }) => {
                self.f64s(g, a, path, shape);
            }
            (Value::I32 { data: g, .. }, Value::I32 { data: a, .. })
            | (Value::Lgl { data: g, .. }, Value::Lgl { data: a, .. }) => {
                for (i, (g, a)) in g.iter().zip(a).enumerate() {
                    if g != a {
                        self.push(
                            path,
                            Some((i, shape)),
                            Detail::Int {
                                golden: *g,
                                actual: *a,
                            },
                        );
                    }
                }
            }
            (Value::Str { values: g, .. }, Value::Str { values: a, .. }) => {
                for (i, (g, a)) in g.iter().zip(a).enumerate() {
                    if g != a {
                        self.push(
                            path,
                            Some((i, shape)),
                            Detail::Str {
                                golden: g.clone(),
                                actual: a.clone(),
                            },
                        );
                    }
                }
            }
            (Value::List(g), Value::List(a)) => self.list(g, a, path, false),
            _ => {}
        }
    }

    fn f64s(&mut self, golden: &[f64], actual: &[f64], path: &str, shape: &[usize]) {
        if path == "output/logLR" && self.loglr.as_ref().is_some_and(|r| r.accepted) {
            return;
        }
        for (i, (g, a)) in golden.iter().zip(actual).enumerate() {
            let (gb, ab) = (g.to_bits(), a.to_bits());
            let (gc, ac) = (classify(gb), classify(ab));
            if !same_f64(gb, ab) {
                let ulp = (gc == F64Class::Number && ac == F64Class::Number)
                    .then(|| ulp_distance(gb, ab));
                self.push(
                    path,
                    Some((i, shape)),
                    Detail::F64 {
                        golden_bits: format!("{gb:#018x}"),
                        actual_bits: format!("{ab:#018x}"),
                        golden_class: gc,
                        actual_class: ac,
                        ulp,
                    },
                );
            }
        }
    }

    // `attrs` lists render as `node@name`; ordinary lists as `node/name`, or `node/[i]` unnamed.
    fn list(&mut self, golden: &List, actual: &List, path: &str, attrs: bool) {
        if golden.names != actual.names {
            self.push(
                path,
                None,
                Detail::Names {
                    golden: golden.names.clone(),
                    actual: actual.names.clone(),
                },
            );
        }
        if golden.items.len() != actual.items.len() {
            self.push(
                path,
                None,
                Detail::Length {
                    golden: golden.items.len(),
                    actual: actual.items.len(),
                },
            );
        }
        for (i, (g, a)) in golden.items.iter().zip(&actual.items).enumerate() {
            let name = golden
                .names
                .as_ref()
                .and_then(|n| n.get(i))
                .and_then(|n| n.as_deref())
                .filter(|n| !n.is_empty());
            let child = match (attrs, name) {
                (true, Some(n)) => format!("{path}{n}"),
                (true, None) => format!("{path}[{i}]"),
                (false, Some(n)) => format!("{path}/{n}"),
                (false, None) => format!("{path}/[{i}]"),
            };
            self.node(g, a, &child);
        }
    }

    fn messages(&mut self, golden: &[Message], actual: &[Message]) {
        let prefixes = &self.options.ignore_message_prefixes;
        let verbose = self.options.ignore_verbose_progress;
        let keep = |m: &&Message| {
            !(prefixes.iter().any(|p| m.text.starts_with(p.as_str()))
                || verbose && is_verbose_progress(m))
        };
        let g: Vec<&Message> = golden.iter().filter(keep).collect();
        let a: Vec<&Message> = actual.iter().filter(keep).collect();
        self.dropped = DroppedMessages {
            golden: golden.len() - g.len(),
            actual: actual.len() - a.len(),
        };
        let shape = [g.len().max(a.len())];
        for i in 0..shape[0] {
            let (gm, am) = (g.get(i).copied(), a.get(i).copied());
            if gm != am {
                self.push(
                    "messages",
                    Some((i, &shape)),
                    Detail::Message {
                        golden: gm.cloned(),
                        actual: am.cloned(),
                    },
                );
            }
        }
    }

    fn trace(&mut self, golden: &Case, actual: &Case) {
        if golden.trace.len() != actual.trace.len() {
            self.push(
                "trace",
                None,
                Detail::Length {
                    golden: golden.trace.len(),
                    actual: actual.trace.len(),
                },
            );
        }
        for (i, (g, a)) in golden.trace.iter().zip(&actual.trace).enumerate() {
            let path = format!("trace[{i}]");
            if (g.iter, g.l) != (a.iter, a.l) {
                self.push(
                    &path,
                    None,
                    Detail::TraceKey {
                        golden: (g.iter, g.l),
                        actual: (a.iter, a.l),
                    },
                );
            }
            self.node(&g.fields, &a.fields, &format!("{path}/fields"));
        }
    }
}

fn shape_len(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

// The 1-based R subscript of the 0-based column-major `index` into an array of `shape`, or None
// when the index is outside it.
fn subscript(index: usize, shape: &[usize]) -> Option<Vec<usize>> {
    if shape.is_empty() || index >= shape_len(shape)? {
        return None;
    }
    let mut rest = index;
    Some(
        shape
            .iter()
            .map(|&d| {
                let s = rest % d + 1;
                rest /= d;
                s
            })
            .collect(),
    )
}

fn element_count(value: &Value) -> Option<usize> {
    match value {
        Value::F64 { data, .. } => Some(data.len()),
        Value::I32 { data, .. } | Value::Lgl { data, .. } => Some(data.len()),
        Value::Str { values, .. } => Some(values.len()),
        Value::Null | Value::List(_) => None,
    }
}

// Sorts an attribute list by name. A list without one name per item, which the loader rejects,
// stays in its own order so that no item is dropped from the comparison.
fn by_name(attrs: &List) -> List {
    let names = match &attrs.names {
        Some(names) if names.len() == attrs.items.len() => names.clone(),
        _ => return attrs.clone(),
    };
    let mut pairs: Vec<_> = names.into_iter().zip(attrs.items.iter().cloned()).collect();
    pairs.sort_by(|(a, _), (b, _)| a.cmp(b));
    let (names, items) = pairs.into_iter().unzip();
    List {
        names: Some(names),
        items,
    }
}

#[cfg(test)]
mod tests {
    use super::subscript;

    #[test]
    fn subscripts_are_column_major_and_one_based() {
        assert_eq!(subscript(0, &[5, 50]), Some(vec![1, 1]));
        assert_eq!(subscript(7, &[5, 50]), Some(vec![3, 2]));
        assert_eq!(subscript(249, &[5, 50]), Some(vec![5, 50]));
        assert_eq!(subscript(3, &[10]), Some(vec![4]));
        assert_eq!(subscript(5, &[2, 1, 3]), Some(vec![2, 1, 3]));
        assert_eq!(subscript(250, &[5, 50]), None);
        assert_eq!(subscript(0, &[0, 3]), None);
        assert_eq!(subscript(0, &[]), None);
    }
}
