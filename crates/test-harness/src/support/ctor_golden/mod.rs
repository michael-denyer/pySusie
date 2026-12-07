//! Runs a constructor golden case through the Rust port and encodes the result as the oracle
//! encodes R's `list(data, params)` (`oracle/R/golden.R`), for `parity` to compare.
//!
//! Only the golden case's `case_id`, `call`, `seed` and `inputs` are read. The output and the
//! messages come from the port alone, so a passing comparison is evidence.

mod inputs;
mod nodes;

use std::fs;
use std::path::{Path, PathBuf};

use parity::{Case, Message as PMessage, MessageClass, Node, Value};
use susie_core::data::messages::{Class, Error, Message};
use susie_core::data::params::{IndividualOptions, RssOptions, SsOptions};
use susie_core::data::{
    Matrix, RNum, RssInput, Vector, individual_data_constructor, sufficient_stats_constructor,
    summary_stats_constructor,
};
use susie_core::rmath::profile::OracleProfile;

#[allow(unused_imports)]
pub use inputs::{
    Inputs, eigen_attr, matrix_with, node_r_arg, opt_numbers, read_options, response, rnum, vector,
    x_matrix,
};
#[allow(unused_imports)]
pub use nodes::{
    classed, error_node, f64n, f64s, lgl, list, null, num, slot_prior_node, string, strings,
    vector_node, with_attrs,
};

use inputs::{matrix, scalar_f64, xty_vector};
use nodes::{constructed, individual_node, rss_node, ss_fields};

/// The entry point a slice's cases call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Individual,
    Ss,
    Rss,
}

impl Entry {
    /// From a slice directory name: `ctor-individual`, `ctor-perf`, `ctor-ss` or `ctor-rss`.
    pub fn of_slice(slice: &str) -> Entry {
        match slice {
            "ctor-individual" | "ctor-perf" => Entry::Individual,
            "ctor-ss" => Entry::Ss,
            "ctor-rss" => Entry::Rss,
            other => panic!("no constructor slice named {other}"),
        }
    }
}

/// `susie()` and `susie_rss()` with `init_only = TRUE` return the constructed objects, which
/// the port builds. With `FALSE` they run IBSS, which PR2 does not port.
fn init_only(inp: &mut Inputs<'_>) {
    if let Some(v) = inp.lgl("init_only") {
        assert!(v, "init_only = FALSE runs IBSS");
    }
}

/// The arguments of a `susie_ss()` call.
pub fn ss_inputs<'n>(inp: &mut Inputs<'n>) -> (Matrix<'n>, Vector<'n>, f64, RNum, SsOptions) {
    let xtx = matrix(inp.take("XtX").expect("XtX"));
    let xty = xty_vector(inp.take("Xty").expect("Xty"));
    let yty = scalar_f64(inp.take("yty").expect("yty"));
    let n = rnum(inp.take("n").expect("n"));
    let mut opts = SsOptions::default();
    read_options(&mut opts, |o| o.read(inp));
    (xtx, xty, yty, n, opts)
}

/// `susie_rss()`'s inputs and options. The options are R's stop when the call's `control`
/// fails `susie_rss_control()`'s checks, which the reader runs; the case records that stop.
pub fn rss_inputs<'n>(inp: &mut Inputs<'n>) -> (RssInput<'n>, Result<RssOptions, Error>) {
    // A list of panels is R = list(...) or X = list(...).
    let split = |node: Option<&'n Node>| match node {
        Some(n) if matches!(n.value, Value::List(_)) => (None, Some(n)),
        other => (other, None),
    };
    let items = |n: &'n Node| match &n.value {
        Value::List(list) => list.items.iter(),
        _ => unreachable!("split keeps lists"),
    };
    let (r_node, r_list) = split(inp.take("R"));
    let (x_node, x_list) = split(inp.take("X"));
    // attr(R, "eigen"), which R_mismatch reads in place of decomposing R.
    let r_eigen = r_node.and_then(eigen_attr).map(std::borrow::Cow::Owned);
    let input = RssInput {
        // The cases give z, bhat and shat as doubles.
        z: inp.take("z").map(|n| vector(n).into()),
        bhat: inp.take("bhat").map(|n| vector(n).into()),
        shat: inp.take("shat").map(|n| vector(n).into()),
        r: r_node.map(|n| matrix_with(n, &["dimnames", "eigen"]).into()),
        r_list: r_list.map(|n| items(n).map(|m| matrix_with(m, &["dimnames"])).collect()),
        x_list: x_list.map(|n| items(n).map(x_matrix).collect()),
        r_eigen,
        // The port does not carry a `scale()`d panel's `scaled:*` attributes. R shows them only
        // in `init_only` output for a low-rank `X` with `standardize = FALSE`.
        x: x_node.map(x_matrix),
        n: inp
            .take("n")
            .filter(|n| !matches!(n.value, Value::Null))
            .map(|n| rnum(n).into()),
        var_y: inp.f64("var_y"),
    };
    let mut opts = RssOptions::default();
    let mut control = inp.take("control").map_or_else(Inputs::empty, Inputs::new);
    match opts.read(inp, &mut control) {
        Ok(()) => {
            control.done();
            (input, Ok(opts))
        }
        Err(e @ Error::Stop(_)) => (input, Err(e)),
        Err(e) => panic!("an option the reader rejects: {e}"),
    }
}

/// Runs the case's inputs through the port. Returns the encoded output and the messages, and
/// the port's error when it refused the case for a reason R does not have.
pub fn run<P: OracleProfile>(entry: Entry, inputs: &Node) -> (Node, Vec<Message>, Option<Error>) {
    let mut inp = Inputs::new(inputs);
    let mut log = Vec::new();
    let (output, err) = match entry {
        Entry::Individual => {
            let x = x_matrix(inp.take("X").expect("X"));
            let y = response(inp.take("y").expect("y"));
            let mut opts = IndividualOptions::default();
            read_options(&mut opts, |o| o.read(&mut inp));
            init_only(&mut inp);
            inp.done();
            let r = individual_data_constructor::<P>(x, y, &opts, &mut log);
            (constructed(&r, individual_node), r.err())
        }
        Entry::Ss => {
            let (xtx, xty, yty, n, opts) = ss_inputs(&mut inp);
            inp.done();
            let r = sufficient_stats_constructor::<P>(xtx, xty, yty, n.into(), &opts, &mut log);
            (constructed(&r, |d| classed(ss_fields(d), "ss")), r.err())
        }
        Entry::Rss => {
            let (input, opts) = rss_inputs(&mut inp);
            let r = opts.and_then(|opts| {
                init_only(&mut inp);
                inp.done();
                summary_stats_constructor::<P>(input, &opts, &mut log)
            });
            (constructed(&r, rss_node), r.err())
        }
    };
    let refused = err.filter(|e| !matches!(e, Error::Stop(_)));
    (output, log, refused)
}

pub fn message(m: &Message) -> PMessage {
    PMessage {
        class: match m.class {
            Class::Message => MessageClass::Message,
            Class::Warning => MessageClass::Warning,
        },
        text: m.text.clone(),
    }
}

/// The actual case for a golden case: the golden case's identity and inputs, with the port's
/// output and messages.
pub fn actual_case<P: OracleProfile>(entry: Entry, golden: &Case) -> (Case, Option<Error>) {
    let (output, messages, refused) = run::<P>(entry, &golden.inputs);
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

/// The case directories under `dir`, sorted.
pub fn case_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("directory entry").path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    dirs
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
