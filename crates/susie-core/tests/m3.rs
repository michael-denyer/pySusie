//! The milestone 3 slices against the x86_64 Linux oracle: the committed fixtures under
//! `tests/fixtures/m3` and, with `--include-ignored`, the generated slices of the locked corpus
//! (`oracle/m3/lanes.sh`).
#![cfg(all(oracle_profile, not(kani)))]

#[path = "m3/kernels_and_priors.rs"]
mod kernels_and_priors;
#[path = "m3/mrash_and_svd.rs"]
mod mrash_and_svd;
#[path = "m3/unmappable_and_panels.rs"]
mod unmappable_and_panels;

use std::path::PathBuf;

use parity::{Case, CompareOptions, Node, Value, compare_cases, load_case};
use susie_core::data::messages::Error;
use susie_core::rmath::profile::{Host as P, OracleProfile};
use susie_test_harness::corpus_slices::{Corpus, select};
use susie_test_harness::fit_golden::{self, Entry, actual_case, check_slice};
use susie_test_harness::support::ctor_golden::{case_dirs, repo_root};

pub(crate) fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/m3")
}

pub(crate) fn fixture(case: &str) -> Case {
    let dir = fixtures().join(case);
    load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

fn selected_slices(only: Option<&str>) -> Vec<String> {
    let slices = Corpus::repo().lane("m3");
    if only.is_some() {
        return select(slices, only, "m3");
    }
    slices
        .into_iter()
        .filter(|name| {
            // A profile that refuses susieR's Armadillo code has no ash or mrash fits to check.
            !(P::ARMADILLO_REFUSAL.is_some()
                && matches!(name.split('-').next(), Some("ash" | "mrash")))
        })
        .collect()
}

#[test]
#[should_panic(expected = "unknown m3 slice")]
fn empty_m3_selection_fails() {
    selected_slices(Some(""));
}

#[test]
#[should_panic(expected = "unknown m3 slice")]
fn partially_unknown_m3_selection_fails() {
    selected_slices(Some("nig,typo"));
}

pub(crate) fn check(base: &std::path::Path, only: Option<&str>) {
    let mut failures = Vec::new();
    for slice in selected_slices(only) {
        let result = check_slice::<P>(base, &slice);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
        failures.extend(
            result
                .refused
                .iter()
                .map(|f| format!("{slice}/{f} (refused)")),
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn m3_fixtures_match_the_oracle() {
    check(&fixtures(), None);
}

/// The `*-gaps` slices (lane `m3-gaps`) record what the port refuses, and no corpus lane compares
/// them. Each must have a committed fixture for every case the lock counts, and the port must
/// refuse each case or match it, so a new refusal slice is checked without a test that names it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn every_gaps_case_is_refused_or_matches_the_fixture() {
    let corpus = Corpus::repo();
    let mut failures = Vec::new();
    for slice in corpus.lane("m3-gaps") {
        assert!(
            fixtures().join(&slice).is_dir(),
            "{slice}: commit its fixtures under tests/fixtures/m3/{slice}"
        );
        assert_eq!(
            case_dirs(&fixtures().join(&slice)).len(),
            corpus.cases(&slice),
            "{slice}: tests/fixtures/m3/{slice} must hold every case of the slice"
        );
        let result = check_slice::<P>(&fixtures(), &slice);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the generated m3 slices; run oracle/m3/lanes.sh"]
fn m3_corpus_matches_the_oracle() {
    let base: PathBuf = std::env::var_os("SUSIE_M3_CORPUS")
        .expect("SUSIE_M3_CORPUS names the directory holding the m3 slices")
        .into();
    let only = std::env::var("SUSIE_M3_SLICES").ok();
    Corpus::repo().check_generated(&base, &selected_slices(only.as_deref()));
    check(&base, only.as_deref());
}

/// The output leaf at `path`, such as `rv`, `value/b` or `lbf_grid/1`, where a list without
/// names is indexed from 0. `None` is the output itself.
pub(crate) fn output_leaf<'c>(case: &'c mut Case, path: Option<&str>) -> &'c mut Node {
    fn leaf<'n>(node: &'n mut Node, path: &str) -> &'n mut Node {
        if path.is_empty() {
            return node;
        }
        let (field, rest) = path.split_once('/').unwrap_or((path, ""));
        let Value::List(list) = &mut node.value else {
            panic!("{field}: the node is not a list")
        };
        let at = match &list.names {
            Some(names) => names
                .iter()
                .position(|n| n.as_deref() == Some(field))
                .unwrap_or_else(|| panic!("no output field {field}")),
            None => field.parse().expect("an index into a list without names"),
        };
        leaf(&mut list.items[at], rest)
    }
    leaf(&mut case.output, path.unwrap_or(""))
}

/// The doubles of the output leaf at `path`.
pub(crate) fn output_f64<'c>(case: &'c mut Case, path: Option<&str>) -> &'c mut Vec<f64> {
    let Value::F64 { data, .. } = &mut output_leaf(case, path).value else {
        panic!("{path:?} is not doubles")
    };
    data
}

/// A pass means something only if a one-bit change in one output leaf fails the comparison.
pub(crate) fn a_flipped_bit_fails(case: &str, field: Option<&str>, at: usize) {
    let golden = fixture(case);
    let (mut actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{case}: {refused:?}");
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed, "{case}");
    let leaf = output_f64(&mut actual, field);
    leaf[at] = f64::from_bits(leaf[at].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed, "{case}: a flipped bit in {field:?} passed");
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].path, report_path(field));
}

/// The path a comparison report gives the output leaf at `path`. A number in `path` indexes a list
/// without names, as in `output_leaf`, and the report writes it `[i]`.
fn report_path(path: Option<&str>) -> String {
    let parts = path.into_iter().flat_map(|p| p.split('/'));
    parts.fold("output".to_owned(), |at, part| {
        match part.parse::<usize>() {
            Ok(i) => format!("{at}/[{i}]"),
            Err(_) => format!("{at}/{part}"),
        }
    })
}

/// Sets argument `name` of a case's call, adding it when the call does not have it.
pub(crate) fn set_arg(inputs: &mut Node, name: &str, value: Node) {
    let Value::List(list) = &mut inputs.value else {
        panic!("the inputs are not a list")
    };
    let names = list.names.as_mut().expect("named arguments");
    match names.iter().position(|n| n.as_deref() == Some(name)) {
        Some(at) => list.items[at] = value,
        None => {
            names.push(Some(name.to_string()));
            list.items.push(value);
        }
    }
}

pub(crate) fn without_arg(inputs: &mut Node, name: &str) {
    let Value::List(list) = &mut inputs.value else {
        panic!("the inputs are not a list")
    };
    let names = list.names.as_mut().expect("named arguments");
    let at = names
        .iter()
        .position(|n| n.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no argument {name}"));
    names.remove(at);
    list.items.remove(at);
}

pub(crate) fn doubles_of(inputs: &Node, name: &str) -> (Vec<usize>, Vec<f64>) {
    match &inputs.get(name).expect(name).value {
        Value::F64 { shape, data } => (shape.clone(), data.clone()),
        other => panic!("{name}: {}", other.kind()),
    }
}

/// The refusal message when running `entry` on `inputs`.
pub(crate) fn refused_option(entry: Entry, inputs: &Node, seed: Option<i64>) -> &'static str {
    match fit_golden::run::<P>(entry, inputs, seed).refused {
        Some(Error::Unsupported(option)) => option,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The refusal message for a fixture case whose inputs are modified by `edit`.
pub(crate) fn refused_after(
    golden: &Case,
    entry: Entry,
    edit: impl FnOnce(&mut Node),
) -> &'static str {
    let mut inputs = golden.inputs.clone();
    edit(&mut inputs);
    refused_option(entry, &inputs, golden.seed)
}

/// The message of an R error the oracle recorded, or None when it returned a value.
pub(crate) fn oracle_error(output: &Node) -> Option<String> {
    let Value::List(list) = &output.value else {
        return None;
    };
    let class = output.attrs.as_ref()?;
    let is_error = class.items.iter().any(|n| {
        matches!(&n.value, Value::Str { values, .. }
            if values.iter().any(|v| v.as_deref() == Some("error")))
    });
    match &list.items.first()?.value {
        Value::Str { values, .. } if is_error => values.first().cloned().flatten(),
        _ => None,
    }
}
