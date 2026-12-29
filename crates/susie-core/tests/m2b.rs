//! The eigen gate, RSS-lambda, the summary-data diagnostics and the reference-mismatch options
//! against the x86_64 Linux oracle: the committed fixtures under `tests/fixtures/m2b` and, with
//! `--include-ignored`, the generated slices of the locked milestone 2b corpus
//! (`oracle/m2b/lanes.sh`).
#![cfg(all(oracle_profile, not(kani)))]

use std::path::PathBuf;

use parity::{Case, Node, Value};
use susie_core::rmath::profile::Host as P;
use susie_test_harness::corpus_slices::{Corpus, select};
use susie_test_harness::fit_golden::{assert_flipped_bit_fails, assert_slices_match, golden_case};
use susie_test_harness::support::ctor_golden::repo_root;

fn slices() -> Vec<String> {
    Corpus::repo().lane("m2b")
}

fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/m2b")
}

fn fixture(case: &str) -> Case {
    golden_case(&fixtures().join(case))
}

/// The slices with a fixture directory. The corpus test below requires all of them.
fn fixture_slices() -> Vec<String> {
    slices()
        .into_iter()
        .filter(|s| fixtures().join(s).is_dir())
        .collect()
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn m2b_fixtures_match_the_oracle() {
    let slices = fixture_slices();
    assert!(!slices.is_empty(), "no fixtures under {:?}", fixtures());
    assert_slices_match::<P>(&fixtures(), &slices);
}

#[test]
#[ignore = "needs the generated m2b slices; run oracle/m2b/lanes.sh"]
fn m2b_corpus_matches_the_oracle() {
    let base: PathBuf = std::env::var_os("SUSIE_M2B_CORPUS")
        .expect("SUSIE_M2B_CORPUS names the directory holding the m2b slices")
        .into();
    let slices = select(
        slices(),
        std::env::var("SUSIE_M2B_SLICES").ok().as_deref(),
        "m2b",
    );
    Corpus::repo().check_generated(&base, &slices);
    assert_slices_match::<P>(&base, &slices);
}

/// `field` is a path into the output, or `""` for the output itself.
fn a_flipped_bit_fails(case: &str, field: &str, at: usize) {
    let path = (!field.is_empty()).then_some(field);
    assert_flipped_bit_fails::<P>(&fixture(case), path, at);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn eigen_gate_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("eigen-gate/mm-ld-mismatch", "values", 3);
    a_flipped_bit_fails("eigen-gate/mm-ld-mismatch", "vectors", 1000);
    a_flipped_bit_fails("eigen-gate/two-by-two", "vectors", 0);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn diagnostics_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("diagnostics/s-fr-mle", "", 0);
    a_flipped_bit_fails("diagnostics/s-fr-pseudomle", "", 0);
    a_flipped_bit_fails("diagnostics/s-rd-partialmle", "", 0);
}

/// Every kriging column, `logLR` included, is compared bit for bit.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn a_flipped_bit_in_any_kriging_column_fails() {
    for (field, at) in [
        ("z", 0),
        ("condmean", 5),
        ("condvar", 9),
        ("z_std_diff", 17),
        ("logLR", 3),
    ] {
        a_flipped_bit_fails("diagnostics/k-mm-allele-flip", field, at);
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn rss_lambda_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("rss-lambda/rd-estimate-resid", "alpha", 7);
    a_flipped_bit_fails("rss-lambda/rd-estimate-resid", "sigma2", 0);
    a_flipped_bit_fails("rss-lambda/fr-l0", "pip", 2);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mismatch_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("mismatch/lm-eb", "alpha", 7);
    a_flipped_bit_fails("mismatch/lm-finite-only", "pip", 2);
    a_flipped_bit_fails("mismatch/sk-finite-true", "mu", 11);
}

/// R tests `susie_rss_lambda`'s `estimate_residual_method` with `identical(x, "MLE")`
/// (`R/susie_constructors.R:1479`), so `"ML"`, which `match.arg` would take for `"MLE"`, is not
/// MLE. Only an attribute-free `"MLE"` is.
#[test]
fn rss_lambda_tests_the_residual_method_as_r_does() {
    let given = |value: Node| {
        let inputs = Node::new(Value::List(parity::List {
            names: Some(vec![Some("estimate_residual_method".into())]),
            items: vec![value],
        }));
        let mut opts = susie_core::rss_lambda::RssLambdaOptions::default();
        opts.read(&mut susie_test_harness::support::ctor_golden::Inputs::new(
            &inputs,
        ))
        .expect("the reader stops on nothing here");
        opts.residual_method_is_mle
    };
    let string = |s: &str| {
        Node::new(Value::Str {
            shape: vec![1],
            values: vec![Some(s.into())],
        })
    };
    assert!(given(string("MLE")));
    assert!(!given(string("ML")));
    assert!(!given(string("MoM")));
    assert!(!given(Node::new(Value::F64 {
        shape: vec![1],
        data: vec![5.0],
    })));
    assert!(!given(Node::new(Value::Null)));
}
