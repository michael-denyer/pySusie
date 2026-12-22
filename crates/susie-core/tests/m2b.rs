//! The eigen gate, RSS-lambda, the summary-data diagnostics and the reference-mismatch options
//! against the x86_64 Linux oracle: the committed fixtures under `tests/fixtures/m2b` and, with
//! `--include-ignored`, the generated slices of the locked milestone 2b corpus
//! (`oracle/m2b/lanes.sh`).
#![cfg(all(oracle_profile, not(kani)))]

use std::path::PathBuf;

use parity::{Case, CompareOptions, Node, Value, compare_cases, load_case};
use susie_core::rmath::profile::Host as P;
use susie_test_harness::corpus_slices::{Corpus, select};
use susie_test_harness::fit_golden::{actual_case, check_slice};
use susie_test_harness::support::ctor_golden::repo_root;

fn slices() -> Vec<String> {
    Corpus::repo().slices("m2b", |_| true)
}

fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/m2b")
}

fn fixture(case: &str) -> Case {
    let dir = fixtures().join(case);
    load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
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
    let mut failures = Vec::new();
    for slice in slices {
        let result = check_slice::<P>(&fixtures(), &slice);
        assert!(result.refused.is_empty(), "{slice}: {:?}", result.refused);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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
    let mut failures = Vec::new();
    for slice in slices {
        let result = check_slice::<P>(&base, &slice);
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

/// The doubles of the output leaf at `path`, such as `values` or `pip`.
fn output_f64<'c>(case: &'c mut Case, path: &str) -> &'c mut Vec<f64> {
    susie_test_harness::fit_golden::output_f64(case, (!path.is_empty()).then_some(path))
}

/// A pass means something only if a one-bit change in one output leaf fails the comparison.
fn a_flipped_bit_fails(case: &str, field: &str, at: usize) {
    let golden = fixture(case);
    let (mut actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{case}: {refused:?}");
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed, "{case}");
    let leaf = output_f64(&mut actual, field);
    leaf[at] = f64::from_bits(leaf[at].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed, "{case}: a flipped bit in {field} passed");
    assert_eq!(report.mismatches.len(), 1);
    let path = if field.is_empty() {
        "output".to_owned()
    } else {
        format!("output/{field}")
    };
    assert_eq!(report.mismatches[0].path, path);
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
