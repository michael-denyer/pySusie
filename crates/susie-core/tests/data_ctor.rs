//! The three constructors against the x86_64 Linux oracle: every committed `ctor-*` fixture
//! (`oracle/constructors/gen.sh fixtures`) and, with `--include-ignored`, the generated corpus
//! (`oracle/constructors/gen.sh full`), compared field by field with `parity`.
#![cfg(all(oracle_profile, not(kani)))]

use std::path::Path;

use parity::{CompareOptions, compare_cases, load_case};
use susie_core::rmath::profile::Host as P;
use susie_test_harness::support::ctor_golden::{Entry, actual_case, case_dirs, repo_root};

fn check_slice(base: &Path, slice: &str) {
    let dirs = case_dirs(&base.join(slice));
    assert!(
        !dirs.is_empty(),
        "{slice} under {} holds no cases",
        base.display()
    );
    let entry = Entry::of_slice(slice);
    let mut failures = Vec::new();
    for dir in &dirs {
        let golden = load_case(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let (actual, refused) = actual_case::<P>(entry, &golden);
        let report = compare_cases(&golden, &actual, &CompareOptions::default());
        if let Some(e) = refused {
            failures.push(format!("{}: refused: {e}", golden.case_id));
        } else if !report.passed {
            let first = report
                .mismatches
                .first()
                .map(|m| format!("{} {:?}: {:?}", m.path, m.index, m.detail))
                .unwrap_or_default();
            failures.push(format!(
                "{}: {} fields differ, first {first}",
                golden.case_id,
                report.fields.len()
            ));
        }
    }
    println!(
        "{slice}: {} cases, {} pass, {} fail",
        dirs.len(),
        dirs.len() - failures.len(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn fixtures() -> std::path::PathBuf {
    repo_root().join("tests/fixtures/constructors")
}

fn corpus() -> std::path::PathBuf {
    std::env::var_os("SUSIE_CTOR_CORPUS")
        .map(Into::into)
        .unwrap_or_else(|| repo_root().join("corpus/constructors"))
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn data_ctor_individual_fixtures_match_the_oracle() {
    check_slice(&fixtures(), "ctor-individual");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn data_ctor_ss_fixtures_match_the_oracle() {
    check_slice(&fixtures(), "ctor-ss");
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn data_ctor_rss_fixtures_match_the_oracle() {
    check_slice(&fixtures(), "ctor-rss");
}

#[test]
#[ignore = "needs corpus/constructors from oracle/constructors/gen.sh full"]
fn data_ctor_corpus_matches_the_oracle() {
    for slice in ["ctor-individual", "ctor-ss", "ctor-rss", "ctor-perf"] {
        check_slice(&corpus(), slice);
    }
}

/// The m1 corpus (`oracle/gen_corpus.R`) records `init_only = TRUE` among the inputs of its
/// `susie` and `susie_rss` cases. It leaves the constructed objects unchanged.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn data_ctor_init_only_true_is_accepted() {
    for (entry, case) in [
        (Entry::Individual, "ctor-individual/ind-sim-default"),
        (Entry::Rss, "ctor-rss/rss-sc-z-n"),
    ] {
        let mut golden = load_case(&fixtures().join(case)).unwrap();
        let parity::Value::List(inputs) = &mut golden.inputs.value else {
            panic!("inputs is a list")
        };
        inputs.items.push(parity::Node::new(parity::Value::Lgl {
            shape: vec![1],
            data: vec![1],
        }));
        inputs
            .names
            .as_mut()
            .unwrap()
            .push(Some("init_only".into()));
        let (actual, refused) = actual_case::<P>(entry, &golden);
        assert!(refused.is_none(), "{case}");
        assert!(
            compare_cases(&golden, &actual, &CompareOptions::default()).passed,
            "{case}"
        );
    }
}

/// A one-bit change in the port's output must fail the comparison, so a pass means something.
#[test]
fn data_ctor_a_flipped_bit_fails() {
    let dir = fixtures().join("ctor-ss/ss-sim-default");
    let golden = load_case(&dir).unwrap();
    let (mut actual, _) = actual_case::<P>(Entry::Ss, &golden);
    assert!(compare_cases(&golden, &actual, &CompareOptions::default()).passed);
    let parity::Value::List(out) = &mut actual.output.value else {
        panic!("output is a list")
    };
    let parity::Value::List(data) = &mut out.items[0].value else {
        panic!("data is a list")
    };
    let parity::Value::F64 { data: xtx, .. } = &mut data.items[0].value else {
        panic!("XtX is doubles")
    };
    xtx[1] = f64::from_bits(xtx[1].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!report.passed);
    assert_eq!(report.mismatches.len(), 1);
}
