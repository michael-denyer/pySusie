//! Refinement, greedy L, `model_init`, `susie_auto` and `susie_trendfilter` against the x86_64
//! Linux oracle: the committed fixtures under `tests/fixtures/m2a` and, with `--include-ignored`,
//! the generated slices of the locked milestone 2a corpus (`oracle/m2a/lanes.sh`).
#![cfg(all(oracle_profile, not(kani)))]

use std::path::PathBuf;

use parity::{Case, CompareOptions, Node, Value, compare_cases, load_case};
use susie_core::rmath::blas;
use susie_core::rmath::profile::Host as P;
use susie_test_harness::corpus_slices::Corpus;
use susie_test_harness::fit_golden::{actual_case, check_slice, output_f64};
use susie_test_harness::support::ctor_golden::{f64n, repo_root};

fn slices() -> Vec<String> {
    Corpus::repo().slices("m2a", |_| true)
}

fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/m2a")
}

fn fixture(case: &str) -> Case {
    let dir = fixtures().join(case);
    load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn m2a_fixtures_match_the_oracle() {
    let mut failures = Vec::new();
    for slice in slices() {
        let result = check_slice::<P>(&fixtures(), &slice);
        assert!(result.refused.is_empty(), "{slice}: {:?}", result.refused);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the generated m2a slices; run oracle/m2a/lanes.sh"]
fn m2a_corpus_matches_the_oracle() {
    let base: PathBuf = std::env::var_os("SUSIE_M2A_CORPUS")
        .expect("SUSIE_M2A_CORPUS names the directory holding the m2a slices")
        .into();
    let slices = slices();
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

/// A pass means something only if a one-bit change in one output leaf fails the comparison.
fn a_flipped_bit_fails(case: &str, field: &str, at: usize) {
    let golden = fixture(case);
    let (mut actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{case}: {refused:?}");
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed, "{case}");
    let leaf = output_f64(&mut actual, Some(field));
    leaf[at] = f64::from_bits(leaf[at].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed, "{case}: a flipped bit in {field} passed");
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].path, format!("output/{field}"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn refine_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("refine/decoy-s11-sampled", "alpha", 7);
    // The purity of a sampled credible set, which depends on the order of the draws.
    let golden = fixture("refine/decoy-s11-sampled");
    let (mut actual, _) = actual_case::<P>(&golden);
    let purity = actual
        .output
        .at("sets/purity/min.abs.corr")
        .expect("the fit has sampled sets");
    let Value::F64 { data, .. } = &purity.value else {
        panic!("purity is doubles")
    };
    assert_eq!(data.len(), 2, "two credible sets above n_purity");
    let pip = output_f64(&mut actual, Some("pip"));
    pip[0] = f64::from_bits(pip[0].to_bits() ^ 1);
    assert!(!compare_cases(&golden, &actual, &CompareOptions::default()).passed);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn wrappers_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("wrappers/auto-sim01", "mu", 11);
    a_flipped_bit_fails("wrappers/greedy-sim01-step1", "lbf", 0);
    a_flipped_bit_fails("wrappers/init-from-fit", "sigma2", 0);
    a_flipped_bit_fails("wrappers/coef-value", "mu2", 13);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn trendfilter_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("trendfilter/cp-default", "alpha", 3);
    a_flipped_bit_fails("trendfilter/cp-order2", "Xr", 5);
}

/// The golden case with one more input, as if the R call had named it.
fn with_input(golden: &Case, name: &str, value: Node) -> Case {
    let mut case = golden.clone();
    let Value::List(inputs) = &mut case.inputs.value else {
        panic!("the inputs are a list")
    };
    inputs
        .names
        .as_mut()
        .expect("the inputs are named")
        .push(Some(name.to_string()));
    inputs.items.push(value);
    case
}

/// The port's run of `case` compared with `golden`'s output, messages and trace.
fn matches_golden(golden: &Case, case: &Case) -> bool {
    let (mut actual, refused) = actual_case::<P>(case);
    assert!(refused.is_none(), "{refused:?}");
    actual.inputs = golden.inputs.clone();
    compare_cases(golden, &actual, &CompareOptions::default()).passed
}

/// susieR's claim (`tests/testthat/test_l_greedy.R`): `L_greedy = NULL` is the fixed-L fit, bit
/// for bit. The locked case is R's fixed-L fit; the port's run without `L_greedy` must equal it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn greedy_null_is_bit_identical_to_fixed_l() {
    let dir = repo_root().join("tests/fixtures/ibss/ind-priors/sim01-optim");
    let golden = load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    assert!(golden.inputs.get("L_greedy").is_none());
    assert!(matches_golden(&golden, &golden));
}

/// One greedy round at `L_greedy = L` is the fixed-L fit as well: it runs the same IBSS, reports
/// "L_max reached" and adds no message.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn greedy_at_l_is_bit_identical_to_fixed_l() {
    let dir = repo_root().join("tests/fixtures/ibss/ind-priors/sim01-optim");
    let golden = load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let stepped = with_input(&golden, "L_greedy", f64n(10.0));
    assert!(matches_golden(&golden, &stepped));
    // A smaller step grows L in rounds and must not reproduce the fixed-L fit's bits.
    let grown = with_input(&golden, "L_greedy", f64n(1.0));
    assert!(!matches_golden(&golden, &grown));
}

/// The candidates' IBSS loops run on worker threads when the thread budget allows. One thread
/// runs them one after another; both must give the oracle's bits, sampled purity included.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn refine_parallel_candidates_match_serial() {
    for case in [
        "refine/decoy-s11-sampled",
        "refine/decoy-s14-null-weight",
        "refine/fc-vignette",
    ] {
        let golden = fixture(case);
        let options = CompareOptions::default();
        let (serial, _) = blas::with_thread_budget(1, || actual_case::<P>(&golden));
        let (parallel, _) = blas::with_thread_budget(4, || actual_case::<P>(&golden));
        assert!(compare_cases(&golden, &serial, &options).passed, "{case}");
        assert!(compare_cases(&golden, &parallel, &options).passed, "{case}");
        assert!(compare_cases(&serial, &parallel, &options).passed, "{case}");
    }
}
