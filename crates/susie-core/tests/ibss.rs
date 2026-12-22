//! `susie()` on individual data against the x86_64 Linux oracle: the committed fixtures under
//! `tests/fixtures/ibss` and, with `--include-ignored`, the generated `ind-*` slices of the
//! locked milestone 1 corpus (`oracle/ibss/lanes.sh`). Each fit, its messages and, where
//! the oracle traced the case, the state after every effect update are compared with `parity`.
#![cfg(all(oracle_profile, not(kani)))]

use std::path::PathBuf;

use parity::{Case, CompareOptions, Value, bisect, compare_cases, load_case};
use susie_core::rmath::profile::Host as P;
use susie_test_harness::corpus_slices::Corpus;
use susie_test_harness::fit_golden::{actual_case, check_slice, output_f64};
use susie_test_harness::support::ctor_golden::repo_root;

/// The `ind-*` slices of the locked milestone 1 corpus.
fn slices() -> Vec<String> {
    Corpus::repo().slices("m1", |name| name.starts_with("ind-"))
}

/// The slices with committed fixtures. The `ind-*` ones are case directories of the locked
/// corpus; every `ind-datasets` case holds an `X` above the repository's 1 MiB file limit, so it
/// has none. The `ibss-*` ones come from `oracle/ibss/gen.sh` and cover what no locked case does:
/// `track_fit`, named inputs, the convergence messages, and `L` and `max_iter` values R rejects.
const FIXTURE_SLICES: [&str; 8] = [
    "ind-priors",
    "ind-options",
    "ind-trace",
    "ind-edge",
    "ibss-names",
    "ibss-messages",
    "ibss-track",
    "ibss-invalid",
];

/// Cases the port refuses because they need a later PR, by slice and case, with the option.
const REFUSED: [(&str, &str, &str); 0] = [];

fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/ibss")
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
fn ibss_fixtures_match_the_oracle() {
    let mut failures = Vec::new();
    for slice in FIXTURE_SLICES {
        let result = check_slice::<P>(&fixtures(), slice);
        assert!(result.refused.is_empty(), "{slice}: {:?}", result.refused);
        failures.extend(result.failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs the generated ind-* slices; run oracle/ibss/lanes.sh"]
fn ibss_corpus_matches_the_oracle() {
    let base: PathBuf = std::env::var_os("SUSIE_IND_CORPUS")
        .expect("SUSIE_IND_CORPUS names the directory holding the ind-* slices")
        .into();
    let slices = slices();
    Corpus::repo().check_generated(&base, &slices);
    let mut failures = Vec::new();
    let mut refused = Vec::new();
    for slice in slices {
        let result = check_slice::<P>(&base, &slice);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
        refused.extend(result.refused.iter().map(|f| format!("{slice}/{f}")));
    }
    let expected: Vec<String> = REFUSED
        .iter()
        .map(|(slice, case, option)| format!("{slice}/{case}: {option}"))
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(refused, expected, "the refused cases changed");
}

/// A one-bit change in one output leaf must fail the comparison, so a pass means something.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ibss_a_flipped_output_bit_fails() {
    let golden = fixture("ind-priors/sim01-optim");
    let (mut actual, _) = actual_case::<P>(&golden);
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed);
    let alpha = output_f64(&mut actual, Some("alpha"));
    alpha[7] = f64::from_bits(alpha[7].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed);
    assert_eq!(report.mismatches.len(), 1);
    assert_eq!(report.mismatches[0].path, "output/alpha");
}

/// The trace is compared: a run without one fails a traced case, and a one-bit change in one
/// record is found at that record.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ibss_a_missing_or_flipped_trace_fails() {
    let golden = fixture("ind-trace/sim01-L3");
    assert!(!golden.trace.is_empty());
    let (actual, _) = actual_case::<P>(&golden);
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed);
    assert!(bisect(&golden, &actual, &options).is_none());

    let mut untraced = actual.clone();
    untraced.trace.clear();
    assert!(!compare_cases(&golden, &untraced, &options).passed);

    let mut flipped = actual;
    let record = 4;
    let Value::List(fields) = &mut flipped.trace[record].fields.value else {
        panic!("trace fields are a list")
    };
    let Value::F64 { data, .. } = &mut fields.items[1].value else {
        panic!("mu is doubles")
    };
    data[0] = f64::from_bits(data[0].to_bits() ^ 1);
    assert!(!compare_cases(&golden, &flipped, &options).passed);
    let divergence = bisect(&golden, &flipped, &options).expect("a diverging record");
    assert_eq!(divergence.record, record);
}

/// A `max_iter` in (-2, 0) is refused as `Invalid` before either loop starts, on the plain and
/// the SuSiE-inf path alike, where susieR stops with "argument must be coercible to
/// non-negative integer" (`docs/susier-divergences.md`). At or below -2 the port
/// stops where susieR's `rep()` does (`oracle/probes/negative-max-iter.R`).
#[test]
fn a_negative_max_iter_stops_or_is_invalid_on_the_plain_and_inf_paths() {
    use susie_core::data::params::Unmappable;
    use susie_core::data::{Error, IndividualOptions, Matrix, Vector};
    use susie_core::fit::{FitContext, susie};
    use susie_core::rmath::rng::MersenneTwister;

    let (n, p) = (50, 10);
    // Any well-posed design will do: the refusal comes before the first update.
    let x: Vec<f64> = (0..n * p)
        .map(|k| ((k * 37 + 11) % 101) as f64 / 101.0 - 0.5)
        .collect();
    let y: Vec<f64> = (0..n).map(|i| x[i] + 0.1 * x[n + i]).collect();
    for unmappable in [Unmappable::None, Unmappable::Inf] {
        for max_iter in [-0.5, -1.0, -1.0000001, -1.5, -1.9, -2.0, -2.5] {
            let mut opts = IndividualOptions::default();
            opts.common.l = Some(2.0);
            opts.common.max_iter = Some(max_iter);
            opts.common.unmappable_effects = unmappable;
            let mut rng = MersenneTwister::set_seed(1);
            let mut log = Vec::new();
            let mut ctx = FitContext {
                rng: &mut rng,
                log: &mut log,
                trace: None,
                passes: None,
            };
            let xm = Matrix::new(n, p, x.as_slice(), None).expect("a valid X");
            let refused = susie::<P>(xm, Vector::new(y.as_slice()), &opts, &mut ctx).err();
            let want = if max_iter > -2.0 {
                Error::Invalid(format!("max_iter must not be negative, got {max_iter}"))
            } else {
                Error::Stop("invalid 'times' argument".to_owned())
            };
            assert_eq!(refused, Some(want), "{unmappable:?}, {max_iter}");
            let warned = log.iter().any(|m| m.text.contains("did not converge"));
            assert!(!warned, "{unmappable:?}: {log:?}");
        }
    }
}
