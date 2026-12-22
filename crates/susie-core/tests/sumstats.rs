//! `susie_ss()` and `susie_rss()` against the x86_64 Linux oracle: the committed fixtures under
//! `tests/fixtures/sumstats` and, with `--include-ignored`, the seven generated `ss-*` and
//! `rss-*` slices of the locked milestone 1 corpus (`oracle/sumstats/lanes.sh`). Each fit, its
//! messages and, where the oracle traced the case, the state after every effect update are
//! compared with `parity`; a case whose recorded output is an R error must stop with the same
//! message.
#![cfg(all(oracle_profile, not(kani)))]

use std::path::PathBuf;

use parity::{Case, CompareOptions, Value, bisect, compare_cases, load_case};
use susie_core::fit::{FitContext, FittedField, Passes, susie_rss};
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::rng::MersenneTwister;
use susie_test_harness::corpus_slices::Corpus;
use susie_test_harness::fit_golden::{actual_case, check_slice, output_f64};
use susie_test_harness::support::ctor_golden::{Inputs, repo_root, rss_inputs};

/// The `ss-*`, `rss-*` and `ser` slices of the locked milestone 1 corpus.
fn slices() -> Vec<String> {
    Corpus::repo().slices("m1", |name| {
        name.starts_with("ss-") || name.starts_with("rss-") || name == "ser"
    })
}

/// The slices with committed fixtures. The `sumstats-*` ones come from `oracle/sumstats/gen.sh`
/// and cover what no locked case does: `maf`, `track_fit`, traced fits, and a factor matrix `X`
/// small enough to commit, low-rank or tall, named or not. The others are case directories of
/// the locked corpus.
const FIXTURE_SLICES: [&str; 7] = [
    "sumstats-fit",
    "sumstats-track",
    "sumstats-maf",
    "sumstats-lowrank",
    "ss-options",
    "rss-options",
    "rss-errors",
];

fn fixtures() -> PathBuf {
    repo_root().join("tests/fixtures/sumstats")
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
fn sumstats_fixtures_match_the_oracle() {
    let mut failures = Vec::new();
    let mut trace_records = 0;
    for slice in FIXTURE_SLICES {
        let result = check_slice::<P>(&fixtures(), slice);
        assert!(result.refused.is_empty(), "{slice}: {:?}", result.refused);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
        trace_records += result.trace_records;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(trace_records > 0, "no fixture is traced");
}

/// A one-bit change in one output leaf must fail the comparison, so a pass means something: for
/// `susie_ss`, for `susie_rss` with `R` and for `susie_rss` with the factor matrix.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn sumstats_a_flipped_output_bit_fails() {
    for (case, field) in [
        ("sumstats-fit/ss-default", "alpha"),
        ("sumstats-fit/rss-z-n", "XtXr"),
        ("sumstats-lowrank/x30-n", "mu"),
    ] {
        let golden = fixture(case);
        let (mut actual, _) = actual_case::<P>(&golden);
        let options = CompareOptions::default();
        assert!(compare_cases(&golden, &actual, &options).passed, "{case}");
        let values = output_f64(&mut actual, Some(field));
        values[7] = f64::from_bits(values[7].to_bits() ^ 1);
        let report = compare_cases(&golden, &actual, &options);
        assert!(!report.passed, "{case}");
        assert_eq!(report.mismatches.len(), 1, "{case}");
        assert_eq!(report.mismatches[0].path, format!("output/{field}"));
    }
}

/// A one-bit change in one trace record of a sufficient-statistics fit is found at that record.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn sumstats_a_flipped_trace_record_is_found() {
    let golden = fixture("sumstats-fit/ss-default");
    assert!(!golden.trace.is_empty());
    let (mut actual, _) = actual_case::<P>(&golden);
    let options = CompareOptions::default();
    assert!(bisect(&golden, &actual, &options).is_none());
    let record = 5;
    let Value::List(fields) = &mut actual.trace[record].fields.value else {
        panic!("trace fields are a list")
    };
    let Value::F64 { data, .. } = &mut fields.items[1].value else {
        panic!("mu is doubles")
    };
    data[0] = f64::from_bits(data[0].to_bits() ^ 1);
    let divergence = bisect(&golden, &actual, &options).expect("a diverging record");
    assert_eq!(divergence.record, record);
}

/// With `R` and the default start, the fit computes one product for the initialization and, per
/// iteration, one for each effect and one for `get_ER2`. R computes as many again: each effect's
/// product for its residual, and `compute_BR`.
#[test]
fn sumstats_products_with_r_are_halved() {
    for case in ["sumstats-fit/rss-z-n", "sumstats-lowrank/x30-n"] {
        let golden = fixture(case);
        let mut inp = Inputs::new(&golden.inputs);
        let (input, opts) = rss_inputs(&mut inp);
        let opts = opts.expect("options R accepted");
        inp.done();
        let mut rng = MersenneTwister::set_seed(golden.seed.expect("a seed") as i32);
        let mut passes = Passes::default();
        let fit = susie_rss::<P>(
            input,
            &opts,
            &mut FitContext {
                rng: &mut rng,
                log: &mut Vec::new(),
                trace: None,
                passes: Some(&mut passes),
            },
        )
        .unwrap_or_else(|e| panic!("{case}: {e}"));
        assert!(matches!(fit.fitted_field, FittedField::XtXr(_)));
        let per_iteration = fit.alpha.nrow() + 1;
        let iterations = fit.niter as usize;
        assert_eq!(passes.computed, 1 + iterations * per_iteration, "{case}");
        assert_eq!(passes.reused, iterations * per_iteration, "{case}");
    }
}

/// `fit_golden` must decode `susie_ser` inputs where R passes `n` as `Value::I32` (as in
/// `oracle/cases/ser/ser.json` and `oracle/fuzz/gen_fuzz.R`), and must not run `susie()`'s
/// `match_args()` (which includes `"EM"`) before `SerOptions::read`.
#[test]
fn ser_fit_golden_handles_integer_n_and_invalid_prior_method() {
    use parity::{List, Node};

    let make_case = |items: Vec<(&str, Node)>| Case {
        case_id: "ser-smoke".to_owned(),
        call: "susie_ser(z = z, n = n)".to_owned(),
        seed: Some(1),
        oracle: serde_json::json!({}),
        inputs: Node::new(Value::List(List {
            names: Some(items.iter().map(|(k, _)| Some((*k).to_owned())).collect()),
            items: items.into_iter().map(|(_, v)| v).collect(),
        })),
        output: Node::new(Value::Null),
        messages: Vec::new(),
        trace: Vec::new(),
    };

    let ok_case = make_case(vec![
        (
            "z",
            Node::new(Value::F64 {
                shape: vec![4],
                data: vec![0.1, -0.2, 6.0, 0.3],
            }),
        ),
        (
            "n",
            Node::new(Value::I32 {
                shape: vec![1],
                data: vec![500],
            }),
        ),
        ("null_weight", Node::new(Value::Null)),
    ]);
    let (actual, refused) = actual_case::<P>(&ok_case);
    assert!(refused.is_none(), "{refused:?}");
    let Value::List(fields) = &actual.output.value else {
        panic!("expected list fit, got {:?}", actual.output.value.kind());
    };
    assert!(
        fields
            .names
            .as_ref()
            .unwrap()
            .iter()
            .any(|n| n.as_deref() == Some("pve_adjustment"))
    );

    let bad_method_case = make_case(vec![
        (
            "z",
            Node::new(Value::F64 {
                shape: vec![2],
                data: vec![0.1, 6.0],
            }),
        ),
        (
            "estimate_prior_method",
            Node::new(Value::Str {
                shape: vec![1],
                values: vec![Some("bad".to_owned())],
            }),
        ),
    ]);
    let (actual, refused) = actual_case::<P>(&bad_method_case);
    assert!(refused.is_none(), "{refused:?}");
    let Value::Str { values, .. } = &actual.output.get("message").expect("message field").value
    else {
        panic!("expected error message string");
    };
    let msg = values[0].as_deref().unwrap();
    assert_eq!(msg, "'arg' should be one of “optim”, “simple”");
}

#[test]
#[ignore = "needs the generated ss-* and rss-* slices; run oracle/sumstats/lanes.sh"]
fn sumstats_corpus_matches_the_oracle() {
    let base: PathBuf = std::env::var_os("SUSIE_SUMSTATS_CORPUS")
        .expect("SUSIE_SUMSTATS_CORPUS names the directory holding the ss-* and rss-* slices")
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
                .map(|f| format!("{slice}/refused {f}")),
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
