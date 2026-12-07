//! The 80-bit `LDOUBLE` reductions (`sum`, `mean`, `colSums`, `colMeans`, `cumsum`, `prod`)
//! against the x86_64 Linux oracle.
#![cfg(all(target_arch = "x86_64", target_os = "linux", not(kani)))]

use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::{Binary64, LongDouble, X86_64Linux as P};
use susie_core::rmath::reduce;
use susie_core::rmath::x87::F80;
use susie_test_harness::common::{
    self, Case, KernelNode, Report, corpus_cases, fixture_cases, mat,
};

fn check(cases: &[Case], what: &str) {
    let mut r = Report::default();
    for c in cases {
        let (n, p, x) = mat(c.inputs.req("X"));
        let xm = MatRef::new(n, p, x).unwrap();
        let pv = c.inputs.req("pv").f64s();
        let o = &c.output;
        let id = c.case_id.as_str();
        r.f64s(
            id,
            "sum",
            &[reduce::sum::<P>(x, false)],
            o.req("sum").f64s(),
        );
        r.f64s(
            id,
            "sum_narm",
            &[reduce::sum::<P>(x, true)],
            o.req("sum_narm").f64s(),
        );
        r.f64s(
            id,
            "mean",
            &[reduce::mean::<P>(x, false)],
            o.req("mean").f64s(),
        );
        r.f64s(
            id,
            "mean_narm",
            &[reduce::mean::<P>(x, true)],
            o.req("mean_narm").f64s(),
        );
        r.f64s(
            id,
            "prod",
            &[reduce::prod::<P>(x, false)],
            o.req("prod").f64s(),
        );
        r.f64s(
            id,
            "prod_pv",
            &[reduce::prod::<P>(pv, false)],
            o.req("prod_pv").f64s(),
        );
        r.f64s(
            id,
            "prod_narm",
            &[reduce::prod::<P>(x, true)],
            o.req("prod_narm").f64s(),
        );
        r.f64s(
            id,
            "cumsum",
            &reduce::cumsum::<P>(x),
            o.req("cumsum").f64s(),
        );
        r.f64s(
            id,
            "cumsum_pv",
            &reduce::cumsum::<P>(pv),
            o.req("cumsum_pv").f64s(),
        );
        r.f64s(
            id,
            "colSums",
            &reduce::col_sums::<P>(xm, false),
            o.req("colSums").f64s(),
        );
        r.f64s(
            id,
            "colSums_narm",
            &reduce::col_sums::<P>(xm, true),
            o.req("colSums_narm").f64s(),
        );
        r.f64s(
            id,
            "colMeans",
            &reduce::col_means::<P>(xm, false),
            o.req("colMeans").f64s(),
        );
        r.f64s(
            id,
            "colMeans_narm",
            &reduce::col_means::<P>(xm, true),
            o.req("colMeans_narm").f64s(),
        );
    }
    r.finish(what);
}

#[test]
fn x87_reductions_match_oracle_fixtures() {
    check(
        &fixture_cases("reduce"),
        "x87 reductions, committed fixtures",
    );
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn x87_reductions_match_oracle_corpus() {
    check(&corpus_cases("reduce"), "x87 reductions, generated corpus");
}

/// The control for the tests above: the same kernels with binary64 accumulators must miss the
/// oracle somewhere in each field, or the fixtures could not tell the two precisions apart.
#[test]
fn x87_fixtures_separate_80_bit_from_binary64() {
    let cases = fixture_cases("reduce");
    let mut missed = std::collections::BTreeMap::<&str, usize>::new();
    for c in &cases {
        let (n, p, x) = mat(c.inputs.req("X"));
        let xm = MatRef::new(n, p, x).unwrap();
        let o = &c.output;
        let fields: [(&str, Vec<f64>); 6] = [
            ("sum", vec![reduce::sum::<Binary64>(x, false)]),
            ("mean", vec![reduce::mean::<Binary64>(x, false)]),
            (
                "prod_pv",
                vec![reduce::prod::<Binary64>(c.inputs.req("pv").f64s(), false)],
            ),
            ("cumsum", reduce::cumsum::<Binary64>(x)),
            ("colSums", reduce::col_sums::<Binary64>(xm, false)),
            ("colMeans", reduce::col_means::<Binary64>(xm, false)),
        ];
        for (field, got) in fields {
            let bad = got
                .iter()
                .zip(o.req(field).f64s())
                .filter(|(g, w)| !common::same_f64(**g, **w))
                .count();
            *missed.entry(field).or_default() += bad;
        }
    }
    println!("binary64 accumulators miss the oracle on {missed:?}");
    for (field, bad) in &missed {
        assert!(
            *bad > 0,
            "{field}: binary64 matched every fixture, so the fixtures do not test 80-bit"
        );
    }
}

/// Checks that the x87 unit runs at 64-bit significand precision: `1 + 1e-17`
/// survives in long double, so subtracting 1 leaves about 1e-17 rather than 0.
#[test]
fn x87_precision_is_extended() {
    let r = F80::from_f64(1.0).add_f64(1e-17).sub_f64(1.0).to_f64();
    assert!((r - 1e-17).abs() < 1e-19, "got {r:e}");
}

/// The x87 operations assume the control word Linux starts processes with: 64-bit significand,
/// round to nearest, every exception masked. A host that lowered the precision would change
/// sums without an error, so this pins it where the tests run.
#[test]
fn x87_control_word_is_the_linux_default() {
    assert_eq!(susie_core::rmath::x87::control_word(), 0x037f);
}
