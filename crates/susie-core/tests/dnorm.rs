//! `dnorm` (density and log) and the libm functions the kernels call, against the x86_64 Linux
//! oracle. Bit-exactness needs the oracle's glibc, so these run in the oracle image.
#![cfg(all(oracle_profile, not(kani)))]

use susie_core::rmath::dnorm::dnorm;
use susie_core::rmath::profile::{FusedSite, Host as P, NanPropagation, OracleProfile};
use susie_test_harness::common::{
    self, Case, KernelNode, Report, corpus_cases, fixture_cases, message_strings,
};

fn check(cases: &[Case], what: &str) {
    let mut r = Report::default();
    for c in cases {
        let id = c.case_id.as_str();
        let x = c.inputs.req("x").f64s();
        if id == "libm" {
            let o = &c.output;
            let pos = c.inputs.req("pos").f64s();
            let map = |f: fn(f64) -> f64, v: &[f64]| v.iter().map(|&a| f(a)).collect::<Vec<f64>>();
            r.f64s(id, "exp", &map(f64::exp, x), o.req("exp").f64s());
            r.f64s(id, "log", &map(f64::ln, x), o.req("log").f64s());
            r.f64s(id, "log1p", &map(f64::ln_1p, x), o.req("log1p").f64s());
            r.f64s(id, "log2", &map(f64::log2, x), o.req("log2").f64s());
            r.f64s(id, "sqrt", &map(f64::sqrt, x), o.req("sqrt").f64s());
            r.f64s(id, "log_pos", &map(f64::ln, pos), o.req("log_pos").f64s());
            let ints: Vec<f64> = (1..=4096)
                .map(f64::from)
                .chain((13..=52).map(|k| 2f64.powi(k)))
                .chain((13..=52).map(|k| 2f64.powi(k) + 1.0))
                .chain((13..=52).map(|k| 2f64.powi(k) - 1.0))
                .collect();
            r.f64s(
                id,
                "log2_int",
                &map(f64::log2, &ints),
                o.req("log2_int").f64s(),
            );
            continue;
        }
        let (mean, sd) = (c.inputs.req("mean").f64s(), c.inputs.req("sd").f64s());
        let mut warnings = Vec::new();
        if id == "dnorm-recycled" {
            let (y, w) = dnorm::<P>(x, mean, sd, false);
            warnings.extend(w);
            r.f64s(id, "density", &y, c.output.f64s());
        } else {
            for (field, log) in [("density", false), ("log", true)] {
                let (y, w) = dnorm::<P>(x, mean, sd, log);
                warnings.extend(w);
                r.f64s(id, field, &y, c.output.req(field).f64s());
            }
        }
        let got: Vec<String> = warnings.iter().map(|w| format!("warning: {w}")).collect();
        let want = message_strings(&c.messages);
        r.strings(id, "messages", &got, &want);
    }
    r.finish(what);
}

/// The oracle's profile with the log branch fused, as the arm64 build compiles it.
struct FusedLog;
impl OracleProfile for FusedLog {
    type LongDouble = <P as OracleProfile>::LongDouble;
    const FUSED_SITES: &'static [FusedSite] = &[FusedSite::DnormLog];
    const NAN_PROPAGATION: NanPropagation = <P as OracleProfile>::NAN_PROPAGATION;
}

/// The control: the fused log branch must miss the oracle somewhere, or the fixtures could not
/// tell the two builds apart.
#[test]
fn dnorm_fixtures_separate_unfused_from_fused() {
    let (mut missed, mut total) = (0usize, 0usize);
    for c in fixture_cases("dnorm")
        .iter()
        .filter(|c| c.case_id.starts_with("dnorm-pair"))
    {
        let x = c.inputs.req("x").f64s();
        let (y, _) = dnorm::<FusedLog>(
            x,
            c.inputs.req("mean").f64s(),
            c.inputs.req("sd").f64s(),
            true,
        );
        let want = c.output.req("log").f64s();
        total += want.len();
        missed += y
            .iter()
            .zip(want)
            .filter(|(g, w)| !common::same_f64(**g, **w))
            .count();
    }
    println!("fused log branch misses the oracle on {missed} of {total} values");
    assert!(
        missed > 0,
        "fused and unfused log densities agree on every fixture"
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn dnorm_matches_oracle_fixtures() {
    check(
        &fixture_cases("dnorm"),
        "dnorm and libm, committed fixtures",
    );
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn dnorm_matches_oracle_corpus() {
    check(&corpus_cases("dnorm"), "dnorm and libm, generated corpus");
}
