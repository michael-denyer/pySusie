//! `rowSums`, `rowMeans`, `var`, `sd`, `scale` and `matrixStats::colSds` against the x86_64
//! Linux oracle.
#![cfg(all(oracle_profile, not(kani)))]

use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::reduce;
use susie_test_harness::common::{
    Case, KernelNode, Node, Report, corpus_cases, fixture_cases, mat,
};

fn check_scaled(r: &mut Report, id: &str, field: &str, got: &reduce::Scaled, want: &Node) {
    r.f64s(
        id,
        &format!("{field}.x"),
        got.x.data(),
        want.req("x").f64s(),
    );
    for (part, value) in [("center", &got.center), ("scale", &got.scale)] {
        match (value, want.req(part)) {
            (None, w) if w.is_null() => {}
            (Some(v), w) if !w.is_null() => r.f64s(id, &format!("{field}.{part}"), v, w.f64s()),
            _ => r.fail(format!(
                "{id} {field}.{part}: presence differs from the oracle"
            )),
        }
    }
}

fn check(cases: &[Case], what: &str) {
    let mut r = Report::default();
    for c in cases {
        let (n, p, x) = mat(c.inputs.req("X"));
        let xm = MatRef::new(n, p, x).unwrap();
        let o = &c.output;
        let id = c.case_id.as_str();
        r.f64s(
            id,
            "rowSums",
            &reduce::row_sums::<P>(xm, false),
            o.req("rowSums").f64s(),
        );
        r.f64s(
            id,
            "rowSums_narm",
            &reduce::row_sums::<P>(xm, true),
            o.req("rowSums_narm").f64s(),
        );
        r.f64s(
            id,
            "rowMeans",
            &reduce::row_means::<P>(xm, false),
            o.req("rowMeans").f64s(),
        );
        r.f64s(
            id,
            "rowMeans_narm",
            &reduce::row_means::<P>(xm, true),
            o.req("rowMeans_narm").f64s(),
        );
        r.f64s(
            id,
            "var",
            &[reduce::var::<P>(x, false)],
            o.req("var").f64s(),
        );
        r.f64s(
            id,
            "var_narm",
            &[reduce::var::<P>(x, true)],
            o.req("var_narm").f64s(),
        );
        r.f64s(id, "sd", &[reduce::sd::<P>(x, false)], o.req("sd").f64s());
        r.f64s(
            id,
            "sd_narm",
            &[reduce::sd::<P>(x, true)],
            o.req("sd_narm").f64s(),
        );
        check_scaled(
            &mut r,
            id,
            "scale_tt",
            &reduce::scale::<P>(xm, true, true),
            o.req("scale_tt"),
        );
        check_scaled(
            &mut r,
            id,
            "scale_tf",
            &reduce::scale::<P>(xm, true, false),
            o.req("scale_tf"),
        );
        check_scaled(
            &mut r,
            id,
            "scale_ft",
            &reduce::scale::<P>(xm, false, true),
            o.req("scale_ft"),
        );
        r.f64s(
            id,
            "colSds",
            &reduce::col_sds(xm, false),
            o.req("colSds").f64s(),
        );
        r.f64s(
            id,
            "colSds_narm",
            &reduce::col_sds(xm, true),
            o.req("colSds_narm").f64s(),
        );
    }
    r.finish(what);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn reductions_match_oracle_fixtures() {
    check(&fixture_cases("reduce"), "reductions, committed fixtures");
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn reductions_match_oracle_corpus() {
    check(&corpus_cases("reduce"), "reductions, generated corpus");
}
