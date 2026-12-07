//! Milestone 3 tests for SuSiE-inf, reference panels, outcome configuration, sparse X, and SuSiE-ash.

use parity::{CompareOptions, Node, Value, compare_cases};
use susie_core::rmath::profile::Host as P;

use crate::{
    a_flipped_bit_fails, check, doubles_of, fixture, fixtures, oracle_error, output_f64,
    output_leaf, refused_after, refused_option, set_arg, without_arg,
};
use susie_test_harness::fit_golden::{Entry, actual_case};
use susie_test_harness::support::ctor_golden::{f64n, f64s, strings};

/// The gate of PR9i: R's `chol(pivot = TRUE)`, `solve` and `matrixStats::logSumExp`, with R's
/// warning and stops.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn inf_kernels_match_the_fixture() {
    check(&fixtures(), Some("chol-pivot,solve,logsumexp"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn inf_kernels_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("chol-pivot/xtx-65x100", None, 6400);
    a_flipped_bit_fails("chol-pivot/dup-cols", None, 0);
    a_flipped_bit_fails("solve/mom-shape", None, 1);
    a_flipped_bit_fails("solve/mat-b", None, 5);
    a_flipped_bit_fails("logsumexp/near-max-5000", None, 0);
    a_flipped_bit_fails("logsumexp/objective-1", None, 0);
}

/// The gate of PR9j: R's `chol`, `chol2inv` and `backsolve` on both sides of LAPACK's block size,
/// `cov2cor` and susieR's `safe_cov2cor`, with R's warnings and stops.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn panel_kernels_match_the_fixture() {
    check(&fixtures(), Some("potrf,cov2cor"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn panel_kernels_a_flipped_output_bit_fails() {
    // The last entry of a factor of order 129 lies in the partial block after 128.
    a_flipped_bit_fails("potrf/chol-pd-129", None, 129 * 129 - 1);
    a_flipped_bit_fails("potrf/chol2inv-pd-129", None, 100);
    a_flipped_bit_fails("potrf/backsolve-t-vec-129", None, 128);
    a_flipped_bit_fails("potrf/backsolve-lower-mat-5", None, 34);
    a_flipped_bit_fails("cov2cor/cov-129", None, 5);
    a_flipped_bit_fails("cov2cor/safe-std-panel-short", None, 130);
}

/// PR9j: `susie_rss` with a list of R panels or X panels, the joint fit of the panels, and the
/// stops susieR raises on a list.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn panels_match_the_fixture() {
    check(
        &fixtures(),
        Some(
            "panels,panels-options,panels-x,panels-mismatch,panels-one,panels-stage1,panels-errors",
        ),
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn panels_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("panels/sim-default", Some("omega_weights"), 0);
    a_flipped_bit_fails("panels/sim-default", Some("single_panel_fits/1/alpha"), 7);
    a_flipped_bit_fails("panels/k3-default", Some("omega_weights"), 2);
    a_flipped_bit_fails("panels-x/x-short-default", Some("omega_weights"), 1);
    a_flipped_bit_fails("panels-mismatch/r-eb", Some("lambda_bias"), 0);
    a_flipped_bit_fails("panels-one/r1-default", Some("zbar"), 11);
    a_flipped_bit_fails("panels-one/xs1-default", Some("diag_postb2"), 3);
    a_flipped_bit_fails("panels-stage1/x-gate", Some("omega"), 0);
    a_flipped_bit_fails("panels-stage1/k3", Some("Z"), 5);
}

/// SuSiE-inf on `susie`, `susie_ss` and `susie_rss`, and the getters on its fits.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn inf_matches_the_fixture() {
    check(&fixtures(), Some("inf,inf-ss,inf-getters,inf-mismatch"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn inf_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("inf/block-default", Some("theta"), 40);
    a_flipped_bit_fails("inf/block-default", Some("tau2"), 0);
    a_flipped_bit_fails("inf/block-default", Some("omega_var"), 3);
    a_flipped_bit_fails("inf/block-default", Some("XtOmegay"), 7);
    a_flipped_bit_fails("inf/opt-slot-bb", Some("theta"), 11);
    a_flipped_bit_fails("inf/wide-default", Some("alpha"), 7);
    a_flipped_bit_fails("inf/opt-em", Some("elbo"), 0);
    a_flipped_bit_fails("inf-ss/wide-dpstrf", Some("theta"), 9);
    a_flipped_bit_fails("inf-ss/rss-block", Some("sigma2"), 0);
    a_flipped_bit_fails("inf-getters/coef-block", None, 30);
}

/// The SuSiE-inf combinations on which susieR fails by accident, each refused with its cause
/// (`oracle/probes/inf-combinations.R`).
#[test]
fn inf_refusals_name_the_cause() {
    let nig = || strings(&["NIG".to_string()]);
    let ss = fixture("inf-ss/sim-default");
    assert!(
        refused_after(&ss, Entry::SusieSs, |i| {
            set_arg(i, "estimate_residual_method", nig());
        })
        .contains("\"NIG\" in susie_ss")
    );

    let rss = fixture("inf-ss/rss-sim");
    assert!(
        refused_after(&rss, Entry::SusieRss, |i| {
            set_arg(i, "estimate_residual_method", nig());
        })
        .contains("\"NIG\" in susie_ss")
    );

    // n + 1 < p, and no n: the moment update leaves sigma2 = 0 and tau2 = 0.
    assert!(
        refused_after(&rss, Entry::SusieRss, |i| set_arg(i, "n", f64n(30.0)))
            .contains("sigma2 = 0 and tau2 = 0")
    );
    assert!(
        refused_after(&rss, Entry::SusieRss, |i| without_arg(i, "n"))
            .contains("sigma2 = 0 and tau2 = 0")
    );
    // Under EM susieR returns a theta of NaN there.
    assert!(
        refused_after(&rss, Entry::SusieRss, |i| {
            set_arg(i, "n", f64n(30.0));
            set_arg(i, "estimate_prior_method", strings(&["EM".to_string()]));
            set_arg(i, "max_iter", f64n(5.0));
        })
        .contains("sigma2 = 0 and tau2 = 0")
    );

    // One variable on the sufficient-statistics path.
    assert!(
        refused_after(&ss, Entry::SusieSs, |i| {
            set_arg(i, "XtX", Node::f64_matrix(1, 1, vec![119.0]));
            set_arg(i, "Xty", f64s(&[12.0]));
            set_arg(i, "L", f64n(1.0));
        })
        .contains("one variable")
    );

    // A low-rank X: 40 rows of the 60 variables of the individual-data fixture.
    let ind = fixture("inf/sim-default");
    let (shape, data) = doubles_of(&ind.inputs, "X");
    let (n, p) = (shape[0], shape[1]);
    let rows: Vec<f64> = (0..p)
        .flat_map(|j| data[j * n..j * n + 40].to_vec())
        .collect();
    assert!(
        refused_after(&rss, Entry::SusieRss, |i| {
            without_arg(i, "R");
            set_arg(i, "X", Node::f64_matrix(40, p, rows));
        })
        .contains("low-rank X")
    );
}

/// `susie_trendfilter` with SuSiE-inf: susieR decomposes the all-zero placeholder of its `X` and
/// returns an inconsistent fit, which `inf-gaps` records and the port refuses.
#[test]
fn inf_gaps_are_refused_where_susier_returns_an_inconsistent_fit() {
    for case in ["inf-gaps/tf-order0", "inf-gaps/tf-order1"] {
        let golden = fixture(case);
        assert!(
            matches!(&golden.output.value, Value::List(_)),
            "{case}: susieR returns a fit"
        );
        let option = refused_option(Entry::SusieTrendfilter, &golden.inputs, golden.seed);
        assert!(option.contains("susie_trendfilter"), "{case}: {option}");
    }
}

/// The lists of panels on which susieR fails by accident or that need an option the port has
/// not ported, each refused with its cause (`oracle/probes/panel-combinations.R`).
#[test]
fn panel_gaps_are_refused_with_their_cause() {
    for (case, r, cause) in [
        (
            "panels-gaps/nig",
            Some("replacement has length zero"),
            "\"NIG\"",
        ),
        (
            "panels-gaps/inf",
            Some("'dims' cannot be of length 0"),
            "\"inf\"",
        ),
        (
            "panels-gaps/ash-x",
            Some("requires numeric/complex"),
            "\"ash\"",
        ),
        (
            "panels-gaps/xs-maf",
            Some("non-conformable arguments"),
            "a maf filter",
        ),
        (
            "panels-gaps/xs-null",
            Some("non-conformable arguments"),
            "null_weight",
        ),
        (
            "panels-gaps/xs-na-z",
            Some("infinite or missing values"),
            "a missing z-score",
        ),
        (
            "panels-gaps/empty",
            Some("subscript out of bounds"),
            "an empty list",
        ),
        ("panels-gaps/init-only", None, "init_only = TRUE"),
        (
            "panels-gaps/xs1-eb-null",
            Some("number of rows of matrices must match"),
            "R_mismatch",
        ),
        (
            "panels-gaps/xs1-eb-maf50",
            Some("number of rows of matrices must match"),
            "R_mismatch",
        ),
        // Here the decomposition of the unfiltered panel goes through, and susieR returns a fit
        // whose mismatch diagnostics read the wrong variables.
        ("panels-gaps/xs1-eb-maf20", None, "R_mismatch"),
        (
            "panels-gaps/r1-verbose",
            Some("non-numeric argument"),
            "verbose = TRUE",
        ),
    ] {
        let golden = fixture(case);
        let error = oracle_error(&golden.output);
        match r {
            Some(want) => assert!(
                error.as_deref().is_some_and(|e| e.contains(want)),
                "{case}: susieR returned {error:?}"
            ),
            None => assert!(error.is_none(), "{case}: susieR returned {error:?}"),
        }
        let option = refused_option(Entry::SusieRss, &golden.inputs, golden.seed);
        assert!(option.contains(cause), "{case}: {option}");
    }
}

/// `panels-gaps/ash-r`, which PR9j recorded before SuSiE-ash: susieR fits a list of `R` panels
/// with `unmappable_effects = "ash"`, and so does the port.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn panels_with_ash_match_the_fixture() {
    let golden = fixture("panels-gaps/ash-r");
    let (actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{refused:?}");
    let report = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(report.passed, "{:?}", report.mismatches);
}

/// PR9f: `susie_post_outcome_configuration` and its summary on the committed fixtures.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn outcome_matches_the_fixture() {
    check(&fixtures(), Some("outcome,outcome-coloc,outcome-summary"));
}

#[test]
fn outcome_a_flipped_output_bit_fails() {
    a_flipped_bit_fails(
        "outcome/s2-default",
        Some("susiex/config_1/config_probability/config_prob"),
        3,
    );
    a_flipped_bit_fails(
        "outcome/s2-default",
        Some("susiex/config_2/config_summary/logBF_outcome"),
        1,
    );
    a_flipped_bit_fails("outcome-coloc/c2-default", Some("coloc_pairwise/PP.H3"), 0);
    a_flipped_bit_fails(
        "outcome-summary/sx-default",
        Some("summary/susiex/top_prob"),
        0,
    );
}

/// The printed text is compared as strings: one changed character in one line must fail.
#[test]
fn outcome_a_changed_print_line_fails() {
    for case in ["outcome-summary/sx-default", "outcome-summary/cl-color"] {
        let golden = fixture(case);
        let (mut actual, refused) = actual_case::<P>(&golden);
        assert!(refused.is_none(), "{case}: {refused:?}");
        let Value::Str { values, .. } = &mut output_leaf(&mut actual, Some("print")).value else {
            panic!("{case}: print is not strings")
        };
        let line = values
            .iter_mut()
            .flatten()
            .find(|l| l.contains("0."))
            .expect("a number");
        *line = line.replacen("0.", "1.", 1);
        let report = compare_cases(&golden, &actual, &CompareOptions::default());
        assert!(!report.passed, "{case}: a changed print line passed");
        assert_eq!(report.mismatches.len(), 1);
    }
}

/// The gate of PR9g: Matrix's products and column sums on a `dgCMatrix`, and susieR's
/// `compute_colSds`, `compute_colstats`, `compute_Xb`, `compute_Xty` and `compute_MXt`.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn sparse_kernels_match_the_fixture() {
    check(&fixtures(), Some("sparse-kernels"));
}

/// `susie()` and `susie_auto()` on a sparse `X`.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn sparse_fits_match_the_fixture() {
    check(&fixtures(), Some("sparse,sparse-options"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn sparse_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("sparse-kernels/200x50-z0.9-cancel", Some("Xty"), 3);
    a_flipped_bit_fails("sparse-kernels/37x1001-z0.99-normal", Some("Xb"), 0);
    a_flipped_bit_fails("sparse-kernels/40x7-z0.5-normal", Some("colMeans"), 6);
    a_flipped_bit_fails("sparse-kernels/class-dgRMatrix", Some("MXt"), 11);
    a_flipped_bit_fails("sparse/a-default", Some("alpha"), 17);
    a_flipped_bit_fails("sparse/vignette-default", Some("pip"), 299);
    a_flipped_bit_fails("sparse-options/a-refine", Some("sigma2"), 0);
}

/// `compute_Xb` with the columns of `X` taken in reverse fails where the oracle's order passes:
/// the control of the gate's order of additions.
#[test]
fn sparse_xb_in_reverse_column_order_fails() {
    use susie_core::rmath::reduce;
    let mut differ = 0;
    for name in [
        "200x50-z0.9-cancel",
        "200x50-z0.5-wide",
        "37x1001-z0.9-normal",
    ] {
        let mut golden = fixture(&format!("sparse-kernels/{name}"));
        let ints = |v: &str| -> Vec<i64> {
            match &golden.inputs.get(v).expect(v).value {
                Value::I32 { data, .. } => data.iter().map(|&x| i64::from(x)).collect(),
                other => panic!("{v} is {}", other.kind()),
            }
        };
        let (rows, ptr, dim) = (ints("X_i"), ints("X_p"), ints("X_dim"));
        let (_, x) = doubles_of(&golden.inputs, "X_x");
        let (_, b) = doubles_of(&golden.inputs, "b");
        let cm = output_f64(&mut golden, Some("cm")).clone();
        let csd = output_f64(&mut golden, Some("csd")).clone();
        let want = output_f64(&mut golden, Some("Xb")).clone();
        let mut y = vec![0.0; dim[0] as usize];
        for j in (0..dim[1] as usize).rev() {
            for k in ptr[j] as usize..ptr[j + 1] as usize {
                y[rows[k] as usize] += x[k] * (b[j] / csd[j]);
            }
        }
        let terms: Vec<f64> = (0..b.len()).map(|j| cm[j] * b[j] / csd[j]).collect();
        let center = reduce::sum::<P>(&terms, false);
        let got: Vec<f64> = y.iter().map(|v| v - center).collect();
        differ += usize::from(
            got.iter()
                .zip(&want)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
        );
    }
    assert!(differ > 0, "the reversed order matched every case");
}

/// `sparse-gaps`: what the port refuses on a sparse `X`, as susieR does it.
#[test]
fn sparse_gaps_are_refused() {
    let cases: [(&str, Option<&str>, &str); 7] = [
        ("nan-sd-default", Some("missing value"), "one-pass sd"),
        (
            "nan-sd-no-standardize",
            Some("missing value"),
            "one-pass sd",
        ),
        ("nan-sd-nig", Some("missing value"), "one-pass sd"),
        ("nan-sd-fixed-residual", None, "one-pass sd"),
        ("a-dgT", Some("missing value"), "dgTMatrix"),
        ("a-one-row", Some("missing value"), "one row"),
        ("a-inf", None, "unmappable_effects"),
    ];
    for (id, r_error, refusal) in cases {
        let golden = fixture(&format!("sparse-gaps/{id}"));
        let error = oracle_error(&golden.output);
        match r_error {
            Some(want) => assert!(
                error.as_deref().is_some_and(|e| e.contains(want)),
                "{id}: susieR stops with {want:?}, the fixture holds {error:?}"
            ),
            None => assert!(error.is_none(), "{id}: susieR returns a fit, not {error:?}"),
        }
        let option = refused_option(Entry::SusieSparse, &golden.inputs, golden.seed);
        assert!(option.contains(refusal), "{id}: {option}");
    }
}

/// PR9l: SuSiE-ash on the committed fixtures.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ash_matches_the_fixture() {
    check(
        &fixtures(),
        Some("ash,ash-archived,ash-ss,ash-mismatch,ash-getters,ash-panels"),
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ash_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("ash/block-default", Some("theta"), 3);
    a_flipped_bit_fails("ash/block-default", Some("tau2"), 0);
    a_flipped_bit_fails("ash/block-default", Some("ash_pi"), 2);
    a_flipped_bit_fails("ash/block-default", Some("fitted"), 5);
    a_flipped_bit_fails("ash/block-default", Some("alpha"), 7);
    a_flipped_bit_fails("ash/opt-fixed-sigma2", Some("theta"), 11);
    a_flipped_bit_fails("ash-archived/block-default", Some("theta"), 5);
    a_flipped_bit_fails("ash-ss/ss-block-default", Some("theta"), 4);
    a_flipped_bit_fails("ash-ss/ss-nig", Some("rv"), 1);
    a_flipped_bit_fails("ash-ss/rss-block", Some("ash_pi"), 0);
    a_flipped_bit_fails("ash-mismatch/rf-block", Some("theta"), 1);
    a_flipped_bit_fails("ash-getters/coef-block", None, 30);
}

/// `ash-gaps`: what the port refuses with SuSiE-ash, as susieR does it
/// (`oracle/probes/ash-combinations.R`).
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ash_gaps_are_refused() {
    let cases: [(&str, Entry, Option<&str>, &str); 8] = [
        (
            "null-weight",
            Entry::Susie,
            Some("missing value"),
            "no variance",
        ),
        (
            "constant-column",
            Entry::Susie,
            Some("missing value"),
            "no variance",
        ),
        (
            "sparse-x",
            Entry::SusieSparse,
            Some("argument is not a matrix"),
            "sparse X",
        ),
        (
            "trendfilter",
            Entry::SusieTrendfilter,
            Some("Not compatible with requested type"),
            "susie_trendfilter",
        ),
        ("ss-null-weight", Entry::SusieSs, None, "no variance"),
        ("rss-no-n", Entry::SusieRss, None, "n = 2"),
        ("rss-null-weight", Entry::SusieRss, None, "no variance"),
        (
            "rss-low-rank-x",
            Entry::SusieRss,
            Some("requires numeric/complex matrix/vector arguments"),
            "low-rank X",
        ),
    ];
    for (id, entry, r_error, refusal) in cases {
        let golden = fixture(&format!("ash-gaps/{id}"));
        let error = oracle_error(&golden.output);
        match r_error {
            Some(want) => assert!(
                error.as_deref().is_some_and(|e| e.contains(want)),
                "{id}: susieR stops with {want:?}, the fixture holds {error:?}"
            ),
            None => {
                assert!(error.is_none(), "{id}: susieR returns a fit, not {error:?}");
                let theta = golden.output.get("theta").map(|n| &n.value);
                assert!(
                    matches!(theta, Some(Value::F64 { data, .. }) if data.iter().any(|v| v.is_nan())),
                    "{id}: susieR's theta holds NaN"
                );
            }
        }
        let option = refused_option(entry, &golden.inputs, golden.seed);
        assert!(option.contains(refusal), "{id}: {option}");
    }
}
