//! Milestone 3 tests for gamma/RNG/spearman kernels, NIG, mismatch2, getters2, mixture, and slot priors.

use parity::{CompareOptions, Node, Value, compare_cases};
use susie_core::data::SlotPrior;
use susie_core::rmath::profile::Host as P;

use crate::{a_flipped_bit_fails, check, fixture, fixtures, output_leaf, refused_after, set_arg};
use susie_test_harness::fit_golden::{Entry, actual_case};
use susie_test_harness::support::ctor_golden::{f64n, f64s, slot_prior_node, strings};

/// The gate of PR9a: R's five gamma functions, bit for bit, on grids over every branch.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn gamma_kernels_match_the_fixture() {
    check(&fixtures(), Some("gamma-kernels"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn gamma_kernels_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("gamma-kernels/gamma-grid", None, 17);
    a_flipped_bit_fails("gamma-kernels/digamma-grid", None, 1500);
    a_flipped_bit_fails("gamma-kernels/lbeta-grid", None, 400);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn nig_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("nig/small-l1", Some("rv"), 0);
    a_flipped_bit_fails("nig/small-l1", Some("V"), 0);
    a_flipped_bit_fails("nig/small-l1", Some("elbo"), 2);
    a_flipped_bit_fails("nig/ss-sim-n345", Some("yy_residual"), 0);
    a_flipped_bit_fails("nig/ss-sim-n345", Some("alpha"), 7);
}

/// The gate of PR9b: `qnorm`, and `rnorm`, `rbinom` and `rmultinom` with the generator's state
/// after each call.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn rng_kernels_match_the_fixture() {
    check(&fixtures(), Some("rng-kernels"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn rng_kernels_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("rng-kernels/qnorm-lower", None, 40);
    a_flipped_bit_fails("rng-kernels/qnorm-log-upper", None, 2010);
    a_flipped_bit_fails("rng-kernels/rnorm-mean-sd", Some("value"), 2999);
}

/// A draw that agrees while the stream is left somewhere else must fail: the state is part of
/// every case that draws.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn rng_kernels_a_shifted_stream_fails() {
    for case in [
        "rng-kernels/rbinom-btpe",
        "rng-kernels/rmultinom-size1",
        "getters2/samples-blocks",
    ] {
        let golden = fixture(case);
        let (mut actual, refused) = actual_case::<P>(&golden);
        assert!(refused.is_none(), "{case}: {refused:?}");
        let Value::I32 { data, .. } = &mut output_leaf(&mut actual, Some("seed_after")).value
        else {
            panic!("{case}: seed_after is not integers")
        };
        // The position of the generator, as one more draw would leave it.
        data[0] += 1;
        let report = compare_cases(&golden, &actual, &CompareOptions::default());
        assert!(!report.passed, "{case}: a shifted stream passed");
        assert_eq!(report.mismatches.len(), 1);
    }
}

/// The gate of PR9e: R's `cor(method = "spearman")`, with the ranks, mean, median, maximum and
/// standard deviation one row of the `R_mismatch` trace takes, ties included.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn spearman_matches_the_fixture() {
    check(&fixtures(), Some("spearman"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn spearman_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("spearman/ties-rounded", Some("cor"), 0);
    a_flipped_bit_fails("spearman/squares-chisq", Some("x/median"), 0);
    a_flipped_bit_fails("spearman/n4-even-median", Some("x/median"), 0);
    a_flipped_bit_fails("spearman/ties-heavy", Some("y/rank"), 17);
    a_flipped_bit_fails("spearman/wide-range", Some("y/sd"), 0);
}

/// What PR9e made `susie_rss` combine with `R_finite` and `R_mismatch`: any
/// `mixture_reference_p`, `track_fit`, the NIG method, `refine`, `L_greedy` and `model_init`,
/// and a cycle of alpha that the `lambda_bias` guard continues. `mismatch2` also holds
/// `susie_rss_lambda` with a negative diagonal of `R`.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mismatch2_matches_the_fixture() {
    check(
        &fixtures(),
        Some(
            "mismatch2,mismatch2-cycle,mismatch2-track,mismatch2-track-options,mismatch2-nig,\
             mismatch2-refine,mismatch2-warm",
        ),
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mismatch2_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("mismatch2/lm-refp-1e-6", Some("lambda_bias"), 0);
    a_flipped_bit_fails(
        "mismatch2-cycle/sf-cycle-eb-mix-l2-resid",
        Some("sigma2"),
        0,
    );
    let tracked = "mismatch2-track/lm-track-eb-mix";
    a_flipped_bit_fails(tracked, Some("R_mismatch_trace/1/cor_r2_s"), 0);
    a_flipped_bit_fails(tracked, Some("trace/diagnosis/iteration/median_r2"), 1);
    a_flipped_bit_fails(tracked, Some("trace/diagnosis/final/B_effective"), 0);
    a_flipped_bit_fails(tracked, Some("trace/iteration/lambda_bias"), 1);
    a_flipped_bit_fails(
        "mismatch2-track/lm-track-finite",
        Some("trace/cs_sensitivity/cs_max_bf_attenuation"),
        0,
    );
    a_flipped_bit_fails("mismatch2-nig/lm-nig-eb", Some("rv"), 1);
    a_flipped_bit_fails(
        "mismatch2-warm/lm-init-eb-from-eb",
        Some("R_finite_diagnostics/ser_model/alpha"),
        3,
    );
}

/// The getters of PR9b on a fit, each case fitting first.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn getters_match_the_fixture() {
    check(&fixtures(), Some("getters2"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn getters_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("getters2/samples-blocks", Some("value/b"), 5);
    a_flipped_bit_fails("getters2/attainable-diffuse", Some("coverage"), 0);
    a_flipped_bit_fails("getters2/correlation-x", None, 1);
    a_flipped_bit_fails("getters2/extension-susie-loose", Some("pip"), 9);
    a_flipped_bit_fails("getters2/get-cs-xcorr", Some("coverage"), 0);
}

/// The fixed mixture prior of PR9c on every fit function, and the z scores of a fit whose `y` is
/// a one-column matrix.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mixture_matches_the_fixture() {
    check(&fixtures(), Some("mixture"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mixture_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("mixture/sim-weights", Some("lbf_grid/1"), 7);
    a_flipped_bit_fails("mixture/sim-weights", Some("V"), 0);
    a_flipped_bit_fails("mixture/rss-sim", Some("mu"), 3);
    a_flipped_bit_fails("mixture/lambda-sim", Some("alpha"), 11);
    a_flipped_bit_fails("mixture/rss-blocks-mismatch-eb", Some("lbf_grid/4"), 100);
    a_flipped_bit_fails("mixture/zscore-matrix-y-sim", Some("z"), 4);
}

/// susieR returns the z scores of a one-column matrix `y` as a p by 1 matrix, so the same
/// numbers as a plain vector must fail.
#[test]
fn mixture_z_of_a_matrix_y_as_a_vector_fails() {
    let golden = fixture("mixture/zscore-matrix-y-sim");
    let (mut actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{refused:?}");
    let Value::F64 { shape, data } = &mut output_leaf(&mut actual, Some("z")).value else {
        panic!("z is not doubles")
    };
    assert_eq!(*shape, [data.len(), 1]);
    *shape = vec![data.len()];
    let report = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!report.passed, "z as a vector passed");
}

/// Under a grid susieR stops by accident on a missing value wherever a variable has no
/// variance, and on an infinite grid point, and it runs the NIG method into an inconsistent
/// fit. The port refuses each of them and names the option.
#[test]
fn mixture_refuses_what_susier_fails_on() {
    let golden = fixture("mixture/sim-weights");
    let refused = |edit: &dyn Fn(&mut Node)| refused_after(&golden, Entry::Susie, edit);
    let no_variance = "prior_variance_grid with a variable that has no variance";
    assert!(refused(&|i| set_arg(i, "null_weight", f64n(0.3))).starts_with(no_variance));
    assert_eq!(
        refused(&|i| set_arg(i, "prior_variance_grid", f64s(&[0.5, 1.0, f64::INFINITY]))),
        "prior_variance_grid with a point that is not finite"
    );
    let constant_column = |inputs: &mut Node| {
        let x = inputs.get("X").expect("X").clone();
        let Value::F64 { shape, mut data } = x.value else {
            panic!("X is not doubles")
        };
        let n = shape[0];
        data[4 * n..5 * n].fill(1.0);
        set_arg(inputs, "X", Node::new(Value::F64 { shape, data }));
    };
    assert!(refused(&constant_column).starts_with(no_variance));
    let infinite_under_inf = |i: &mut Node| {
        set_arg(i, "unmappable_effects", strings(&["inf".to_string()]));
        set_arg(i, "prior_variance_grid", f64s(&[0.5, 1.0, f64::INFINITY]));
    };
    assert_eq!(
        refused(&infinite_under_inf),
        "prior_variance_grid with a point that is not finite"
    );
    let nig = |i: &mut Node| set_arg(i, "estimate_residual_method", strings(&["NIG".to_string()]));
    assert_eq!(
        refused(&nig),
        "prior_variance_grid with estimate_residual_method = \"NIG\""
    );
}

/// The slot priors of PR9d on every fit function, their two constructors, and the getters that
/// read slot weights.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn slot_matches_the_fixture() {
    check(&fixtures(), Some("slot,slot-sumstats"));
}

/// The trace carries no slot weights, so the fit's own fields are the direct check on them.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn slot_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("slot/sim-bb", Some("slot_weights"), 2);
    a_flipped_bit_fails("slot/sim-bb", Some("C_hat"), 0);
    a_flipped_bit_fails("slot/sim-bb", Some("elbo"), 1);
    a_flipped_bit_fails("slot/sim-po-batch-nu", Some("a_g"), 0);
    a_flipped_bit_fails("slot/sim-po-nu", Some("c_hat"), 3);
    a_flipped_bit_fails(
        "slot-sumstats/rss-blocks-mismatch-eb",
        Some("slot_weights"),
        4,
    );
    a_flipped_bit_fails("slot-sumstats/lambda-sim-po", Some("b_g"), 0);
    a_flipped_bit_fails("slot-sumstats/ss-sim-po-nig", Some("pip"), 5);
    a_flipped_bit_fails("slot/get-pip", None, 7);
    a_flipped_bit_fails("slot/get-coef", None, 3);
    a_flipped_bit_fails("slot/get-posterior-sd", None, 11);
    a_flipped_bit_fails("slot/ctor-po-all", Some("nu"), 0);
}

/// susieR checks neither the weights a slot prior starts from nor its skip multiplier. On an NA
/// it stops by accident on a missing value in an `if`, and from a negative weight it returns a
/// fit that still holds it. The port refuses each of them, and a shape that is not finite.
#[test]
fn slot_refuses_what_susier_fails_on() {
    let golden = fixture("slot/sim-bb");
    let refused = |edit: &dyn Fn(&mut Node)| refused_after(&golden, Entry::Susie, edit);
    let with = |prior: SlotPrior| {
        move |inputs: &mut Node| set_arg(inputs, "slot_prior", slot_prior_node(&prior))
    };
    let betabinom = |a: Option<f64>, b: Option<f64>, init: Option<Vec<f64>>, skip: f64| {
        SlotPrior::betabinom(a, b, init, skip).expect("a prior R constructs")
    };
    let out_of_range =
        "a slot prior whose c_hat_init has a value that is NA, negative or not a number";
    let init = Some(vec![2.0, -1.0, 0.5, 3.0, 0.1]);
    assert_eq!(
        refused(&with(betabinom(None, None, init, 0.0))),
        out_of_range
    );
    let init = Some(vec![0.5, f64::NAN, 0.5, 0.5, 0.5]);
    assert_eq!(
        refused(&with(betabinom(None, None, init, 0.0))),
        out_of_range
    );
    assert_eq!(
        refused(&with(betabinom(None, None, None, f64::NAN))),
        "a slot prior whose skip_threshold_multiplier is NA or not one number"
    );
    let infinite = betabinom(Some(f64::INFINITY), Some(f64::INFINITY), None, 0.0);
    assert_eq!(
        refused(&with(infinite)),
        "slot_prior_betabinom with a_beta or b_beta that is not finite"
    );
}

/// With `b_beta` below 1 and every slot active the skip threshold's baseline is the log of a
/// negative number. susieR's next iteration stops on the NA, which the port refuses; one
/// iteration alone returns a fit with R's warning, which the fixture locks.
#[test]
fn slot_refuses_a_skip_threshold_that_is_not_a_number() {
    let golden = fixture("slot/sim-bb-skip-nan-threshold-max-iter-1");
    assert!(
        golden.messages.iter().any(|m| m.text == "NaNs produced"),
        "the one-iteration case no longer warns"
    );
    let option = refused_after(&golden, Entry::Susie, |i| set_arg(i, "max_iter", f64n(5.0)));
    assert!(option.starts_with("a slot prior whose skip threshold is not a number"));
}
