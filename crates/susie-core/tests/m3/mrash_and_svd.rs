//! Milestone 3 tests for mr.ash / mr.ash.rss, SVD, and `susie_rss_lambda` with factor matrix `X`.

use parity::{CompareOptions, Node, Value, compare_cases};
use susie_core::rmath::profile::Host as P;

use crate::{a_flipped_bit_fails, check, doubles_of, fixture, fixtures, refused_after, set_arg};
use susie_test_harness::fit_golden::{self, Entry, actual_case};
use susie_test_harness::support::ctor_golden::{f64n, f64s};

/// The Armadillo gate of PR9k: susieR's compiled `caisa_cpp`, `mr_ash_rss_cpp` and
/// `random_order`, called directly, and `mr.ash` and `mr.ash.rss` with their helpers.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mrash_matches_the_fixture() {
    check(&fixtures(), Some("mrash-kernels,mrash,mrash-rss"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mrash_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("mrash-kernels/caisa-n5", Some("beta"), 3);
    a_flipped_bit_fails("mrash-kernels/caisa-objective-rises", Some("varobj"), 0);
    a_flipped_bit_fails("mrash-kernels/rss-p33", Some("w1"), 5);
    a_flipped_bit_fails("mrash-kernels/rss-standardize", Some("ELBO"), 0);
    a_flipped_bit_fails("mrash/default", Some("beta"), 4);
    a_flipped_bit_fails("mrash/default", Some("intercept"), 0);
    a_flipped_bit_fails("mrash/default", Some("data/ZtZiZX"), 3);
    a_flipped_bit_fails("mrash/standardize", Some("varobj"), 10);
    a_flipped_bit_fails("mrash/random", Some("pi"), 1);
    a_flipped_bit_fails("mrash/posterior", Some("phi"), 7);
    a_flipped_bit_fails("mrash/predict", None, 2);
    a_flipped_bit_fails("mrash-rss/default", Some("mu1"), 3);
    a_flipped_bit_fails("mrash-rss/default", Some("ELBO"), 0);
    a_flipped_bit_fails("mrash-rss/standardize", Some("w1"), 20);
}

/// Armadillo's generator ignores `set.seed` and runs on through the R process, so an order
/// drawn after other draws differs from the first: the same case without the earlier calls,
/// or with the permutation's two entries swapped, must fail.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mrash_a_shifted_armadillo_stream_fails() {
    for case in ["mrash-kernels/order-after-burn", "mrash/random-after-burn"] {
        let golden = fixture(case);
        let mut inputs = golden.inputs.clone();
        let Value::List(list) = &mut inputs.value else {
            panic!("inputs are not a list")
        };
        let names = list.names.as_mut().expect("named inputs");
        let burn = names
            .iter()
            .position(|n| matches!(n.as_deref(), Some("burn" | "arma_burn")))
            .expect("the case burns draws first");
        names.remove(burn);
        list.items.remove(burn);
        let mut actual = actual_case::<P>(&golden).0;
        actual.output =
            fit_golden::run::<P>(Entry::of_call(&golden.call), &inputs, golden.seed).output;
        let report = compare_cases(&golden, &actual, &CompareOptions::default());
        assert!(
            !report.passed,
            "{case}: an order from a fresh stream passed"
        );
    }
    let golden = fixture("mrash-kernels/order-p17");
    let (mut actual, _) = actual_case::<P>(&golden);
    let Value::I32 { data, .. } = &mut actual.output.value else {
        panic!("the order is not integers")
    };
    data.swap(0, 1);
    assert!(!compare_cases(&golden, &actual, &CompareOptions::default()).passed);
}

fn mrash_refusal(case: &str, edit: &dyn Fn(&mut Node)) -> &'static str {
    let golden = fixture(case);
    refused_after(&golden, Entry::of_call(&golden.call), edit)
}

fn matrix_node(shape: Vec<usize>, data: Vec<f64>) -> Node {
    Node::new(Value::F64 { shape, data })
}

/// Where susieR fails by accident or returns a fit of NaN, the port refuses, and
/// `oracle/probes/mrash-refusals.R` records what susieR does with each of these inputs.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mrash_refuses_what_susier_fails_on() {
    let case = "mrash/default";
    let order = |v: Vec<f64>| move |i: &mut Node| set_arg(i, "update.order", f64s(&v));
    let mut with_zero: Vec<f64> = (0..30).map(f64::from).collect();
    with_zero[0] = 0.0;
    assert!(mrash_refusal(case, &order(with_zero)).starts_with("update.order with an entry"));
    let past_end: Vec<f64> = (2..32).map(f64::from).collect();
    assert!(mrash_refusal(case, &order(past_end)).starts_with("update.order with an entry"));
    assert_eq!(
        mrash_refusal(case, &|i| set_arg(i, "max.iter", f64n(0.0))),
        "mr.ash with max.iter below 1"
    );
    assert_eq!(
        mrash_refusal(case, &|i| set_arg(i, "pi", f64s(&[0.5, 0.5]))),
        "pi whose length differs from that of sa2"
    );
    let x_with_na = |i: &mut Node| {
        let (shape, mut data) = doubles_of(i, "X");
        data[2] = f64::NAN;
        set_arg(i, "X", matrix_node(shape, data));
    };
    assert!(mrash_refusal(case, &x_with_na).starts_with("mr.ash with a missing"));
    let constant_y = |i: &mut Node| {
        let (_, y) = doubles_of(i, "y");
        set_arg(i, "y", f64s(&vec![0.0; y.len()]));
    };
    assert!(mrash_refusal(case, &constant_y).starts_with("mr.ash with a residual variance"));
    assert!(
        mrash_refusal(case, &|i| set_arg(i, "sigma2", f64n(0.0)))
            .starts_with("mr.ash with a residual variance")
    );
    let constant_columns = |i: &mut Node| {
        let (shape, mut data) = doubles_of(i, "X");
        data[..16 * shape[0]].fill(1.0);
        set_arg(i, "X", matrix_node(shape, data));
    };
    assert!(mrash_refusal(case, &constant_columns).starts_with("mr.ash without sa2"));
    let recycled_beta = |i: &mut Node| {
        set_arg(i, "beta.init", f64s(&[1.0, 2.0]));
        set_arg(i, "standardize", Node::lgl_scalar(true));
    };
    assert!(mrash_refusal(case, &recycled_beta).starts_with("mr.ash with a beta.init"));

    let case = "mrash-rss/default";
    let k320 = |i: &mut Node| {
        let grid: Vec<f64> = (0..320)
            .map(|k| (2f64.powf(f64::from(k) / 320.0) - 1.0).powi(2))
            .collect();
        set_arg(i, "s0", f64s(&grid));
        set_arg(i, "w0", f64s(&[1.0 / 320.0; 320]));
    };
    assert!(mrash_refusal(case, &k320).contains("depends on its OpenMP thread count"));
    assert_eq!(
        mrash_refusal(case, &|i| set_arg(i, "max_iter", f64n(0.0))),
        "mr.ash.rss with max_iter below 1"
    );
    assert!(
        mrash_refusal(case, &|i| set_arg(i, "w0", f64s(&[0.5, 0.5])))
            .starts_with("mr.ash.rss with s0 and w0")
    );
    assert!(
        mrash_refusal(case, &|i| set_arg(i, "mu1_init", f64s(&[1.0, 2.0])))
            .starts_with("mr.ash.rss with a mu1_init")
    );
    let small_r = |i: &mut Node| set_arg(i, "R", matrix_node(vec![2, 2], vec![1.0, 0.5, 0.5, 1.0]));
    assert!(mrash_refusal(case, &small_r).starts_with("mr.ash.rss with an R"));
    let bhat_with_na = |i: &mut Node| {
        let (_, mut b) = doubles_of(i, "bhat");
        b[1] = f64::NAN;
        set_arg(i, "bhat", f64s(&b));
    };
    assert!(mrash_refusal(case, &bhat_with_na).starts_with("mr.ash.rss with a missing value"));
}

/// The gate of PR9h: R's `svd` through `dgesdd` job `"S"`, its factors dropped and truncated as
/// `nu` and `nv` ask, and R's errors, on the shapes and structures of the svd gate.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn svd_matches_the_fixture() {
    check(&fixtures(), Some("svd"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn svd_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("svd/rand-110x60", Some("d"), 59);
    a_flipped_bit_fails("svd/rand-110x60", Some("u"), 6599);
    a_flipped_bit_fails("svd/rand-60x111", Some("v"), 0);
    a_flipped_bit_fails("svd/sketch-standardized", Some("v"), 1000);
    a_flipped_bit_fails("svd/rand-30x20-nu2-nv3", Some("u"), 59);
}

/// `susie_rss_lambda` with a factor matrix `X`, the list-of-panels stops included.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn lambda_x_matches_the_fixture() {
    check(&fixtures(), Some("lambda-x"));
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn lambda_x_a_flipped_output_bit_fails() {
    a_flipped_bit_fails("lambda-x/low-estimate", Some("alpha"), 7);
    a_flipped_bit_fails("lambda-x/low-l05-resid", Some("sigma2"), 0);
    a_flipped_bit_fails("lambda-x/low-null-weight", Some("pip"), 49);
    a_flipped_bit_fails("lambda-x/sketch-rows60-estimate", Some("elbo"), 0);
    a_flipped_bit_fails("lambda-x/low-grid", Some("lbf_grid/1"), 3);
}

/// With one variable, `eigen_from_X` drops its eigenvectors to a vector and susieR stops by
/// accident (`oracle/probes/rss-lambda-x.R`). The port refuses it and names the input.
#[test]
fn lambda_x_refuses_one_variable() {
    let golden = fixture("lambda-x/low-l01");
    let option = refused_after(&golden, Entry::SusieRssLambda, |inputs| {
        let (_, x) = doubles_of(inputs, "X");
        let (_, z) = doubles_of(inputs, "z");
        set_arg(inputs, "X", Node::f64_matrix(30, 1, x[..30].to_vec()));
        set_arg(inputs, "z", f64s(&z[..1]));
    });
    assert_eq!(option, "susie_rss_lambda with an X of one variable");
}
