//! `lambda = 0` beside `susie_rss` on one model.
//!
//! The two paths are different algorithms: RSS-lambda works in the eigenbasis of `R`, and
//! `susie_rss` on sufficient statistics. With a full-rank `R`, no `n`, and the same fixed prior
//! variance they fit the same model, and R's own two fits agree to about 1e-14 without being
//! bit-identical. The gate chose tier A, so the port must reproduce each of R's fits bit for
//! bit, and with them R's difference between the paths.

use std::path::{Path, PathBuf};

use parity::{Case, Node, Value, load_case};

use crate::data::params::RssOptions;
use crate::data::{Matrix, RNumeric, RssInput, Vector};
use crate::fit::{FitContext, SusieFit, susie_rss};
use crate::rmath::profile::Host as P;
use crate::rmath::rng::MersenneTwister;
use crate::rss_lambda::{Lambda, PanelArg, RssLambdaOptions, susie_rss_lambda};

fn fixture(case: &str) -> Case {
    let dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/m2b/rss-lambda")
        .join(case);
    load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

fn doubles(node: &Node) -> &[f64] {
    match &node.value {
        Value::F64 { data, .. } => data,
        other => panic!("expected doubles, got {}", other.kind()),
    }
}

fn input<'c>(case: &'c Case, name: &str) -> &'c [f64] {
    doubles(
        case.inputs
            .get(name)
            .unwrap_or_else(|| panic!("no input {name}")),
    )
}

fn output<'c>(case: &'c Case, name: &str) -> &'c [f64] {
    doubles(
        case.output
            .get(name)
            .unwrap_or_else(|| panic!("no output {name}")),
    )
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        worst = worst.max((x - y).abs());
    }
    worst
}

fn run(fit: impl FnOnce(&mut FitContext<'_>) -> SusieFit) -> SusieFit {
    let mut rng = MersenneTwister::set_seed(1);
    let mut log = Vec::new();
    let mut ctx = FitContext {
        rng: &mut rng,
        log: &mut log,
        trace: None,
        passes: None,
    };
    fit(&mut ctx)
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn rss_lambda_at_zero_agrees_with_susie_rss_exactly_as_r_does() {
    let golden_lambda = fixture("fr-l0-pair-lambda");
    let golden_rss = fixture("fr-l0-pair-rss");
    let (z, r) = (input(&golden_lambda, "z"), input(&golden_lambda, "R"));
    assert!(same_bits(z, input(&golden_rss, "z")), "the pair shares z");
    assert!(same_bits(r, input(&golden_rss, "R")), "the pair shares R");
    let p = z.len();
    let matrix = || Matrix::new(p, p, r, None).expect("p by p");

    // susie_rss_lambda(z, R, lambda = 0, prior_variance = 50, estimate_prior_variance = FALSE,
    // L = 3).
    let mut lambda_opts = RssLambdaOptions {
        lambda: Some(Lambda::Value(0.0)),
        prior_variance: RNumeric::Dbl(vec![50.0]),
        ..RssLambdaOptions::default()
    };
    lambda_opts.common.estimate_prior_variance = false;
    lambda_opts.common.l = Some(3.0);
    let by_lambda = run(|ctx| {
        susie_rss_lambda::<P>(
            Some(Vector::new(z)),
            Some(PanelArg::Matrix(matrix())),
            None,
            None,
            None,
            &lambda_opts,
            ctx,
        )
        .expect("the lambda = 0 fit")
    });

    // susie_rss(z, R, scaled_prior_variance = 50, estimate_prior_variance = FALSE, L = 3).
    let mut rss_opts = RssOptions::default();
    rss_opts.common.scaled_prior_variance = RNumeric::Dbl(vec![50.0]);
    rss_opts.common.estimate_prior_variance = false;
    rss_opts.common.l = Some(3.0);
    let by_rss = run(|ctx| {
        let input = RssInput {
            z: Some(Vector::new(z).into()),
            r: Some(matrix().into()),
            ..RssInput::default()
        };
        susie_rss::<P>(input, &rss_opts, ctx).expect("the susie_rss fit")
    });

    // Tier A on each path.
    for field in ["alpha", "mu", "mu2"] {
        let (ours_lambda, ours_rss) = match field {
            "alpha" => (by_lambda.alpha.data(), by_rss.alpha.data()),
            "mu" => (by_lambda.mu.data(), by_rss.mu.data()),
            _ => (by_lambda.mu2.data(), by_rss.mu2.data()),
        };
        assert!(
            same_bits(ours_lambda, output(&golden_lambda, field)),
            "lambda = 0: {field}"
        );
        assert!(
            same_bits(ours_rss, output(&golden_rss, field)),
            "susie_rss: {field}"
        );
    }
    assert!(same_bits(
        &by_lambda.pip.data,
        output(&golden_lambda, "pip")
    ));
    assert!(same_bits(&by_rss.pip.data, output(&golden_rss, "pip")));
    assert!(same_bits(&by_lambda.elbo, output(&golden_lambda, "elbo")));

    // The paths agree as closely as R's do, and no closer: they are not the same code.
    let ours = largest_difference(&by_lambda.pip.data, &by_rss.pip.data);
    let theirs = largest_difference(output(&golden_lambda, "pip"), output(&golden_rss, "pip"));
    assert_eq!(ours.to_bits(), theirs.to_bits());
    assert!(ours > 0.0, "the two paths gave identical PIPs");
    assert!(ours < 1e-12, "the two paths differ by {ours:e}");
    assert_eq!(by_lambda.niter, by_rss.niter);
}
