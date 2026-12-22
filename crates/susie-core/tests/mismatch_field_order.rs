//! The order of the fields a fit with `R_finite` or `R_mismatch` adds between `converged` and
//! `elbo`, for each mix of the fields `ibss_initialize` starts the model with, the ones the first
//! effect and weight updates add, and the ones the first sweep ends with. Each test fits a small
//! problem under `Binary64` and checks the names `SusieFit::r_fields` lays out.

use susie_core::data::params::{ModelInit, RFinite, RMismatch, ResidualMethod, RssOptions};
use susie_core::data::{Matrix, RNum, RssInput, Vector};
use susie_core::fit::{FitContext, RValue, SusieFit, susie_rss, susie_rss_panel_stage1};
use susie_core::rmath::profile::Binary64;
use susie_core::rmath::rng::MersenneTwister;

const P: usize = 20;

/// The correlation matrix `rho^|i - j|`.
fn ar1(rho: f64) -> Vec<f64> {
    (0..P * P)
        .map(|k| rho.powi((k % P).abs_diff(k / P) as i32))
        .collect()
}

/// Two signals, at variables 4 and 13, spread over their neighbours.
fn z() -> Vec<f64> {
    (0..P)
        .map(|j| 6.0 * 0.5f64.powi(j.abs_diff(4) as i32) - 5.0 * 0.5f64.powi(j.abs_diff(13) as i32))
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Reference {
    /// `R` as one matrix, with `R_finite = 400`, fitted by `susie_rss`.
    One,
    /// `R` as a list of two panels, with `R_finite = c(250, 400)`, fitted by
    /// `susie_rss_panel_stage1`, the joint fit on the panels' mixture.
    Two,
}

fn fit(reference: Reference, configure: impl FnOnce(&mut RssOptions)) -> SusieFit {
    let z = z();
    let (first, second) = (ar1(0.5), ar1(0.3));
    let matrix = |r: &[f64]| Matrix::new(P, P, r.to_vec(), None).expect("P by P");
    let mut opts = RssOptions::default();
    opts.common.l = Some(5.0);
    let mut input = RssInput {
        z: Some(Vector::new(&z[..]).into()),
        n: Some(RNum::Dbl(1000.0).into()),
        ..RssInput::default()
    };
    match reference {
        Reference::One => {
            input.r = Some(matrix(&first).into());
            opts.r_finite = Some(RFinite::B(vec![400.0]));
        }
        Reference::Two => {
            input.r_list = Some(vec![matrix(&first), matrix(&second)]);
            opts.r_finite = Some(RFinite::B(vec![250.0, 400.0]));
        }
    }
    configure(&mut opts);
    let mut rng = MersenneTwister::set_seed(1);
    let mut log = Vec::new();
    let mut ctx = FitContext {
        rng: &mut rng,
        log: &mut log,
        trace: None,
        passes: None,
    };
    let fit = match reference {
        Reference::One => susie_rss::<Binary64>(input, &opts, &mut ctx),
        Reference::Two => susie_rss_panel_stage1::<Binary64>(input, &opts, &mut ctx),
    };
    fit.unwrap_or_else(|e| panic!("{reference:?}: {e}"))
}

/// A cold fit, then a warm start from it, which carries its `R_mismatch_init`.
fn cold_and_warm(
    reference: Reference,
    configure: impl Fn(&mut RssOptions),
) -> (SusieFit, SusieFit) {
    let cold = fit(reference, &configure);
    let init = ModelInit::from_fit(&cold);
    assert!(
        init.mismatch_init.is_some(),
        "{reference:?}: nothing to carry"
    );
    let warm = fit(reference, |opts| {
        configure(opts);
        opts.common.model_init = Some(init);
    });
    (cold, warm)
}

/// The names of the fields between `converged` and `elbo`.
fn between_converged_and_elbo(fit: &SusieFit) -> Vec<&'static str> {
    let names: Vec<_> = fit.r_fields().iter().map(|f| f.name).collect();
    let start = names
        .iter()
        .position(|&n| n == "converged")
        .expect("converged");
    let end = names.iter().position(|&n| n == "elbo").expect("elbo");
    names[start + 1..end].to_vec()
}

const LAMBDA: [&str; 3] = ["lambda_bias", "B_corrected", "R_finite_B"];
const REGION: [&str; 8] = [
    "R_mismatch_method",
    "Q_art",
    "artifact_evaluable",
    "artifact_flag",
    "low_eigen_count",
    "low_eigen_fraction",
    "eig_delta",
    "mode_label",
];
const INIT: &str = "R_mismatch_init";
const TRACE: &str = "R_mismatch_trace";
const MIXTURE: [&str; 3] = ["Z", "zbar", "diag_postb2"];

fn names(parts: &[&[&'static str]]) -> Vec<&'static str> {
    parts.concat()
}

#[test]
fn lbf_grid_follows_the_lambda_fields_and_a_carried_init() {
    let (cold, warm) = cold_and_warm(Reference::One, |opts| {
        opts.r_mismatch = RMismatch::Eb;
        opts.common.prior_variance_grid = Some(vec![0.005, 0.02, 0.1, 0.5]);
    });
    assert_eq!(
        between_converged_and_elbo(&cold),
        names(&[
            &LAMBDA,
            &["lbf_grid"],
            &REGION,
            &[INIT],
            &["convergence_reason"]
        ])
    );
    assert_eq!(
        between_converged_and_elbo(&warm),
        names(&[
            &LAMBDA,
            &[INIT],
            &["lbf_grid"],
            &REGION,
            &["convergence_reason"]
        ])
    );
}

#[test]
fn nig_fields_follow_the_lambda_fields_and_a_carried_init() {
    let (cold, warm) = cold_and_warm(Reference::One, |opts| {
        opts.r_mismatch = RMismatch::Eb;
        opts.common.estimate_residual_method = ResidualMethod::Nig;
    });
    assert_eq!(
        between_converged_and_elbo(&cold),
        names(&[
            &LAMBDA,
            &["yy_residual"],
            &REGION,
            &[INIT],
            &["convergence_reason"]
        ])
    );
    assert_eq!(
        between_converged_and_elbo(&warm),
        names(&[
            &LAMBDA,
            &[INIT],
            &["yy_residual"],
            &REGION,
            &["convergence_reason"]
        ])
    );
}

/// On a mixture of panels the weight update sets `R_finite_B` where `R_mismatch` started it.
#[test]
fn mixture_fields_follow_the_lambda_fields_and_a_carried_init() {
    let (cold, warm) = cold_and_warm(Reference::Two, |opts| {
        opts.r_mismatch = RMismatch::Eb;
        opts.common.track_fit = true;
    });
    let tail = ["omega", "omega_converged", "convergence_reason"];
    assert_eq!(
        between_converged_and_elbo(&cold),
        names(&[&LAMBDA, &MIXTURE, &REGION, &[TRACE, INIT], &tail])
    );
    assert_eq!(
        between_converged_and_elbo(&warm),
        names(&[&LAMBDA, &[INIT], &MIXTURE, &REGION, &[TRACE], &tail])
    );
    for fit in [&cold, &warm] {
        // Otherwise the start's `R_finite_B` would pass for the weight update's.
        let m = fit.mismatch.as_ref().expect("mismatch fields");
        let start = m.b.value();
        let update = fit.mixture.as_ref().and_then(|x| x.r_finite_b);
        assert_ne!(Some(start.to_bits()), update.map(f64::to_bits));
        assert_r_finite_b_is_the_weight_updates(fit);
    }
}

/// Without `R_mismatch` nothing starts `R_finite_B`, and the weight update adds it after `omega`.
#[test]
fn mixture_without_mismatch_adds_r_finite_b_after_omega() {
    let fit = fit(Reference::Two, |_| {});
    assert_eq!(
        between_converged_and_elbo(&fit),
        names(&[
            &MIXTURE,
            &[
                "omega",
                "R_finite_B",
                "omega_converged",
                "convergence_reason"
            ]
        ])
    );
    assert_r_finite_b_is_the_weight_updates(&fit);
}

fn assert_r_finite_b_is_the_weight_updates(fit: &SusieFit) {
    let expected = fit
        .mixture
        .as_ref()
        .and_then(|m| m.r_finite_b)
        .expect("the weight update sets R_finite_B");
    let fields = fit.r_fields();
    let b = fields
        .iter()
        .find(|f| f.name == "R_finite_B")
        .expect("R_finite_B");
    match b.value {
        RValue::Number(RNum::Dbl(b)) => assert_eq!(b.to_bits(), expected.to_bits()),
        _ => panic!("R_finite_B is not a double"),
    }
}
