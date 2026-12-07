//! The mismatch correction of `R_finite` and `R_mismatch` on paths no oracle corpus case reaches:
//! `sigma2` at or below machine epsilon, a list of panels under a grid prior, and the options a
//! list of panels refuses. Each test fits a small problem under `Binary64` and checks what the fit
//! reports.

use susie_core::data::params::{RFinite, RMismatch, ResidualMethod, RssOptions, Unmappable};
use susie_core::data::{Error, Matrix, RNum, RNumeric, RssInput, Vector};
use susie_core::fit::mismatch::MismatchFit;
use susie_core::fit::{FitContext, SusieFit, susie_rss, susie_rss_panel_stage1};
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
    /// `R` as a list of two panels, with `R_finite = c(400, 250)`, fitted by
    /// `susie_rss_panel_stage1`. That is the joint fit on the panels' mixture, which runs the
    /// correction on the list. `susie_rss` keeps only its weights and refits one weighted panel.
    Two,
}

fn fit(reference: Reference, configure: impl FnOnce(&mut RssOptions)) -> Result<SusieFit, Error> {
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
            opts.r_finite = Some(RFinite::B(vec![400.0, 250.0]));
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
    match reference {
        Reference::One => susie_rss::<Binary64>(input, &opts, &mut ctx),
        Reference::Two => susie_rss_panel_stage1::<Binary64>(input, &opts, &mut ctx),
    }
}

fn mismatch(what: &str, fit: Result<SusieFit, Error>) -> MismatchFit {
    fit.unwrap_or_else(|e| panic!("{what}: {e}"))
        .mismatch
        .unwrap_or_else(|| panic!("{what}: no mismatch fields"))
}

/// `compute_residuals.ss` and `compute_residuals.ss_mixture` compute the inflation only while
/// `sigma2` exceeds machine epsilon. At epsilon itself the fit has no per-variable penalty and
/// records no attenuation.
#[test]
fn mismatch_leaves_no_inflation_at_a_sigma2_of_machine_epsilon() {
    let cases = [
        (Reference::One, RMismatch::None),
        (Reference::One, RMismatch::Eb),
        (Reference::One, RMismatch::EbMix),
        (Reference::Two, RMismatch::None),
        (Reference::Two, RMismatch::Eb),
    ];
    for (reference, mode) in cases {
        let what = format!("{reference:?}, {mode:?}");
        let fit = fit(reference, |opts| {
            opts.r_mismatch = mode;
            opts.common.residual_variance = Some(RNumeric::Dbl(vec![f64::EPSILON]));
        });
        let m = mismatch(&what, fit);
        assert_eq!(m.per_variable_penalty, None, "{what}");
        assert!(m.bf_attenuation.is_none(), "{what}");
    }
}

/// `loglik_mixture()` records no attenuation, on one panel or a list. The inflation still scales
/// `shat2`, so the penalty is there. A Gaussian prior on the same panels records it.
#[test]
fn mismatch_under_a_grid_prior_records_no_attenuation() {
    for reference in [Reference::One, Reference::Two] {
        let what = format!("{reference:?}, grid");
        let fit = fit(reference, |opts| {
            opts.r_mismatch = RMismatch::Eb;
            opts.common.prior_variance_grid = Some(vec![0.005, 0.02, 0.1, 0.5]);
        })
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(fit.lbf_grid.is_some(), "{what}");
        let m = mismatch(&what, Ok(fit));
        assert!(m.per_variable_penalty.is_some(), "{what}");
        assert!(m.bf_attenuation.is_none(), "{what}");
    }
    let m = mismatch(
        "Two, Gaussian",
        fit(Reference::Two, |opts| opts.r_mismatch = RMismatch::Eb),
    );
    assert!(m.per_variable_penalty.is_some());
    assert!(m.bf_attenuation.is_some());
}

/// A list of panels refuses NIG and `unmappable_effects = "inf"`, on which susieR stops by
/// accident, so the mismatch correction on a list of panels has no oracle for either.
#[test]
fn mismatch_on_a_list_of_panels_refuses_nig_and_inf() {
    let nig = fit(Reference::Two, |opts| {
        opts.r_mismatch = RMismatch::Eb;
        opts.common.estimate_residual_method = ResidualMethod::Nig;
    });
    let inf = fit(Reference::Two, |opts| {
        opts.r_mismatch = RMismatch::Eb;
        opts.common.unmappable_effects = Unmappable::Inf;
    });
    for (what, result, option) in [
        ("NIG", nig, "estimate_residual_method = \"NIG\""),
        ("inf", inf, "unmappable_effects = \"inf\""),
    ] {
        match result {
            Err(Error::Unsupported(o)) => assert!(o.contains(option), "{what}: {o}"),
            Err(other) => panic!("{what}: {other}"),
            Ok(_) => panic!("{what}: a fit"),
        }
    }
}
