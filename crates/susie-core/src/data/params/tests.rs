//! Original work: unit tests for `data::params`.

use super::super::messages::{self, na_condition, r_double_str, stop};
use super::*;
use crate::rmath::profile::Binary64 as Profile;

#[test]
fn data_match_arg_takes_exact_and_unique_partial_matches() {
    let choices = ["optim", "EM", "simple"];
    assert_eq!(match_arg("EM", &choices), Ok(1));
    assert_eq!(match_arg("s", &choices), Ok(2));
    assert_eq!(match_arg("elbo", &["elbo", "elbow"]), Ok(0));
    let refused = Err(stop(
        "'arg' should be one of \u{201c}optim\u{201d}, \u{201c}EM\u{201d}, \u{201c}simple\u{201d}",
    ));
    assert_eq!(match_arg("bogus", &choices), refused);
    assert_eq!(match_arg("", &choices), refused);
    assert_eq!(match_arg("em", &choices), refused);
    assert!(match_arg("el", &["elbo", "elbow"]).is_err());
    assert_eq!(
        PriorMethodChoice::from_r_str("opt"),
        Ok(PriorMethodChoice::Optim)
    );
    assert_eq!(Convergence::from_r_str("pip"), Ok(Convergence::Pip));
    assert_eq!(ResidualMethod::from_r_str("MLE"), Ok(ResidualMethod::Mle));
    assert_eq!(NPurity::from_r_str("auto"), NPurity::Auto);
    assert!(matches!(NPurity::from_r_str("all"), NPurity::Value(v) if v.is_nan()));
}

/// What a constructor computes for two variables and ten samples, from the options `c`, with
/// `L` from `c` or 10.
fn params_input(c: &CommonOptions) -> ParamsInput {
    ParamsInput {
        residual_variance_lowerbound: Some(0.0),
        intercept: true,
        standardize: true,
        ..ParamsInput::from_common(
            c,
            c.l.unwrap_or(10.0),
            RNum::Int(10),
            Vector::new(vec![0.5, 0.5]),
        )
    }
}

/// [`Params::new`] on `susie()`'s options after `edit`, and what [`params_input`] gives for them,
/// with the messages it logged.
fn built(edit: impl FnOnce(&mut CommonOptions)) -> Result<(Params, Vec<Message>), Error> {
    let mut c = CommonOptions::susie();
    edit(&mut c);
    let v = params_input(&c);
    let supported = c.check_supported::<Profile>()?;
    let mut log = Vec::new();
    Params::new(supported, &c, v, &mut log).map(|p| (p, log))
}

fn validated(edit: impl FnOnce(&mut CommonOptions)) -> Result<Params, Error> {
    built(edit).map(|(p, _)| p)
}

#[test]
fn data_entry_defaults_differ_where_r_differs() {
    let (ind, ss, rss) = (
        CommonOptions::susie(),
        CommonOptions::susie_ss(),
        CommonOptions::susie_rss(),
    );
    assert_eq!(ind.residual_variance_lowerbound, None);
    assert_eq!(ss.residual_variance_lowerbound, Some(0.0));
    assert_eq!(rss.residual_variance_lowerbound, Some(0.0));
    assert!(ind.estimate_residual_variance && ss.estimate_residual_variance);
    assert!(!rss.estimate_residual_variance);
    assert_eq!(
        (ind.max_iter, ss.max_iter, rss.max_iter),
        (Some(100.0), Some(100.0), None)
    );
    assert!(!SsOptions::default().check_prior);
    assert!(RssOptions::default().control.check_prior);
    assert_eq!(default_l(7), 7.0);
    assert_eq!(default_l(1001), 10.0);
}

#[test]
fn data_tol_defaults_to_1e4_and_rejects_negative_and_nonfinite() {
    assert_eq!(validated(|_| {}).unwrap().convergence.tol, 1e-4);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            validated(|c| c.tol = Some(RScalar::Dbl(bad))),
            Err(stop(messages::TOL_INVALID))
        );
    }
    assert_eq!(
        validated(|c| c.tol = Some(RScalar::Dbl(1e-3)))
            .unwrap()
            .convergence
            .tol,
        1e-3
    );
}

#[test]
fn data_prior_estimation_off_sets_method_none() {
    let p = validated(|c| {
        c.estimate_prior_variance = false;
        c.estimate_prior_method = PriorMethodChoice::Em;
    })
    .unwrap();
    assert_eq!(p.prior.method(), Some(PriorMethod::None));
    assert!(!p.use_nig());
    let p = validated(|c| c.estimate_prior_method = PriorMethodChoice::Simple).unwrap();
    assert_eq!(p.prior.method(), Some(PriorMethod::Simple));
}

#[test]
fn data_validation_errors_follow_r_order_and_na_rules() {
    let both = validated(|c| {
        c.prior_tol = RScalar::Dbl(-1.0);
        c.residual_variance_upperbound = RScalar::Dbl(0.0);
    });
    assert_eq!(both, Err(stop(messages::PRIOR_TOL_NEGATIVE)));
    assert_eq!(
        validated(|c| c.prior_tol = RScalar::Dbl(f64::NAN)),
        Err(na_condition())
    );
    assert_eq!(
        validated(|c| c.residual_variance_upperbound = RScalar::Dbl(f64::NAN)),
        Err(na_condition())
    );
    assert_eq!(
        validated(|c| c.residual_variance_upperbound = RScalar::Dbl(-1.0)),
        Err(stop(messages::UPPERBOUND_NOT_POSITIVE))
    );
    assert_eq!(
        validated(|c| c.greedy_lbf_cutoff = RScalar::Dbl(f64::INFINITY)),
        Err(stop(messages::GREEDY_CUTOFF_INVALID))
    );
    assert_eq!(
        validated(|c| c.scaled_prior_variance = RNumeric::Dbl(vec![0.1, f64::NAN])),
        Err(na_condition())
    );
    assert_eq!(
        validated(|c| c.scaled_prior_variance = RNumeric::Dbl(vec![-0.1, f64::NAN])),
        Err(stop(messages::SPV_NEGATIVE))
    );
    assert_eq!(
        validated(|c| {
            c.l = Some(3.0);
            c.scaled_prior_variance = RNumeric::Dbl(vec![0.1, 0.2]);
        }),
        Err(stop(messages::SPV_LENGTH))
    );
    assert!(
        validated(|c| {
            c.l = Some(3.0);
            c.scaled_prior_variance = RNumeric::Dbl(vec![0.1, 0.2, 0.3]);
        })
        .is_ok()
    );
}

/// `TRUE`, as the readers give a logical.
fn lgl() -> RScalar {
    RScalar::Other("TRUE".to_owned())
}

#[test]
fn data_values_that_are_not_doubles_stop_where_is_numeric_does() {
    type Edit = fn(&mut CommonOptions);
    let cases: [(Edit, &str); 7] = [
        (|c| c.prior_tol = lgl(), messages::PRIOR_TOL_NOT_NUMERIC),
        (|c| c.tol = Some(lgl()), messages::TOL_INVALID),
        (
            |c| c.cs_extension_corr = Some(lgl()),
            messages::CS_EXTENSION_CORR_INVALID,
        ),
        (|c| c.l_greedy = Some(lgl()), messages::L_GREEDY_INVALID),
        (
            |c| c.greedy_lbf_cutoff = lgl(),
            messages::GREEDY_CUTOFF_INVALID,
        ),
        (
            |c| c.residual_variance_upperbound = lgl(),
            messages::UPPERBOUND_NOT_NUMERIC,
        ),
        (
            |c| c.scaled_prior_variance = RNumeric::Other("TRUE".to_owned()),
            messages::SPV_NEGATIVE,
        ),
    ];
    for (edit, text) in cases {
        assert_eq!(validated(edit), Err(stop(text)));
    }
    // R checks prior_tol first.
    let both = validated(|c| {
        c.prior_tol = lgl();
        c.residual_variance_upperbound = lgl();
    });
    assert_eq!(both, Err(stop(messages::PRIOR_TOL_NOT_NUMERIC)));
    // A constructor's own upperbound, as susie_rss_lambda sets, replaces the option's.
    let mut c = CommonOptions::susie();
    c.residual_variance_upperbound = lgl();
    let mut v = params_input(&c);
    v.residual_variance_upperbound = RScalar::Dbl(1.0);
    let supported = c.check_supported::<Profile>().unwrap();
    let params = Params::new(supported, &c, v, &mut Vec::new()).unwrap();
    assert_eq!(params.residual_variance_upperbound, 1.0);
    // The NIG prior prints what R pastes of each value. Without the method neither is read.
    let nig = |c: &mut CommonOptions| {
        c.estimate_residual_method = ResidualMethod::Nig;
        c.alpha0 = Some(lgl());
    };
    let default = r_double_str(1.0 / 10f64.sqrt());
    assert_eq!(
        validated(nig),
        Err(stop(messages::nig_prior_improper("TRUE", &default)))
    );
    assert!(validated(|c| c.alpha0 = Some(lgl())).is_ok());
}

#[test]
fn data_out_of_milestone_options_are_unsupported() {
    let base = CommonOptions::susie();
    let nig_null = CommonOptions {
        estimate_residual_method: ResidualMethod::Nig,
        null_weight: 0.1,
        ..base.clone()
    };
    assert_eq!(
        nig_null.check_supported::<Profile>().map(drop),
        Err(Error::Unsupported(
            "null_weight with estimate_residual_method = \"NIG\""
        ))
    );
    assert_eq!(base.check_supported::<Profile>().map(drop), Ok(()));
    let inf = CommonOptions {
        unmappable_effects: Unmappable::Inf,
        ..base.clone()
    };
    assert_eq!(inf.check_supported::<Profile>().map(drop), Ok(()));
    let ash = CommonOptions {
        unmappable_effects: Unmappable::AshFilterArchived,
        ..base.clone()
    };
    assert_eq!(ash.check_supported::<Profile>().map(drop), Ok(()));
    let nig = CommonOptions {
        estimate_residual_method: ResidualMethod::Nig,
        ..base
    };
    assert_eq!(nig.check_supported::<Profile>().map(drop), Ok(()));
    let extended = CommonOptions {
        cs_extension_corr: Some(RScalar::Dbl(0.99)),
        ..CommonOptions::susie()
    };
    assert_eq!(extended.check_supported::<Profile>().map(drop), Ok(()));
    assert_eq!(
        validated(|c| c.cs_extension_corr = Some(RScalar::Dbl(1.5))),
        Err(stop(messages::CS_EXTENSION_CORR_INVALID))
    );
    assert_eq!(
        validated(|c| c.cs_extension_corr = Some(RScalar::Dbl(f64::NAN))),
        Err(stop(messages::CS_EXTENSION_CORR_INVALID))
    );
}

#[test]
fn data_mixture_prior_resolves_as_resolve_mixture_prior() {
    let with = |grid: Option<Vec<f64>>, weights: Option<Vec<f64>>| CommonOptions {
        prior_variance_grid: grid,
        mixture_weights: weights,
        estimate_prior_method: PriorMethodChoice::Em,
        ..CommonOptions::susie()
    };
    let failed = |expr: &str| Err(stop(format!("{expr} is not TRUE")));
    // Uniform weights by default, and the caller's own without a grid, unchecked.
    let uniform = with(Some(vec![0.5, 4.0]), None);
    assert_eq!(
        uniform.mixture_weights::<Profile>(),
        Ok(Some(vec![0.5, 0.5]))
    );
    let ignored = with(None, Some(vec![2.0, -1.0]));
    assert_eq!(
        ignored.mixture_weights::<Profile>(),
        Ok(Some(vec![2.0, -1.0]))
    );
    assert_eq!(ignored.check_supported::<Profile>().map(drop), Ok(()));
    // stopifnot() reports the first condition that fails, and an NA fails.
    for (grid, weights, expr) in [
        (
            vec![-1.0, 1.0],
            Some(vec![0.5, 0.2, 0.3]),
            "length(mixture_weights) == K",
        ),
        (vec![0.0, 1.0], None, "all(prior_variance_grid > 0)"),
        (vec![1.0, f64::NAN], None, "all(prior_variance_grid > 0)"),
        (
            vec![1.0, 2.0],
            Some(vec![-0.5, 1.5]),
            "all(mixture_weights >= 0)",
        ),
        (
            vec![1.0, 2.0],
            Some(vec![0.5, f64::NAN]),
            "all(mixture_weights >= 0)",
        ),
        (
            vec![1.0, 2.0],
            Some(vec![0.5, 0.5 + 2e-8]),
            "abs(sum(mixture_weights) - 1) < 1e-08",
        ),
        (
            vec![1.0, 2.0],
            Some(vec![0.5, f64::INFINITY]),
            "abs(sum(mixture_weights) - 1) < 1e-08",
        ),
        (vec![], None, "abs(sum(mixture_weights) - 1) < 1e-08"),
    ] {
        let opts = with(Some(grid), weights);
        assert_eq!(opts.check_supported::<Profile>().map(drop), failed(expr));
    }
    assert!(
        with(Some(vec![1.0, 2.0]), Some(vec![0.5, 0.5 + 5e-9]))
            .check_supported::<Profile>()
            .is_ok()
    );

    // The grid fixes the method and turns the estimation off, whatever the call asked for.
    let c = uniform;
    let supported = c.check_supported::<Profile>().unwrap();
    let p = Params::new(supported, &c, params_input(&c), &mut Vec::new()).unwrap();
    assert_eq!(p.prior.r_str(), "fixed_mixture");
    assert!(!p.estimate_prior_variance);
    assert_eq!(p.prior.grid(), Some(&[0.5, 4.0][..]));
    assert_eq!(p.prior.weights(), Some(&[0.5, 0.5][..]));
}

fn nig(edit: impl FnOnce(&mut CommonOptions)) -> Result<(Params, Vec<Message>), Error> {
    built(|c| {
        c.estimate_residual_method = ResidualMethod::Nig;
        edit(c);
    })
}

#[test]
fn data_nig_overrides_follow_r() {
    let (p, log) = nig(|c| c.l = Some(3.0)).unwrap();
    let prior_default = 1.0 / p.n.value().sqrt();
    assert!(p.use_nig());
    assert_eq!(p.convergence.tol, 1e-6);
    assert_eq!(
        p.nig,
        Some(NigPrior {
            alpha0: prior_default,
            beta0: prior_default,
        })
    );
    assert_eq!(p.convergence.method, Convergence::Pip);
    assert_eq!(p.prior.method(), Some(PriorMethod::Em));
    let hints: Vec<&str> = log.iter().map(|m| m.text.as_str()).collect();
    assert_eq!(hints.len(), 3, "{hints:?}");
    assert!(hints[0].contains(messages::NIG_TOL));
    assert!(hints[1].contains(messages::NIG_FORCES_PIP));
    assert!(hints[2].contains(messages::NIG_FORCES_EM));

    // One effect keeps the ELBO criterion, and a fixed prior variance keeps its method.
    let (p, _) = nig(|c| {
        c.l = Some(1.0);
        c.estimate_prior_variance = false;
        c.estimate_residual_variance = false;
    })
    .unwrap();
    assert_eq!(p.convergence.method, Convergence::Elbo);
    assert_eq!(p.prior.method(), Some(PriorMethod::None));
    assert!(p.estimate_residual_variance);

    assert_eq!(
        nig(|c| c.alpha0 = Some(RScalar::Dbl(0.0))).map(|_| ()),
        Err(stop(messages::nig_prior_improper(
            "0",
            &r_double_str(prior_default)
        )))
    );
    assert_eq!(
        nig(|c| c.beta0 = Some(RScalar::Dbl(f64::INFINITY))).map(|_| ()),
        Err(stop(messages::nig_prior_improper(
            &r_double_str(prior_default),
            "Inf"
        )))
    );
    // A grid is refused under the method, after the method's own stops.
    let refused = Err(Error::Unsupported(
        "prior_variance_grid with estimate_residual_method = \"NIG\"",
    ));
    let grid = |c: &mut CommonOptions| c.prior_variance_grid = Some(vec![0.5, 4.0]);
    assert_eq!(nig(grid).map(|_| ()), refused);
    assert_eq!(
        nig(|c| {
            grid(c);
            c.alpha0 = Some(RScalar::Dbl(0.0));
        })
        .map(|_| ()),
        Err(stop(messages::nig_prior_improper(
            "0",
            &r_double_str(prior_default)
        )))
    );
    // Without the method, alpha0 and beta0 are dropped as R sets them to NULL.
    let plain = validated(|c| c.alpha0 = Some(RScalar::Dbl(3.0))).unwrap();
    assert_eq!(plain.nig, None);
}

#[test]
fn data_control_validation_matches_susie_rss_control() {
    assert_eq!(RssControl::default().validate(), Ok(()));
    let bad_p = RssControl {
        mixture_reference_p: 0.0,
        ..RssControl::default()
    };
    assert_eq!(bad_p.validate(), Err(stop(messages::MIXTURE_P_INVALID)));
    let bad_tol = RssControl {
        r_tol: -1.0,
        sensitivity_threshold: f64::NAN,
        ..RssControl::default()
    };
    assert_eq!(
        bad_tol.validate(),
        Err(stop(
            "sensitivity_threshold must be a single nonnegative finite numeric value."
        ))
    );
    let bad_a = RssControl {
        artifact_threshold: 1.5,
        ..RssControl::default()
    };
    assert_eq!(
        bad_a.validate(),
        Err(stop(messages::ARTIFACT_THRESHOLD_INVALID))
    );
}
