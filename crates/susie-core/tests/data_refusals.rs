//! The constructors refuse unsupported option combinations with `Unsupported` and refuse inputs R
//! would only reject later with `Invalid`.
#![cfg(all(oracle_profile, not(kani)))]

use susie_core::data::params::{RFinite, RMismatch, ResidualMethod};
use susie_core::data::{
    ColMeansInput, Error, IndividualOptions, Matrix, RNum, RScalar, RssInput, RssOptions,
    SsOptions, Vector, individual_data_constructor, sufficient_stats_constructor,
    summary_stats_constructor, trend_filter_constructor,
};
use susie_core::rmath::profile::Host as P;

fn unsupported(option: &'static str) -> Error {
    Error::Unsupported(option)
}

fn identity(p: usize) -> Vec<f64> {
    (0..p * p)
        .map(|k| if k % (p + 1) == 0 { 1.0 } else { 0.0 })
        .collect()
}

#[test]
fn data_individual_refuses_out_of_milestone_options() {
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let y = [1.0, 2.0, 0.5, -1.0];
    let run = |opts: &IndividualOptions, y: &[f64]| {
        let xm = Matrix::new(4, 3, x.as_slice(), None).unwrap();
        individual_data_constructor::<P>(xm, Vector::new(y), opts, &mut Vec::new()).err()
    };
    let z = IndividualOptions {
        compute_univariate_zscore: true,
        ..IndividualOptions::default()
    };
    assert_eq!(run(&z, &y), None);
    let mut refine = IndividualOptions::default();
    refine.common.refine = true;
    refine.common.l_greedy = Some(RScalar::Dbl(2.0));
    assert_eq!(run(&refine, &y), None);
    let mut extension = IndividualOptions::default();
    extension.common.cs_extension_corr = Some(RScalar::Dbl(0.9));
    assert_eq!(run(&extension, &y), None);
    let mut track = IndividualOptions::default();
    track.common.track_fit = true;
    assert_eq!(run(&track, &y), None);
    assert!(matches!(
        run(&IndividualOptions::default(), &y[..3]),
        Some(Error::Invalid(_))
    ));
    assert_eq!(run(&IndividualOptions::default(), &y), None);
}

#[test]
fn data_ss_refuses_out_of_milestone_options() {
    let xtx = identity(3);
    let xty = [0.1, 0.2, 0.3];
    let run = |opts: &SsOptions| {
        let m = Matrix::new(3, 3, xtx.as_slice(), None).unwrap();
        sufficient_stats_constructor::<P>(
            m,
            Vector::new(&xty[..]),
            4.0,
            RNum::Int(10).into(),
            opts,
            &mut Vec::new(),
        )
        .err()
    };
    let maf = SsOptions {
        maf: Some(vec![0.1; 3]),
        ..SsOptions::default()
    };
    assert_eq!(run(&maf), None);
    let check = SsOptions {
        check_input: true,
        ..SsOptions::default()
    };
    assert_eq!(run(&check), None);
    let mut track = SsOptions::default();
    track.common.track_fit = true;
    assert_eq!(run(&track), None);
    let fine = SsOptions {
        x_colmeans: ColMeansInput::Values(Vector::new(vec![0.0])),
        ..SsOptions::default()
    };
    assert_eq!(run(&fine), None);
    // R reads NA past the end of a short prior_weights and fails later; the port refuses it.
    let mut short = SsOptions {
        maf: Some(vec![0.1; 3]),
        ..SsOptions::default()
    };
    short.common.prior_weights = Some(Vector::new(vec![0.5, 0.5]));
    assert!(matches!(run(&short), Some(Error::Invalid(_))));
}

/// A non-square XtX that `Rfast::is.symmetric` calls symmetric, or reads past the end of, makes
/// R build a data object around it without stopping (checked on the oracle for the 3 by 2 case:
/// R returns a 2 by 3 `XtX`). The port refuses it.
#[test]
fn data_ss_refuses_non_square_xtx_that_r_accepts() {
    let run = |nrow: usize, xtx: &[f64], xty: &[f64]| {
        let m = Matrix::new(nrow, xtx.len() / nrow, xtx, None).unwrap();
        let mut log = Vec::new();
        let err = sufficient_stats_constructor::<P>(
            m,
            Vector::new(xty),
            3.0,
            RNum::Dbl(10.0).into(),
            &SsOptions::default(),
            &mut log,
        )
        .err();
        (err, log)
    };
    // Tall with a symmetric top block, and 1 by 2: Rfast says symmetric.
    for (nrow, xtx, xty) in [
        (3, &[1.0, 0.5, 9.0, 0.5, 1.0, 9.0][..], &[1.0, 2.0][..]),
        (1, &[1.0, 2.0][..], &[1.0, 2.0][..]),
        // 1 by 3: Rfast reads past the end.
        (1, &[1.0, 1.0, 1.0][..], &[1.0, 2.0, 3.0][..]),
    ] {
        let (err, log) = run(nrow, xtx, xty);
        assert!(
            matches!(err, Some(Error::Invalid(_))),
            "{nrow} rows: {err:?}"
        );
        assert!(log.is_empty(), "{log:?}");
    }
    // Tall with an asymmetric top block: R warns and stops, and so does the port.
    let (err, log) = run(3, &[1.0, 0.5, 9.0, 0.7, 1.0, 9.0], &[1.0, 2.0]);
    assert_eq!(err, Some(Error::Stop("non-conformable arrays".into())));
    assert_eq!(log.len(), 1);
}

#[test]
fn data_ss_borrows_xtx_until_it_changes() {
    let xtx = identity(3);
    let xty = [0.1, 0.2, 0.3];
    let opts = SsOptions {
        common: susie_core::data::CommonOptions {
            standardize: false,
            ..susie_core::data::CommonOptions::susie_ss()
        },
        ..SsOptions::default()
    };
    let m = Matrix::new(3, 3, xtx.as_slice(), None).unwrap();
    let built = sufficient_stats_constructor::<P>(
        m,
        Vector::new(&xty[..]),
        4.0,
        RNum::Int(10).into(),
        &opts,
        &mut Vec::new(),
    )
    .unwrap();
    assert!(built.data.predictor.matrix().is_borrowed());
    let m = Matrix::new(3, 3, xtx.as_slice(), None).unwrap();
    let built = sufficient_stats_constructor::<P>(
        m,
        Vector::new(&xty[..]),
        4.0,
        RNum::Int(10).into(),
        &SsOptions::default(),
        &mut Vec::new(),
    )
    .unwrap();
    assert!(
        !built.data.predictor.matrix().is_borrowed(),
        "standardize copies XtX once"
    );
    // A bitwise symmetric XtX whose diagonal is n - 1 standardizes to itself, as the R of
    // susie_rss() without n does, where n is 2: nothing is copied.
    let m = Matrix::new(3, 3, xtx.as_slice(), None).unwrap();
    let built = sufficient_stats_constructor::<P>(
        m,
        Vector::new(&xty[..]),
        4.0,
        RNum::Int(2).into(),
        &SsOptions::default(),
        &mut Vec::new(),
    )
    .unwrap();
    assert!(built.data.predictor.matrix().is_borrowed());
    assert_eq!(built.data.scale.data[..], [1.0; 3]);
    // A zero mirrored by a negative zero passes R's symmetry check, and R's transpose swaps the
    // two, so that XtX is still copied.
    let signed = [1.0, 0.0, 0.0, -0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let m = Matrix::new(3, 3, &signed[..], None).unwrap();
    let built = sufficient_stats_constructor::<P>(
        m,
        Vector::new(&xty[..]),
        4.0,
        RNum::Int(2).into(),
        &SsOptions::default(),
        &mut Vec::new(),
    )
    .unwrap();
    let out = built.data.predictor.matrix();
    assert!(!out.is_borrowed());
    assert_eq!(out.get(0, 1).to_bits(), 0.0f64.to_bits());
    assert_eq!(out.get(1, 0).to_bits(), (-0.0f64).to_bits());
}

#[test]
fn data_rss_refuses_out_of_milestone_options() {
    let r = identity(3);
    let z = [1.0, -2.0, 0.5];
    let run = |opts: &RssOptions, with_x: bool| {
        let input = RssInput {
            z: Some(Vector::new(&z[..]).into()),
            r: (!with_x).then(|| Matrix::new(3, 3, r.as_slice(), None).unwrap().into()),
            x: with_x.then(|| Matrix::new(3, 3, r.as_slice(), None).unwrap()),
            n: Some(RNum::Dbl(100.0).into()),
            ..RssInput::default()
        };
        summary_stats_constructor::<P>(input, opts, &mut Vec::new()).err()
    };
    let base = RssOptions::default();
    assert_eq!(run(&base, true), None);
    let mut track = RssOptions::default();
    track.common.track_fit = true;
    assert_eq!(run(&track, false), None);
    let maf = RssOptions {
        maf: Some(vec![0.2; 3]),
        ..base.clone()
    };
    assert_eq!(run(&maf, false), None);
    // R_finite and R_mismatch are ported, with everything susie_rss combines them with.
    for opts in [
        RssOptions {
            r_finite: Some(RFinite::B(vec![500.0])),
            ..base.clone()
        },
        RssOptions {
            r_finite: Some(RFinite::False),
            ..base.clone()
        },
        RssOptions {
            r_mismatch: RMismatch::Eb,
            ..base.clone()
        },
    ] {
        assert_eq!(run(&opts, false), None);
    }
    let mut refined = RssOptions {
        r_mismatch: RMismatch::Eb,
        ..base.clone()
    };
    refined.common.refine = true;
    refined.common.l_greedy = Some(RScalar::Dbl(1.0));
    assert_eq!(run(&refined, false), None);
    let mut tracked = RssOptions {
        r_mismatch: RMismatch::EbMix,
        ..base.clone()
    };
    tracked.common.track_fit = true;
    assert_eq!(run(&tracked, false), None);
    let mut p = base.clone();
    p.control.mixture_reference_p = 1e-6;
    assert_eq!(run(&p, false), None);
    let mut check = base.clone();
    check.control.check_input = true;
    assert_eq!(run(&check, false), None);
    assert_eq!(run(&base, false), None);
}

/// With `maf`, an `R` that has fewer columns than `z` has entries makes R's `R[id, id]` stop
/// with "subscript out of bounds". The port refuses it with the same text.
#[test]
fn data_rss_refuses_a_maf_index_past_r() {
    let r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let z = [1.0, 2.0, 0.5];
    let input = RssInput {
        z: Some(Vector::new(&z[..]).into()),
        r: Some(Matrix::new(3, 2, &r[..], None).unwrap().into()),
        n: Some(RNum::Dbl(100.0).into()),
        ..RssInput::default()
    };
    let opts = RssOptions {
        maf: Some(vec![0.2; 3]),
        ..RssOptions::default()
    };
    assert_eq!(
        summary_stats_constructor::<P>(input, &opts, &mut Vec::new()).err(),
        Some(Error::Invalid("subscript out of bounds".to_string()))
    );
}

/// The NIG method is supported, except where susieR itself fails by accident (a null column,
/// a trend-filtering basis) and with the finite-reference options, which PR9e decides.
#[test]
fn data_nig_refuses_what_susier_cannot_run() {
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let y = [1.0, 2.0, 0.5, -1.0];
    let mut nig = IndividualOptions::default();
    nig.common.estimate_residual_method = ResidualMethod::Nig;
    let individual = |opts: &IndividualOptions| {
        let xm = Matrix::new(4, 3, x.as_slice(), None).unwrap();
        individual_data_constructor::<P>(xm, Vector::new(&y[..]), opts, &mut Vec::new()).err()
    };
    assert_eq!(individual(&nig), None);
    let mut null = nig.clone();
    null.common.null_weight = 0.1;
    assert_eq!(
        individual(&null),
        Some(unsupported(
            "null_weight with estimate_residual_method = \"NIG\""
        ))
    );
    // A weight R rejects reaches R's own error, not the refusal.
    let mut invalid = nig.clone();
    invalid.common.null_weight = 1.5;
    assert!(matches!(individual(&invalid), Some(Error::Stop(_))));
    assert_eq!(
        trend_filter_constructor::<P>(Vector::new(&y[..]), 0, &nig, &mut Vec::new()).err(),
        Some(unsupported(
            "susie_trendfilter with estimate_residual_method = \"NIG\""
        ))
    );

    let r = identity(3);
    let z = [1.0, 2.0, 0.5];
    let rss = |opts: &RssOptions| {
        let input = RssInput {
            z: Some(Vector::new(&z[..]).into()),
            r: Some(Matrix::new(3, 3, r.as_slice(), None).unwrap().into()),
            n: Some(RNum::Dbl(100.0).into()),
            ..RssInput::default()
        };
        summary_stats_constructor::<P>(input, opts, &mut Vec::new()).err()
    };
    let mut plain = RssOptions::default();
    plain.common.estimate_residual_method = ResidualMethod::Nig;
    assert_eq!(rss(&plain), None);
    // NIG runs with the inflation of R_finite and R_mismatch as its tau.
    for opts in [
        RssOptions {
            r_finite: Some(RFinite::False),
            ..plain.clone()
        },
        RssOptions {
            r_finite: Some(RFinite::B(vec![500.0])),
            ..plain.clone()
        },
        RssOptions {
            r_mismatch: RMismatch::EbMix,
            ..plain
        },
    ] {
        assert_eq!(rss(&opts), None);
    }
}

#[test]
fn rss_rejects_a_matrix_and_list_for_the_same_reference() {
    for factor in [false, true] {
        let matrix = Matrix::new(2, 2, identity(2), None).unwrap();
        let (r, x, r_list, x_list) = if factor {
            (None, Some(matrix.clone()), None, Some(vec![matrix]))
        } else {
            (Some(matrix.clone()), None, Some(vec![matrix]), None)
        };
        let input = RssInput {
            r: r.map(Into::into),
            x,
            r_list,
            x_list,
            ..RssInput::default()
        };
        let result = summary_stats_constructor::<P>(input, &RssOptions::default(), &mut Vec::new());
        assert!(matches!(result, Err(Error::Invalid(_))));
    }
}

#[test]
fn rss_lambda_rejects_malformed_cached_eigenvectors() {
    use susie_core::rmath::lapack::Eigen;
    use susie_core::rmath::mat::Mat;
    use susie_core::rss_lambda::{Lambda, PanelArg, RssLambdaOptions, rss_lambda_constructor};
    let matrix = Matrix::new(2, 2, identity(2), None).unwrap();
    let eigen = Eigen {
        values: vec![1.0; 2],
        vectors: Mat::zeros(1, 2),
    };
    let opts = RssLambdaOptions {
        lambda: Some(Lambda::Value(1.0)),
        ..Default::default()
    };
    let result = rss_lambda_constructor::<P>(
        Some(Vector::new(vec![4.0, 1.0])),
        Some(PanelArg::Matrix(matrix)),
        Some(&eigen),
        None,
        Some(RNum::Int(100)),
        &opts,
        &mut Vec::new(),
    );
    assert_eq!(
        result.err(),
        Some(Error::Stop("non-conformable arguments".into()))
    );
}

#[test]
fn public_workhorses_apply_the_constructed_unmappable_effects_model() {
    use susie_core::data::params::Unmappable;
    use susie_core::fit::{FitContext, susie_workhorse, susie_workhorse_ss};
    use susie_core::rmath::rng::MersenneTwister;
    let mut rng = MersenneTwister::set_seed(3);
    let mut log = Vec::new();
    let mut ctx = FitContext {
        rng: &mut rng,
        log: &mut log,
        trace: None,
        passes: None,
    };
    let mut individual = IndividualOptions::default();
    individual.common.unmappable_effects = Unmappable::Inf;
    individual.common.l = Some(1.0);
    individual.common.max_iter = Some(1.0);
    let x = Matrix::new(4, 2, vec![1., 2., 3., 0., 1., -1., 0.5, 1.5], None).unwrap();
    let y = Vector::new(vec![1., 1.5, 2.5, 0.]);
    let built = individual_data_constructor::<P>(x, y, &individual, ctx.log).unwrap();
    assert!(
        susie_workhorse::<P>(&built.data, &built.params, &mut ctx)
            .unwrap()
            .unmappable
            .inf()
            .is_some()
    );

    let opts = SsOptions {
        common: individual.common,
        ..Default::default()
    };
    let built = sufficient_stats_constructor::<P>(
        Matrix::new(2, 2, identity(2), None).unwrap(),
        Vector::new(vec![1., 0.4]),
        4.,
        RNum::Int(10).into(),
        &opts,
        ctx.log,
    )
    .unwrap();
    assert!(
        susie_workhorse_ss::<P>(&built.data, &built.params, &mut ctx)
            .unwrap()
            .unmappable
            .inf()
            .is_some()
    );
}
