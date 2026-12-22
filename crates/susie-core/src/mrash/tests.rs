//! Unit tests for `mr.ash`, `mr.ash.rss`, orderings, and posterior helpers.
//!
//! Original work: unit tests for the `mrash` module.

use super::*;
use crate::data::messages::{Class, Error};
use crate::rmath::arma::rng::ArmaRng;
use crate::rmath::cfmt::format_exp;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::profile::Binary64 as Profile;

#[test]
fn format_exp_2_pads_the_exponent_as_c_does() {
    assert_eq!(format_exp(1.0 / 25.0, 2), "4.00e-02");
    assert_eq!(format_exp(0.5, 2), "5.00e-01");
    assert_eq!(format_exp(1.0, 2), "1.00e+00");
    assert_eq!(format_exp(1.0 / 3.0, 2), "3.33e-01");
}

#[test]
fn path_order_follows_susier_when_a_column_is_all_new() {
    // Row 0 is the intercept. Variable 1 enters first; the second column holds only the
    // new variable 2, which susieR's negative index drops; the third holds 1 and 0.
    let coefficients = [
        0.0, 0.0, 1.0, 0.0, // penalty 1
        0.0, 0.0, 0.0, 1.0, // penalty 2
        0.0, 1.0, 1.0, 0.0, // penalty 3
    ];
    let m = MatRef::new(4, 3, &coefficients).expect("4 by 3");
    assert_eq!(path_order(m).expect("an order"), [1, 0, 2]);
}

/// `oracle/probes/mrash-refusals.R`: R stops on `seq(1, p)[-NULL]` and on `dim()` of the
/// vector that `coef(fit)[-1, ]` drops to.
#[test]
fn path_order_refuses_where_r_fails_by_accident() {
    let refused = |rows: usize, cols: usize, data: &[f64]| {
        let m = MatRef::new(rows, cols, data).expect("the shape fits");
        matches!(path_order(m), Err(Error::Unsupported(_)))
    };
    assert!(refused(4, 2, &[0.0; 8]));
    assert!(refused(4, 1, &[0.0, 1.0, 0.0, 0.0]));
    assert!(refused(2, 3, &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
}

#[test]
fn path_order_drops_a_nan_coefficient_as_which_does() {
    // Row 0 is the intercept. Variable 1 enters first, then 2; the NaN of variable 0 is not
    // an entry, so it comes last with the variables that never enter.
    let coefficients = [
        0.0,
        0.0,
        1.0,
        0.0, // penalty 1
        0.0,
        f64::NAN,
        1.0,
        1.0, // penalty 2
    ];
    let m = MatRef::new(4, 2, &coefficients).expect("4 by 2");
    assert_eq!(path_order(m).expect("an order"), [1, 2, 0]);
}

/// An 8 by 3 design whose first column is constant, and a response.
fn constant_first_column() -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![2.0; 8];
    x.extend([0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.0, 0.1]);
    x.extend([1.1, 0.2, -0.7, -1.3, 0.6, 2.2, -0.5, 0.4]);
    let y = vec![0.5, -1.0, 1.4, 2.0, -0.3, 1.9, -2.2, 0.6];
    (x, y)
}

fn refusal(result: Result<MrAshFit, Error>) -> String {
    match result {
        Err(Error::Unsupported(option)) => option.to_string(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// R draws `random_order(p, max.iter)` before `caisa_cpp` fails on `pi` of the wrong length,
/// so the next random fit in the session starts from where that draw left the stream.
#[test]
fn a_refused_random_fit_moves_the_generator_as_r_does() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 2, &x[8..]).expect("8 by 2");
    let mut rng = ArmaRng::new();
    let mut opts = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        max_iter: 7.0,
        pi: Some(&[0.5, 0.5]),
        ..MrAshOptions::default()
    };
    let refused = refusal(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()));
    assert!(refused.starts_with("pi whose length"), "{refused}");
    let mut expected = ArmaRng::new();
    expected.random_order(2, 7);
    assert_eq!(rng.next_u64(), expected.next_u64());

    // R stops on `X %*% beta` before it draws.
    let mut rng = ArmaRng::new();
    let mut stopped = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        max_iter: 7.0,
        pi: Some(&[0.5, 0.5]),
        beta_init: Some(&[1.0, 2.0, 3.0]),
        ..MrAshOptions::default()
    };
    let result = mr_ash::<Profile>(x, &y, &mut stopped, &mut Vec::new());
    assert!(matches!(result, Err(Error::Stop(_))), "{result:?}");
    assert_eq!(rng.next_u64(), ArmaRng::new().next_u64());
}

fn stop_text(result: Result<MrAshFit, Error>) -> String {
    match result {
        Err(Error::Stop(text)) => text,
        other => panic!("expected R's stop, got {other:?}"),
    }
}

#[test]
fn empty_standardized_initial_coefficients_stop_before_the_random_order() {
    let x = MatRef::new(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut rng = ArmaRng::new();
    let mut opts = MrAshOptions {
        beta_init: Some(&[]),
        standardize: true,
        update_order: UpdateOrder::Random(&mut rng),
        ..MrAshOptions::default()
    };
    let result = mr_ash::<Profile>(x, &[1.0, 2.0], &mut opts, &mut Vec::new());
    assert_eq!(stop_text(result), "non-conformable arguments");
    assert_eq!(rng.next_u64(), ArmaRng::new().next_u64());
}

#[test]
fn empty_posterior_dimensions_and_max_warnings_match_r() {
    for (p, k, warnings) in [(0, 0, 1), (2, 0, 2), (0, 2, 0)] {
        let x = Mat::zeros(3, p);
        let variables = vec![1.0; p];
        let components = vec![1.0; k];
        let parts = PosteriorParts {
            x: x.as_ref(),
            y: &[1.0, 2.0, 3.0],
            w: &variables,
            sa2: &components,
            beta: &variables,
            sigma2: 1.0,
            pi: &components,
        };
        let mut log = Vec::new();
        let posterior = get_full_posterior_with_messages::<Profile>(&parts, &mut log).unwrap();
        for m in [posterior.phi, posterior.m, posterior.s2] {
            assert_eq!((m.nrow(), m.ncol()), (p, k));
        }
        assert_eq!(log.len(), warnings);
        assert!(log.iter().all(|w| w.class == Class::Warning
            && w.text == "no non-missing arguments to max; returning -Inf"));
    }
}

#[test]
fn univar_order_recycles_column_norms_for_a_row_vector_response() {
    let x = MatRef::new(1, 2, &[1.0, 2.0]).unwrap();
    assert_eq!(
        univar_order::<Profile>(x, &[1.0, 2.0]).unwrap(),
        [2, 0, 3, 1]
    );
    assert!(univar_order::<Profile>(x, &[]).unwrap().is_empty());
}

/// `oracle/probes/mrash-refusals.R`: `y - X %*% beta` stops on a longer `y` before
/// `random_order` draws.
#[test]
fn a_longer_y_without_an_intercept_stops_before_it_draws() {
    let (x, mut y) = constant_first_column();
    y.push(0.0);
    let x = MatRef::new(8, 2, &x[8..]).expect("8 by 2");
    let mut rng = ArmaRng::new();
    let mut opts = MrAshOptions {
        intercept: false,
        update_order: UpdateOrder::Random(&mut rng),
        ..MrAshOptions::default()
    };
    let text = stop_text(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()));
    assert_eq!(
        text,
        "dims [product 8] do not match the length of object [9]"
    );
    assert_eq!(rng.next_u64(), ArmaRng::new().next_u64());
}

/// `oracle/probes/mrash-refusals.R`: `rep(o, max.iter)` rejects NaN and -1, and
/// `random_order` rejects NaN as cpp11 does.
#[test]
fn max_iter_stops_as_rep_or_cpp11_does() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 2, &x[8..]).expect("8 by 2");
    let run = |max_iter: f64, update_order: UpdateOrder<'_>| {
        let mut opts = MrAshOptions {
            max_iter,
            update_order,
            ..MrAshOptions::default()
        };
        stop_text(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()))
    };
    assert_eq!(
        run(f64::NAN, UpdateOrder::Sequential),
        "invalid 'times' argument"
    );
    for t in [f64::INFINITY, (1u64 << 52) as f64] {
        assert_eq!(run(t, UpdateOrder::Sequential), "invalid 'times' argument");
    }
    assert_eq!(
        run(f64::INFINITY, UpdateOrder::Listed(&[])),
        "Expected single integer value"
    );
    assert_eq!(
        run(-1.0, UpdateOrder::Listed(&[1.0, 2.0])),
        "invalid 'times' argument"
    );
    assert_eq!(
        run(-0.5, UpdateOrder::Sequential),
        "Expected single integer value"
    );
    let mut rng = ArmaRng::new();
    assert_eq!(
        run(f64::NAN, UpdateOrder::Random(&mut rng)),
        "Expected single integer value"
    );
}

#[test]
fn a_random_order_longer_than_an_int_is_refused_before_it_draws() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 3, &x).expect("8 by 3");
    let mut rng = ArmaRng::new();
    let mut opts = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        max_iter: f64::from(i32::MAX / 2),
        ..MrAshOptions::default()
    };
    let refused = refusal(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()));
    assert!(refused.contains("above 2^31 - 1"), "{refused}");
    assert_eq!(rng.next_u64(), ArmaRng::new().next_u64());
}

/// `scale` turns the constant column into 0 / 0, and R's fit is NaN with an `sa2` of NA.
#[test]
fn a_standardized_constant_column_is_refused() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 3, &x).expect("8 by 3");
    let mut opts = MrAshOptions {
        standardize: true,
        update_pi: false,
        ..MrAshOptions::default()
    };
    let refused = refusal(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()));
    assert!(refused.contains("standardize and a column"), "{refused}");
}

/// From `beta.init`, the centred constant column has `w = 0`, which makes every starting
/// mixture weight NaN, and without `update.pi` R returns a fit of NaN.
#[test]
fn a_fit_of_nan_is_refused() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 3, &x).expect("8 by 3");
    let mut opts = MrAshOptions {
        update_pi: false,
        beta_init: Some(&[0.1, 0.2, 0.3]),
        ..MrAshOptions::default()
    };
    let refused = refusal(mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()));
    assert!(refused.contains("not numbers"), "{refused}");
}

#[test]
fn the_order_r_holds_is_the_period_repeated() {
    let order = OrderUsed::Sequential { p: 3, max_iter: 2 };
    assert_eq!(order.to_vec(), [0, 1, 2, 0, 1, 2]);
}

/// A random-order fit draws `random_order(p, max.iter)` and nothing more, and the refusal of
/// `max.iter` below 1 draws nothing.
#[test]
fn a_random_fit_draws_its_order_and_a_max_iter_below_1_draws_none() {
    let (x, y) = constant_first_column();
    let x = MatRef::new(8, 2, &x[8..]).expect("8 by 2");
    let mut rng = ArmaRng::new();
    let mut opts = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        max_iter: 7.0,
        ..MrAshOptions::default()
    };
    mr_ash::<Profile>(x, &y, &mut opts, &mut Vec::new()).expect("a random-order fit");
    let mut expected = ArmaRng::new();
    expected.random_order(2, 7);
    assert_eq!(rng.next_u64(), expected.next_u64());

    let mut rng = ArmaRng::new();
    let mut below_1 = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        max_iter: 0.0,
        ..MrAshOptions::default()
    };
    let refused = refusal(mr_ash::<Profile>(x, &y, &mut below_1, &mut Vec::new()));
    assert_eq!(refused, "mr.ash with max.iter below 1");
    assert_eq!(rng.next_u64(), ArmaRng::new().next_u64());
}
