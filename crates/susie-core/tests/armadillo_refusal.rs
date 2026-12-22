//! The macOS arm64 profile refuses susieR's Armadillo code, `mr.ash`, `mr.ash.rss` and
//! SuSiE-ash, at every entry point and before it computes anything. The refusal follows the
//! profile, not the host, so these run everywhere.

use susie_core::data::params::{IndividualOptions, RssOptions, SsOptions, Unmappable};
use susie_core::data::{Error, Matrix, RNum, RssInput, Vector};
use susie_core::fit::{FitContext, susie, susie_rss, susie_ss};
use susie_core::mrash::{MrAshOptions, MrAshRssOptions, UpdateOrder, mr_ash, mr_ash_rss};
use susie_core::rmath::arma::rng::ArmaRng;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::{Aarch64Darwin, Binary64, OracleProfile};
use susie_core::rmath::rng::MersenneTwister;

const ASH: [Unmappable; 2] = [Unmappable::Ash, Unmappable::AshFilterArchived];

fn assert_refused<T>(what: &str, result: Result<T, Error>) {
    let expected = Aarch64Darwin::ARMADILLO_REFUSAL.expect("the macOS profile refuses");
    match result {
        Err(Error::Unsupported(option)) => assert_eq!(option, expected, "{what}"),
        Err(other) => panic!("{what}: {other}"),
        Ok(_) => panic!("{what}: a result"),
    }
}

/// Five rows and three columns of plain values.
fn x() -> Vec<f64> {
    (0..15).map(|i| f64::from(i * 7 % 11) - 4.5).collect()
}

#[test]
fn macos_profile_refuses_mr_ash_and_mr_ash_rss() {
    let x = x();
    let y = [0.3, -1.2, 2.1, 0.4, -0.7];
    let mut rng = ArmaRng::new();
    let mut log = Vec::new();
    let mut opts = MrAshOptions {
        update_order: UpdateOrder::Random(&mut rng),
        ..MrAshOptions::default()
    };
    let refused = mr_ash::<Aarch64Darwin>(
        MatRef::new(5, 3, &x).expect("5 by 3"),
        &y,
        &mut opts,
        &mut log,
    );
    assert_refused("mr_ash", refused);
    // Before any computation: Armadillo's generator has not moved and nothing was logged.
    assert_eq!(rng.drawn(), 0);
    assert!(log.is_empty());

    let r = [1.0, 0.2, 0.2, 1.0];
    let refused = mr_ash_rss::<Aarch64Darwin>(
        &[0.5, -0.1],
        &[0.1, 0.1],
        MatRef::new(2, 2, &r).expect("2 by 2"),
        Some(1.0),
        100.0,
        &[0.0, 0.1, 1.0],
        &[0.5, 0.25, 0.25],
        &MrAshRssOptions::default(),
    );
    assert_refused("mr_ash_rss", refused);
}

#[test]
fn macos_profile_refuses_both_ash_options_in_susie_susie_ss_and_susie_rss() {
    let x = x();
    let y = [0.3, -1.2, 2.1, 0.4, -0.7];
    let xtx = [4.0, 1.0, 0.5, 1.0, 4.0, 0.2, 0.5, 0.2, 4.0];
    let r = [1.0, 0.2, 0.1, 0.2, 1.0, 0.3, 0.1, 0.3, 1.0];
    for unmappable in ASH {
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        let name = unmappable.r_str();

        let mut opts = IndividualOptions::default();
        opts.common.unmappable_effects = unmappable;
        let matrix = Matrix::new(5, 3, &x[..], None).expect("5 by 3");
        let refused = susie::<Aarch64Darwin>(matrix, Vector::new(&y[..]), &opts, &mut ctx);
        assert_refused(&format!("susie, {name}"), refused);

        let mut opts = SsOptions::default();
        opts.common.unmappable_effects = unmappable;
        let refused = susie_ss::<Aarch64Darwin>(
            Matrix::new(3, 3, &xtx[..], None).expect("3 by 3"),
            Vector::new(&[1.0, -0.5, 0.2][..]),
            5.0,
            RNum::Dbl(5.0).into(),
            &opts,
            &mut ctx,
        );
        assert_refused(&format!("susie_ss, {name}"), refused);

        let mut opts = RssOptions::default();
        opts.common.unmappable_effects = unmappable;
        let input = RssInput {
            z: Some(Vector::new(&[2.0, -1.0, 0.5][..]).into()),
            r: Some(Matrix::new(3, 3, &r[..], None).expect("3 by 3").into()),
            n: Some(RNum::Dbl(500.0).into()),
            ..RssInput::default()
        };
        let refused = susie_rss::<Aarch64Darwin>(input, &opts, &mut ctx);
        assert_refused(&format!("susie_rss, {name}"), refused);
        assert!(log.is_empty(), "{name}: {log:?}");
    }
}

/// Every other profile keeps them: the refusal is the macOS oracle's alone.
#[test]
fn other_profiles_do_not_refuse_the_armadillo_code() {
    assert_eq!(Binary64::ARMADILLO_REFUSAL, None);
    #[cfg(all(target_arch = "x86_64", target_os = "linux", not(kani)))]
    assert_eq!(
        <susie_core::rmath::profile::X86_64Linux as OracleProfile>::ARMADILLO_REFUSAL,
        None
    );
}
