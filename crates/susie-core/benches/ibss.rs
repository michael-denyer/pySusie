//! PR3's perf probe on the Rust side: `susie(X, y, L = 10)` on the `X` and `y` that
//! `oracle/ibss/perf.R <dataset> <dump-dir>` wrote.
//!
//!   SUSIE_IBSS_PERF=<dump-dir> cargo bench -p susie-core --bench ibss
//!
//! Runs the fit once untimed, then once timed, as `oracle/ibss/perf.R` does, and prints
//! `rust_seconds`, the iteration count and final ELBO of the timed fit, and the process's peak
//! resident memory from `/proc/self/status`.

#[cfg(all(oracle_profile, not(kani)))]
fn main() {
    use susie_core::data::{IndividualOptions, Matrix, Vector};
    use susie_core::fit::{FitContext, susie};
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;
    use susie_test_harness::perf;

    let dir = perf::dump_dir("SUSIE_IBSS_PERF");
    let dim: Vec<usize> = perf::numbers(&dir.join("dim.txt"));
    let x = perf::doubles(&dir.join("X.f64"));
    let y = perf::doubles(&dir.join("y.f64"));
    let mut opts = IndividualOptions::default();
    opts.common.l = Some(10.0);
    let fit = || {
        let xm = Matrix::new(dim[0], dim[1], x.as_slice(), None).expect("valid X");
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        susie::<P>(xm, Vector::new(y.as_slice()), &opts, &mut ctx).expect("the fit succeeds")
    };
    let (seconds, timed) = perf::time_after_warmup(fit);
    perf::print_fit(seconds, &timed);
    perf::print_peak_rss();
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() {
    eprintln!("the ibss bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
