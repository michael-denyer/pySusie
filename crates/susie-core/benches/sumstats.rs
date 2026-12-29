//! PR4's perf probe on the Rust side: `susie_rss(z, R, n, L = 10)` on the `z`, `R` and `n` that
//! `oracle/sumstats/perf.R <dataset> <dump-dir>` wrote.
//!
//!   SUSIE_SUMSTATS_PERF=<dump-dir> cargo bench -p susie-core --bench sumstats
//!
//! Runs the fit once untimed, then once timed, as `oracle/sumstats/perf.R` does, and prints
//! `rust_seconds`, the iteration count and final ELBO of the timed fit, the products with the LD
//! matrix it computed and the ones it reused where R computes them again, and the process's peak
//! resident memory from `/proc/self/status`.

#[cfg(all(oracle_profile, not(kani)))]
fn main() {
    use susie_core::data::{Matrix, RNum, RssInput, RssOptions, Vector};
    use susie_core::fit::{FitContext, Passes, susie_rss};
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;
    use susie_test_harness::perf;

    let dir = perf::dump_dir("SUSIE_SUMSTATS_PERF");
    let n: i32 = perf::number(&dir.join("n.txt"));
    let z = perf::doubles(&dir.join("z.f64"));
    let r = perf::doubles(&dir.join("R.f64"));
    let p = z.len();
    let mut opts = RssOptions::default();
    opts.common.l = Some(10.0);
    let mut passes = Passes::default();
    let fit = || {
        let input = RssInput {
            z: Some(Vector::new(z.as_slice()).into()),
            r: Some(
                Matrix::new(p, p, r.as_slice(), None)
                    .expect("valid R")
                    .into(),
            ),
            n: Some(RNum::Int(n).into()),
            ..RssInput::default()
        };
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: Some(&mut passes),
        };
        susie_rss::<P>(input, &opts, &mut ctx).expect("the fit succeeds")
    };
    let (seconds, timed) = perf::time_after_warmup(fit);
    perf::print_fit(seconds, &timed);
    println!("rust_products_computed {}", passes.computed);
    println!("rust_products_reused {}", passes.reused);
    perf::print_peak_rss();
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() {
    eprintln!("the sumstats bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
