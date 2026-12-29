//! PR7's perf probe on the Rust side: `susie_ss(XtX, Xty, yty, n, refine = TRUE)` on the
//! sufficient statistics that `oracle/m2a/perf.R <dump-dir>` wrote.
//!
//!   SUSIE_REFINE_PERF=<dump-dir> cargo bench -p susie-core --bench refine
//!
//! Runs the fit once untimed, then once timed, as `oracle/m2a/perf.R` does, and prints
//! `rust_seconds`, the iteration count and final ELBO of the timed fit and the process's peak
//! resident memory from `/proc/self/status`. `SUSIE_REFINE_THREADS=<n>` sets the thread budget;
//! with 1 the candidates of each refinement step run one after another.

#[cfg(all(oracle_profile, not(kani)))]
fn main() {
    use susie_core::data::{Matrix, RNum, SsOptions, Vector};
    use susie_core::fit::{FitContext, susie_ss};
    use susie_core::rmath::blas;
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;
    use susie_test_harness::perf;

    let dir = perf::dump_dir("SUSIE_REFINE_PERF");
    let xtx = perf::doubles(&dir.join("XtX.f64"));
    let xty = perf::doubles(&dir.join("Xty.f64"));
    let yty: f64 = perf::number(&dir.join("yty.txt"));
    let n: f64 = perf::number(&dir.join("n.txt"));
    let p = xty.len();
    let refine = std::env::var_os("SUSIE_REFINE_OFF").is_none();
    let mut opts = SsOptions::default();
    opts.common.refine = refine;
    let fit = || {
        let mut rng = MersenneTwister::set_seed(1);
        let mut log = Vec::new();
        let mut ctx = FitContext {
            rng: &mut rng,
            log: &mut log,
            trace: None,
            passes: None,
        };
        susie_ss::<P>(
            Matrix::new(p, p, xtx.as_slice(), None).expect("valid XtX"),
            Vector::new(xty.as_slice()),
            yty,
            RNum::Dbl(n).into(),
            &opts,
            &mut ctx,
        )
        .expect("the fit succeeds")
    };
    let timed_fit = || perf::time_after_warmup(fit);
    let threads = std::env::var("SUSIE_REFINE_THREADS")
        .ok()
        .map(|t| t.parse::<usize>().expect("a thread count"));
    let (seconds, timed) = match threads {
        Some(t) => blas::with_thread_budget(t, timed_fit),
        None => timed_fit(),
    };
    perf::print_fit(seconds, &timed);
    println!("rust_threads {}", threads.unwrap_or_else(blas::max_threads));
    perf::print_peak_rss();
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() {
    eprintln!("the refine bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
