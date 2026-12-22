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
    use std::path::PathBuf;
    use std::time::Instant;

    use susie_core::data::{Matrix, RNum, SsOptions, Vector};
    use susie_core::fit::{FitContext, susie_ss};
    use susie_core::rmath::blas;
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;

    let dir = PathBuf::from(
        std::env::var_os("SUSIE_REFINE_PERF").expect("SUSIE_REFINE_PERF names the dump directory"),
    );
    let doubles = |name: &str| -> Vec<f64> {
        let path = dir.join(name);
        std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect()
    };
    let number = |name: &str| -> f64 {
        std::fs::read_to_string(dir.join(name))
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let (xtx, xty) = (doubles("XtX.f64"), doubles("Xty.f64"));
    let (yty, n) = (number("yty.txt"), number("n.txt"));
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
    let timed_fit = || {
        std::hint::black_box(fit());
        let start = Instant::now();
        let timed = fit();
        (start.elapsed().as_secs_f64(), timed)
    };
    let threads = std::env::var("SUSIE_REFINE_THREADS")
        .ok()
        .map(|t| t.parse::<usize>().expect("a thread count"));
    let (seconds, timed) = match threads {
        Some(t) => blas::with_thread_budget(t, timed_fit),
        None => timed_fit(),
    };
    println!("rust_seconds {seconds:.4}");
    println!(
        "rust_niter {}",
        timed
            .niter
            .expect("a full fit always has an iteration count")
    );
    println!("rust_elbo {:?}", timed.elbo.last().expect("one iteration"));
    println!("rust_threads {}", threads.unwrap_or_else(blas::max_threads));
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let peak: String = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .expect("VmHWM")
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    println!("rust_peak_kb {peak}");
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() {
    eprintln!("the refine bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
