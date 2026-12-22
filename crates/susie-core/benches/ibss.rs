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
    use std::path::PathBuf;
    use std::time::Instant;

    use susie_core::data::{IndividualOptions, Matrix, Vector};
    use susie_core::fit::{FitContext, susie};
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;

    let dir = PathBuf::from(
        std::env::var_os("SUSIE_IBSS_PERF").expect("SUSIE_IBSS_PERF names the dump directory"),
    );
    let doubles = |name: &str| -> Vec<f64> {
        let path = dir.join(name);
        std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect()
    };
    let dim: Vec<usize> = std::fs::read_to_string(dir.join("dim.txt"))
        .expect("dim.txt")
        .lines()
        .map(|l| l.trim().parse().expect("a dimension"))
        .collect();
    let (x, y) = (doubles("X.f64"), doubles("y.f64"));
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
    std::hint::black_box(fit());
    let start = Instant::now();
    let timed = fit();
    println!("rust_seconds {:.4}", start.elapsed().as_secs_f64());
    println!(
        "rust_niter {}",
        timed
            .niter
            .expect("a full fit always has an iteration count")
    );
    println!("rust_elbo {:?}", timed.elbo.last().expect("one iteration"));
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
    eprintln!("the ibss bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
