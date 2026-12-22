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
    use std::path::PathBuf;
    use std::time::Instant;

    use susie_core::data::{Matrix, RNum, RssInput, RssOptions, Vector};
    use susie_core::fit::{FitContext, Passes, susie_rss};
    use susie_core::rmath::profile::Host as P;
    use susie_core::rmath::rng::MersenneTwister;

    let dir = PathBuf::from(
        std::env::var_os("SUSIE_SUMSTATS_PERF")
            .expect("SUSIE_SUMSTATS_PERF names the dump directory"),
    );
    let doubles = |name: &str| -> Vec<f64> {
        let path = dir.join(name);
        std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect()
    };
    let n: i32 = std::fs::read_to_string(dir.join("n.txt"))
        .expect("n.txt")
        .trim()
        .parse()
        .expect("a sample size");
    let (z, r) = (doubles("z.f64"), doubles("R.f64"));
    let p = z.len();
    let mut opts = RssOptions::default();
    opts.common.l = Some(10.0);
    let mut passes = Passes::default();
    let mut fit = || {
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
    println!("rust_products_computed {}", passes.computed);
    println!("rust_products_reused {}", passes.reused);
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
    eprintln!("the sumstats bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
