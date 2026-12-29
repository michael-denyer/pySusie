//! What the `ibss`, `refine` and `sumstats` benches of `susie-core` share: reading the inputs an
//! `oracle/**/perf.R` script dumped, timing one fit, and printing the fields that
//! `oracle/lib/perf-common.sh` reads.

use std::fmt::Debug;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use susie_core::fit::SusieFit;

/// The dump directory that the environment variable `var` names.
pub fn dump_dir(var: &str) -> PathBuf {
    std::env::var_os(var)
        .unwrap_or_else(|| panic!("{var} names the dump directory"))
        .into()
}

/// The little-endian doubles of the file at `path`.
pub fn doubles(path: &Path) -> Vec<f64> {
    fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
        .collect()
}

/// The numbers of the text file at `path`, which whitespace separates.
pub fn numbers<T: FromStr<Err: Debug>>(path: &Path) -> Vec<T> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .split_whitespace()
        .map(|n| {
            n.parse()
                .unwrap_or_else(|e| panic!("{}: {n:?}: {e:?}", path.display()))
        })
        .collect()
}

/// The one number the text file at `path` holds.
pub fn number<T: FromStr<Err: Debug>>(path: &Path) -> T {
    let mut all = numbers(path);
    assert_eq!(all.len(), 1, "{}: not one number", path.display());
    all.remove(0)
}

/// Runs `fit` once untimed, then once timed, as the oracle's scripts do. Returns the seconds and
/// the result of the timed run.
pub fn time_after_warmup<T>(mut fit: impl FnMut() -> T) -> (f64, T) {
    std::hint::black_box(fit());
    let start = Instant::now();
    let timed = fit();
    (start.elapsed().as_secs_f64(), timed)
}

/// Prints the time of a fit, with the iteration count and final ELBO that show it did the same
/// work as the other sides.
pub fn print_fit(seconds: f64, fit: &SusieFit) {
    println!("rust_seconds {seconds:.4}");
    println!(
        "rust_niter {}",
        fit.niter.expect("a full fit always has an iteration count")
    );
    println!("rust_elbo {:?}", fit.elbo.last().expect("one iteration"));
}

/// Prints the process's peak resident memory in kB from `/proc/self/status`, so on Linux only.
pub fn print_peak_rss() {
    let status = fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let peak: String = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .expect("VmHWM")
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    println!("rust_peak_kb {peak}");
}
