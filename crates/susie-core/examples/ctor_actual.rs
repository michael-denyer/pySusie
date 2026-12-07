//! Writes the port's result for every constructor golden case in a slice, for `parity check`.
//!
//!   ctor_actual <golden-slice-dir> <actual-slice-dir>
//!
//! The slice directory's name (`ctor-individual`, `ctor-ss`, `ctor-rss` or `ctor-perf`) picks the
//! constructor. Exits 1 when the port refuses a case for a reason R does not have, 2 on misuse.

#[cfg(all(oracle_profile, not(kani)))]
fn main() -> std::process::ExitCode {
    use std::path::PathBuf;

    use susie_core::rmath::profile::Host as P;
    use susie_test_harness::support::ctor_golden::{Entry, actual_case, case_dirs};

    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [golden_dir, actual_dir] = args.as_slice() else {
        eprintln!("usage: ctor_actual <golden-slice-dir> <actual-slice-dir>");
        return std::process::ExitCode::from(2);
    };
    let slice = golden_dir
        .file_name()
        .and_then(|s| s.to_str())
        .expect("slice directory name");
    let entry = Entry::of_slice(slice);
    let mut refused = 0;
    let dirs = case_dirs(golden_dir);
    for dir in &dirs {
        let golden = parity::load_case(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let (actual, err) = actual_case::<P>(entry, &golden);
        if let Some(e) = err {
            eprintln!("{}: refused: {e}", golden.case_id);
            refused += 1;
        }
        let out = actual_dir.join(&golden.case_id);
        parity::write_case(&out, &actual).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    }
    println!("{slice}: wrote {} cases, {refused} refused", dirs.len());
    if refused > 0 {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() -> std::process::ExitCode {
    eprintln!("ctor_actual needs an oracle profile: x86_64 Linux or macOS arm64");
    std::process::ExitCode::from(2)
}
