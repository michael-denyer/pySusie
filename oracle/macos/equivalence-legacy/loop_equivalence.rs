//! Compatibility driver from 2cba0492 for a checkout with the original local test harness.
//!
//! Base-against-head equivalence: a change that should leave every output alone runs the corpus
//! at a base commit and at the head, and every case must match bit for bit.
//! `oracle/macos/equivalence.sh` drives it in a base and a head worktree.
//!
//! Runs every case of every slice under `LOOP_EQ_CORPUS` through the golden harness under one
//! profile (`LOOP_EQ_PROFILE` = `binary64` or `host`). `LOOP_EQ_SLICES`, a comma-separated list
//! of slice names, limits the run to those slices, and each name must be a slice. With
//! `LOOP_EQ_OUT` it writes each actual case in golden format plus a `status.txt` (refusal, load
//! error or panic). With `LOOP_EQ_BASE` it compares each actual case against that earlier run
//! with `parity::compare_cases` at default options: inputs, output, messages and, where the
//! corpus case has one, the trace, bit for bit. A case that never reaches a fit, such as a call
//! the harness has no entry for, matches on its status alone, and the run counts each such
//! status in a `NOT RUN` line. The test fails when the slices it runs hold no case.
#![cfg(all(oracle_profile, not(kani)))]

#[allow(dead_code)] // this test calls one entry point of the shared harness
mod fit_golden;
mod post_common;
mod support;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use fit_golden::actual_case;
use parity::{Case, CompareOptions, compare_cases, load_case, write_case};
use support::ctor_golden::case_dirs;
use susie_core::rmath::profile::{Binary64, Host, OracleProfile};

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "non-string panic".into())
}

/// `catch_unwind` with the panic hook silenced, so a case's panic prints nothing while the
/// test's own failures still print their reason.
fn quietly<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = catch_unwind(AssertUnwindSafe(f));
    std::panic::set_hook(hook);
    result
}

/// The actual case, or `None` when loading or running it failed, and the status text.
fn run_one<P: OracleProfile>(dir: &Path) -> (Option<Case>, String) {
    let golden = match load_case(dir) {
        Ok(c) => c,
        Err(e) => return (None, format!("load error: {e}")),
    };
    match quietly(|| actual_case::<P>(&golden)) {
        Ok((case, refused)) => (Some(case), format!("refused: {refused:?}")),
        Err(p) => (None, format!("panic: {}", panic_text(&*p))),
    }
}

fn run_all<P: OracleProfile>(corpus: &Path, out: Option<&Path>, base: Option<&Path>) {
    let mut slices: Vec<PathBuf> = std::fs::read_dir(corpus)
        .expect("corpus dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_dir())
        .collect();
    slices.sort();
    let names: Vec<String> = slices
        .iter()
        .map(|s| s.file_name().unwrap().to_string_lossy().to_string())
        .collect();
    let only: Option<Vec<String>> = std::env::var("LOOP_EQ_SLICES")
        .ok()
        .map(|s| s.split(',').map(str::to_string).collect());
    if let Some(only) = &only {
        let unknown: Vec<&String> = only.iter().filter(|o| !names.contains(o)).collect();
        assert!(
            unknown.is_empty(),
            "LOOP_EQ_SLICES names {unknown:?}, which are not slices of {}",
            corpus.display()
        );
    }
    let (mut total, mut ran, mut differ) = (0usize, 0usize, Vec::new());
    let mut not_run: BTreeMap<String, usize> = BTreeMap::new();
    for (slice, name) in slices.iter().zip(&names) {
        if only.as_ref().is_some_and(|o| !o.contains(name)) {
            continue;
        }
        let dirs = case_dirs(slice);
        let mut slice_differ = 0;
        for dir in &dirs {
            let id = dir.file_name().unwrap().to_string_lossy().to_string();
            total += 1;
            let (case, status) = run_one::<P>(dir);
            if case.is_some() {
                ran += 1;
            } else {
                *not_run.entry(status.clone()).or_default() += 1;
            }
            if let Some(out) = out {
                let target = out.join(name).join(&id);
                if let Some(case) = &case {
                    write_case(&target, case).expect("write case");
                } else {
                    std::fs::create_dir_all(&target).expect("mkdir");
                }
                std::fs::write(target.join("status.txt"), &status).expect("status");
            } else if let Some(base) = base {
                let target = base.join(name).join(&id);
                let base_status = std::fs::read_to_string(target.join("status.txt"))
                    .unwrap_or_else(|e| format!("missing base status: {e}"));
                let mut why = Vec::new();
                if base_status != status {
                    why.push(format!("status {base_status:?} -> {status:?}"));
                }
                match (case, target.join("manifest.json").is_file()) {
                    (Some(case), true) => match load_case(&target) {
                        Ok(base_case) => {
                            let report =
                                compare_cases(&base_case, &case, &CompareOptions::default());
                            if !report.passed {
                                why.push(format!("{:?}", report.fields));
                            }
                        }
                        Err(e) => why.push(format!("base case does not load: {e}")),
                    },
                    (None, false) => {}
                    (c, b) => why.push(format!("head ran: {}, base ran: {b}", c.is_some())),
                }
                if !why.is_empty() {
                    slice_differ += 1;
                    differ.push(format!("{name}/{id}: {}", why.join("; ")));
                }
            }
        }
        println!("{name}: {} cases, {slice_differ} differ", dirs.len());
    }
    println!(
        "TOTAL {total} cases, {ran} ran to a case, {} differ",
        differ.len()
    );
    // A case that never reached the port, in base and head alike, matches on its status alone.
    for (status, count) in &not_run {
        println!("  NOT RUN {count} {status}");
    }
    for line in differ.iter().take(60) {
        println!("  DIFF {line}");
    }
    assert!(total > 0, "no case under {}", corpus.display());
    assert!(differ.is_empty(), "{} cases differ", differ.len());
}

#[test]
#[ignore = "needs a corpus from tools/reproduce.sh or oracle/macos/run.sh oracle/gen_corpus.R \
            and base dumps from oracle/macos/equivalence.sh write"]
fn loop_equivalence() {
    let corpus = PathBuf::from(std::env::var_os("LOOP_EQ_CORPUS").expect("LOOP_EQ_CORPUS"));
    let out = std::env::var_os("LOOP_EQ_OUT").map(PathBuf::from);
    let base = std::env::var_os("LOOP_EQ_BASE").map(PathBuf::from);
    assert!(
        out.is_some() != base.is_some(),
        "set exactly one of LOOP_EQ_OUT and LOOP_EQ_BASE"
    );
    match std::env::var("LOOP_EQ_PROFILE").as_deref() {
        Ok("binary64") => run_all::<Binary64>(&corpus, out.as_deref(), base.as_deref()),
        Ok("host") => run_all::<Host>(&corpus, out.as_deref(), base.as_deref()),
        other => panic!("LOOP_EQ_PROFILE must be binary64 or host, not {other:?}"),
    }
}
