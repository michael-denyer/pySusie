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

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use parity::{Case, CompareOptions, compare_cases, load_case, write_case};
use susie_core::data::Error;
use susie_core::rmath::profile::{Binary64, Host, OracleProfile};
use susie_test_harness::fit_golden::{Entry, actual_case, quietly};
use susie_test_harness::support::ctor_golden::case_dirs;

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "non-string panic".into())
}

/// A stable record in status.txt. The text after the first colon is kept verbatim.
enum Status {
    Ran(Option<Error>),
    /// A call that `fit_golden::Entry` does not handle (distinct from a real panic).
    Unhandled(String),
    LoadError(String),
    Panic(String),
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ran(None) => f.write_str("ran"),
            Self::Ran(Some(error)) => {
                let kind = match error {
                    Error::Stop(_) => "stop",
                    Error::Unsupported(_) => "unsupported",
                    Error::Invalid(_) => "invalid",
                };
                write!(f, "{kind}: {error}")
            }
            Self::Unhandled(name) => write!(f, "unhandled: {name}"),
            Self::LoadError(error) => write!(f, "load error: {error}"),
            Self::Panic(message) => write!(f, "panic: {message}"),
        }
    }
}

impl Status {
    /// Compare to a stable record or to a record made by an earlier checkout.
    fn matches_record(&self, record: &str) -> bool {
        if record == self.to_string() {
            return true;
        }
        match self {
            // Build the old wire spellings explicitly. Debug escapes only the old payload.
            Self::Ran(None) => record == "refused: None",
            Self::Ran(Some(Error::Stop(message))) => {
                record == format!("refused: Some(Stop({message:?}))")
            }
            Self::Ran(Some(Error::Invalid(message))) => {
                record == format!("refused: Some(Invalid({message:?}))")
            }
            Self::Ran(Some(Error::Unsupported(option))) => {
                record == format!("refused: Some(Unsupported({option:?}))")
                    || ["no planned PR", ""].iter().any(|lands_in| {
                        record == format!(
                            "refused: Some(Unsupported {{ option: {option:?}, lands_in: {lands_in:?} }})"
                        )
                    })
            }
            // Earlier checkouts panicked in `Entry::of_call` for unhandled calls.
            Self::Unhandled(name) => record == format!("panic: no fitting function named {name}"),
            Self::LoadError(_) | Self::Panic(_) => false,
        }
    }
}

/// The actual case, or `None` when loading or running it failed, and its status.
fn run_one<P: OracleProfile>(dir: &Path) -> (Option<Case>, Status) {
    let golden = match load_case(dir) {
        Ok(c) => c,
        Err(e) => return (None, Status::LoadError(e.to_string())),
    };
    if Entry::try_of_call(&golden.call).is_none() {
        let name = golden.call.split('(').next().unwrap_or(&golden.call);
        return (None, Status::Unhandled(name.to_owned()));
    }
    match quietly(|| actual_case::<P>(&golden)) {
        Ok((case, refused)) => (Some(case), Status::Ran(refused)),
        Err(p) => (None, Status::Panic(panic_text(&*p))),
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
                *not_run.entry(status.to_string()).or_default() += 1;
            }
            if let Some(out) = out {
                let target = out.join(name).join(&id);
                if let Some(case) = &case {
                    write_case(&target, case).expect("write case");
                } else {
                    std::fs::create_dir_all(&target).expect("mkdir");
                }
                std::fs::write(target.join("status.txt"), status.to_string()).expect("status");
            } else if let Some(base) = base {
                let target = base.join(name).join(&id);
                let base_status = std::fs::read_to_string(target.join("status.txt"))
                    .unwrap_or_else(|e| format!("missing base status: {e}"));
                let mut why = Vec::new();
                if !status.matches_record(&base_status) {
                    why.push(format!(
                        "status {base_status:?} -> {:?}",
                        status.to_string()
                    ));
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

#[test]
fn refusal_status_reads_both_historical_formats() {
    let option = "unmappable_effects = \"ash\"";
    let status = Status::Ran(Some(Error::Unsupported(option)));
    assert_eq!(
        status.to_string(),
        format!("unsupported: {option} is not supported")
    );
    assert!(status.matches_record(&format!("refused: Some(Unsupported({option:?}))")));
    assert!(status.matches_record(&format!(
        "refused: Some(Unsupported {{ option: {option:?}, lands_in: \"no planned PR\" }})"
    )));
    assert!(!status.matches_record("refused: Some(Unsupported(\"different option\"))"));
    assert!(!status.matches_record(&format!(
        "refused: Some(Unsupported {{ option: {option:?}, lands_in: \"PR3\" }})"
    )));
}

#[test]
fn status_comparison_distinguishes_error_kinds() {
    let message = "line 1\nline 2";
    let status = Status::Ran(Some(Error::Stop(message.to_string())));
    assert!(status.matches_record(&format!("stop: {message}")));
    assert!(status.matches_record(&format!("refused: Some(Stop({message:?}))")));
    assert!(!status.matches_record(&format!("refused: Some(Invalid({message:?}))")));
    assert!(!status.matches_record(&format!("panic: {message}")));
    assert!(Status::Ran(None).matches_record("refused: None"));

    let unhandled = Status::Unhandled("susie_get_cs".into());
    assert_eq!(unhandled.to_string(), "unhandled: susie_get_cs");
    assert!(unhandled.matches_record("unhandled: susie_get_cs"));
    assert!(unhandled.matches_record("panic: no fitting function named susie_get_cs"));
    assert!(!unhandled.matches_record("panic: index out of bounds"));
    assert!(!Status::Panic("index out of bounds".into()).matches_record("unhandled: susie_get_cs"));
}
