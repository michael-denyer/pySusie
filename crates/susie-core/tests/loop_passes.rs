//! Base-against-head pass counts: the products with the predictor matrix each fit computes and
//! reuses, which `loop_equivalence` cannot see because the outputs match either way.
//! `oracle/macos/equivalence.sh` runs it in a base and a head worktree and diffs the two files.
//!
//! Runs every case of every slice under `LOOP_EQ_CORPUS` that `fit_golden::run` sends straight
//! to `fit_with`, with `passes` recorded, under `LOOP_EQ_PROFILE` (`binary64` or `host`), and
//! writes one line per case, `slice/case computed reused ok|err`, to `LOOP_PASSES_OUT`. Every
//! other case is `skip`: a call with no harness entry, and the entries that do not fit or that
//! fit without recording passes, such as the getters and outcome slices. A case that does not
//! load is `load-error`, and one that panics is `panic`. `LOOP_EQ_SLICES` does not apply.
#![cfg(all(oracle_profile, not(kani)))]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use parity::load_case;
use susie_core::rmath::profile::{Binary64, Host, OracleProfile};
use susie_test_harness::fit_golden::{Entry, quietly, run_passes};
use susie_test_harness::support::ctor_golden::case_dirs;

fn passes_of<P: OracleProfile>(dir: &Path) -> String {
    let Ok(golden) = load_case(dir) else {
        return "load-error".into();
    };
    let Some(entry) = Entry::try_of_call(&golden.call) else {
        return "skip".into();
    };
    let run = quietly(|| run_passes::<P>(entry, &golden.inputs, golden.seed));
    match run {
        Ok(Some((passes, ok))) => format!(
            "{} {} {}",
            passes.computed,
            passes.reused,
            if ok { "ok" } else { "err" }
        ),
        Ok(None) => "skip".into(),
        Err(_) => "panic".into(),
    }
}

fn run_all<P: OracleProfile>(corpus: &Path, out: &Path) {
    let mut slices: Vec<PathBuf> = std::fs::read_dir(corpus)
        .expect("corpus dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_dir())
        .collect();
    slices.sort();
    let mut text = String::new();
    let (mut cases, mut counted) = (0, 0);
    for slice in &slices {
        let name = slice.file_name().unwrap().to_string_lossy().to_string();
        for dir in case_dirs(slice) {
            let id = dir.file_name().unwrap().to_string_lossy().to_string();
            let line = passes_of::<P>(&dir);
            cases += 1;
            counted += usize::from(line.ends_with(" ok") || line.ends_with(" err"));
            writeln!(text, "{name}/{id} {line}").unwrap();
        }
    }
    std::fs::write(out, text).expect("write the pass counts");
    println!("TOTAL {cases} cases, {counted} with pass counts");
    assert!(cases > 0, "no case under {}", corpus.display());
}

#[test]
#[ignore = "needs a corpus from tools/reproduce.sh or oracle/macos/run.sh oracle/gen_corpus.R; \
            run through oracle/macos/equivalence.sh"]
fn loop_passes() {
    let corpus = PathBuf::from(std::env::var_os("LOOP_EQ_CORPUS").expect("LOOP_EQ_CORPUS"));
    let out = PathBuf::from(std::env::var_os("LOOP_PASSES_OUT").expect("LOOP_PASSES_OUT"));
    match std::env::var("LOOP_EQ_PROFILE").as_deref() {
        Ok("binary64") => run_all::<Binary64>(&corpus, &out),
        Ok("host") => run_all::<Host>(&corpus, &out),
        other => panic!("LOOP_EQ_PROFILE must be binary64 or host, not {other:?}"),
    }
}
