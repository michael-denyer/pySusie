//! The case layout, `oracle/corpus.lock` and the slice tables of `docs/corpus.md` agree, and each
//! way a corpus can disagree with them fails with a message that names the slice.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use susie_test_harness::corpus_slices::{Corpus, NESTED_GROUPS, select};
use susie_test_harness::support::ctor_golden::repo_root;

const GROUPS: [&str; 4] = ["m1", "m2a", "m2b", "m3"];

#[test]
fn the_case_layout_matches_the_lock() {
    let corpus = Corpus::repo();
    for group in GROUPS {
        corpus.slices(group, |_| true);
    }
}

#[test]
fn the_slice_tables_of_the_docs_match_the_lock() {
    let corpus = Corpus::repo();
    let mut locked = BTreeMap::new();
    for group in GROUPS {
        for slice in corpus.slices(group, |_| true) {
            let cases = corpus.cases(&slice);
            locked.insert(slice, cases);
        }
    }
    let path = repo_root().join("docs/corpus.md");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut documented = BTreeMap::new();
    let mut in_table = false;
    for line in text.lines() {
        if line.starts_with("| Slice | Cases |") {
            in_table = true;
            continue;
        }
        if !line.starts_with('|') {
            in_table = false;
        }
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        if !in_table || cells.len() < 3 || cells[1].starts_with("---") {
            continue;
        }
        let slice = cells[1].trim_matches('`').to_owned();
        let cases = cells[2]
            .replace(',', "")
            .parse::<usize>()
            .unwrap_or_else(|e| panic!("{}: {line:?}: {e}", path.display()));
        assert!(
            documented.insert(slice.clone(), cases).is_none(),
            "{} lists {slice} twice",
            path.display()
        );
    }
    assert_eq!(
        documented,
        locked,
        "the slice tables of {} must list every locked slice with its case count",
        path.display()
    );
}

/// A scratch case layout, lock and generated corpus under the system temporary directory.
struct Scratch(PathBuf);

impl Scratch {
    /// `m1` holds `ind-a` (2 cases) and each nested group one slice of 1 case, all locked.
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "corpus-slices-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let scratch = Self(dir);
        scratch.case_files("ind-a");
        let mut lock = String::from("format_version 1\nslice ind-a cases 2 files 4 sha256 0\n");
        for group in NESTED_GROUPS {
            let slice = format!("{group}-a");
            scratch.case_files(&slice);
            lock.push_str(&format!("slice {slice} cases 1 files 2 sha256 0\n"));
        }
        scratch.write("corpus.lock", &lock);
        scratch.generated("ind-a", 2);
        scratch
    }

    fn case_files(&self, slice: &str) {
        match slice.split_once('-') {
            Some((group, _)) if NESTED_GROUPS.contains(&group) => {
                self.write(&format!("cases/{group}/{slice}.json"), "{}");
            }
            _ => self.write(&format!("cases/{slice}/a.json"), "{}"),
        }
    }

    fn generated(&self, slice: &str, cases: usize) {
        for i in 0..cases {
            self.write(&format!("corpus/{slice}/case-{i}/manifest.json"), "{}");
        }
    }

    fn write(&self, rel: &str, text: &str) {
        let path = self.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn corpus(&self) -> Corpus {
        Corpus::read(&self.0.join("cases"), &self.0.join("corpus.lock"))
    }

    fn generated_dir(&self) -> PathBuf {
        self.0.join("corpus")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn panic_message(run: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let err = std::panic::catch_unwind(run).expect_err("expected a panic");
    err.downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

fn assert_names(message: &str, needle: &str) {
    assert!(
        message.contains(needle),
        "{message:?} does not say {needle:?}"
    );
}

#[test]
fn a_consistent_scratch_corpus_passes() {
    let scratch = Scratch::new();
    let corpus = scratch.corpus();
    assert_eq!(corpus.slices("m1", |_| true), ["ind-a"]);
    assert_eq!(corpus.slices("m3", |_| true), ["m3-a"]);
    corpus.check_generated(&scratch.generated_dir(), &["ind-a".to_owned()]);
}

#[test]
fn a_slice_without_a_lock_line_fails() {
    let scratch = Scratch::new();
    scratch.case_files("m3-new");
    let message = panic_message(|| {
        scratch.corpus();
    });
    assert_names(&message, "case files without a lock line [\"m3-new\"]");
}

#[test]
fn a_lock_line_without_case_files_fails() {
    let scratch = Scratch::new();
    fs::remove_dir_all(scratch.0.join("cases/ind-a")).unwrap();
    let message = panic_message(|| {
        scratch.corpus();
    });
    assert_names(&message, "lock lines without case files [\"ind-a\"]");
}

#[test]
fn a_group_without_slices_fails() {
    let scratch = Scratch::new();
    fs::remove_file(scratch.0.join("cases/m3/m3-a.json")).unwrap();
    scratch.write(
        "corpus.lock",
        "slice ind-a cases 2 files 4 sha256 0\nslice m2a-a cases 1 files 2 sha256 0\n\
         slice m2b-a cases 1 files 2 sha256 0\n",
    );
    let corpus = scratch.corpus();
    assert_names(
        &panic_message(|| {
            corpus.slices("m3", |_| true);
        }),
        "no m3 slices",
    );
}

#[test]
fn a_filter_that_keeps_nothing_fails() {
    let scratch = Scratch::new();
    let corpus = scratch.corpus();
    assert_names(
        &panic_message(|| {
            corpus.slices("m1", |s| s.starts_with("rss-"));
        }),
        "no m1 slice passes",
    );
}

#[test]
fn a_missing_generated_slice_fails() {
    let scratch = Scratch::new();
    let corpus = scratch.corpus();
    let slices = ["ind-a".to_owned(), "m3-a".to_owned()];
    let message = panic_message(|| corpus.check_generated(&scratch.generated_dir(), &slices));
    assert_names(&message, "m3-a is missing");
}

#[test]
fn a_generated_slice_with_too_few_cases_fails() {
    let scratch = Scratch::new();
    fs::remove_dir_all(scratch.generated_dir().join("ind-a/case-1")).unwrap();
    let corpus = scratch.corpus();
    let slices = ["ind-a".to_owned()];
    let message = panic_message(|| corpus.check_generated(&scratch.generated_dir(), &slices));
    assert_names(&message, "ind-a has 1 of the lock's 2 cases");
}

#[test]
fn an_extra_generated_slice_fails() {
    let scratch = Scratch::new();
    scratch.generated("ind-b", 1);
    let corpus = scratch.corpus();
    let slices = ["ind-a".to_owned()];
    let message = panic_message(|| corpus.check_generated(&scratch.generated_dir(), &slices));
    assert_names(&message, "holds slices the lock does not name: [\"ind-b\"]");
}

#[test]
fn an_empty_generated_corpus_fails() {
    let scratch = Scratch::new();
    fs::remove_dir_all(scratch.generated_dir()).unwrap();
    fs::create_dir_all(scratch.generated_dir()).unwrap();
    let corpus = scratch.corpus();
    let slices = ["ind-a".to_owned()];
    let message = panic_message(|| corpus.check_generated(&scratch.generated_dir(), &slices));
    assert_names(&message, "holds no slices");
}

#[test]
fn an_unknown_selected_slice_fails() {
    let slices = vec!["nig".to_owned(), "slot".to_owned()];
    assert_eq!(select(slices.clone(), Some("slot"), "m3"), ["slot"]);
    assert_names(
        &panic_message(|| {
            select(slices.clone(), Some("nig,typo"), "m3");
        }),
        "unknown m3 slice \"typo\"",
    );
    assert_names(
        &panic_message(|| {
            select(slices, Some(""), "m3");
        }),
        "unknown m3 slice \"\"",
    );
}
