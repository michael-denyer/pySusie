//! The slices of each corpus group, as the corpus tests and `oracle/lib/slices.sh` read them.
//!
//! A slice is its case files: `oracle/cases/<slice>/` for an `m1` slice and
//! `oracle/cases/<group>/<slice>.json` for one of [`NESTED_GROUPS`]. `oracle/corpus.lock`, which
//! `oracle/gen_corpus.R` writes, must name exactly those slices, and gives each one's case count.
//! A test takes its slices from here, so a new case file is checked without editing any list.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::support::ctor_golden::{case_dirs, repo_root};

/// The groups whose case files share one directory, `oracle/cases/<group>/<slice>.json`.
pub const NESTED_GROUPS: [&str; 3] = ["m2a", "m2b", "m3"];

/// A slice line of `oracle/corpus.lock`.
#[derive(Debug)]
struct Locked {
    name: String,
    cases: usize,
}

/// The repository's case layout and lock.
#[derive(Debug)]
pub struct Corpus {
    cases_dir: PathBuf,
    lock: Vec<Locked>,
}

impl Corpus {
    /// Reads `oracle/cases` and `oracle/corpus.lock` of this checkout and checks that they agree.
    pub fn repo() -> Self {
        let root = repo_root();
        Self::read(&root.join("oracle/cases"), &root.join("oracle/corpus.lock"))
    }

    /// Reads a case layout and a lock, and panics, naming every slice that only one of them has.
    pub fn read(cases_dir: &Path, lock_path: &Path) -> Self {
        let text = fs::read_to_string(lock_path)
            .unwrap_or_else(|e| panic!("{}: {e}", lock_path.display()));
        let corpus = Self {
            cases_dir: cases_dir.to_path_buf(),
            lock: parse_lock(&text, lock_path),
        };
        let locked: BTreeSet<&str> = corpus.lock.iter().map(|s| s.name.as_str()).collect();
        let mut laid_out = BTreeSet::new();
        for group in std::iter::once("m1").chain(NESTED_GROUPS) {
            laid_out.extend(corpus.layout(group));
        }
        let unlocked: Vec<_> = laid_out
            .iter()
            .filter(|s| !locked.contains(s.as_str()))
            .collect();
        let unlaid: Vec<_> = locked.iter().filter(|s| !laid_out.contains(**s)).collect();
        assert!(
            unlocked.is_empty() && unlaid.is_empty(),
            "{} and {} disagree: case files without a lock line {unlocked:?}, lock lines \
             without case files {unlaid:?}; regenerate the lock as docs/corpus.md describes",
            cases_dir.display(),
            lock_path.display(),
        );
        corpus
    }

    /// The slices of `group` (`m1` or one of [`NESTED_GROUPS`]) that `keep` accepts, sorted.
    /// Panics when the group has no slice or `keep` accepts none of them.
    pub fn slices(&self, group: &str, keep: impl Fn(&str) -> bool) -> Vec<String> {
        let all = self.layout(group);
        assert!(
            !all.is_empty(),
            "no {group} slices under {}",
            self.cases_dir.display()
        );
        let kept: Vec<String> = all.into_iter().filter(|s| keep(s)).collect();
        assert!(
            !kept.is_empty(),
            "no {group} slice passes the test's filter"
        );
        kept
    }

    /// The lock's case count for `slice`.
    pub fn cases(&self, slice: &str) -> usize {
        self.lock
            .iter()
            .find(|s| s.name == slice)
            .unwrap_or_else(|| panic!("slice {slice} is not in the lock"))
            .cases
    }

    /// Checks a generated corpus directory before a test compares it: every directory in it is a
    /// locked slice, and each of `slices` is there with the lock's number of cases.
    pub fn check_generated(&self, base: &Path, slices: &[String]) {
        let entries = fs::read_dir(base).unwrap_or_else(|e| panic!("{}: {e}", base.display()));
        let mut present = BTreeSet::new();
        for entry in entries {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                present.insert(path.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
        let unknown: Vec<_> = present
            .iter()
            .filter(|s| !self.lock.iter().any(|l| &l.name == *s))
            .collect();
        assert!(
            unknown.is_empty(),
            "{} holds slices the lock does not name: {unknown:?}",
            base.display()
        );
        assert!(!present.is_empty(), "{} holds no slices", base.display());
        let mut wrong = Vec::new();
        for slice in slices {
            let want = self.cases(slice);
            if !present.contains(slice) {
                wrong.push(format!("{slice} is missing"));
                continue;
            }
            let got = case_dirs(&base.join(slice)).len();
            if got != want {
                wrong.push(format!("{slice} has {got} of the lock's {want} cases"));
            }
        }
        assert!(wrong.is_empty(), "{}: {}", base.display(), wrong.join("; "));
    }

    fn layout(&self, group: &str) -> BTreeSet<String> {
        let dir = if group == "m1" {
            self.cases_dir.clone()
        } else {
            assert!(
                NESTED_GROUPS.contains(&group),
                "unknown slice group {group:?}"
            );
            self.cases_dir.join(group)
        };
        let entries = fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let mut names = BTreeSet::new();
        for entry in entries {
            let path = entry.expect("directory entry").path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if group == "m1" {
                if path.is_dir() && !NESTED_GROUPS.contains(&name.as_str()) {
                    names.insert(name);
                }
            } else if let Some(slice) = name.strip_suffix(".json") {
                names.insert(slice.to_owned());
            }
        }
        names
    }
}

fn parse_lock(text: &str, path: &Path) -> Vec<Locked> {
    let mut slices = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.first() != Some(&"slice") {
            continue;
        }
        if let ["slice", name, "cases", n, ..] = words.as_slice()
            && let Ok(cases) = n.parse()
        {
            slices.push(Locked {
                name: (*name).to_owned(),
                cases,
            });
        } else {
            panic!("{}: malformed slice line {line:?}", path.display());
        }
    }
    assert!(!slices.is_empty(), "{} names no slice", path.display());
    slices
}

/// `slices`, or the comma-separated names in `only`, a test's `SUSIE_*_SLICES`. Panics on a name
/// that is not one of `slices`, so a typo cannot select nothing and pass.
pub fn select(slices: Vec<String>, only: Option<&str>, group: &str) -> Vec<String> {
    let Some(names) = only else {
        return slices;
    };
    names
        .split(',')
        .map(|name| {
            assert!(
                slices.iter().any(|s| s == name),
                "unknown {group} slice {name:?}"
            );
            name.to_owned()
        })
        .collect()
}
