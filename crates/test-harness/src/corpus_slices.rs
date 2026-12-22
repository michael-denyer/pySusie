//! The slices of each corpus group and corpus lane, as the corpus tests and `oracle/lib/slices.sh`
//! read them.
//!
//! A slice is its case files: `oracle/cases/<slice>/` for an `m1` slice and
//! `oracle/cases/<group>/<slice>.json` for one of [`NESTED_GROUPS`]. `oracle/corpus.lock`, which
//! `oracle/gen_corpus.R` writes, must name exactly those slices, and gives each one's case count.
//! `oracle/corpus-lanes.txt` says which slices each check compares. A test takes its slices from
//! here, so a new case file is checked without editing any list.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::support::ctor_golden::{case_dirs, repo_root};

/// The groups whose case files share one directory, `oracle/cases/<group>/<slice>.json`.
pub const NESTED_GROUPS: [&str; 3] = ["m2a", "m2b", "m3"];

/// Every slice group, in the order the lock lists them.
pub const GROUPS: [&str; 4] = ["m1", "m2a", "m2b", "m3"];

/// A slice line of `oracle/corpus.lock`.
#[derive(Debug)]
struct Locked {
    name: String,
    cases: usize,
}

/// A checkout's case layout, lock and lane lines.
#[derive(Debug)]
pub struct Corpus {
    root: PathBuf,
    groups: BTreeMap<&'static str, BTreeSet<String>>,
    lock: Vec<Locked>,
}

impl Corpus {
    /// Reads the corpus files of this checkout and checks that they agree.
    pub fn repo() -> Self {
        Self::read(&repo_root())
    }

    /// Reads `oracle/cases` and `oracle/corpus.lock` under `root`. Panics, naming the slices,
    /// when a slice has case files in two groups or only one of the two names it.
    pub fn read(root: &Path) -> Self {
        let lock_path = root.join("oracle/corpus.lock");
        let text = fs::read_to_string(&lock_path)
            .unwrap_or_else(|e| panic!("{}: {e}", lock_path.display()));
        let lock = parse_lock(&text, &lock_path);
        let cases_dir = root.join("oracle/cases");
        let groups: BTreeMap<_, _> = GROUPS
            .into_iter()
            .map(|g| (g, layout(&cases_dir, g)))
            .collect();
        let mut laid_out = BTreeSet::new();
        let mut twice = BTreeSet::new();
        for name in groups.values().flatten() {
            if !laid_out.insert(name.as_str()) {
                twice.insert(name.as_str());
            }
        }
        assert!(
            twice.is_empty(),
            "slices with case files in two groups under {}: {twice:?}",
            cases_dir.display()
        );
        let locked: BTreeSet<&str> = lock.iter().map(|s| s.name.as_str()).collect();
        let unlocked: Vec<_> = laid_out.difference(&locked).collect();
        let unlaid: Vec<_> = locked.difference(&laid_out).collect();
        assert!(
            unlocked.is_empty() && unlaid.is_empty(),
            "{} and {} disagree: case files without a lock line {unlocked:?}, lock lines \
             without case files {unlaid:?}; regenerate the lock as docs/corpus.md describes",
            cases_dir.display(),
            lock_path.display(),
        );
        Self {
            root: root.to_path_buf(),
            groups,
            lock,
        }
    }

    /// Every slice of `group`, sorted bytewise. Panics on an unknown or empty group.
    pub fn group(&self, group: &str) -> Vec<String> {
        let slices = self
            .groups
            .get(group)
            .unwrap_or_else(|| panic!("unknown slice group {group:?}"));
        assert!(!slices.is_empty(), "no {group} slices under oracle/cases");
        slices.iter().cloned().collect()
    }

    /// The slices of `lane`'s line in `oracle/corpus-lanes.txt`, sorted. Panics, naming the
    /// lane or pattern, when the file has no such line or two, when a pattern matches no slice of
    /// the group, and when no slice is left.
    pub fn lane(&self, lane: &str) -> Vec<String> {
        let lines: Vec<_> = self
            .lane_lines()
            .into_iter()
            .filter(|l| l.0 == lane)
            .collect();
        assert!(
            lines.len() == 1,
            "oracle/corpus-lanes.txt needs exactly one line for lane {lane}"
        );
        let (_, group, filters) = &lines[0];
        let mut slices = self.group(group);
        for (pick, patterns) in filters {
            for pattern in patterns {
                assert!(
                    slices.iter().any(|s| glob(pattern, s)),
                    "lane {lane}: no slice matches {pattern}"
                );
            }
            slices.retain(|s| patterns.iter().any(|p| glob(p, s)) == *pick);
        }
        assert!(!slices.is_empty(), "lane {lane}: no slice is left");
        slices
    }

    /// The name of every lane in `oracle/corpus-lanes.txt`, in file order.
    pub fn lanes(&self) -> Vec<String> {
        self.lane_lines().into_iter().map(|l| l.0).collect()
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

    /// Each line of `oracle/corpus-lanes.txt` as its lane, group, and filters, a filter being
    /// whether it picks and its glob patterns.
    #[allow(clippy::type_complexity)]
    fn lane_lines(&self) -> Vec<(String, String, Vec<(bool, Vec<String>)>)> {
        let path = self.root.join("oracle/corpus-lanes.txt");
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut lines = Vec::new();
        for line in text.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.is_empty() || words[0].starts_with('#') {
                continue;
            }
            assert!(
                words.len() >= 2 && words.len().is_multiple_of(2),
                "{}: malformed lane line {line:?}",
                path.display()
            );
            let filters = words[2..]
                .chunks(2)
                .map(|pair| {
                    let pick = match pair[0] {
                        "pick" => true,
                        "drop" => false,
                        other => panic!("{}: {other:?} is not pick or drop", path.display()),
                    };
                    (pick, pair[1].split(',').map(str::to_owned).collect())
                })
                .collect();
            lines.push((words[0].to_owned(), words[1].to_owned(), filters));
        }
        lines
    }
}

fn layout(cases_dir: &Path, group: &str) -> BTreeSet<String> {
    let dir = if group == "m1" {
        cases_dir.to_path_buf()
    } else {
        cases_dir.join(group)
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

/// Whether `name` matches `pattern`, where `*` stands for any run of characters, as a shell glob
/// without `?` or brackets.
fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, rest)) => {
            let Some(tail) = name.strip_prefix(head) else {
                return false;
            };
            (0..=tail.len())
                .filter(|&i| tail.is_char_boundary(i))
                .any(|i| glob(rest, &tail[i..]))
        }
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
