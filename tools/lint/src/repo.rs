//! The set of files a lint looks at.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Files larger than this are not returned by `read`, and a lint that selects one reports it.
/// Golden fixtures and corpora are binary and big.
const MAX_TEXT_BYTES: u64 = 2 * 1024 * 1024;

/// A checkout: a root directory and the files in it, as `/`-separated paths relative to the root.
#[derive(Debug, Clone)]
pub struct Repo {
    root: PathBuf,
    files: Vec<String>,
}

impl Repo {
    /// Tracked files plus untracked files that git does not ignore, so a lint sees new files before
    /// they are staged. Files deleted from the work tree but still in the index are dropped.
    pub fn from_git(root: &Path) -> io::Result<Self> {
        let out = Command::new("git")
            .arg("-C")
            .arg(root)
            .args([
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ])
            .output()?;
        if !out.status.success() {
            return Err(io::Error::other(format!(
                "git ls-files failed: {}",
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        let mut files: Vec<String> = out
            .stdout
            .split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .filter(|rel| root.join(rel).is_file())
            .collect();
        files.sort();
        files.dedup();
        Ok(Self {
            root: root.to_owned(),
            files,
        })
    }

    /// Every file under `root`, skipping `.git` and `target`. Used by tests on throwaway trees.
    pub fn from_walk(root: &Path) -> io::Result<Self> {
        let mut files = Vec::new();
        walk(root, root, &mut files)?;
        files.sort();
        Ok(Self {
            root: root.to_owned(),
            files,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn files(&self) -> &[String] {
        &self.files
    }

    pub fn exists(&self, rel: &str) -> bool {
        self.root.join(rel).is_file()
    }

    /// The file as UTF-8 text, or `None` when it is missing, binary, or too large.
    pub fn read(&self, rel: &str) -> Option<String> {
        let path = self.root.join(rel);
        let meta = fs::metadata(&path).ok()?;
        if !meta.is_file() || meta.len() > MAX_TEXT_BYTES {
            return None;
        }
        fs::read_to_string(path).ok()
    }
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if name == ".git" || name == "target" {
                continue;
            }
            walk(root, &path, out)?;
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}
