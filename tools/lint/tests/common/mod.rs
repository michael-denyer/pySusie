//! A throwaway directory tree for lint tests, removed on drop.
//!
//! Each test file compiles this module separately and uses part of it.
#![allow(dead_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use susie_lint::{Repo, Violation};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

pub struct Tree {
    root: PathBuf,
}

impl Tree {
    pub fn new() -> Self {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root =
            std::env::temp_dir().join(format!("susie-lint-test-{}-{id}", std::process::id()));
        fs::create_dir_all(&root).expect("create temp tree");
        Self { root }
    }

    pub fn file(self, rel: &str, content: &str) -> Self {
        self.bytes(rel, content.as_bytes())
    }

    /// A file of raw bytes, such as one that is not UTF-8.
    pub fn bytes(self, rel: &str, content: &[u8]) -> Self {
        let path = self.root.join(rel);
        fs::create_dir_all(path.parent().expect("file has a parent")).expect("create parent");
        fs::write(path, content).expect("write file");
        self
    }

    pub fn repo(&self) -> Repo {
        Repo::from_walk(&self.root).expect("walk temp tree")
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The lines at which a lint fired, in order.
pub fn lines(found: &[Violation]) -> Vec<usize> {
    found.iter().map(|v| v.line).collect()
}

/// The paths a lint fired on, in order.
pub fn paths(found: &[Violation]) -> Vec<&str> {
    found.iter().map(|v| v.path.as_str()).collect()
}
