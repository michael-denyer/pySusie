//! Kernel golden-case loader and mismatch accumulator, backed by `parity`.

use std::fs;
use std::path::{Path, PathBuf};

pub use parity::{Case, MessageClass, Node, Value};

/// Panicking test accessors over [`parity::Node`] for the kernel test suites.
pub trait KernelNode {
    fn req(&self, name: &str) -> &Node;
    fn f64s(&self) -> &[f64];
    fn f64(&self) -> f64;
    fn i32s(&self) -> Vec<i32>;
    fn dims(&self) -> &[usize];
    fn strs(&self) -> &[Option<String>];
}

impl KernelNode for Node {
    fn req(&self, name: &str) -> &Node {
        self.get(name)
            .unwrap_or_else(|| panic!("no field {name} on node"))
    }

    fn f64s(&self) -> &[f64] {
        self.as_f64s().expect("expected an f64 leaf")
    }

    fn f64(&self) -> f64 {
        self.as_f64().expect("expected one f64")
    }

    /// Integer or logical leaves, or doubles that hold integers (R often returns `numeric` counts).
    fn i32s(&self) -> Vec<i32> {
        match &self.value {
            Value::I32 { data, .. } | Value::Lgl { data, .. } => data.clone(),
            Value::F64 { data, .. } => data.iter().map(|&x| x as i32).collect(),
            _ => panic!("expected an integer leaf"),
        }
    }

    fn dims(&self) -> &[usize] {
        self.shape().expect("expected a leaf with a shape")
    }

    fn strs(&self) -> &[Option<String>] {
        self.as_strs().expect("expected a str leaf")
    }
}

pub fn message_strings(messages: &[parity::Message]) -> Vec<String> {
    messages
        .iter()
        .map(|m| {
            let class = match m.class {
                MessageClass::Message => "message",
                MessageClass::Warning => "warning",
            };
            format!("{class}: {}", m.text)
        })
        .collect()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Committed fixtures: `$SUSIE_KERNEL_FIXTURES` or `<repo>/tests/fixtures/kernels`.
pub fn fixture_cases(slice: &str) -> Vec<Case> {
    let base = std::env::var_os("SUSIE_KERNEL_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("tests/fixtures/kernels"));
    load_slice(&base, slice)
}

/// The macOS arm64 oracle's committed fixtures, under `<repo>/tests/fixtures/macos/kernels`.
pub fn macos_fixture_cases(slice: &str) -> Vec<Case> {
    load_slice(&repo_root().join("tests/fixtures/macos/kernels"), slice)
}

/// The generated corpus: `$SUSIE_KERNEL_CORPUS` or `<repo>/corpus/kernels`, written by
/// `oracle/kernels/gen.sh full`.
pub fn corpus_cases(slice: &str) -> Vec<Case> {
    let base = std::env::var_os("SUSIE_KERNEL_CORPUS")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("corpus/kernels"));
    load_slice(&base, slice)
}

fn load_slice(base: &Path, slice: &str) -> Vec<Case> {
    let dir = base.join(format!("kernels-{slice}"));
    let mut dirs: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| {
            panic!(
                "{} is missing ({e}); run oracle/kernels/gen.sh",
                dir.display()
            )
        })
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "{} holds no cases", dir.display());
    dirs.iter()
        .map(|d| parity::load_case(d).unwrap_or_else(|e| panic!("{}: {e}", d.display())))
        .collect()
}

/// The golden comparison: NA and NaN compare by class, every other value by bit pattern.
pub fn same_f64(got: f64, want: f64) -> bool {
    parity::same_f64(got.to_bits(), want.to_bits())
}

/// Collects mismatches across many cases and fails once, naming the first few.
#[derive(Default)]
pub struct Report {
    values: usize,
    mismatches: usize,
    first: Vec<String>,
}

impl Report {
    pub fn f64s(&mut self, case: &str, field: &str, got: &[f64], want: &[f64]) {
        if got.len() != want.len() {
            self.fail(format!(
                "{case} {field}: length {} against oracle {}",
                got.len(),
                want.len()
            ));
            return;
        }
        self.values += want.len();
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if !same_f64(g, w) {
                self.fail(format!(
                    "{case} {field}[{i}]: got {g:e} ({:#018x}), oracle {w:e} ({:#018x})",
                    g.to_bits(),
                    w.to_bits()
                ));
            }
        }
    }

    pub fn i32s(&mut self, case: &str, field: &str, got: &[i32], want: &[i32]) {
        if got.len() != want.len() {
            self.fail(format!(
                "{case} {field}: length {} against oracle {}",
                got.len(),
                want.len()
            ));
            return;
        }
        self.values += want.len();
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            if g != w {
                self.fail(format!("{case} {field}[{i}]: got {g}, oracle {w}"));
            }
        }
    }

    pub fn strings(&mut self, case: &str, field: &str, got: &[String], want: &[String]) {
        self.values += want.len().max(1);
        if got != want {
            self.fail(format!("{case} {field}: got {got:?}, oracle {want:?}"));
        }
    }

    pub fn fail(&mut self, msg: String) {
        self.mismatches += 1;
        if self.first.len() < 20 {
            self.first.push(msg);
        }
    }

    pub fn finish(self, what: &str) {
        println!(
            "{what}: {} values checked, {} mismatches",
            self.values, self.mismatches
        );
        assert!(self.values > 0, "{what}: nothing was checked");
        assert!(
            self.mismatches == 0,
            "{what}: {} mismatches\n{}",
            self.mismatches,
            self.first.join("\n")
        );
    }
}

pub fn mat(node: &Node) -> (usize, usize, &[f64]) {
    let s = node.dims();
    let (n, p) = match s {
        [n] => (*n, 1),
        [n, p] => (*n, *p),
        _ => panic!("expected a vector or matrix"),
    };
    (n, p, node.f64s())
}
