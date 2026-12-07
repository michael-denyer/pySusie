//! Discovery for the nightly workflows: which fuzz targets and which Kani packages exist.
//!
//! The workflows turn the answer into a job matrix. Names are checked against a strict character set
//! because a matrix value reaches a shell; the workflows also pass it through `env:`, never inline.

use crate::Repo;
use crate::rust_tokens::{Kind, Tok, is_ident, is_open, is_punct, tokenize};
use crate::text::{file_name, under};
use toml::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzTarget {
    pub crate_dir: String,
    pub target: String,
}

fn safe_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// `[[bin]]` targets of every `crates/*/fuzz/Cargo.toml`. A target file with no `[[bin]]` entry is an
/// error, because `cargo fuzz run` would fail on it and a silent skip would hide an unfuzzed target.
pub fn fuzz_targets(repo: &Repo) -> Result<Vec<FuzzTarget>, Vec<String>> {
    let mut found = Vec::new();
    let mut errors = Vec::new();
    for manifest in repo.files().iter().filter(|p| is_fuzz_manifest(p)) {
        let crate_dir = manifest.trim_end_matches("/fuzz/Cargo.toml").to_owned();
        let Some(doc) = repo
            .read(manifest)
            .and_then(|t| t.parse::<toml::Table>().ok())
        else {
            errors.push(format!("{manifest}: cannot read or parse"));
            continue;
        };
        if !doc.contains_key("workspace") {
            errors.push(format!(
                "{manifest}: add an empty `[workspace]` table, or cargo refuses to build it inside the root workspace"
            ));
        }
        let bins: Vec<String> = doc
            .get("bin")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|b| b.get("name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect();
        for name in &bins {
            if safe_name(name) {
                found.push(FuzzTarget {
                    crate_dir: crate_dir.clone(),
                    target: name.clone(),
                });
            } else {
                errors.push(format!(
                    "{manifest}: target name `{name}` has characters outside [A-Za-z0-9_-]"
                ));
            }
        }
        let dir = format!("{crate_dir}/fuzz/fuzz_targets/");
        for file in repo
            .files()
            .iter()
            .filter(|p| p.starts_with(&dir) && p.ends_with(".rs"))
        {
            let stem = file_name(file).trim_end_matches(".rs");
            if !bins.iter().any(|b| b == stem) {
                errors.push(format!(
                    "{file}: no `[[bin]] name = \"{stem}\"` in {manifest}, so it would never run"
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok(found)
    } else {
        Err(errors)
    }
}

fn is_fuzz_manifest(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    parts.len() == 4 && parts[0] == "crates" && parts[2] == "fuzz" && parts[3] == "Cargo.toml"
}

/// Packages under `crates/` with a Kani harness (`#[kani::proof]` or `#[cfg(kani)]`), by package name.
pub fn kani_packages(repo: &Repo) -> Result<Vec<String>, Vec<String>> {
    let mut found = Vec::new();
    let mut errors = Vec::new();
    for manifest in repo.files().iter().filter(|p| is_crate_manifest(p)) {
        let crate_dir = manifest.trim_end_matches("/Cargo.toml");
        let has_harness = repo
            .files()
            .iter()
            .filter(|p| {
                p.ends_with(".rs") && under(p, crate_dir) && !under(p, &format!("{crate_dir}/fuzz"))
            })
            .filter_map(|p| repo.read(p))
            .filter_map(|src| tokenize(&src).ok())
            .any(|toks| has_kani_harness(&toks));
        if !has_harness {
            continue;
        }
        let name = repo
            .read(manifest)
            .and_then(|t| t.parse::<toml::Table>().ok())
            .and_then(|d| d.get("package")?.get("name")?.as_str().map(str::to_owned));
        match name {
            Some(n) if safe_name(&n) => found.push(n),
            Some(n) => errors.push(format!(
                "{manifest}: package name `{n}` has characters outside [A-Za-z0-9_-]"
            )),
            None => errors.push(format!(
                "{manifest}: has Kani harnesses but no `[package] name`"
            )),
        }
    }
    if errors.is_empty() {
        Ok(found)
    } else {
        Err(errors)
    }
}

fn is_crate_manifest(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    parts.len() == 3 && parts[0] == "crates" && parts[2] == "Cargo.toml"
}

pub fn has_kani_harness(toks: &[Tok]) -> bool {
    for (i, tok) in toks.iter().enumerate() {
        if is_ident(Some(tok), "cfg") && is_open(toks.get(i + 1), '(') {
            let mut depth = 0usize;
            for t in &toks[i + 1..] {
                match &t.kind {
                    Kind::Open(_) => depth += 1,
                    Kind::Close(_) => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    Kind::Ident(s) if s == "kani" => return true,
                    _ => {}
                }
            }
        }
        if is_ident(Some(tok), "kani")
            && is_punct(toks.get(i + 1), ':')
            && is_punct(toks.get(i + 2), ':')
            && matches!(toks.get(i + 3), Some(Tok { kind: Kind::Ident(s), .. }) if s.starts_with("proof"))
        {
            return true;
        }
    }
    false
}

/// `{"include":[{"crate":"crates/x","target":"t"}]}`. Names are validated, so no escaping is needed.
pub fn fuzz_matrix(targets: &[FuzzTarget]) -> String {
    let items: Vec<String> = targets
        .iter()
        .map(|t| format!(r#"{{"crate":"{}","target":"{}"}}"#, t.crate_dir, t.target))
        .collect();
    format!(r#"{{"include":[{}]}}"#, items.join(","))
}

pub fn kani_matrix(packages: &[String]) -> String {
    let items: Vec<String> = packages
        .iter()
        .map(|p| format!(r#"{{"package":"{p}"}}"#))
        .collect();
    format!(r#"{{"include":[{}]}}"#, items.join(","))
}
