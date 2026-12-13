//! Lint `cargo-test-targets`: every `--test <name>` in a workflow, script or tool configuration
//! names an integration test that exists.
//!
//! Cargo stops with "no test target named `<name>`" before it runs a single test, so deleting a
//! test file breaks every command that still names it, and a scheduled workflow finds out days
//! later. A target exists when a directory holds both a `Cargo.toml` and `tests/<name>.rs` or
//! `tests/<name>/main.rs`, in any crate, because most commands name the package on another line
//! or through a wrapper. A name a shell or workflow fills in, such as `"$1"`, is skipped. A
//! `--test` that is not cargo's takes a reason: `# lint-allow(cargo-test-targets): <reason>` on
//! the same line, or on a comment-only line above.

use crate::text::{Comment, Lines, is_command_file, is_vendored, strip_comment};
use crate::{Repo, Violation, unreadable};
use regex::Regex;
use std::collections::BTreeSet;

pub const NAME: &str = "cargo-test-targets";

pub fn check(repo: &Repo) -> Vec<Violation> {
    let targets = test_targets(repo);
    // The value runs to the next delimiter, so `"$1"` and `gate_$n` come out whole and fail
    // `literal`, and the delimiter stays for the next `--test` to start after.
    let flag = Regex::new(r#"(?:^|[\s"'\[(,=])--test(?:=|\s+)['"]?([^\s'",;)\]|&\\]*)"#)
        .expect("static regex");
    let literal = Regex::new(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$").expect("static regex");
    let mut out = Vec::new();
    for path in repo.files() {
        if is_vendored(path) || !is_command_file(path) {
            continue;
        }
        let Some(text) = repo.read(path) else {
            out.push(unreadable(NAME, path));
            continue;
        };
        let lines = Lines::new(&text, Comment::Hash);
        for (idx, raw) in lines.iter().enumerate() {
            let line = strip_comment(raw, Comment::Hash);
            for found in flag.captures_iter(line) {
                let name = &found[1];
                if literal.is_match(name)
                    && !targets.contains(name)
                    && !lines.allowed(idx + 1, NAME)
                {
                    out.push(Violation::new(
                        NAME,
                        path,
                        idx + 1,
                        format!("`--test {name}` names no test target: no crate has `tests/{name}.rs` or `tests/{name}/main.rs`"),
                    ));
                }
            }
        }
    }
    out
}

/// The integration tests cargo finds on its own: `tests/<name>.rs` and `tests/<name>/main.rs` in a
/// directory that holds a `Cargo.toml`.
fn test_targets(repo: &Repo) -> BTreeSet<&str> {
    let files: BTreeSet<&str> = repo.files().iter().map(String::as_str).collect();
    repo.files()
        .iter()
        .filter_map(|path| {
            let (krate, rest) = match path.strip_prefix("tests/") {
                Some(rest) => ("", rest),
                None => path.rsplit_once("/tests/")?,
            };
            let name = rest
                .strip_suffix("/main.rs")
                .or_else(|| rest.strip_suffix(".rs"))?;
            let manifest = if krate.is_empty() {
                "Cargo.toml".to_owned()
            } else {
                format!("{krate}/Cargo.toml")
            };
            (!name.contains('/') && files.contains(manifest.as_str())).then_some(name)
        })
        .collect()
}
