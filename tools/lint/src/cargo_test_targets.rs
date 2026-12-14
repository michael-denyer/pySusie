//! Lint `cargo-test-targets`: every `--test <name>` in a workflow, script or tool configuration
//! names an integration test that exists.
//!
//! Cargo stops with "no test target named `<name>`" before it runs a single test, so deleting a
//! test file breaks every command that still names it, and a scheduled workflow finds out days
//! later. A target exists when a directory holds both a `Cargo.toml` and `tests/<name>.rs` or
//! `tests/<name>/main.rs`, in any crate, because most commands name the package on another line
//! or through a wrapper. It reads `--test name`, `--test=name`, `"--test", "name"` in a list, and a
//! name on the line after `--test \`. A name a shell or workflow fills in, such as `"$1"` or
//! `gate_"$n"`, and an upper-case placeholder such as `NAME` are skipped. A `--test` that is not
//! cargo's takes a reason: `# lint-allow(cargo-test-targets): <reason>` on the same line, or on a
//! comment-only line above.

use crate::text::{Comment, Lines, is_command_file, is_vendored, strip_comment};
use crate::{Repo, Violation, unreadable};
use regex::Regex;
use std::collections::BTreeSet;

pub const NAME: &str = "cargo-test-targets";

pub fn check(repo: &Repo) -> Vec<Violation> {
    let targets = test_targets(repo);
    // `--test name`, `--test=name`, or `"--test", "name"` in a list. The value runs to the next
    // delimiter, so `"$1"` and `gate_$n` come out whole and fail `literal`, and the delimiter stays
    // for the next `--test` to start after.
    let flag = Regex::new(
        r#"(?:(?:^|[\s"'\[(,=])--test(?:=|\s+)['"]?|['"]--test['"]\s*,\s*['"])([^\s'",;)\]|&\\]*)"#,
    )
    .expect("static regex");
    let continues = Regex::new(r#"(?:^|[\s"'\[(,=])--test\s*\\\s*$"#).expect("static regex");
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
        let mut continued = false;
        for (idx, raw) in lines.iter().enumerate() {
            let code = strip_comment(raw, Comment::Hash);
            let joined;
            let line = if continued {
                joined = format!("--test {code}");
                &joined
            } else {
                code
            };
            continued = continues.is_match(code);
            for found in flag.captures_iter(line) {
                let value = found.get(1).expect("the value group always takes part");
                let name = value.as_str();
                if is_whole(&line[value.end()..])
                    && literal.is_match(name)
                    && !is_placeholder(name)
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

/// True when the value ends the word, after an optional closing quote. In `gate_"$n"` the shell
/// appends to `gate_`, so `gate_` is not the name.
fn is_whole(after: &str) -> bool {
    let after = after.strip_prefix(['"', '\'']).unwrap_or(after);
    after
        .chars()
        .next()
        .is_none_or(|c| c.is_whitespace() || ";)|&],\\".contains(c))
}

/// An upper-case word such as `NAME` in usage text stands for a name; cargo targets are lower case.
fn is_placeholder(name: &str) -> bool {
    name.bytes().any(|b| b.is_ascii_uppercase()) && !name.bytes().any(|b| b.is_ascii_lowercase())
}

/// The integration tests cargo finds on its own: `tests/<name>.rs` and `tests/<name>/main.rs` in a
/// directory that holds a `Cargo.toml`.
fn test_targets(repo: &Repo) -> BTreeSet<&str> {
    repo.files()
        .iter()
        .filter_map(|path| {
            let (manifest, rest) = match path.strip_prefix("tests/") {
                Some(rest) => ("Cargo.toml".to_owned(), rest),
                None => {
                    let (krate, rest) = path.rsplit_once("/tests/")?;
                    (format!("{krate}/Cargo.toml"), rest)
                }
            };
            let name = rest
                .strip_suffix("/main.rs")
                .or_else(|| rest.strip_suffix(".rs"))?;
            (!name.contains('/') && repo.files().contains(&manifest)).then_some(name)
        })
        .collect()
}
