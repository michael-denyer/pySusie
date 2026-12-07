//! Lint `derived-from`: every core source file says where its code comes from.
//!
//! The port is GPL-2.0-or-later because it translates R's GPL sources, Rfast, and BSD-licensed susieR.
//! Whether a file "ports" something cannot be read off the code, so the lint is default-deny: each
//! `.rs` file under `crates/susie-core/src` carries one of two headers in its leading comments.
//!
//! ```text
//! //! Derived from: R 4.5.2 src/nmath/dnorm.c (dnorm4)
//! //! Original work: the oracle profile is this project's own design
//! ```
//!
//! `Derived from:` must name a source file (a `.c`, `.cpp`, `.h`, `.f`, `.R` or `.Rmd` path, with an
//! optional `:line`). `Original work:` needs a reason. Two kinds of file need neither: a module index
//! that only holds `mod`, `use` and `extern crate` items, and anything under a `tests/` directory.

use crate::text::{file_name, under};
use crate::{Repo, Violation, unreadable};
use regex::Regex;

pub const NAME: &str = "derived-from";

const ROOT: &str = "crates/susie-core/src";

pub fn in_scope(path: &str) -> bool {
    path.ends_with(".rs")
        && under(path, ROOT)
        && !path.split('/').any(|part| part == "tests")
        && file_name(path) != "tests.rs"
}

pub fn check(repo: &Repo) -> Vec<Violation> {
    let source_file =
        Regex::new(r"[A-Za-z0-9_][A-Za-z0-9_./+-]*\.(c|h|cc|cpp|hpp|f|f90|R|r|Rmd)\b")
            .expect("static regex");
    let mut out = Vec::new();
    for path in repo.files().iter().filter(|p| in_scope(p)) {
        let Some(src) = repo.read(path) else {
            out.push(unreadable(NAME, path));
            continue;
        };
        if is_module_index(&src) {
            continue;
        }
        match header(&src) {
            Header::Derived(value) if source_file.is_match(&value) => {}
            Header::Derived(value) => out.push(Violation::new(
                NAME,
                path,
                1,
                format!("`Derived from: {value}` names no source file; give the R, Rfast or susieR file, e.g. `R 4.5.2 src/nmath/dnorm.c`"),
            )),
            Header::Original(reason) if !reason.is_empty() => {}
            Header::Original(_) => out.push(Violation::new(NAME, path, 1, "`Original work:` needs a reason")),
            Header::Missing => out.push(Violation::new(
                NAME,
                path,
                1,
                "no `Derived from: <upstream file>` or `Original work: <reason>` in the leading comments",
            )),
        }
    }
    out
}

enum Header {
    Derived(String),
    Original(String),
    Missing,
}

/// Reads the comments before the first line of code.
fn header(src: &str) -> Header {
    let mut in_block = false;
    let mut lines = src.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        let text = if in_block {
            if let Some(idx) = trimmed.find("*/") {
                in_block = false;
                &trimmed[..idx]
            } else {
                trimmed
            }
        } else if let Some(rest) = trimmed.strip_prefix("/*") {
            if let Some(idx) = rest.find("*/") {
                &rest[..idx]
            } else {
                in_block = true;
                rest
            }
        } else if let Some(rest) = trimmed.strip_prefix("//") {
            rest
        } else if trimmed.is_empty() || trimmed.starts_with("#!") || trimmed.starts_with("#[") {
            continue;
        } else {
            break;
        };
        let text = text.trim_start_matches(['/', '!', '*']).trim();
        if let Some(value) = text.strip_prefix("Derived from:") {
            let mut value = value.trim().to_owned();
            if value.is_empty()
                && let Some(next) = lines.peek()
            {
                value = next
                    .trim()
                    .trim_start_matches(['/', '!', '*'])
                    .trim()
                    .to_owned();
            }
            return Header::Derived(value);
        }
        if let Some(reason) = text.strip_prefix("Original work:") {
            return Header::Original(reason.trim().to_owned());
        }
    }
    Header::Missing
}

/// A file that only declares modules and re-exports ports nothing.
fn is_module_index(src: &str) -> bool {
    use syn::Item;
    let Ok(file) = syn::parse_file(src) else {
        return false;
    };
    file.items.iter().all(|item| match item {
        Item::Mod(m) => m.content.is_none(),
        Item::Use(_) | Item::ExternCrate(_) => true,
        _ => false,
    })
}
