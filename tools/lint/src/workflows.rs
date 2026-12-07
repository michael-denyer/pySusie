//! Workflow hardening lints.
//!
//! - `action-pins`: every `uses:` is a full commit SHA with a version comment, because tags can be
//!   moved to inject code.
//! - `run-interpolation`: no `${{ ... }}` inside a `run:` script. Pass values through `env:` and
//!   read them as shell variables.
//! - `workflow-permissions`: each workflow declares top-level `permissions:`, and no `permissions`
//!   that GitHub reads, at the top level or in a job, is `write-all`.

use crate::text::{Comment, extension, strip_comment};
use crate::yaml_ast::{Node, load};
use crate::{Repo, Violation, unreadable};
use regex::Regex;
use std::sync::OnceLock;

pub const PINS_NAME: &str = "action-pins";
pub const RUN_NAME: &str = "run-interpolation";
pub const PERMS_NAME: &str = "workflow-permissions";

fn is_workflow(path: &str) -> bool {
    matches!(extension(path), "yml" | "yaml")
        && (path.starts_with(".github/workflows/")
            || (path.starts_with(".github/actions/")
                && matches!(crate::text::file_name(path), "action.yml" | "action.yaml")))
}

pub fn check_pins(repo: &Repo) -> Vec<Violation> {
    static USES: OnceLock<Regex> = OnceLock::new();
    static SHA: OnceLock<Regex> = OnceLock::new();
    static DIGEST: OnceLock<Regex> = OnceLock::new();
    let uses = USES.get_or_init(|| {
        Regex::new(r#"^\s*(?:-\s+)?(?:\{\s*(?:[^}]*?,\s*)?)?uses:\s*("[^"]+"|'[^']+'|[^\s,}]+)"#)
            .expect("static regex")
    });
    let sha = SHA.get_or_init(|| {
        Regex::new(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(/[A-Za-z0-9_./-]+)?@[0-9a-f]{40}$")
            .expect("static regex")
    });
    let digest = DIGEST
        .get_or_init(|| Regex::new(r"^docker://\S+@sha256:[0-9a-f]{64}$").expect("static regex"));
    let mut out = Vec::new();
    for path in repo.files().iter().filter(|p| is_workflow(p)) {
        let Some(text) = repo.read(path) else {
            out.push(unreadable(PINS_NAME, path));
            continue;
        };
        for (idx, line) in text.lines().enumerate() {
            let code = strip_comment(line, Comment::Hash);
            let Some(cap) = uses.captures(code) else {
                continue;
            };
            let target = cap[1].trim_matches(['\'', '"']);
            if target.starts_with("./") {
                continue;
            }
            let pinned = sha.is_match(target) || digest.is_match(target);
            let commented = line[code.len()..]
                .strip_prefix('#')
                .is_some_and(|c| !c.trim().is_empty());
            if !pinned {
                out.push(Violation::new(
                    PINS_NAME,
                    path,
                    idx + 1,
                    format!(
                        "`{target}` is not pinned to a full commit SHA (or a sha256 image digest)"
                    ),
                ));
            } else if !commented {
                out.push(Violation::new(
                    PINS_NAME,
                    path,
                    idx + 1,
                    format!("`{target}` needs a `# vX.Y.Z` comment naming the pinned version"),
                ));
            }
        }
    }
    out
}

/// A `run:` key in block style: its indent, an optional `- `, and the rest of the line.
const RUN_KEY: &str = r"^(\s*)(-\s+)?run:\s*(.*)$";
/// A quoted `run:` value inside a flow mapping.
const FLOW_RUN: &str = r#"[{,]\s*run:\s*("(?:[^"\\]|\\.)*"|'[^']*')"#;

pub fn check_run_interpolation(repo: &Repo) -> Vec<Violation> {
    static RUN: OnceLock<Regex> = OnceLock::new();
    static FLOW: OnceLock<Regex> = OnceLock::new();
    let run = RUN.get_or_init(|| Regex::new(RUN_KEY).expect("static regex"));
    let flow = FLOW.get_or_init(|| Regex::new(FLOW_RUN).expect("static regex"));
    let mut out = Vec::new();
    for path in repo.files().iter().filter(|p| is_workflow(p)) {
        let Some(text) = repo.read(path) else {
            out.push(unreadable(RUN_NAME, path));
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        let mut idx = 0;
        while idx < lines.len() {
            if let Some(cap) = flow.captures(lines[idx]) {
                flag_expression(path, idx + 1, &cap[1], &mut out);
            }
            let Some(cap) = run.captures(lines[idx]) else {
                idx += 1;
                continue;
            };
            let key_indent = cap[1].len() + cap.get(2).map_or(0, |m| m.as_str().len());
            let value = strip_comment(&cap[3], Comment::Hash).trim();
            flag_expression(path, idx + 1, value, &mut out);
            let quoted_or_block = value.starts_with(['|', '>', '\'', '"']);
            idx += 1;
            while idx < lines.len()
                && (lines[idx].trim().is_empty() || indent(lines[idx]) > key_indent)
            {
                let line = if quoted_or_block {
                    lines[idx]
                } else {
                    strip_comment(lines[idx], Comment::Hash)
                };
                flag_expression(path, idx + 1, line, &mut out);
                idx += 1;
            }
        }
    }
    out
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

fn flag_expression(path: &str, line_no: usize, text: &str, out: &mut Vec<Violation>) {
    if text.contains("${{") {
        out.push(Violation::new(
            RUN_NAME,
            path,
            line_no,
            "`${{ ... }}` inside `run:` is expanded before the shell runs; pass the value through `env:` and use `\"$NAME\"`",
        ));
    }
}

pub fn check_permissions(repo: &Repo) -> Vec<Violation> {
    let mut out = Vec::new();
    for path in repo
        .files()
        .iter()
        .filter(|p| p.starts_with(".github/workflows/") && is_workflow(p))
    {
        let Some(text) = repo.read(path) else {
            out.push(unreadable(PERMS_NAME, path));
            continue;
        };
        let root = match load(&text) {
            Ok(Some(root @ Node::Map { .. })) => root,
            Ok(Some(other)) => {
                out.push(Violation::new(
                    PERMS_NAME,
                    path,
                    other.line(),
                    "is not a YAML mapping, so its `permissions:` cannot be checked",
                ));
                continue;
            }
            Ok(None) => {
                out.push(no_top_level(path));
                continue;
            }
            Err((line, message)) => {
                out.push(Violation::new(
                    PERMS_NAME,
                    path,
                    line,
                    format!(
                        "cannot be read as YAML, so its `permissions:` cannot be checked: {message}"
                    ),
                ));
                continue;
            }
        };
        // GitHub reads `permissions` at the top level and in each job, and nowhere else.
        let top = root.entries("permissions");
        let mut granted = top.clone();
        for (jobs, _) in root.entries("jobs") {
            for (id, job, via) in jobs.members() {
                // A job an alias or a merge put there is reported where it is used.
                let aliased = matches!(job, Node::Map { aliased: true, .. });
                let at = via.or_else(|| aliased.then(|| id.line()));
                for (value, line) in job.entries("permissions") {
                    granted.push((value, at.unwrap_or(line)));
                }
            }
        }
        let mut lines: Vec<usize> = granted
            .into_iter()
            // A block scalar keeps its newline, and GitHub may trim it, so the check trims too.
            .filter(|(value, _)| value.text().is_some_and(|t| t.trim() == "write-all"))
            .map(|(_, line)| line)
            .collect();
        lines.sort_unstable();
        lines.dedup();
        for line in lines {
            out.push(Violation::new(
                PERMS_NAME,
                path,
                line,
                "`write-all` grants every scope; list only the scopes the job needs",
            ));
        }
        if top.is_empty() {
            out.push(no_top_level(path));
        }
    }
    out
}

fn no_top_level(path: &str) -> Violation {
    Violation::new(
        PERMS_NAME,
        path,
        0,
        "no top-level `permissions:`; declare `contents: read` and raise it per job",
    )
}
