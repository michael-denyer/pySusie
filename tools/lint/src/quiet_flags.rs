//! Lint `quiet-flags`: no `--quiet`, `-q` or `--silent` in scripts, workflows or tool configuration.
//!
//! A tool that fails silently leaves only an exit code to diagnose. Filter noisy output instead of
//! silencing it. A flag that tests state rather than quiets output, such as `grep -q`, takes a
//! reason: `# lint-allow(quiet-flags): <reason>` on the same line, or on a
//! comment-only line above.

use crate::text::{Comment, Lines, extension, is_command_file, is_vendored, strip_comment};
use crate::{Repo, Violation, unreadable};
use regex::Regex;

pub const NAME: &str = "quiet-flags";

/// `-q` alone or in a short cluster (`-qq`, `-yq`, `-qO-`), `--quiet`, `--silent`, and the
/// single-dash spellings. `-eq` (shell test) and `-quit` (find) are filtered out afterwards.
fn flag_regex(before: &str, after: &str) -> Regex {
    Regex::new(&format!(
        r"{before}(--quiet|--silent|-quiet|-silent|-[A-Za-z]{{0,3}}q[A-Za-z]{{0,3}}){after}"
    ))
    .expect("static regex")
}

pub fn check(repo: &Repo) -> Vec<Violation> {
    // Where a flag starts and ends: line start or end, whitespace, or a list, quote or assignment
    // delimiter. Python drops the parentheses so that `norm_cdf(-q)` is not a flag.
    let shell = flag_regex(r#"(?:^|[\s\[\(,'"=])"#, r#"(?:$|[\s\]\),'"=-])"#);
    let python = flag_regex(r#"(?:^|[\s\[,'"=])"#, r#"(?:$|[\s\],'"=-])"#);
    // curl's `-s` is `--silent`.
    let curl =
        Regex::new(r#"\bcurl\b[^|;&\]\n]*(?:\s['"]?|,\s*['"])-[A-Za-z]*s[A-Za-z]*(?:$|[\s'"])"#)
            .expect("static regex");
    let curl_continues = Regex::new(r"\bcurl\b[^|;&\]\n]*\\$").expect("static regex");
    let mut out = Vec::new();
    for path in repo.files() {
        if is_vendored(path) || !is_command_file(path) {
            continue;
        }
        let Some(text) = repo.read(path) else {
            out.push(unreadable(NAME, path));
            continue;
        };
        let quiet = if extension(path) == "py" {
            &python
        } else {
            &shell
        };
        let lines = Lines::new(&text, Comment::Hash);
        let mut continued_curl = false;
        for (idx, raw) in lines.iter().enumerate() {
            let line = strip_comment(raw, Comment::Hash);
            let continuation;
            let command = if continued_curl {
                continuation = format!("curl {line}");
                &continuation
            } else {
                line
            };
            continued_curl = curl_continues.is_match(command);
            let hit = quiet
                .captures_iter(line)
                .map(|c| c[1].to_owned())
                .find(|flag| flag != "-eq" && flag != "-quit")
                .or_else(|| curl.find(command).map(|_| "curl -s".to_owned()));
            if let Some(flag) = hit
                && !lines.allowed(idx + 1, NAME)
            {
                out.push(Violation::new(
                    NAME,
                    path,
                    idx + 1,
                    format!("`{flag}` hides output a failure needs; filter the output instead, or add `lint-allow({NAME}): <reason>`"),
                ));
            }
        }
    }
    out
}
