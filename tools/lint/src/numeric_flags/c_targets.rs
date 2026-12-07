//! C `target` / `target_clones` attributes and `#pragma GCC target` / `_Pragma` checking.

use super::line_scan::{CPU_COMPUTED, FMA, is_fma_feature, refused_cpu};
use super::{NAME, is_c_family};
use crate::Violation;
use crate::text::{Lines, strip_comment};
use regex::Regex;
use std::sync::OnceLock;

/// Where a C `target`, `__target__` or `target_clones` attribute or `#pragma GCC target` starts.
const C_TARGET: &str =
    r"(?P<name>\b(?:__)?target(?:_clones)?(?:__)?)\s*\(|#\s*pragma\s+GCC\s+target\b";

/// Reads every string in the argument list of a C `target`, `__target__` or `target_clones`
/// attribute, or a `#pragma GCC target`, as comma-separated items.
pub(super) fn check_c_targets(path: &str, lines: &Lines, out: &mut Vec<Violation>) {
    static PRAGMA: OnceLock<Regex> = OnceLock::new();
    static START: OnceLock<Regex> = OnceLock::new();
    let pragma = PRAGMA.get_or_init(|| {
        Regex::new(r#"_Pragma\s*\(\s*"((?:[^"\\]|\\.)*)"\s*\)"#).expect("static regex")
    });
    let start = START.get_or_init(|| Regex::new(C_TARGET).expect("static regex"));
    // `_Pragma("GCC target(\"fma\")")` is the pragma its string spells.
    let owned: Vec<String> = lines
        .iter()
        .map(|l| {
            pragma
                .replace_all(strip_comment(l, lines.style()), |c: &regex::Captures| {
                    format!(
                        "#pragma {}",
                        c[1].replace("\\\"", "\"").replace("\\\\", "\\")
                    )
                })
                .into_owned()
        })
        .collect();
    let code: Vec<&str> = owned.iter().map(String::as_str).collect();
    for (line, text) in code.iter().enumerate() {
        for cap in start.captures_iter(text) {
            let open = cap.get(0).map_or(0, |m| m.end());
            // The match ends after the attribute's `(`; a pragma's list has not opened yet.
            let depth = usize::from(cap.name("name").is_some());
            let (strings, computed) = target_strings(&code, line, open, depth);
            let shown = format!(
                "{}({})",
                cap.name("name").map_or("target", |m| m.as_str()),
                strings
                    .iter()
                    .map(|(_, s)| format!("\"{s}\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let mut hits: Vec<(usize, &str)> = Vec::new();
            if computed && is_c_family(path) {
                hits.push((line, CPU_COMPUTED));
            }
            for (at, s) in &strings {
                for item in s.split(',').map(|i| i.trim().trim_start_matches('+')) {
                    let item = item.to_ascii_lowercase();
                    let why = if item.starts_with("no-") {
                        None
                    } else if let Some(cpu) = item
                        .strip_prefix("arch=")
                        .or_else(|| item.strip_prefix("cpu="))
                    {
                        let named = !cpu.is_empty()
                            && cpu
                                .chars()
                                .all(|c| c.is_ascii_alphanumeric() || "_.+-".contains(c));
                        if named {
                            refused_cpu(cpu)
                        } else {
                            Some(CPU_COMPUTED)
                        }
                    } else {
                        is_fma_feature(&item, true).then_some(FMA)
                    };
                    if let Some(why) = why {
                        hits.push((*at, why));
                    }
                }
            }
            hits.dedup();
            for (at, why) in hits {
                if !lines.allowed(line + 1, NAME) && !lines.allowed(at + 1, NAME) {
                    out.push(Violation::new(
                        NAME,
                        path,
                        at + 1,
                        format!("`{shown}`: {why}"),
                    ));
                }
            }
        }
    }
}

/// The strings of the argument list that starts at `code[line][open..]`, each with its line, up to
/// the parenthesis that closes it, and whether the list holds anything but strings.
fn target_strings(
    code: &[&str],
    line: usize,
    open: usize,
    mut depth: usize,
) -> (Vec<(usize, String)>, bool) {
    let mut strings: Vec<(usize, String)> = Vec::new();
    let mut computed = false;
    // Only whitespace since the last string closed, so the next one continues it.
    let mut adjacent = false;
    for (at, text) in code.iter().enumerate().skip(line) {
        let mut chars = text[if at == line { open } else { 0 }..].chars();
        let mut string: Option<(usize, String)> = None;
        while let Some(c) = chars.next() {
            match (string.as_mut(), c) {
                (Some(_), '"') => {
                    strings.extend(string.take());
                    adjacent = true;
                }
                (Some((_, s)), '\\') => s.extend(chars.next()),
                (Some((_, s)), c) => s.push(c),
                (None, '"') => {
                    let joined = if adjacent { strings.pop() } else { None };
                    string = Some(joined.unwrap_or((at, String::new())));
                }
                (None, c) if c.is_whitespace() || c == '\\' => {}
                (None, '(') => {
                    depth += 1;
                    adjacent = false;
                }
                (None, ')') if depth <= 1 => return (strings, computed),
                (None, ')') => {
                    depth -= 1;
                    adjacent = false;
                }
                (None, ',') => adjacent = false,
                (None, _) => {
                    computed = true;
                    adjacent = false;
                }
            }
        }
        if depth == 0 && !text.trim_end().ends_with('\\') {
            break;
        }
    }
    (strings, computed)
}
