//! CMake preset `"include"` graph resolution for `numeric-flags`.

use super::NAME;
use crate::text::{Comment, is_vendored};
use crate::{Repo, Violation};
use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;

pub(super) fn is_cmake_preset(name: &str) -> bool {
    name == "CMakePresets.json" || name == "CMakeUserPresets.json"
}

/// Follows `"include"` edges out of CMake preset files and scans any JSON file not already
/// scanned by the top-level file walk.
pub(super) fn scan_included(
    repo: &Repo,
    roots: Vec<(String, String)>,
    comment_style: fn(&str) -> Option<Comment>,
    scan_file: fn(&str, &str, Comment, &mut Vec<Violation>),
    out: &mut Vec<Violation>,
) {
    let mut includes: Vec<(String, String, Option<String>)> = roots
        .iter()
        .flat_map(|(preset, text)| preset_includes(preset, text))
        .collect();
    let mut seen = HashSet::new();
    while let Some((preset, written, included)) = includes.pop() {
        let Some(path) = included else {
            out.push(cannot_include(&preset, &written));
            continue;
        };
        let scanned = repo.files().contains(&path) && comment_style(&path).is_some();
        if scanned || is_vendored(&path) || !seen.insert(path.clone()) {
            continue;
        }
        match repo.read(&path) {
            Some(text) => {
                scan_file(&path, &text, Comment::Hash, out);
                includes.extend(preset_includes(&path, &text));
            }
            None => out.push(cannot_include(&preset, &written)),
        }
    }
}

/// Each path a CMake preset file lists under `"include"`: the preset, the path as written, and the
/// path in the checkout it names, or `None` when it names none, being absolute, outside the
/// checkout, or built from a macro such as `${sourceDir}`.
fn preset_includes(preset: &str, text: &str) -> Vec<(String, String, Option<String>)> {
    static LIST: OnceLock<Regex> = OnceLock::new();
    static STRING: OnceLock<Regex> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        Regex::new(r#""include"\s*:\s*\[(?P<items>[^\]]*)\]"#).expect("static regex")
    });
    let string = STRING.get_or_init(|| Regex::new(r#""((?:[^"\\]|\\.)*)""#).expect("static regex"));
    let dir = preset.rsplit_once('/').map_or("", |(dir, _)| dir);
    list.captures_iter(text)
        .flat_map(|cap| string.captures_iter(cap.name("items").map_or("", |m| m.as_str())))
        .map(|s| {
            let written = s[1].to_owned();
            let path = resolve(dir, &written);
            (preset.to_owned(), written, path)
        })
        .collect()
}

fn resolve(dir: &str, rel: &str) -> Option<String> {
    if rel.starts_with('/') || rel.contains('$') {
        return None;
    }
    let mut parts: Vec<&str> = dir.split('/').filter(|p| !p.is_empty()).collect();
    for part in rel.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            part => parts.push(part),
        }
    }
    Some(parts.join("/"))
}

fn cannot_include(preset: &str, written: &str) -> Violation {
    Violation::new(
        NAME,
        preset,
        0,
        format!("includes `{written}`, which cannot be read, so it cannot be checked"),
    )
}
