//! Cargo manifest and lockfile `libm` dependency checks for `numeric-flags`.

use super::NAME;
use crate::Violation;
use toml::Value;

const DEP_TABLES: &[&str] = &["dependencies", "dev-dependencies", "build-dependencies"];

pub(super) fn check_lockfile(path: &str, text: &str, out: &mut Vec<Violation>) {
    let Some(doc) = toml_table(path, text, out) else {
        return;
    };
    let Some(Value::Array(pkgs)) = doc.get("package") else {
        return;
    };
    for pkg in pkgs {
        if pkg.get("name").and_then(Value::as_str) == Some("libm") {
            out.push(Violation::new(
                NAME,
                path,
                0,
                "the `libm` crate is in the dependency graph; R and Rust must share the system libm",
            ));
        }
    }
}

pub(super) fn check_manifest(path: &str, text: &str, out: &mut Vec<Violation>) {
    let Some(doc) = toml_table(path, text, out) else {
        return;
    };
    let mut tables: Vec<&toml::Table> = Vec::new();
    for key in DEP_TABLES {
        if let Some(Value::Table(t)) = doc.get(*key) {
            tables.push(t);
        }
    }
    if let Some(Value::Table(ws)) = doc.get("workspace")
        && let Some(Value::Table(t)) = ws.get("dependencies")
    {
        tables.push(t);
    }
    if let Some(Value::Table(targets)) = doc.get("target") {
        for cfg in targets.values().filter_map(Value::as_table) {
            for key in DEP_TABLES {
                if let Some(Value::Table(t)) = cfg.get(*key) {
                    tables.push(t);
                }
            }
        }
    }
    for deps in tables {
        for (key, spec) in deps {
            let renamed = spec.get("package").and_then(Value::as_str);
            if renamed.unwrap_or(key) == "libm" || enables_libm_feature(spec) {
                out.push(Violation::new(
                    NAME,
                    path,
                    0,
                    format!(
                        "dependency `{key}` brings in the `libm` crate; use the system libm through std"
                    ),
                ));
            }
        }
    }
    if let Some(Value::Table(features)) = doc.get("features") {
        for (name, members) in features {
            let hit = members
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(is_libm_member);
            if hit {
                out.push(Violation::new(
                    NAME,
                    path,
                    0,
                    format!(
                        "feature `{name}` enables the `libm` crate; use the system libm through std"
                    ),
                ));
            }
        }
    }
}

fn toml_table(path: &str, text: &str, out: &mut Vec<Violation>) -> Option<toml::Table> {
    match text.parse::<toml::Table>() {
        Ok(doc) => Some(doc),
        Err(e) => {
            out.push(Violation::new(
                NAME,
                path,
                0,
                format!(
                    "is not valid TOML, so it cannot be checked for `libm`: {}",
                    e.message()
                ),
            ));
            None
        }
    }
}

fn enables_libm_feature(spec: &Value) -> bool {
    spec.get("features")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .any(is_libm_member)
}

/// `libm`, `dep:libm`, `num-traits/libm`, `num-traits?/libm`.
fn is_libm_member(s: &str) -> bool {
    s == "libm" || s == "dep:libm" || s.ends_with("/libm")
}
