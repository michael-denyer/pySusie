//! Discovery for the fuzz and Kani workflows: which fuzz targets and which Kani harnesses exist.
//!
//! The workflows turn the answer into a job matrix. Names are checked against a strict character set
//! because a matrix value reaches a shell; the workflows also pass it through `env:`, never inline.

use crate::Repo;
use crate::rust_tokens::{Kind, Tok, is_punct, tokenize};
use crate::text::{file_name, under};
use std::cmp::Reverse;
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

/// Lists every Kani harness, as `<package> <harness> <covers> <seconds>`. run-kani.sh checks the
/// covers.
const KANI_EXPECTED: &str = "tools/lint/kani-expected.txt";

/// The most harness time one job takes, unless a single harness takes longer.
const SHARD_SECONDS: u32 = 900;

/// One Kani job: some of a package's harnesses, by the paths `cargo kani --exact` takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KaniShard {
    pub package: String,
    pub harnesses: Vec<String>,
}

struct Harness {
    package: String,
    path: String,
    seconds: u32,
}

/// The harnesses that [`KANI_EXPECTED`] lists, split into jobs. A harness under `crates/` that it
/// does not list is an error, because no job would run it, and so is a line with no harness.
pub fn kani_shards(repo: &Repo) -> Result<Vec<KaniShard>, Vec<String>> {
    let mut errors = Vec::new();
    let mut listed = listed_harnesses(repo, &mut errors);
    let mut unlisted = source_harnesses(repo, &mut errors);
    for Harness { package, path, .. } in &listed {
        let name = path.rsplit("::").next().unwrap_or(path);
        if let Some(i) = unlisted
            .iter()
            .position(|(p, n, _)| p == package && n == name)
        {
            unlisted.swap_remove(i);
        } else {
            errors.push(format!(
                "{KANI_EXPECTED}: `{path}` is not a harness in `{package}`, or is listed twice"
            ));
        }
    }
    errors.extend(unlisted.iter().map(|(package, name, file)| {
        format!("{file}: harness `{name}` has no `{package}` line in {KANI_EXPECTED}, so no job would run it")
    }));
    if !errors.is_empty() {
        return Err(errors);
    }

    listed.sort_by(|a, b| a.package.cmp(&b.package));
    Ok(listed
        .chunk_by_mut(|a, b| a.package == b.package)
        .flat_map(pack)
        .collect())
}

fn listed_harnesses(repo: &Repo, errors: &mut Vec<String>) -> Vec<Harness> {
    let text = repo.read(KANI_EXPECTED).unwrap_or_default();
    let mut listed = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if let [package, path, covers, seconds] = fields[..]
            && let (Ok(_), Ok(seconds)) = (covers.parse::<u32>(), seconds.parse())
            && safe_name(package)
            && path.split("::").all(safe_name)
        {
            listed.push(Harness {
                package: package.to_owned(),
                path: path.to_owned(),
                seconds,
            });
        } else {
            errors.push(format!(
                "{KANI_EXPECTED}:{}: not `<package> <harness> <covers> <seconds>`",
                idx + 1
            ));
        }
    }
    listed
}

/// The package, name and file of every harness under `crates/`.
fn source_harnesses(repo: &Repo, errors: &mut Vec<String>) -> Vec<(String, String, String)> {
    let mut found = Vec::new();
    for manifest in repo.files().iter().filter(|p| is_crate_manifest(p)) {
        let package = repo
            .read(manifest)
            .and_then(|t| t.parse::<toml::Table>().ok())
            .and_then(|d| d.get("package")?.get("name")?.as_str().map(str::to_owned))
            .unwrap_or_default();
        let crate_dir = manifest.trim_end_matches("/Cargo.toml");
        for file in repo.files().iter().filter(|p| {
            p.ends_with(".rs") && under(p, crate_dir) && !under(p, &format!("{crate_dir}/fuzz"))
        }) {
            let Some(Ok(toks)) = repo.read(file).map(|text| tokenize(&text)) else {
                errors.push(format!("{file}: cannot read or tokenize"));
                continue;
            };
            for name in kani_harnesses(&toks) {
                found.push((package.clone(), name, file.clone()));
            }
        }
    }
    found
}

/// One package's harnesses in the fewest shards that each take at most [`SHARD_SECONDS`], or as long
/// as the slowest harness if that is longer. Each harness, slowest first, goes to the shard with the
/// least work so far.
fn pack(harnesses: &mut [Harness]) -> Vec<KaniShard> {
    harnesses.sort_by_key(|h| Reverse(h.seconds));
    let limit = harnesses[0].seconds.max(SHARD_SECONDS);
    let mut shards = Vec::new();
    for count in 1..=harnesses.len() {
        shards = vec![(0, Vec::new()); count];
        for h in harnesses.iter() {
            if let Some((seconds, paths)) = shards.iter_mut().min_by_key(|(seconds, _)| *seconds) {
                *seconds += h.seconds;
                paths.push(h.path.clone());
            }
        }
        if shards.iter().all(|(seconds, _)| *seconds <= limit) {
            break;
        }
    }
    shards
        .into_iter()
        .map(|(_, paths)| KaniShard {
            package: harnesses[0].package.clone(),
            harnesses: paths,
        })
        .collect()
}

fn is_crate_manifest(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    parts.len() == 3 && parts[0] == "crates" && parts[2] == "Cargo.toml"
}

/// The functions with a `#[kani::proof]`, except those with a `#[cfg(kani_heavy)]`, which no job
/// builds. A name that a macro fills in comes back as `$`.
fn kani_harnesses(toks: &[Tok]) -> Vec<String> {
    let mut found = Vec::new();
    let (mut proof, mut heavy) = (false, false);
    let mut attribute_depth = 0;
    let mut previous = None;
    for (at, tok) in toks.iter().enumerate() {
        match &tok.kind {
            Kind::Open(_) if attribute_depth > 0 || is_punct(previous, '#') => attribute_depth += 1,
            Kind::Close(_) if attribute_depth > 0 => attribute_depth -= 1,
            Kind::Ident(s) if attribute_depth > 0 => {
                heavy |= s == "cfg" && ident(toks.get(at + 2)) == "kani_heavy";
                proof |= s == "kani" && ident(toks.get(at + 3)).starts_with("proof");
            }
            Kind::Ident(s) if s == "fn" => {
                if proof && !heavy {
                    found.push(ident(toks.get(at + 1)).to_owned());
                }
                (proof, heavy) = (false, false);
            }
            Kind::Open('{') | Kind::Close('}') | Kind::Punct(';') => {
                (proof, heavy) = (false, false);
            }
            _ => {}
        }
        previous = Some(tok);
    }
    found
}

fn ident(tok: Option<&Tok>) -> &str {
    match tok.map(|t| &t.kind) {
        Some(Kind::Ident(s)) => s,
        _ => "$",
    }
}

/// `{"include":[{"crate":"crates/x","target":"t"}]}`. Names are validated, so no escaping is needed.
pub fn fuzz_matrix(targets: &[FuzzTarget]) -> String {
    let items: Vec<String> = targets
        .iter()
        .map(|t| format!(r#"{{"crate":"{}","target":"{}"}}"#, t.crate_dir, t.target))
        .collect();
    format!(r#"{{"include":[{}]}}"#, items.join(","))
}

/// `{"include":[{"package":"p","shard":"1/2","harnesses":"m::a m::b"}]}`, with the shards of each
/// package numbered from 1.
pub fn kani_matrix(shards: &[KaniShard]) -> String {
    let items: Vec<String> = shards
        .chunk_by(|a, b| a.package == b.package)
        .flat_map(|jobs| {
            jobs.iter().enumerate().map(|(i, job)| {
                format!(
                    r#"{{"package":"{}","shard":"{}/{}","harnesses":"{}"}}"#,
                    job.package,
                    i + 1,
                    jobs.len(),
                    job.harnesses.join(" ")
                )
            })
        })
        .collect();
    format!(r#"{{"include":[{}]}}"#, items.join(","))
}
