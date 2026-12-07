//! `susie-lint`: run the repository lints, or discover fuzz targets and Kani packages.
//!
//! ```text
//! susie-lint [--root DIR] all              run every lint
//! susie-lint [--root DIR] <lint-name>      run one lint (see `list`)
//! susie-lint list                          print the lint names
//! susie-lint [--root DIR] discover fuzz    print `matrix=...` and `count=N` for a workflow
//! susie-lint [--root DIR] discover kani    print `matrix=...` and `count=N` for a workflow
//! ```
//!
//! Exit status is 0 when clean, 1 when a lint fires or discovery fails, and 2 on a usage error.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use susie_lint::discover::{fuzz_matrix, fuzz_targets, kani_matrix, kani_packages};
use susie_lint::{LINTS, Repo};

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let root = match args.iter().position(|a| a == "--root") {
        Some(i) if i + 1 < args.len() => {
            let dir = PathBuf::from(&args[i + 1]);
            args.drain(i..=i + 1);
            dir
        }
        Some(_) => return usage("--root needs a directory"),
        None => repo_root(),
    };
    let Some(command) = args.first().map(String::as_str) else {
        return usage("no command");
    };
    match command {
        "list" => {
            for (name, _) in LINTS {
                println!("{name}");
            }
            ExitCode::SUCCESS
        }
        "discover" => discover(&root, args.get(1).map(String::as_str)),
        "all" => run(&root, LINTS.iter().map(|(n, _)| *n).collect()),
        name if LINTS.iter().any(|(n, _)| *n == name) => run(&root, vec![name]),
        other => usage(&format!("unknown command `{other}`")),
    }
}

fn run(root: &Path, names: Vec<&str>) -> ExitCode {
    let repo = match load(root) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let mut failed = 0usize;
    for (name, lint) in LINTS.iter().filter(|(n, _)| names.contains(n)) {
        let found = lint(&repo);
        for v in &found {
            eprintln!("{v}");
        }
        if found.is_empty() {
            println!("ok   {name}");
        } else {
            println!("FAIL {name}: {} violation(s)", found.len());
            failed += 1;
        }
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn discover(root: &Path, what: Option<&str>) -> ExitCode {
    let repo = match load(root) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let (matrix, count) = match what {
        Some("fuzz") => match fuzz_targets(&repo) {
            Ok(t) => (fuzz_matrix(&t), t.len()),
            Err(e) => return fail_all(&e),
        },
        Some("kani") => match kani_packages(&repo) {
            Ok(p) => (kani_matrix(&p), p.len()),
            Err(e) => return fail_all(&e),
        },
        _ => return usage("discover needs `fuzz` or `kani`"),
    };
    println!("matrix={matrix}");
    println!("count={count}");
    ExitCode::SUCCESS
}

fn fail_all(errors: &[String]) -> ExitCode {
    for e in errors {
        eprintln!("{e}");
    }
    ExitCode::FAILURE
}

fn load(root: &Path) -> Result<Repo, ExitCode> {
    Repo::from_git(root).map_err(|e| {
        eprintln!("cannot list files under {}: {e}", root.display());
        ExitCode::from(2)
    })
}

/// The git top level of the current directory, or the directory itself outside a repository.
fn repo_root() -> PathBuf {
    Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn usage(why: &str) -> ExitCode {
    eprintln!("susie-lint: {why}");
    eprintln!(
        "usage: susie-lint [--root DIR] (all | list | <lint-name> | discover fuzz | discover kani)"
    );
    ExitCode::from(2)
}
