//! Lint `numeric-flags`: no build flag or dependency that changes floating-point results.
//!
//! The port reproduces R's bits, and R shares the system libm with the Rust build. Three things move
//! those bits without touching the port's arithmetic: a `libm` crate that replaces the system math
//! library, fast-math or contraction flags, and a build tuned to a CPU that has FMA. This lint checks
//! every manifest, lockfile, workflow, script, Rust, C and R source, and build configuration for
//! them. `deny.toml` bans the `libm` crate for the whole dependency graph, which also catches
//! transitive uses.
//!
//! A line that has to name a banned flag, such as a guard that greps a `Makeconf` for it, takes
//! `lint-allow(numeric-flags): <reason>` on the same line, or on a comment-only line above.
//! The `libm` checks have no marker.

mod c_targets;
mod cargo_libm;
mod cmake_presets;
mod line_scan;
mod rust_attrs;

use crate::text::{Comment, Lines, extension, file_name, is_command_file, is_vendored};
use crate::{Repo, Violation, unreadable};

pub const NAME: &str = "numeric-flags";

pub fn check(repo: &Repo) -> Vec<Violation> {
    let mut out = Vec::new();
    let mut preset_roots = Vec::new();
    for path in repo.files() {
        if is_vendored(path) {
            continue;
        }
        let name = file_name(path);
        if name == "Cargo.lock" {
            match repo.read(path) {
                Some(text) => cargo_libm::check_lockfile(path, &text, &mut out),
                None => out.push(unreadable(NAME, path)),
            }
            continue;
        }
        let Some(style) = comment_style(path) else {
            continue;
        };
        let Some(text) = repo.read(path) else {
            out.push(unreadable(NAME, path));
            continue;
        };
        if name == "Cargo.toml" {
            cargo_libm::check_manifest(path, &text, &mut out);
        }
        scan_file(path, &text, style, &mut out);
        if cmake_presets::is_cmake_preset(name) {
            preset_roots.push((path.to_owned(), text));
        }
    }
    cmake_presets::scan_included(repo, preset_roots, comment_style, scan_file, &mut out);
    out
}

fn scan_file(path: &str, text: &str, style: Comment, out: &mut Vec<Violation>) {
    let lines = Lines::new(text, style);
    rust_attrs::check_target_features(path, text, &lines, out);
    line_scan::scan_lines(path, &lines, style, out);
    c_targets::check_c_targets(path, &lines, out);
}

/// The comment syntax of a file this lint reads, or `None` for a file it does not read.
fn comment_style(path: &str) -> Option<Comment> {
    let name = file_name(path);
    match extension(path) {
        "rs" | "c" | "h" | "cc" | "cpp" | "hpp" => Some(Comment::Slash),
        "cmake" | "R" | "r" | "bzl" => Some(Comment::Hash),
        _ if matches!(name, "configure.ac" | "configure.in") => Some(Comment::M4),
        _ if is_command_file(path)
            || is_cargo_config(path)
            || matches!(
                name,
                "config.site"
                    | "CMakeLists.txt"
                    | "Makefile.in"
                    | "Makefile.am"
                    | "GNUmakefile"
                    | "meson.build"
                    | "meson.options"
                    | "meson_options.txt"
                    | ".bazelrc"
                    | "BUILD"
                    | "BUILD.bazel"
                    | "configure"
                    | "configure.win"
                    | "configure.ucrt"
            )
            || cmake_presets::is_cmake_preset(name) =>
        {
            Some(Comment::Hash)
        }
        _ => None,
    }
}

/// C and C++ sources and headers.
pub(super) fn is_c_family(path: &str) -> bool {
    matches!(extension(path), "c" | "h" | "cc" | "cpp" | "hpp")
}

fn is_cargo_config(path: &str) -> bool {
    path.ends_with(".cargo/config") || (path.contains(".cargo/") && extension(path) == "toml")
}
