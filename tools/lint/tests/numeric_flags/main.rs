#[path = "../common/mod.rs"]
mod common;

use common::Tree;
use susie_lint::numeric_flags;

pub(crate) fn fires_on(rel: &str, content: &str) -> bool {
    let t = Tree::new().file(rel, content);
    !numeric_flags::check(&t.repo()).is_empty()
}

pub(crate) fn messages(rel: &str, content: &str) -> Vec<String> {
    let t = Tree::new().file(rel, content);
    numeric_flags::check(&t.repo())
        .into_iter()
        .map(|v| v.message)
        .collect()
}

pub(crate) fn quoted(rel: &str, content: &str) -> Vec<String> {
    messages(rel, content)
        .into_iter()
        .map(|m| m.split('`').nth(1).unwrap_or("").to_owned())
        .collect()
}

mod c_and_rust_attrs;
mod cargo_and_build_files;
mod flags_and_cpus;
