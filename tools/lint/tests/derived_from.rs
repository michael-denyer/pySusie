mod common;

use common::{Tree, paths};
use susie_lint::derived_from::check;

const CORE: &str = "crates/susie-core/src";

fn fires_on(src: &str) -> bool {
    let tree = Tree::new().file(&format!("{CORE}/rmath/dnorm.rs"), src);
    !check(&tree.repo()).is_empty()
}

const CODE: &str = "pub fn dnorm(x: f64) -> f64 { x }\n";

#[test]
fn fires_on_a_file_with_code_and_no_header() {
    assert!(fires_on(CODE));
}

#[test]
fn fires_when_the_header_names_no_source_file() {
    assert!(fires_on(&format!(
        "//! Derived from: memory of how R does it\n{CODE}"
    )));
    assert!(fires_on(&format!("//! Derived from:\n{CODE}")));
}

#[test]
fn fires_on_original_work_without_a_reason() {
    assert!(fires_on(&format!("//! Original work:\n{CODE}")));
}

#[test]
fn fires_when_the_header_comes_after_code() {
    assert!(fires_on(&format!(
        "{CODE}// Derived from: R 4.5.2 src/nmath/dnorm.c\n"
    )));
}

#[test]
fn passes_a_derived_from_header_that_names_a_source_file() {
    assert!(!fires_on(&format!(
        "//! Derived from: R 4.5.2 src/nmath/dnorm.c (dnorm4)\n{CODE}"
    )));
    assert!(!fires_on(&format!(
        "// Derived from: susieR R/susie_utils.R:2621\n{CODE}"
    )));
    assert!(!fires_on(&format!(
        "/* Derived from: Rfast src/cora.cpp */\n{CODE}"
    )));
    assert!(!fires_on(&format!(
        "/*\n * Derived from: R 4.5.2 src/appl/dgemv.f\n */\n{CODE}"
    )));
}

#[test]
fn passes_when_the_source_file_is_on_the_next_comment_line() {
    assert!(!fires_on(&format!(
        "//! Derived from:\n//!   R 4.5.2 src/main/array.c\n{CODE}"
    )));
}

#[test]
fn passes_a_header_after_inner_attributes_and_blank_lines() {
    assert!(!fires_on(&format!(
        "#![allow(clippy::many_single_char_names)]\n\n//! Derived from: R 4.5.2 src/nmath/dnorm.c\n{CODE}"
    )));
}

#[test]
fn passes_original_work_with_a_reason() {
    assert!(!fires_on(&format!(
        "//! Original work: the oracle profile is this project's own design.\n{CODE}"
    )));
}

#[test]
fn passes_a_module_index_with_no_header() {
    assert!(!fires_on(
        "pub mod blas;\nmod brent;\npub use brent::brent_fmin;\n"
    ));
}

#[test]
fn does_not_pass_a_file_that_declares_an_inline_module_with_code() {
    assert!(fires_on("mod inner {\n    pub fn f() {}\n}\n"));
}

#[test]
fn silent_for_tests_directories_and_other_crates() {
    let tree = Tree::new()
        .file(&format!("{CORE}/rmath/tests/blas.rs"), CODE)
        .file(&format!("{CORE}/fit/tests.rs"), CODE)
        .file("crates/parity/src/lib.rs", CODE);
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn names_the_file_missing_a_header() {
    let tree = Tree::new()
        .file(
            &format!("{CORE}/a.rs"),
            &format!("//! Derived from: R 4.5.2 src/nmath/dnorm.c\n{CODE}"),
        )
        .file(&format!("{CORE}/b.rs"), CODE);
    assert_eq!(
        paths(&check(&tree.repo())),
        vec!["crates/susie-core/src/b.rs"]
    );
}

#[test]
fn a_file_the_lint_cannot_read_is_a_violation_not_a_silent_skip() {
    let big = "// pad\n".repeat(400_000) + CODE;
    assert!(fires_on(&big));
}
