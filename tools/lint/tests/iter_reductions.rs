mod common;

use common::{Tree, lines};
use susie_lint::iter_reductions::check;

const CORE: &str = "crates/susie-core/src";

fn fires_on(src: &str) -> Vec<usize> {
    let tree = Tree::new().file(&format!("{CORE}/fit.rs"), src);
    lines(&check(&tree.repo()))
}

#[test]
fn fires_on_float_and_untyped_reductions() {
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().sum::<f64>() }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().sum() }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().product() }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().fold(0.0, |a, b| a + b) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64], s: f64) -> f64 { v.iter().fold(s, |a, b| a + b) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> Option<f64> { v.iter().copied().reduce(|a, b| a + b) }\n"),
        vec![1]
    );
}

#[test]
fn reports_the_line_of_the_reducer_in_a_chain() {
    assert_eq!(
        fires_on(
            "fn f(v: &[f64]) -> f64 {\n    v.iter()\n        .map(|x| x * 2.0)\n        .sum()\n}\n"
        ),
        vec![4]
    );
}

#[test]
fn fires_inside_macro_bodies() {
    assert_eq!(
        fires_on("fn t(v: &[f64]) {\n    assert!(v.iter().sum::<f64>() > 0.0);\n}\n"),
        vec![2]
    );
}

#[test]
fn fires_on_the_path_forms_and_the_traits() {
    assert_eq!(
        fires_on("fn f(v: Vec<f64>) -> f64 { Iterator::sum(v.into_iter()) }\n"),
        vec![1]
    );
    assert_eq!(fires_on("use std::iter::Sum;\n"), vec![1]);
    assert_eq!(fires_on("impl Product for Acc {}\n"), vec![1]);
}

#[test]
fn passes_reductions_the_tokens_prove_are_integers() {
    assert!(fires_on("fn f(v: &[usize]) -> usize { v.iter().sum::<usize>() }\n").is_empty());
    assert!(
        fires_on(
            "fn f(v: &[bool]) -> usize { v.iter().fold(0usize, |n, b| n + usize::from(*b)) }\n"
        )
        .is_empty()
    );
    assert!(
        fires_on("fn f(v: &[bool]) -> usize { v.iter().fold(0, |n, b| n + usize::from(*b)) }\n")
            .is_empty()
    );
}

#[test]
fn a_float_literal_start_is_not_an_integer_reduction() {
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().fold(0f64, |a, b| a + b) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().fold(1e3, |a, b| a + b) }\n"),
        vec![1]
    );
}

#[test]
fn passes_with_an_allow_marker_that_gives_a_reason() {
    let same_line = "fn f(v: &[u8]) -> usize { v.iter().map(|b| usize::from(*b)).sum() } // lint-allow(iter-reductions): counts bytes\n";
    assert!(fires_on(same_line).is_empty());
    let line_above = "// lint-allow(iter-reductions): counts credible sets\nfn f(v: &[u8]) -> usize { v.iter().map(|b| usize::from(*b)).sum() }\n";
    assert!(fires_on(line_above).is_empty());
}

#[test]
fn a_marker_beside_code_does_not_cover_the_next_line() {
    let block = "fn f(v: &[u8], w: &[f64]) -> f64 {\n    /* lint-allow(iter-reductions): counts bytes */ let n: usize = v.iter().map(|b| usize::from(*b)).sum();\n    w.iter().sum::<f64>() + n as f64\n}\n";
    assert_eq!(fires_on(block), vec![3]);
}

#[test]
fn a_marker_without_a_reason_or_for_another_rule_does_not_pass() {
    assert_eq!(
        fires_on("// lint-allow(iter-reductions):\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n"),
        vec![2]
    );
    assert_eq!(
        fires_on(
            "// lint-allow(quiet-flags): not this rule\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n"
        ),
        vec![2]
    );
}

#[test]
fn silent_inside_rmath_and_outside_the_core_crate() {
    let tree = Tree::new()
        .file(
            &format!("{CORE}/rmath/reduce.rs"),
            "fn f(v: &[f64]) -> f64 { v.iter().sum() }\n",
        )
        .file(
            "crates/parity/src/lib.rs",
            "fn f(v: &[f64]) -> f64 { v.iter().sum() }\n",
        );
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn silent_on_comments_strings_fields_and_the_rmath_kernel_call() {
    let src = "// v.iter().sum() is banned\nfn f(a: &Acc, v: &[f64]) -> f64 {\n    let _ = \"v.iter().sum()\";\n    let _ = a.sum + 1.0;\n    rmath::sum(v)\n}\n";
    assert!(fires_on(src).is_empty());
}

#[test]
fn fires_on_try_rfold_and_raw_identifiers() {
    assert_eq!(
        fires_on(
            "fn f(v: &[f64]) -> Option<f64> { v.iter().try_rfold(0.0, |a, &x| Some(a + x)) }\n"
        ),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { v.iter().r#sum::<f64>() }\n"),
        vec![1]
    );
}

#[test]
fn a_function_return_arrow_does_not_close_a_turbofish() {
    assert_eq!(
        fires_on("fn f() { let _ = it.sum::<Wrapper<fn() -> f64>>(); }"),
        vec![1]
    );
}

#[test]
fn fires_on_a_reduction_called_through_any_path_but_the_kernels() {
    assert_eq!(
        fires_on("fn f<I: Iterator<Item = f64>>(i: I) -> f64 { I::sum(i) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f(v: &[f64]) -> f64 { <_ as Iterator>::sum::<f64>(v.iter()) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on(
            "use std::iter::Iterator as It;\nfn f(v: &[f64]) -> f64 { It::sum::<f64>(v.iter()) }\n"
        ),
        vec![2]
    );
}

#[test]
fn passes_the_kernels_called_by_path() {
    let src = "fn f(v: &[f64]) -> f64 {\n    let a = rmath::sum(v);\n    let b = crate::rmath::reduce::sum(v);\n    a + b + reduce::sum(v)\n}\n";
    assert!(fires_on(src).is_empty());
}

#[test]
fn a_file_the_lint_cannot_read_is_a_violation_not_a_silent_skip() {
    let big = "// pad\n".repeat(400_000) + "fn f(v: &[f64]) -> f64 { v.iter().sum() }\n";
    assert_eq!(fires_on(&big), vec![0]);
}

#[test]
fn a_reason_counts_only_on_a_line_that_is_a_whole_comment() {
    let one_line = "/* lint-allow(iter-reductions): integer count */\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n";
    assert!(fires_on(one_line).is_empty());
    // A line inside a comment that an earlier line opened is read on its own, as code.
    let continued = "/* Counts bytes.\n * lint-allow(iter-reductions): integer count */\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n";
    assert_eq!(fires_on(continued), vec![3]);
}

#[test]
fn a_reason_after_code_covers_only_its_line_whatever_sits_above() {
    let glob = "const G: &str = \"src/**/*.rs\";\nfn f(v: &[f64]) -> f64 { v.iter().sum() } // lint-allow(iter-reductions): this one only\nfn g(v: &[f64]) -> f64 { v.iter().sum() }\n";
    assert_eq!(fires_on(glob), vec![3]);
}

#[test]
fn reads_a_file_of_many_markers_in_linear_time() {
    let above = "// lint-allow(iter-reductions): integer count\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n";
    let after_code = "let n = 0; // lint-allow(iter-reductions): integer count\nfn f(v: &[f64]) -> f64 { v.iter().sum() }\n";
    let started = std::time::Instant::now();
    assert!(fires_on(&above.repeat(10_000)).is_empty());
    assert_eq!(fires_on(&after_code.repeat(10_000)).len(), 10_000);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn a_reason_after_code_covers_only_its_line_below_a_string_that_spans_lines() {
    for string in [
        "const H: &str = \"globs:\n  src/*\n\";\n",
        "const H: &str = r\"globs:\n  src/*\n\";\n",
        "const H: &str = r#\"globs \"quoted\":\n  src/*\n\"#;\n",
    ] {
        let src = format!(
            "{string}fn f(v: &[f64]) -> f64 {{ v.iter().sum() }} // lint-allow(iter-reductions): this one only\nfn g(v: &[f64]) -> f64 {{ v.iter().sum() }}\n"
        );
        let last = src.lines().count();
        assert_eq!(fires_on(&src), vec![last], "{src:?}");
    }
}
