mod common;

use common::{Tree, lines, paths};
use susie_lint::fused_math::check;

const CORE: &str = "crates/susie-core/src";

fn fires_on(src: &str) -> Vec<usize> {
    let tree = Tree::new().file(&format!("{CORE}/fit.rs"), src);
    lines(&check(&tree.repo()))
}

#[test]
fn fires_on_a_mul_add_method_call() {
    assert_eq!(
        fires_on("fn f(a: f64) -> f64 {\n    a.mul_add(2.0, 1.0)\n}\n"),
        vec![2]
    );
}

#[test]
fn fires_on_the_path_form_and_in_macro_bodies() {
    assert_eq!(
        fires_on("fn f() -> f64 { f64::mul_add(1.0, 2.0, 3.0) }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn t() {\n    assert_eq!(a.mul_add(b, c), d);\n}\n"),
        vec![2]
    );
}

#[test]
fn fires_on_fma_intrinsics_and_fast_math_intrinsics() {
    assert_eq!(
        fires_on("use core::arch::x86_64::_mm256_fmadd_pd;\n"),
        vec![1]
    );
    assert_eq!(fires_on("fn f() { vfmaq_f64(a, b, c); }\n"), vec![1]);
    assert_eq!(
        fires_on("fn f() { core::intrinsics::fadd_fast(a, b); }\n"),
        vec![1]
    );
}

#[test]
fn fires_on_an_fma_instruction_in_inline_assembly() {
    assert_eq!(
        fires_on("fn f() {\n    core::arch::asm!(\"vfmadd231sd xmm0, xmm1, xmm2\");\n}\n"),
        vec![2]
    );
}

#[test]
fn silent_inside_rmath() {
    let tree = Tree::new()
        .file(
            &format!("{CORE}/rmath/blas.rs"),
            "fn f(a: f64) -> f64 { a.mul_add(2.0, 1.0) }\n",
        )
        .file(
            &format!("{CORE}/rmath.rs"),
            "fn g(a: f64) -> f64 { a.mul_add(2.0, 1.0) }\n",
        );
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn silent_on_comments_strings_and_unfused_math() {
    let src = "// a.mul_add(b, c) would fuse\n/// `mul_add` is banned\nfn f(a: f64) -> f64 {\n    let _ = \"mul_add\";\n    a * 2.0 + 1.0\n}\n";
    assert!(fires_on(src).is_empty());
}

#[test]
fn silent_outside_the_core_crate() {
    let tree = Tree::new().file(
        "crates/parity/src/lib.rs",
        "fn f(a: f64) -> f64 { a.mul_add(2.0, 1.0) }\n",
    );
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn reports_the_file_path() {
    let tree = Tree::new().file(
        &format!("{CORE}/fit/ser.rs"),
        "fn f(a: f64) -> f64 { a.mul_add(2.0, 1.0) }\n",
    );
    assert_eq!(
        paths(&check(&tree.repo())),
        vec!["crates/susie-core/src/fit/ser.rs"]
    );
}

#[test]
fn fires_on_raw_identifiers_and_renamed_links_to_fma() {
    assert_eq!(
        fires_on("fn f(a: f64) -> f64 { a.r#mul_add(2.0, 1.0) }\n"),
        vec![1]
    );
    let src = "unsafe extern \"C\" {\n    #[link_name = \"fma\"]\n    pub safe fn fused(a: f64, b: f64, c: f64) -> f64;\n}\n";
    assert_eq!(fires_on(src), vec![2]);
    assert_eq!(
        fires_on(r##"#[link_name = r#"fma"#] fn wrapped();"##),
        vec![1]
    );
    assert_eq!(
        fires_on(r#"#[link_name = "\x66ma"] fn wrapped();"#),
        vec![1]
    );
}

#[test]
fn fires_on_assembly_with_any_delimiter_and_every_fma_mnemonic() {
    assert_eq!(
        fires_on("fn f() {\n    core::arch::asm! { \"vfmadd231sd {0}, {1}, {2}\" }\n}\n"),
        vec![2]
    );
    assert_eq!(
        fires_on("fn f() { asm!(\"vfmaddsub231pd xmm0, xmm1, xmm2\"); }\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("fn f() { asm!(\"vfmsubadd132ps xmm0, xmm1, xmm2\"); }\n"),
        vec![1]
    );
}

#[test]
fn fires_on_code_pulled_in_from_outside_the_scanned_files() {
    assert_eq!(
        fires_on("#[path = \"../kernels/fma.rs\"]\nmod k;\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("include!(concat!(env!(\"OUT_DIR\"), \"/k.rs\"));\n"),
        vec![1]
    );
    assert!(fires_on("const D: &str = include_str!(\"data.txt\");\n").is_empty());
    assert_eq!(
        fires_on("#[cfg_attr(any(unix, windows), path = \"k.rs\")] mod k;"),
        vec![1]
    );
    assert!(fires_on("#[cfg(any(unix, path = \"custom\"))] mod k;").is_empty());
}

#[test]
fn a_file_the_lint_cannot_read_is_a_violation_not_a_silent_skip() {
    let big = "// pad\n".repeat(400_000) + "fn f(a: f64) -> f64 { a.mul_add(2.0, 1.0) }\n";
    assert_eq!(fires_on(&big), vec![0]);
}
