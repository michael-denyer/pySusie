use crate::common::{Tree, lines, paths};
use crate::fires_on;
use susie_lint::numeric_flags::check;

#[test]
fn fires_on_a_libm_dependency_in_every_form() {
    let dep = "[package]\nname = \"x\"\n\n[dependencies]\nlibm = \"0.2\"\n";
    assert!(fires_on("crates/x/Cargo.toml", dep));
    let renamed = "[dependencies]\nmymath = { package = \"libm\", version = \"0.2\" }\n";
    assert!(fires_on("crates/x/Cargo.toml", renamed));
    let target = "[target.'cfg(unix)'.dependencies]\nlibm = \"0.2\"\n";
    assert!(fires_on("crates/x/Cargo.toml", target));
    let workspace = "[workspace.dependencies]\nlibm = \"0.2\"\n";
    assert!(fires_on("Cargo.toml", workspace));
    let build = "[build-dependencies]\nlibm = \"0.2\"\n";
    assert!(fires_on("crates/x/Cargo.toml", build));
}

#[test]
fn fires_when_a_feature_switches_libm_on() {
    let via_dep_feature =
        "[dependencies]\nnum-traits = { version = \"0.2\", features = [\"libm\"] }\n";
    assert!(fires_on("crates/x/Cargo.toml", via_dep_feature));
    let via_feature = "[features]\nmath = [\"num-traits/libm\"]\n";
    assert!(fires_on("crates/x/Cargo.toml", via_feature));
}

#[test]
fn fires_when_libm_is_in_a_lockfile() {
    let lock = "version = 4\n\n[[package]]\nname = \"libm\"\nversion = \"0.2.15\"\n";
    assert!(fires_on("Cargo.lock", lock));
}

#[test]
fn silent_on_clean_manifests_lockfiles_and_flags() {
    assert!(!fires_on(
        "crates/x/Cargo.toml",
        "[dependencies]\nserde = \"1\"\n"
    ));
    assert!(!fires_on(
        "Cargo.lock",
        "version = 4\n\n[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\n"
    ));
    assert!(!fires_on(
        "tools/build.sh",
        "gcc -O2 -ffp-contract=off -march=x86-64 -c kernel.c\n"
    ));
    assert!(!fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target-feature=+crt-static\"]\n"
    ));
}

#[test]
fn silent_on_comments_docs_and_the_lints_own_sources() {
    assert!(!fires_on(
        "tools/build.sh",
        "# never pass -ffast-math here\ngcc -O2 x.c\n"
    ));
    assert!(!fires_on(
        "Cargo.toml",
        "# no fast-math: it changes bits\n[workspace]\n"
    ));
    assert!(!fires_on(
        "docs/notes.md",
        "Do not use -ffast-math or target-cpu=native.\n"
    ));
    assert!(!fires_on(
        "tools/lint/src/numeric_flags.rs",
        "const P: &str = \"-ffast-math\";\n"
    ));
}

#[test]
fn names_the_offending_file() {
    let tree = Tree::new()
        .file("tools/ok.sh", "echo ok\n")
        .file("tools/bad.sh", "gcc -ffast-math x.c\n");
    assert_eq!(paths(&check(&tree.repo())), vec!["tools/bad.sh"]);
}

#[test]
fn fires_on_the_underscore_spelling_and_quoted_values() {
    assert!(fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target_cpu=native\", \"-C\", \"target_feature=+fma\"]\n"
    ));
    assert!(fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-Ctarget-cpu=native\"]\n[env]\nX = { value = \"target-cpu = \\\"native\\\"\" }\n"
    ));
}

#[test]
fn fires_in_every_kind_of_build_file() {
    assert!(fires_on(
        "oracle/config.site",
        "CFLAGS=\"-O2 -ffast-math\"\n"
    ));
    assert!(fires_on(
        "CMakeLists.txt",
        "set(CMAKE_C_FLAGS \"-ffast-math\")\n"
    ));
    assert!(fires_on(
        "oracle/build.R",
        "Sys.setenv(PKG_CXXFLAGS = \"-O3 -ffast-math\")\n"
    ));
    assert!(fires_on(
        "xtask/src/main.rs",
        "fn main() {\n    std::env::set_var(\"RUSTFLAGS\", \"-C target-cpu=native\");\n}\n"
    ));
    assert!(fires_on("native/kernel.c", "#pragma STDC FP_CONTRACT ON\n"));
}

#[test]
fn passes_the_safe_spellings_and_a_guard_with_a_reason() {
    assert!(!fires_on(
        "Dockerfile",
        "ENV CFLAGS=\"-O2 -fno-fast-math -fno-associative-math -fno-reciprocal-math -fno-unsafe-math-optimizations\"\n"
    ));
    let guard = "if grep -e -ffast-math Makeconf; then exit 1; fi # lint-allow(numeric-flags): the guard looks for the bad flag\n";
    assert!(!fires_on("oracle/guard.sh", guard));
}

#[test]
fn reports_a_file_it_cannot_read() {
    for rel in ["tools/build.sh", "Cargo.lock"] {
        let tree = Tree::new().bytes(rel, b"\xff\xfe echo\n");
        assert_eq!(paths(&check(&tree.repo())), vec![rel], "{rel}");
    }
}

#[test]
fn reports_a_manifest_or_lockfile_that_is_not_toml() {
    for rel in ["Cargo.toml", "Cargo.lock"] {
        let tree = Tree::new().file(rel, "[package\nname = \"libm\"\n");
        assert_eq!(paths(&check(&tree.repo())), vec![rel], "{rel}");
    }
}

#[test]
fn silent_on_rust_comments_that_name_a_banned_flag() {
    assert!(!fires_on(
        "crates/susie-core/src/rmath/blas.rs",
        "//! No fast-math: target-cpu=native would change bits.\nfn f() {}\n"
    ));
}

#[test]
fn reads_a_line_of_many_inline_comments_in_linear_time() {
    let row: String = (0..40).map(|i| format!("/*{i}*/ {i}.0, ")).collect();
    let started = std::time::Instant::now();
    assert!(!fires_on(
        "src/table.c",
        &format!("static const double w[] = {{ {row}}};\n")
    ));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    assert!(
        susie_lint::text::strip_comment(
            "a /*x*/ b /*y*/ c /*z*/",
            susie_lint::text::Comment::Slash
        ) == "a /*x*/ b /*y*/ c "
    );
}

#[test]
fn a_reason_counts_only_on_a_line_that_is_a_whole_comment() {
    let one_line = "/* lint-allow(numeric-flags): bench-only kernel */\n__attribute__((target(\"arch=haswell\"))) void k(void);\n";
    assert!(!fires_on("src/k.c", one_line));
    let continued = "/* Bench kernel only.\n * lint-allow(numeric-flags): bench-only kernel */\n__attribute__((target(\"arch=haswell\"))) void k(void);\n";
    assert!(fires_on("src/k.c", continued));
    let code_then_comment = "int x = 1; /* lint-allow(numeric-flags): not for the next line */\n__attribute__((target(\"arch=haswell\"))) void k(void);\n";
    assert!(fires_on("src/k.c", code_then_comment));
}

#[test]
fn silent_on_c_code_and_tar_that_look_like_intel_flags() {
    assert!(!fires_on(
        "src/k.c",
        "int lo(void) { return -xMIN; }\nint c(int v) { return clamp(v, (-xMAX), xMAX); }\n"
    ));
    assert!(!fires_on("tools/unpack.sh", "tar -xZVF data.tar.Z\n"));
    assert!(fires_on("tools/build.sh", "icx -O2 -xcore-avx2 -c k.c\n"));
    assert!(fires_on("tools/build.sh", "icx /arch:CORE-AVX2 k.c\n"));
}

#[test]
fn fires_on_a_cpu_built_from_pieces() {
    for (rel, code) in [
        ("tools/build.sh", "gcc -march=x86-64\"$SUFFIX\" -c k.c\n"),
        (
            "tools/build.py",
            "flags.append(\"-march=x86-64\" + (\"-v3\" if avx2 else \"\"))\n",
        ),
        (
            "src/k.c",
            "static const char *f = \"-march=x86-64\" \"-v3\";\n",
        ),
        (
            "src/k.c",
            "__attribute__((target(\"arch=x86-64\" \"-v3\"))) void k(void) {}\n",
        ),
        (
            "src/k.c",
            "#define TGT \"arch=haswell\"\n__attribute__((target(TGT))) void k(void) {}\n",
        ),
        (
            "src/k.c",
            "_Pragma(\"GCC target(\\\"avx2,fma\\\")\")\nvoid k(void) {}\n",
        ),
        (
            "src/k.c",
            "#pragma GCC target \\\n  (\"avx2,fma\")\nvoid k(void) {}\n",
        ),
    ] {
        assert!(fires_on(rel, code), "{code:?}");
    }
    assert!(!fires_on(
        "tools/build.py",
        "flags.append(\"-march=x86-64\")\n"
    ));
    assert!(!fires_on(
        "src/k.c",
        "__attribute__((target(\"arch=x86-64\", \"avx2\"))) void k(void) {}\n"
    ));
}

#[test]
fn fires_on_other_compilers_fast_math_and_fma() {
    for (rel, code) in [
        ("tools/build.sh", "cl /O2 /fp:fast k.c\n"),
        ("tools/build.sh", "icx -O2 -fp-model fast k.c\n"),
        ("tools/build.sh", "icx -O2 -fp-model=fast=2 k.c\n"),
        ("tools/build.sh", "llc -O2 -mattr=+avx2,+fma k.ll\n"),
        (
            "src/k.c",
            "__attribute__((optimize(\"Ofast\"))) void k(void) {}\n",
        ),
        ("configure.ac", "CFLAGS=\"$CFLAGS -march=haswell\"\n"),
        (".bazelrc", "build --copt=-march=haswell\n"),
        ("GNUmakefile", "CFLAGS += -march=haswell\n"),
        (
            "meson.options",
            "option('arch', type: 'string', value: '-march=haswell')\n",
        ),
    ] {
        assert!(fires_on(rel, code), "{code:?}");
    }
    assert!(!fires_on("tools/build.sh", "cl /O2 /fp:precise k.c\n"));
    assert!(!fires_on(
        "tools/build.sh",
        "llc -O2 -mattr=+avx2,-fma k.ll\n"
    ));
}

#[test]
fn a_reason_after_code_covers_only_its_line_whatever_sits_above() {
    let attr = "__attribute__((target(\"arch=haswell\"))) void k(void);\n";
    for above in [
        "static const char *glob = \"src/**/*.c\";\n",
        "// handles paths like lib/*\n",
    ] {
        let c = format!("{above}int x = 1; // lint-allow(numeric-flags): only this line\n{attr}");
        let tree = Tree::new().file("src/k.c", &c);
        assert_eq!(lines(&check(&tree.repo())), vec![3], "{c:?}");
    }
    let build = "fn main() {\n    println!(\"cargo:rerun-if-changed=csrc/*.c\");\n    let a = \"-march=haswell\"; // lint-allow(numeric-flags): this line only\n    let b = \"-march=skylake\";\n}\n";
    let tree = Tree::new().file("crates/x/build.rs", build);
    assert_eq!(lines(&check(&tree.repo())), vec![4]);
}

#[test]
fn fires_on_intel_codes_of_any_length_and_case_that_turn_fma_on() {
    for (rel, code) in [
        ("tools/build.sh", "icc -O2 -xKNL -c k.c\n"),
        ("tools/build.sh", "icc -O2 -axKNM -c k.c\n"),
        ("tools/build.sh", "icl /O2 /QxKNL k.c\n"),
        ("tools/build.sh", "icx -O2 -xhaswell -c k.c\n"),
        ("tools/build.sh", "icx -O2 -xHost -c k.c\n"),
        ("R/k.R", "Sys.setenv(PKG_CFLAGS = \"-xCORE-AVX2\")\n"),
    ] {
        assert!(fires_on(rel, code), "{code:?}");
    }
    assert!(!fires_on(
        "tools/build.sh",
        "gcc -xassembler-with-cpp -c k.S\n"
    ));
}

#[test]
fn fails_closed_on_any_target_argument_that_is_not_a_string() {
    for code in [
        "__attribute__((noinline, target(TGT))) void k(void) {}\n",
        "[[gnu::target(TGT)]] void k(void) {}\n",
        "__attribute__((\n    target(TGT))) void k(void) {}\n",
        "__attribute((target(ARCH))) double k1(double a);\n",
        "__attribute__((nonnull(1),\n    hot, target(ARCH))) double k2(const double *a);\n",
    ] {
        assert!(fires_on("src/k.c", code), "{code:?}");
    }
}

#[test]
fn reads_dnl_as_a_comment_in_autoconf() {
    assert!(!fires_on(
        "configure.ac",
        "dnl Never pass -march=native here.\nAC_INIT([x], [1])\n"
    ));
    assert!(!fires_on(
        "configure.ac",
        "dnl lint-allow(numeric-flags): the probe checks the flag is refused\nAX_CHECK_COMPILE_FLAG([-march=haswell])\n"
    ));
    assert!(fires_on(
        "configure.ac",
        "AX_CHECK_COMPILE_FLAG([-march=haswell]) dnl tuned\n"
    ));
}

#[test]
fn fires_on_a_cpu_joined_from_literals_the_language_concatenates() {
    for (rel, code) in [
        (
            "src/k.c",
            "static const char *f = \"-march=x86-64\"\"-v3\";\n",
        ),
        (
            "src/k.c",
            "static const char *f = \"-march=x86-64\"\n                       \"-v3\";\n",
        ),
        (
            "tools/build.py",
            "flags = (\"-march=x86-64\"\n         \"-v3\")\n",
        ),
        ("tools/build.py", "flags.append('-march=x86-64' '-v3')\n"),
        ("tools/build.sh", "gcc -march=x86-64\"-v3\" -c k.c\n"),
        ("tools/build.sh", "gcc -march=\"x86-64\"-v3 -c k.c\n"),
        (
            "crates/x/build.rs",
            "fn main() { cc::Build::new().flag(concat!(\"-march=x86-64\", \"-v3\")); }\n",
        ),
    ] {
        assert!(fires_on(rel, code), "{code:?}");
    }
    for (rel, code) in [
        (
            "crates/x/build.rs",
            "fn main() { cc::Build::new().flag(\"-march=x86-64\".to_owned()); }\n",
        ),
        (
            "src/k.c",
            "static const char *f[] = {\"-march=x86-64\",\n    \"-O2\"};\n",
        ),
    ] {
        assert!(!fires_on(rel, code), "{code:?}");
    }
}

#[test]
fn fires_on_fast_math_and_fma_spelled_as_separate_arguments() {
    for (rel, code) in [
        (
            "CMakeLists.txt",
            "target_compile_options(k PRIVATE \"-fp-model\" \"fast\")\n",
        ),
        (
            "meson.build",
            "add_project_arguments('-fp-model', 'fast', language: 'c')\n",
        ),
        ("tools/build.sh", "llc -O2 -mattr=\"+avx2,+fma\" k.ll\n"),
        ("tools/build.sh", "llc -O2 -mattr +fma k.ll\n"),
        ("tools/build.sh", "llc -O2 -mattr=fma k.ll\n"),
        (
            "src/k.c",
            "#pragma GCC optimize \"Ofast\"\nvoid k(void) {}\n",
        ),
        (
            "src/k.c",
            "__attribute__((optimize(\"associative-math\"))) void k(void) {}\n",
        ),
        (
            "src/k.c",
            "#pragma float_control(precise, off)\nvoid k(void) {}\n",
        ),
        (
            "src/k.c",
            "void k(void) {\n#pragma clang fp reassociate(on)\n}\n",
        ),
        (
            "src/k.c",
            "void k(void) {\n#pragma clang fp reciprocal(on)\n}\n",
        ),
    ] {
        assert!(fires_on(rel, code), "{code:?}");
    }
    for (rel, code) in [
        ("tools/build.sh", "llc -O2 -mattr=-fma,+avx2 k.ll\n"),
        (
            "src/k.c",
            "__attribute__((optimize(\"no-associative-math\"))) void k(void) {}\n",
        ),
        ("src/k.c", "#pragma float_control(precise, on)\n"),
        ("src/k.c", "#pragma clang fp reassociate(off)\n"),
    ] {
        assert!(!fires_on(rel, code), "{code:?}");
    }
}

#[test]
fn reads_bazel_build_files_and_r_configure_scripts() {
    for (rel, code) in [
        (
            "BUILD.bazel",
            "cc_library(name = \"k\", copts = [\"-march=haswell\"])\n",
        ),
        (
            "BUILD",
            "cc_library(name = \"k\", copts = [\"-march=haswell\"])\n",
        ),
        ("tools/defs.bzl", "COPTS = [\"-march=haswell\"]\n"),
        ("configure", "#!/bin/sh\nCFLAGS=\"$CFLAGS -march=native\"\n"),
        ("configure.win", "CFLAGS=\"$CFLAGS -march=native\"\n"),
    ] {
        assert!(fires_on(rel, code), "{rel}");
    }
}

#[test]
fn a_reason_beside_one_line_of_a_literal_chain_covers_only_that_line() {
    let c = "static const char *f =\n    \"-mcpu=apple-m1 \" // lint-allow(numeric-flags): this line only\n    \"-march=haswell\";\n";
    let tree = Tree::new().file("src/k.c", c);
    assert_eq!(lines(&check(&tree.repo())), vec![3]);
    let py = "flags = (\n    \"-mcpu=apple-m1 \"  # lint-allow(numeric-flags): this line only\n    \"-march=haswell\"\n)\n";
    let tree = Tree::new().file("tools/build.py", py);
    assert_eq!(lines(&check(&tree.repo())), vec![3]);
}

#[test]
fn a_reason_after_code_covers_only_its_line_below_a_string_that_spans_lines() {
    let c = "static const char *g = \"src/\\\n/*.c\";\nint x = 1; // lint-allow(numeric-flags): only this line\n__attribute__((target(\"arch=haswell\"))) void k(void);\n";
    let tree = Tree::new().file("src/k.c", c);
    assert_eq!(lines(&check(&tree.repo())), vec![4]);
}

#[test]
fn fails_closed_on_an_unknown_intel_code_in_a_source_string() {
    assert!(fires_on(
        "crates/x/build.rs",
        "fn main() { cc::Build::new().flag(\"-xNEWCODE\"); }\n"
    ));
    assert!(fires_on(
        "setup.py",
        "extra_compile_args = [\"-xNEWCODE\"]\n"
    ));
    assert!(fires_on(
        "tools/build.py",
        "SCRIPT = \"\"\"\nicx -O2 -xNEWCODE -c k.c\n\"\"\"\n"
    ));
    assert!(fires_on(
        "R/k.R",
        "cmd <- \"icx -O2\n  -xNEWCODE -c k.c\"\n"
    ));
}

#[test]
fn fires_on_any_intel_code_naming_avx2_or_avx512_and_on_any_mattr_spelling() {
    assert!(fires_on("tools/build.sh", "icx -O2 -xfoo-avx512 -c k.c\n"));
    assert!(fires_on(
        "tools/build.sh",
        "llc -O2 -mattr=+avx2;+fma k.ll\n"
    ));
}
