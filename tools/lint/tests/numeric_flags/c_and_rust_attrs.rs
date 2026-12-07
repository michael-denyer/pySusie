use crate::common::{Tree, lines};
use crate::fires_on;
use susie_lint::numeric_flags::check;

#[test]
fn reads_every_string_of_every_c_target_spelling() {
    // clang 21 fuses under the first four. GCC takes several strings and the pragma; that is from
    // GCC's documentation, as no x86_64 GCC was run.
    for code in [
        "__attribute__((__target__(\"fma\"))) double f(double);\n",
        "__attribute__((__target__(\"arch=haswell\"))) double f(double);\n",
        "__attribute__((target_clones(\"fma\",\"default\"))) double f(double);\n",
        "__attribute__((target_clones(\"arch=haswell\",\"default\"))) double f(double);\n",
        "__attribute__((target(\"avx2\",\"fma\"))) void k(void);\n",
        "#pragma GCC target(\"tune=generic\", \"arch=haswell\")\n",
        "#pragma GCC target \"fma\"\n",
    ] {
        assert!(fires_on("src/k.c", code), "{code:?}");
    }
    for code in [
        "__attribute__((target_clones(\"avx2\",\"default\"))) double f(double);\n",
        "#pragma GCC target(\"tune=haswell\")\n",
        "__attribute__((target(\"arch=x86-64-v2\"))) void k(void);\n",
    ] {
        assert!(!fires_on("src/k.c", code), "{code:?}");
    }
    let tree = Tree::new().file(
        "src/k.c",
        "__attribute__((target_clones(\n    \"avx2\",\n    \"arch=haswell\",\n    \"default\")))\ndouble f(double);\n",
    );
    assert_eq!(lines(&check(&tree.repo())), [3]);
}

#[test]
fn silent_on_a_c_target_that_turns_fma_off() {
    for code in [
        "__attribute__((target(\"no-fma\"))) void k(void);\n",
        "__attribute__((target(\"avx2,no-fma,no-fma4\"))) void k(void);\n",
        "__attribute__((target(\"no-avx512f\"))) void k(void);\n",
    ] {
        assert!(!fires_on("src/k.c", code), "{code:?}");
    }
}

#[test]
fn pins_spellings_that_already_fire() {
    for (rel, content) in [
        ("tools/build.sh", "cl /O2 /arch:AVX512 kernel.c\n"),
        ("tools/build.sh", "cl /O2 /arch:AVX10.1 kernel.c\n"),
        (
            "tools/build.sh",
            "RUSTFLAGS=\"--codegen target_cpu=haswell\"\n",
        ),
        (
            "src/k.c",
            "__attribute__((target(\"xop\"))) void k(void);\n",
        ),
        (
            "src/k.c",
            "__attribute__((target(\"avx512f\"))) void k(void);\n",
        ),
    ] {
        assert!(fires_on(rel, content), "{content:?}");
    }
}

#[test]
fn reads_containerfiles_and_cmake_presets() {
    assert!(fires_on("Containerfile", "ENV CFLAGS=-march=haswell\n"));
    assert!(fires_on(
        "CMakePresets.json",
        "{\"cacheVariables\": {\"CMAKE_C_FLAGS\": \"-march=haswell\"}}\n"
    ));
}

#[test]
fn reads_automake_templates_and_meson_builds() {
    for (rel, content) in [
        ("Makefile.in", "CFLAGS = -march=haswell\n"),
        ("src/Makefile.am", "AM_CFLAGS = -mfma\n"),
        (
            "meson.build",
            "add_project_arguments('-march=haswell', language: 'c')\n",
        ),
    ] {
        assert!(fires_on(rel, content), "{rel}");
    }
}

#[test]
fn reads_the_files_a_cmake_preset_includes() {
    let tree = Tree::new()
        .file(
            "sub/CMakePresets.json",
            "{\"version\": 6,\n \"include\": [\"../cmake/linux.json\",\n  \"missing.json\"]}\n",
        )
        .file(
            "cmake/linux.json",
            "{\"include\": [\"base.json\"],\n \"cacheVariables\": {\"CMAKE_C_FLAGS\": \"-march=haswell\"}}\n",
        )
        .file(
            "cmake/base.json",
            "{\"include\": [\"linux.json\"],\n \"cacheVariables\": {\"CMAKE_C_FLAGS\": \"-mfma\"}}\n",
        )
        .file(
            "cmake/unused.json",
            "{\"cacheVariables\": {\"CMAKE_C_FLAGS\": \"-march=haswell\"}}\n",
        );
    let found = check(&tree.repo());
    let mut at: Vec<(&str, usize)> = found.iter().map(|v| (v.path.as_str(), v.line)).collect();
    at.sort();
    assert_eq!(
        at,
        [
            ("cmake/base.json", 2),
            ("cmake/linux.json", 2),
            ("sub/CMakePresets.json", 0)
        ]
    );
}

#[test]
fn a_trailing_reason_covers_only_its_own_line() {
    let flags = "const F: &[&str] = &[\n    \"-mcpu=apple-m1\", // lint-allow(numeric-flags): the oracle's LAPACK\n    \"-march=haswell\",\n];\n";
    let tree = Tree::new().file("crates/x/build.rs", flags);
    assert_eq!(lines(&check(&tree.repo())), [3]);
}

#[test]
fn a_reason_on_a_comment_line_above_covers_the_next_line() {
    for (rel, content) in [
        (
            "tools/build.sh",
            "# control build. lint-allow(numeric-flags): why\ngcc -march=haswell -c k.c\n",
        ),
        (
            "oracle/build.R",
            "#' lint-allow(numeric-flags): roxygen reason\nSys.setenv(PKG_CFLAGS = \"-march=haswell\")\n",
        ),
        (
            "CMakeLists.txt",
            "#[[ lint-allow(numeric-flags): bracket reason ]]\nset(CMAKE_C_FLAGS \"-march=haswell\")\n",
        ),
        (
            "crates/x/build.rs",
            "/* lint-allow(numeric-flags): block reason */\nconst F: &str = \"-march=haswell\";\n",
        ),
    ] {
        assert!(!fires_on(rel, content), "{content:?}");
    }
}

#[test]
fn a_reason_beside_code_on_the_line_above_does_not_cover_the_next_line() {
    for (rel, content, fired) in [
        (
            "crates/x/build.rs",
            "const F: &[&str] = &[\n    /* lint-allow(numeric-flags): first */ \"-mcpu=apple-m1\",\n    \"-march=haswell\",\n];\n",
            3,
        ),
        (
            "src/k.rs",
            "#[inline] // lint-allow(numeric-flags): reason on another attribute\n#[target_feature(enable = \"fma\")]\nunsafe fn k() {}\n",
            2,
        ),
        (
            "tools/build.sh",
            "- # lint-allow(numeric-flags): dash reason\ngcc -march=haswell -c k.c\n",
            2,
        ),
    ] {
        let tree = Tree::new().file(rel, content);
        assert_eq!(lines(&check(&tree.repo())), [fired], "{content:?}");
    }
}

#[test]
fn fires_on_contraction_and_fma_flags() {
    assert!(fires_on(
        "tools/build.sh",
        "gcc -ffp-contract=fast -c kernel.c\n"
    ));
    assert!(fires_on(
        "tools/build.sh",
        "clang -ffp-contract=on -c kernel.c\n"
    ));
    assert!(fires_on("tools/build.sh", "gcc -mfma -c kernel.c\n"));
    assert!(fires_on(
        "tools/build.sh",
        "gcc -ffp-contract=\"fast\" -c kernel.c\n"
    ));
    assert!(!fires_on(
        "tools/build.sh",
        "gcc -ffp-contract='off' -c kernel.c\n"
    ));
    assert!(fires_on(
        "src/k.rs",
        "#[target_feature(\n enable = \"sse,fma\")] fn k() {}"
    ));
    assert!(!fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"sse\")] fn k() {}"
    ));
    assert!(fires_on(
        ".github/workflows/ci.yml",
        "env:\n  RUSTFLAGS: -C target-feature=+avx2,+fma\n"
    ));
}

#[test]
fn fires_on_fma_in_any_enable_of_one_target_feature() {
    assert!(fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"avx2\", enable = \"fma\")] fn k() {}"
    ));
    assert!(!fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"avx2\", enable = \"sse\")] fn k() {}"
    ));
}

#[test]
fn fires_on_features_that_imply_fma() {
    // rustc 1.97 turns `fma` on with every `avx512*` and `avx10*` feature, and clang with
    // `-mavx512f`.
    assert!(fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"avx512f\")] fn k() {}"
    ));
    assert!(fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"avx10.1\")] fn k() {}"
    ));
    assert!(fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target-feature=+avx512vl\"]\n"
    ));
    assert!(fires_on("tools/build.sh", "gcc -mavx512f -c kernel.c\n"));
    assert!(!fires_on(
        "src/k.rs",
        "#[target_feature(enable = \"avx2\")] fn k() {}"
    ));
    assert!(!fires_on(
        "tools/build.sh",
        "gcc -mavx2 -mno-avx512f -c kernel.c\n"
    ));
    assert!(!fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target-feature=-avx512f\"]\n"
    ));
}

#[test]
fn a_reason_beside_the_enable_of_a_long_attribute_allows_it() {
    let attr = "#[target_feature(\n    // lint-allow(numeric-flags): the kernel needs it\n    enable = \"fma\"\n)]\nfn k() {}\n";
    assert!(!fires_on("src/k.rs", attr));
    let tree = Tree::new().file(
        "src/k.rs",
        "#[target_feature(\n    enable = \"sse\",\n    enable = \"fma\",\n)]\nfn k() {}\n",
    );
    assert_eq!(lines(&check(&tree.repo())), [3]);
}

#[test]
fn fires_on_flags_emitted_by_a_build_script() {
    assert!(fires_on(
        "crates/susie-core/build.rs",
        "fn main() {\n    println!(\"cargo:rustc-flags=-C target-cpu=native\");\n}\n"
    ));
}

#[test]
fn reports_the_line_of_the_flag() {
    let tree = Tree::new().file(
        "tools/build.sh",
        "#!/bin/sh\necho start\ngcc -ffast-math x.c\n",
    );
    let found = check(&tree.repo());
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].line, 3);
}
