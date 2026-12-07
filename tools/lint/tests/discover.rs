mod common;

use common::Tree;
use susie_lint::discover::{FuzzTarget, fuzz_matrix, fuzz_targets, kani_matrix, kani_packages};

const FUZZ_MANIFEST: &str = "[package]\nname = \"susie-core-fuzz\"\n\n[workspace]\n\n[[bin]]\nname = \"parse_case\"\npath = \"fuzz_targets/parse_case.rs\"\n";

#[test]
fn an_empty_repo_has_no_fuzz_targets_and_an_empty_matrix() {
    let tree = Tree::new().file("README.md", "x\n");
    let targets = fuzz_targets(&tree.repo()).expect("empty is not an error");
    assert!(targets.is_empty());
    assert_eq!(fuzz_matrix(&targets), r#"{"include":[]}"#);
}

#[test]
fn finds_every_bin_of_every_fuzz_crate() {
    let tree = Tree::new()
        .file("crates/susie-core/fuzz/Cargo.toml", FUZZ_MANIFEST)
        .file("crates/susie-core/fuzz/fuzz_targets/parse_case.rs", "fn main() {}\n")
        .file(
            "crates/parity/fuzz/Cargo.toml",
            "[workspace]\n\n[[bin]]\nname = \"a\"\npath = \"fuzz_targets/a.rs\"\n\n[[bin]]\nname = \"b\"\npath = \"fuzz_targets/b.rs\"\n",
        )
        .file("crates/parity/fuzz/fuzz_targets/a.rs", "fn main() {}\n")
        .file("crates/parity/fuzz/fuzz_targets/b.rs", "fn main() {}\n");
    let targets = fuzz_targets(&tree.repo()).expect("valid fuzz crates");
    assert_eq!(
        targets,
        vec![
            FuzzTarget {
                crate_dir: "crates/parity".into(),
                target: "a".into()
            },
            FuzzTarget {
                crate_dir: "crates/parity".into(),
                target: "b".into()
            },
            FuzzTarget {
                crate_dir: "crates/susie-core".into(),
                target: "parse_case".into()
            },
        ]
    );
    assert_eq!(
        fuzz_matrix(&targets),
        r#"{"include":[{"crate":"crates/parity","target":"a"},{"crate":"crates/parity","target":"b"},{"crate":"crates/susie-core","target":"parse_case"}]}"#
    );
}

#[test]
fn a_target_file_with_no_bin_entry_is_an_error_not_a_silent_skip() {
    let tree = Tree::new()
        .file("crates/susie-core/fuzz/Cargo.toml", FUZZ_MANIFEST)
        .file(
            "crates/susie-core/fuzz/fuzz_targets/parse_case.rs",
            "fn main() {}\n",
        )
        .file(
            "crates/susie-core/fuzz/fuzz_targets/orphan.rs",
            "fn main() {}\n",
        );
    let errors = fuzz_targets(&tree.repo()).expect_err("orphan target must fail discovery");
    assert!(errors.iter().any(|e| e.contains("orphan")), "{errors:?}");
}

#[test]
fn a_target_name_with_shell_characters_is_an_error() {
    let manifest = "[workspace]\n\n[[bin]]\nname = \"a;b\"\npath = \"fuzz_targets/a.rs\"\n";
    let tree = Tree::new().file("crates/susie-core/fuzz/Cargo.toml", manifest);
    let errors = fuzz_targets(&tree.repo()).expect_err("unsafe name must fail");
    assert!(errors.iter().any(|e| e.contains("a;b")), "{errors:?}");
}

#[test]
fn a_fuzz_crate_the_root_workspace_would_absorb_is_an_error() {
    let manifest = "[[bin]]\nname = \"a\"\npath = \"fuzz_targets/a.rs\"\n";
    let tree = Tree::new()
        .file(
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/susie-core\"]\n",
        )
        .file("crates/susie-core/fuzz/Cargo.toml", manifest)
        .file("crates/susie-core/fuzz/fuzz_targets/a.rs", "fn main() {}\n");
    let errors = fuzz_targets(&tree.repo()).expect_err("must name the workspace problem");
    assert!(errors.iter().any(|e| e.contains("workspace")), "{errors:?}");
}

#[test]
fn kani_finds_packages_with_a_cfg_kani_module_or_a_proof_attribute() {
    let tree = Tree::new()
        .file(
            "crates/susie-core/Cargo.toml",
            "[package]\nname = \"susie-core\"\n",
        )
        .file(
            "crates/susie-core/src/lib.rs",
            "#[cfg(kani)]\nmod proofs {\n    #[kani::proof]\n    fn p() {}\n}\n",
        )
        .file("crates/parity/Cargo.toml", "[package]\nname = \"parity\"\n")
        .file(
            "crates/parity/src/lib.rs",
            "#[cfg(any(test, kani))]\nmod t {}\n",
        )
        .file("crates/other/Cargo.toml", "[package]\nname = \"other\"\n")
        .file("crates/other/src/lib.rs", "#[kani::proof]\nfn p() {}\n");
    let found = kani_packages(&tree.repo()).expect("valid crates");
    assert_eq!(found, vec!["other", "parity", "susie-core"]);
    assert_eq!(
        kani_matrix(&found),
        r#"{"include":[{"package":"other"},{"package":"parity"},{"package":"susie-core"}]}"#
    );
}

#[test]
fn kani_ignores_comments_strings_and_fuzz_crates_and_finds_none_in_an_empty_repo() {
    let tree = Tree::new()
        .file(
            "crates/susie-core/Cargo.toml",
            "[package]\nname = \"susie-core\"\n",
        )
        .file(
            "crates/susie-core/src/lib.rs",
            "// #[kani::proof] lives elsewhere\nfn f() { let _ = \"cfg(kani)\"; }\n",
        )
        .file("crates/susie-core/fuzz/Cargo.toml", FUZZ_MANIFEST)
        .file(
            "crates/susie-core/fuzz/fuzz_targets/parse_case.rs",
            "#[cfg(kani)]\nfn f() {}\n",
        );
    assert!(kani_packages(&tree.repo()).expect("valid").is_empty());
    assert_eq!(kani_matrix(&[]), r#"{"include":[]}"#);
}
