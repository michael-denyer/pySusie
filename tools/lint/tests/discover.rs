mod common;

use common::Tree;
use susie_lint::discover::{
    FuzzTarget, KaniShard, fuzz_matrix, fuzz_targets, kani_matrix, kani_packages, kani_shards,
};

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

const PINS: &str = "tools/lint/kani-expected.txt";

/// A repo with one crate, `demo`, whose `src/lib.rs` is `source`, and with `pins`.
fn demo(source: &str, pins: &str) -> Tree {
    Tree::new()
        .file("crates/demo/Cargo.toml", "[package]\nname = \"demo\"\n")
        .file("crates/demo/src/lib.rs", source)
        .file(PINS, pins)
}

fn shard(package: &str, harnesses: &[&str]) -> KaniShard {
    KaniShard {
        package: package.into(),
        harnesses: harnesses.iter().map(|&h| h.into()).collect(),
    }
}

/// The shards of a `demo` with harnesses of these names, pinned at the seconds beside them.
fn demo_with_seconds(seconds: &[(&str, u32)]) -> Vec<KaniShard> {
    let pins: String = seconds
        .iter()
        .map(|(name, s)| format!("demo {name} 0 {s}\n"))
        .collect();
    kani_shards(&demo("", &pins).repo()).expect("valid lines")
}

#[test]
fn kani_gives_each_package_its_own_shards() {
    let pins = "# A comment.\ndemo m::a 0 1\nother c 0 1\ndemo m::b 2 1\n";
    assert_eq!(
        kani_shards(&demo("", pins).repo()).expect("valid lines"),
        [shard("demo", &["m::a", "m::b"]), shard("other", &["c"])]
    );
}

#[test]
fn kani_starts_another_shard_when_one_would_take_over_900_seconds() {
    assert_eq!(
        demo_with_seconds(&[("a", 300), ("b", 600)]),
        [shard("demo", &["b", "a"])]
    );
    assert_eq!(
        demo_with_seconds(&[("a", 301), ("b", 600), ("c", 2)]),
        [shard("demo", &["b"]), shard("demo", &["a", "c"])]
    );
}

#[test]
fn kani_fills_shards_up_to_a_harness_slower_than_900_seconds() {
    assert_eq!(
        demo_with_seconds(&[("a", 1), ("b", 500), ("c", 2000), ("d", 1400)]),
        [shard("demo", &["c"]), shard("demo", &["d", "b", "a"])]
    );
}

#[test]
fn a_kani_package_without_a_line_is_an_error() {
    for source in [
        "#[kani::proof]\nfn a() {}\n",
        "#[cfg(kani)]\nmod proofs;\n",
        "fn cannot_be_tokenized() { \"",
    ] {
        let errors = kani_shards(&demo(source, "other a 0 1\n").repo()).expect_err(source);
        assert_eq!(errors.len(), 1, "{source}{errors:?}");
        assert!(errors[0].contains("`demo`"), "{errors:?}");
    }
}

#[test]
fn a_malformed_kani_line_is_an_error() {
    for line in [
        "demo a 0",
        "demo a 0 1 2",
        "demo a zero 1",
        "demo a 0 1.5",
        "demo $(id) 0 1",
        "de;mo a 0 1",
    ] {
        let tree = demo("fn a() {}\n", &format!("# A comment.\n\n{line}\n"));
        let errors = kani_shards(&tree.repo()).expect_err(line);
        assert!(errors[0].contains(&format!("{PINS}:3")), "{errors:?}");
    }
}

#[test]
fn the_kani_matrix_numbers_the_shards_of_each_package() {
    assert_eq!(
        kani_matrix(&[
            shard("a", &["p"]),
            shard("b", &["m::q", "m::r"]),
            shard("b", &["m::s"])
        ]),
        r#"{"include":[{"package":"a","shard":"1/1","harnesses":"p"},{"package":"b","shard":"1/2","harnesses":"m::q m::r"},{"package":"b","shard":"2/2","harnesses":"m::s"}]}"#
    );
}
