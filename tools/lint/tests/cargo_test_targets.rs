mod common;

use common::{Tree, lines, paths};
use susie_lint::cargo_test_targets::check;

/// A crate with the integration tests `detects`, a file, and `fixture`, a directory.
fn workspace() -> Tree {
    Tree::new()
        .file("crates/parity/Cargo.toml", "[package]\nname = \"parity\"\n")
        .file("crates/parity/tests/detects.rs", "")
        .file("crates/parity/tests/fixture/main.rs", "")
}

fn fires_on(rel: &str, content: &str) -> Vec<usize> {
    let tree = workspace().file(rel, content);
    lines(&check(&tree.repo()))
}

#[test]
fn fires_on_a_workflow_that_names_a_deleted_test() {
    let tree = workspace().file(
        ".github/workflows/sanitizers.yml",
        "jobs:\n  miri:\n    steps:\n      - run: |\n          cargo miri test -p parity \\\n            --lib --test detects --test kriging \\\n            -- --skip slow\n",
    );
    let found = check(&tree.repo());
    assert_eq!(lines(&found), vec![6]);
    assert!(found[0].message.contains("`--test kriging`"));
}

#[test]
fn reports_every_missing_name_on_a_line() {
    assert_eq!(
        fires_on(
            "tools/t.sh",
            "cargo test --test kriging --test detects --test gone\n"
        ),
        vec![1, 1]
    );
}

#[test]
fn accepts_test_files_and_test_directories() {
    let both = "cargo test -p parity --test detects --test fixture\n";
    assert!(fires_on("tools/t.sh", both).is_empty());
}

#[test]
fn reads_the_equals_and_quoted_spellings() {
    assert!(fires_on("tools/t.sh", "cargo test --test=detects --test 'fixture'\n").is_empty());
    assert_eq!(
        fires_on("tools/t.sh", "cargo test --test=kriging\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("tools/t.sh", "cargo test --test \"kriging\"\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("prek.toml", "args = [\"--test=kriging\"]\n"),
        vec![1]
    );
}

#[test]
fn reads_a_name_in_the_next_list_item() {
    assert_eq!(
        fires_on("prek.toml", "args = [\"--test\", \"kriging\"]\n"),
        vec![1]
    );
    assert_eq!(
        fires_on(
            "tools/run.py",
            "subprocess.run([\"cargo\", \"test\", \"--test\", 'kriging'])\n"
        ),
        vec![1]
    );
    assert!(fires_on("prek.toml", "args = [\"--test\", \"detects\"]\n").is_empty());
    assert!(
        fires_on(
            "tools/run.py",
            "cmd = [\"cargo\", \"test\", \"--test\", name]\n"
        )
        .is_empty()
    );
}

#[test]
fn reads_a_name_on_the_next_line_after_a_continuation() {
    assert_eq!(
        fires_on(
            "tools/t.sh",
            "cargo test --lib --test \\\n    kriging -- --ignored\n"
        ),
        vec![2]
    );
    assert!(fires_on("tools/t.sh", "cargo test --test \\\n    detects\n").is_empty());
}

#[test]
fn skips_names_a_shell_or_workflow_fills_in() {
    for line in [
        "cargo test --test \"$1\" -- --ignored\n",
        "cargo test --test \"$test_target\"\n",
        "cargo test --test \"${target}_gate\"\n",
        "cargo test --test gate_$n\n",
        "cargo test --test gate_\"$n\"\n",
        "cargo test --test \"gate_\"$n\n",
        "cargo test --test ${{ matrix.target }}\n",
        "cargo test --tests\n",
    ] {
        assert!(fires_on("tools/t.sh", line).is_empty(), "{line}");
    }
}

#[test]
fn skips_upper_case_usage_placeholders() {
    let usage = "echo \"usage: run.sh [--test NAME] [--test TEST_2]\"\n";
    assert!(fires_on("tools/t.sh", usage).is_empty());
    assert_eq!(
        fires_on("tools/t.sh", "cargo test --test Kriging\n"),
        vec![1]
    );
}

#[test]
fn a_contraction_does_not_hide_a_trailing_comment() {
    let workflow = "jobs:\n  a:\n    steps:\n      - name: Don't cache  # was --test kriging\n";
    assert!(fires_on(".github/workflows/ci.yml", workflow).is_empty());
}

#[test]
fn a_tests_file_outside_a_crate_is_not_a_target() {
    let tree = workspace()
        .file("tools/scratch/tests/orphan.rs", "")
        .file("tools/t.sh", "cargo test --test orphan\n");
    assert_eq!(lines(&check(&tree.repo())), vec![1]);
}

#[test]
fn a_root_crate_has_targets_too() {
    let tree = Tree::new()
        .file("Cargo.toml", "[package]\nname = \"root\"\n")
        .file("tests/smoke.rs", "")
        .file("tools/t.sh", "cargo test --test smoke\n");
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn ignores_comments_and_takes_an_allow_marker() {
    assert!(fires_on("tools/t.sh", "# cargo test --test kriging\n").is_empty());
    let trailing = "other --test kriging # lint-allow(cargo-test-targets): not cargo\n";
    assert!(fires_on("tools/t.sh", trailing).is_empty());
    let above = "# lint-allow(cargo-test-targets): not cargo\nother --test kriging\n";
    assert!(fires_on("tools/t.sh", above).is_empty());
}

#[test]
fn scans_command_files_only() {
    assert!(fires_on("docs/notes.md", "cargo test --test kriging\n").is_empty());
    assert!(fires_on("oracle/vendor/x/run.sh", "cargo test --test kriging\n").is_empty());
}

#[test]
fn reports_a_command_file_it_cannot_read() {
    let tree = workspace().bytes("tools/t.sh", &[0xff, 0xfe, b'\n']);
    assert_eq!(paths(&check(&tree.repo())), vec!["tools/t.sh"]);
}
