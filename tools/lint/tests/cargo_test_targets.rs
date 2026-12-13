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

const NONE: Vec<usize> = Vec::new();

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
    assert_eq!(
        fires_on(
            "tools/t.sh",
            "cargo test -p parity --test detects --test fixture\n"
        ),
        NONE
    );
}

#[test]
fn reads_the_equals_and_quoted_spellings() {
    assert_eq!(
        fires_on("tools/t.sh", "cargo test --test=detects --test 'fixture'\n"),
        NONE
    );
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
fn skips_names_a_shell_or_workflow_fills_in() {
    for line in [
        "cargo test --test \"$1\" -- --ignored\n",
        "cargo test --test \"$test_target\"\n",
        "cargo test --test \"${target}_gate\"\n",
        "cargo test --test gate_$n\n",
        "cargo test --test ${{ matrix.target }}\n",
        "cargo test --tests\n",
    ] {
        assert_eq!(fires_on("tools/t.sh", line), NONE, "{line}");
    }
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
    assert_eq!(lines(&check(&tree.repo())), NONE);
}

#[test]
fn ignores_comments_and_takes_an_allow_marker() {
    assert_eq!(
        fires_on("tools/t.sh", "# cargo test --test kriging\n"),
        NONE
    );
    assert_eq!(
        fires_on(
            "tools/t.sh",
            "other --test kriging # lint-allow(cargo-test-targets): not cargo\n"
        ),
        NONE
    );
    assert_eq!(
        fires_on(
            "tools/t.sh",
            "# lint-allow(cargo-test-targets): not cargo\nother --test kriging\n"
        ),
        NONE
    );
}

#[test]
fn scans_command_files_only() {
    assert_eq!(
        fires_on("docs/notes.md", "cargo test --test kriging\n"),
        NONE
    );
    assert_eq!(
        fires_on("oracle/vendor/x/run.sh", "cargo test --test kriging\n"),
        NONE
    );
}

#[test]
fn reports_a_command_file_it_cannot_read() {
    let tree = workspace().bytes("tools/t.sh", &[0xff, 0xfe, b'\n']);
    assert_eq!(paths(&check(&tree.repo())), vec!["tools/t.sh"]);
}
