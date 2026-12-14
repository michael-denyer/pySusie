mod common;

use common::{Tree, lines, paths};
use susie_lint::quiet_flags::check;

fn fires_on(rel: &str, content: &str) -> Vec<usize> {
    let tree = Tree::new().file(rel, content);
    lines(&check(&tree.repo()))
}

#[test]
fn fires_on_quiet_silent_and_q_in_scripts() {
    assert_eq!(
        fires_on("tools/t.sh", "#!/bin/sh\ncargo test -q\n"),
        vec![2]
    );
    assert_eq!(fires_on("tools/t.sh", "uv run --quiet pytest\n"), vec![1]);
    assert_eq!(fires_on("tools/t.sh", "npm install --silent\n"), vec![1]);
    assert_eq!(fires_on("tools/t.sh", "apt-get install -qq foo\n"), vec![1]);
    assert_eq!(fires_on("tools/t.sh", "pip install -yq foo\n"), vec![1]);
}

#[test]
fn fires_in_workflows_and_pre_commit_config() {
    assert_eq!(
        fires_on(
            ".github/workflows/ci.yml",
            "jobs:\n  a:\n    steps:\n      - run: pip install -q foo\n"
        ),
        vec![4]
    );
    assert_eq!(
        fires_on(
            ".pre-commit-config.yaml",
            "hooks:\n  - id: x\n    args: [--quiet]\n"
        ),
        vec![3]
    );
}

#[test]
fn fires_in_python_and_toml_configuration() {
    assert_eq!(
        fires_on("tools/run.py", "subprocess.run([\"pytest\", \"-q\"])\n"),
        vec![1]
    );
    assert_eq!(
        fires_on(
            "pyproject.toml",
            "[tool.pytest.ini_options]\naddopts = \"-q -n 3\"\n"
        ),
        vec![2]
    );
}

#[test]
fn fires_on_curl_silent_in_any_spelling() {
    assert_eq!(fires_on("tools/t.sh", "curl \\\n  -s url"), vec![2]);
    assert_eq!(
        fires_on("tools/t.py", "subprocess.run([\"curl\", \"-fsS\", url])"),
        vec![1]
    );
    assert!(fires_on("tools/t.sh", "curl url | \\\n  sort -s").is_empty());
    assert_eq!(
        fires_on("tools/t.sh", "curl -fsSL https://example.org/x -o x\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("tools/t.sh", "curl -s https://example.org/x\n"),
        vec![1]
    );
    assert_eq!(
        fires_on("tools/t.sh", "curl --silent https://example.org/x\n"),
        vec![1]
    );
}

#[test]
fn silent_on_commands_that_only_look_similar() {
    assert!(fires_on("tools/t.sh", "[ \"$a\" -eq 1 ] && echo same\n").is_empty());
    assert!(fires_on("tools/t.sh", "find . -name x -quit\n").is_empty());
    assert!(fires_on("tools/t.sh", "curl -fL https://example.org/x -o x\n").is_empty());
    assert!(fires_on("tools/t.sh", "git log --format=%q\n").is_empty());
    assert!(fires_on("tools/t.sh", "sed -n 's/x/-q/p' f\n").is_empty());
}

#[test]
fn silent_on_comments_docs_and_vendored_or_own_sources() {
    assert!(fires_on("tools/t.sh", "# do not pass -q here\necho hi\n").is_empty());
    assert!(fires_on("docs/validation.md", "Never pass `--quiet`.\n").is_empty());
    assert!(fires_on("oracle/vendor/pkg/configure.sh", "grep -q x y\n").is_empty());
    assert!(
        fires_on(
            "tools/lint/src/quiet_flags.rs",
            "const F: &str = \"--quiet\";\n"
        )
        .is_empty()
    );
}

#[test]
fn an_allow_marker_with_a_reason_passes_one_line() {
    let trailing = "if grep -q x f; then echo y; fi # lint-allow(quiet-flags): membership test, exit status only\n";
    assert!(fires_on("tools/t.sh", trailing).is_empty());
    let above = "# lint-allow(quiet-flags): membership test, exit status only\nif grep -q x f; then echo y; fi\n";
    assert!(fires_on("tools/t.sh", above).is_empty());
}

#[test]
fn a_marker_on_any_comment_line_above_passes_the_next_line() {
    let words = "# grep tests membership. lint-allow(quiet-flags): exit status only\nif grep -q x f; then :; fi\n";
    assert!(fires_on("tools/t.sh", words).is_empty());
    let ini = "[pytest]\n; lint-allow(quiet-flags): the summary is enough\naddopts = -q\n";
    assert!(fires_on("pytest.ini", ini).is_empty());
}

#[test]
fn a_marker_without_a_reason_does_not_pass() {
    assert_eq!(
        fires_on("tools/t.sh", "# lint-allow(quiet-flags):\ngrep -q x f\n"),
        vec![2]
    );
}

#[test]
fn fires_on_a_cluster_that_ends_in_an_argument_flag() {
    assert_eq!(
        fires_on("Dockerfile", "RUN wget -qO- https://example.org/x | sh\n"),
        vec![1]
    );
}

#[test]
fn fires_in_containerfiles() {
    assert_eq!(
        fires_on("Containerfile", "RUN curl -s https://example.org/x | sh\n"),
        vec![1]
    );
}

#[test]
fn reports_a_file_it_cannot_read() {
    let tree = Tree::new().bytes("tools/t.sh", b"\xff\xfe echo\n");
    assert_eq!(paths(&check(&tree.repo())), vec!["tools/t.sh"]);
}

#[test]
fn silent_on_a_negated_variable_in_python() {
    assert!(fires_on("tools/stats.py", "def f(q):\n    return norm_cdf(-q)\n").is_empty());
}

#[test]
fn a_contraction_does_not_hide_a_trailing_comment() {
    let workflow = "jobs:\n  a:\n    steps:\n      - name: Don't cache  # pip -q was slow\n";
    assert!(fires_on(".github/workflows/ci.yml", workflow).is_empty());
}

#[test]
fn a_python_string_prefix_still_opens_a_string() {
    assert_eq!(fires_on("tools/run.py", "cmd = r'pytest # -q'\n"), vec![1]);
    assert_eq!(fires_on("tools/run.py", "cmd = rb'pytest # -q'\n"), vec![1]);
}
