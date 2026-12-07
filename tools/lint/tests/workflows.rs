mod common;

use common::{Tree, lines, paths};
use susie_lint::workflows::{check_permissions, check_pins, check_run_interpolation};

const SHA: &str = "3d3c42e5aac5ba805825da76410c181273ba90b1";

fn wf(body: &str) -> Tree {
    Tree::new().file(".github/workflows/ci.yml", body)
}

#[test]
fn pins_fire_on_a_tag_or_branch_ref() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/cache@main\n",
    );
    assert_eq!(lines(&check_pins(&tree.repo())), vec![4, 5]);
}

#[test]
fn pins_fire_on_a_sha_without_a_version_comment() {
    let tree = wf(&format!(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n"
    ));
    assert_eq!(lines(&check_pins(&tree.repo())), vec![4]);
}

#[test]
fn pins_fire_on_a_short_sha_and_an_unpinned_image() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@3d3c42e  # v7\n      - uses: docker://alpine:3\n",
    );
    assert_eq!(lines(&check_pins(&tree.repo())), vec![4, 5]);
}

#[test]
fn composite_actions_and_flow_mapping_steps_follow_the_same_rules() {
    let tree = Tree::new().file(
        ".github/actions/example/action.yaml",
        &format!("runs:\n  steps:\n    - {{ uses: actions/checkout@v4 }}\n    - {{ name: build, uses: 'actions/checkout@{SHA}' }} # v7\n    - run: echo\n        ${{{{ inputs.value }}}}\n"),
    );
    assert_eq!(lines(&check_pins(&tree.repo())), vec![3]);
    assert_eq!(lines(&check_run_interpolation(&tree.repo())), vec![6]);
}

#[test]
fn pins_pass_for_sha_with_comment_local_actions_and_image_digests() {
    let digest = "a".repeat(64);
    let tree = wf(&format!(
        "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}  # v7.0.1\n      - uses: ./.github/actions/x\n      - uses: docker://alpine@sha256:{digest}  # 3.20\n      - uses: owner/repo/sub/dir@{SHA} # v1\n"
    ));
    assert!(check_pins(&tree.repo()).is_empty());
}

#[test]
fn run_interpolation_fires_inline_and_in_block_scripts() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - run: echo ${{ github.event.pull_request.title }}\n      - name: b\n        run: |\n          echo hi\n          echo ${{ github.head_ref }}\n",
    );
    assert_eq!(lines(&check_run_interpolation(&tree.repo())), vec![4, 8]);
}

#[test]
fn run_interpolation_passes_when_values_go_through_env() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - name: b\n        env:\n          TITLE: ${{ github.event.pull_request.title }}\n        run: |\n          echo \"$TITLE\"\n",
    );
    assert!(check_run_interpolation(&tree.repo()).is_empty());
}

#[test]
fn run_interpolation_ignores_the_next_key_after_a_block() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - run: |\n          echo hi\n      - uses: x/y@abc\n        with:\n          v: ${{ matrix.v }}\n",
    );
    assert!(check_run_interpolation(&tree.repo()).is_empty());
}

#[test]
fn permissions_fire_when_the_workflow_declares_none() {
    let tree = wf("name: ci\non: push\njobs: {}\n");
    assert_eq!(check_permissions(&tree.repo()).len(), 1);
}

#[test]
fn permissions_pass_with_a_top_level_block() {
    let tree = wf("name: ci\npermissions:\n  contents: read\n");
    assert!(check_permissions(&tree.repo()).is_empty());
}

#[test]
fn permissions_pass_with_an_empty_top_level_map() {
    let tree = wf("name: ci\npermissions: {}\n");
    assert!(check_permissions(&tree.repo()).is_empty());
}

#[test]
fn run_interpolation_fires_in_a_flow_mapping() {
    let tree = wf(
        "jobs:\n  a:\n    steps:\n      - { name: t, run: \"echo ${{ github.event.pull_request.title }}\" }\n",
    );
    assert_eq!(lines(&check_run_interpolation(&tree.repo())), vec![4]);
}

#[test]
fn folded_and_quoted_scalars_include_their_indented_continuation_lines() {
    let tree = wf(
        "steps:\n  - run: echo\n      ${{ inputs.a }}\n  - run: \"echo\n      ${{ inputs.b }}\"\n    env:\n      ALLOWED: ${{ inputs.c }}\n",
    );
    assert_eq!(lines(&check_run_interpolation(&tree.repo())), vec![3, 5]);
}

#[test]
fn each_workflow_lint_reports_a_workflow_it_cannot_read() {
    let tree = Tree::new().bytes(
        ".github/workflows/ci.yml",
        b"\xff\xfe\npermissions:\n  contents: read\n",
    );
    let repo = tree.repo();
    let workflow = vec![".github/workflows/ci.yml"];
    assert_eq!(paths(&check_pins(&repo)), workflow);
    assert_eq!(paths(&check_run_interpolation(&repo)), workflow);
    assert_eq!(paths(&check_permissions(&repo)), workflow);
}

#[test]
fn permissions_fire_on_write_all_at_any_level() {
    let top = wf("permissions: write-all\n");
    assert_eq!(check_permissions(&top.repo()).len(), 1);
    let job = wf("permissions:\n  contents: read\njobs:\n  a:\n    permissions: write-all\n");
    assert_eq!(check_permissions(&job.repo()).len(), 1);
    assert_eq!(
        check_permissions(&wf("permissions: 'write-all' # all scopes\n").repo()).len(),
        1
    );
}

#[test]
fn permissions_fire_on_write_all_below_the_key() {
    for top in [
        "permissions:\n  write-all\n",
        "permissions: # all scopes\n# every one\n  'write-all'\n",
        "permissions: >-\n  write-all\n",
    ] {
        assert_eq!(lines(&check_permissions(&wf(top).repo())), [1], "{top:?}");
    }
    let job =
        wf("permissions:\n  contents: read\njobs:\n  a:\n    permissions:\n      write-all\n");
    assert_eq!(lines(&check_permissions(&job.repo())), [5]);
    let scopes = wf(
        "permissions:\n  contents: read\njobs:\n  a:\n    permissions:\n      contents: write\n",
    );
    assert!(check_permissions(&scopes.repo()).is_empty());
}

#[test]
fn permissions_fire_on_write_all_in_a_flow_mapping() {
    for (body, line) in [
        (
            "jobs:\n  a: { runs-on: x, permissions: \"write-all\" }\n",
            3,
        ),
        ("jobs:\n  a: { permissions: write-all, runs-on: x }\n", 3),
        (
            "jobs:\n  a: {\n    runs-on: x,\n    permissions: write-all,\n  }\n",
            5,
        ),
        (
            "jobs:\n  a: { runs-on: x,\n       permissions: write-all }\n",
            4,
        ),
        ("jobs:\n  a: { permissions:\n    write-all }\n", 3),
    ] {
        let tree = wf(&format!("permissions: {{}}\n{body}"));
        assert_eq!(lines(&check_permissions(&tree.repo())), [line], "{body:?}");
    }
    let scoped = wf("permissions: {}\njobs:\n  a: { permissions: { contents: write } }\n");
    assert!(check_permissions(&scoped.repo()).is_empty());
}

#[test]
fn permissions_fire_through_quoted_keys_tags_anchors_and_aliases() {
    for body in [
        "\"permissions\": write-all\n",
        "permissions : write-all\n",
        "permissions: !!str write-all\n",
        "permissions: &all write-all\n",
    ] {
        assert_eq!(lines(&check_permissions(&wf(body).repo())), [1], "{body:?}");
    }
    let alias = wf(
        "permissions: {}\njobs:\n  a:\n    permissions: &all\n      write-all\n  b:\n    permissions: *all\n",
    );
    assert_eq!(lines(&check_permissions(&alias.repo())), [4, 7]);
    let scopes = wf("permissions: &read\n  contents: read\njobs:\n  a:\n    permissions: *read\n");
    assert!(check_permissions(&scopes.repo()).is_empty());
    assert!(check_permissions(&wf("'permissions': {}\n").repo()).is_empty());
}

#[test]
fn permissions_ignore_run_scripts() {
    let heredoc = "permissions: read-all\njobs:\n  a:\n    steps:\n      - run: |\n          cat <<EOF\n          permissions:\n            write-all\n          EOF\n";
    let inline = "permissions: read-all\njobs:\n  a:\n    steps:\n      - run: \"echo '{ a: 1, permissions: write-all }'\"\n      - { name: x, run: \"echo permissions: write-all\" }\n";
    for body in [heredoc, inline] {
        assert!(check_permissions(&wf(body).repo()).is_empty(), "{body:?}");
    }
    let after = wf(&format!("{heredoc}  b:\n    permissions: write-all\n"));
    assert_eq!(lines(&check_permissions(&after.repo())), [11]);
}

#[test]
fn permissions_fire_in_a_job_named_run() {
    for (body, line) in [
        (
            "jobs:\n  run:\n    runs-on: x\n    permissions: write-all\n",
            5,
        ),
        (
            "jobs:\n  run:\n    runs-on: x\n    permissions:\n      write-all\n",
            5,
        ),
        ("jobs:\n  run: { runs-on: x, permissions: write-all }\n", 3),
    ] {
        let tree = wf(&format!("permissions: {{}}\n{body}"));
        assert_eq!(lines(&check_permissions(&tree.repo())), [line], "{body:?}");
    }
}

#[test]
fn permissions_read_only_the_keys_github_honours() {
    for body in [
        "permissions: read-all\njobs:\n  a:\n    steps:\n      - uses: actions/github-script@v7\n        with:\n          script: |\n            const job = {\n              permissions: 'write-all',\n            };\n",
        "permissions: read-all\njobs:\n  a:\n    steps:\n      - uses: x/y@v1\n        with:\n          body: |\n            Avoid broad tokens, permissions: write-all\n",
        "permissions: read-all\njobs:\n  a:\n    steps:\n      - { name: x, run: \"echo\n          permissions: write-all\" }\n",
        "permissions: read-all\njobs:\n  a:\n    steps:\n      - { name: x, run: 'echo it''s, permissions: write-all' }\n",
        "permissions: read-all\non:\n  workflow_dispatch:\n    inputs:\n      permissions:\n        default: write-all\n",
        "permissions: read-all\nenv:\n  permissions: write-all\n",
        "permissions: \"*all\"\n",
    ] {
        assert!(check_permissions(&wf(body).repo()).is_empty(), "{body:?}");
    }
}

#[test]
fn permissions_fire_on_every_yaml_spelling_of_write_all() {
    for (body, line) in [
        (
            "jobs:\n  a: {\n    runs-on: x,\n    permissions:\n    write-all }\n",
            5,
        ),
        (
            "env:\n  A: &p read-all\n  B: &p write-all\njobs:\n  a:\n    permissions: *p\n",
            7,
        ),
        (
            "env: { A: &ab x, B: &a write-all }\njobs:\n  a:\n    permissions: *a\n",
            5,
        ),
        (
            "env:\n  L: [ &w write-all ]\njobs:\n  a:\n    permissions: *w\n",
            6,
        ),
        ("jobs:\n  a:\n    \"permi\\x73sions\": write-all\n", 4),
        ("jobs:\n  a:\n    ? permissions\n    : write-all\n", 4),
        ("jobs:\n  a:\n    !!str permissions: write-all\n", 4),
        ("jobs:\n  a:\n    permissions: \"write\\x2Dall\"\n", 4),
        ("jobs:\n  a:\n    permissions: \"write-\\\n      all\"\n", 4),
        (
            "jobs:\n  a:\n    permissions: read-all\n    permissions: write-all\n",
            5,
        ),
    ] {
        let tree = wf(&format!("permissions: {{}}\n{body}"));
        assert_eq!(lines(&check_permissions(&tree.repo())), [line], "{body:?}");
    }
}

#[test]
fn permissions_fire_through_an_alias_or_merge_at_the_use_site() {
    let aliased = wf(
        "permissions: {}\njobs:\n  a: &job\n    runs-on: x\n    permissions: write-all\n  b: *job\n",
    );
    assert_eq!(lines(&check_permissions(&aliased.repo())), [5, 6]);
    let merged = wf(
        "permissions: {}\njobs:\n  a: &job\n    runs-on: x\n    permissions: write-all\n  b:\n    <<: *job\n    runs-on: y\n",
    );
    assert_eq!(lines(&check_permissions(&merged.repo())), [5, 7]);
}

#[test]
fn permissions_refuse_a_workflow_the_parser_cannot_read() {
    for body in [
        "permissions: {\n",
        "permissions: {}\njobs:\n  a:\n    permissions: *missing\n",
        "- permissions: read-all\n",
    ] {
        let found = check_permissions(&wf(body).repo());
        assert_eq!(found.len(), 1, "{body:?}");
        assert!(
            found[0].message.contains("YAML"),
            "{body:?}: {}",
            found[0].message
        );
    }
}

#[test]
fn permissions_refuse_aliases_that_expand_without_bound() {
    let mut body = String::from("permissions: {}\nenv:\n  x0: &a0 [a, a]\n");
    for level in 1..30 {
        body.push_str(&format!(
            "  x{level}: &a{level} [*a{}, *a{}]\n",
            level - 1,
            level - 1
        ));
    }
    let started = std::time::Instant::now();
    let found = check_permissions(&wf(&body).repo());
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(found.len(), 1);
    assert!(found[0].message.contains("YAML"), "{}", found[0].message);
}

#[test]
fn permissions_follow_a_merge_into_jobs() {
    let tree = wf(
        "permissions: {}\non: &alljobs\n  build:\n    runs-on: x\n    permissions: write-all\njobs:\n  <<: *alljobs\n",
    );
    assert_eq!(lines(&check_permissions(&tree.repo())), [7]);
}

#[test]
fn permissions_count_anchored_copies_toward_the_cap() {
    // The parser stops nesting past a few hundred levels, so five chains of 250 each copy about
    // 31,000 nodes into the anchor table.
    let chain = format!("{}x{}", "&a [".repeat(250), "]".repeat(250));
    let body: String = (0..5).fold("permissions: {}\nenv:\n".to_owned(), |body, c| {
        body + &format!("  c{c}: {chain}\n")
    });
    let found = check_permissions(&wf(&body).repo());
    assert_eq!(found.len(), 1);
    assert!(found[0].message.contains("100000"), "{}", found[0].message);
}

#[test]
fn permissions_let_a_key_after_a_merge_override_it_but_not_one_before() {
    let job = "permissions: {}\nenv:\n  d: &d {permissions: write-all}\njobs:\n  build:\n    <<: *d\n    permissions: read-all\n    runs-on: x\n";
    assert!(check_permissions(&wf(job).repo()).is_empty());
    let jobs = "permissions: {}\non: &alljobs\n  build:\n    runs-on: x\n    permissions: write-all\njobs:\n  <<: *alljobs\n  build:\n    runs-on: x\n";
    assert!(check_permissions(&wf(jobs).repo()).is_empty());
    // Ruby's parser applies `<<` in order, so the merge replaces a key set before it.
    let before = "permissions: {}\nenv:\n  d: &d {permissions: write-all}\njobs:\n  build:\n    permissions: read-all\n    <<: *d\n    runs-on: x\n";
    assert_eq!(lines(&check_permissions(&wf(before).repo())), [7]);
    let top = "permissions: read-all\n<<: {permissions: write-all}\njobs: {}\n";
    assert_eq!(lines(&check_permissions(&wf(top).repo())), [2]);
    let jobs_before = "permissions: {}\non: &alljobs\n  build:\n    runs-on: x\n    permissions: write-all\njobs:\n  build:\n    runs-on: x\n  <<: *alljobs\n";
    assert_eq!(lines(&check_permissions(&wf(jobs_before).repo())), [9]);
}

#[test]
fn permissions_refuse_a_second_document_and_a_padded_write_all() {
    let second = "permissions: {}\njobs:\n  a:\n    runs-on: x\n---\npermissions: write-all\n";
    let found = check_permissions(&wf(second).repo());
    assert_eq!(found.len(), 1);
    assert!(
        found[0].message.contains("document"),
        "{}",
        found[0].message
    );
    let padded = "permissions: |\n  write-all\n";
    assert_eq!(lines(&check_permissions(&wf(padded).repo())), [1]);
    let one = "---\npermissions: read-all\njobs: {}\n...\n";
    assert!(check_permissions(&wf(one).repo()).is_empty());
}
