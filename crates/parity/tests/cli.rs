use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use parity::{Message, MessageClass, Value, load_case, write_case};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/golden/example-rss")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_parity"))
        .args(args)
        .output()
        .unwrap()
}

fn parity(args: &[&str]) -> i32 {
    run(args).status.code().expect("exit code")
}

// The fixture rewritten to a temp directory after `edit`.
fn edited(tag: &str, edit: fn(&mut parity::Case)) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("parity-cli-{tag}-{}", std::process::id()));
    let mut case = load_case(&fixture_dir()).unwrap();
    edit(&mut case);
    write_case(&dir, &case).unwrap();
    dir
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn check_exit_codes_follow_the_flags() {
    let golden = fixture_dir();
    let no_messages = edited("no-messages", |c| c.messages.clear());
    let no_trace = edited("no-trace", |c| c.trace.clear());

    assert_eq!(parity(&["check", s(&golden), s(&golden)]), 0);
    assert_eq!(parity(&["check", s(&golden), s(&no_messages)]), 1);
    let hint = ["--ignore-message-prefix", "HINT:"];
    assert_eq!(
        parity(&[&["check", s(&golden), s(&no_messages)][..], &hint].concat()),
        0
    );
    assert_eq!(parity(&["check", s(&golden), s(&no_trace)]), 1);
    assert_eq!(
        parity(&["check", s(&golden), s(&no_trace), "--no-trace"]),
        0
    );
    assert_eq!(parity(&["check", s(&golden), s(&golden), "--bogus"]), 2);

    std::fs::remove_dir_all(no_messages).unwrap();
    std::fs::remove_dir_all(no_trace).unwrap();
}

#[test]
fn bisect_refuses_a_golden_case_without_trace_records() {
    let golden = fixture_dir();
    let no_trace = edited("bisect-no-trace", |c| c.trace.clear());

    assert_eq!(parity(&["bisect", s(&golden), s(&golden)]), 0);
    assert_eq!(parity(&["bisect", s(&no_trace), s(&no_trace)]), 2);
    assert_eq!(parity(&["bisect", s(&golden), s(&no_trace)]), 1);

    std::fs::remove_dir_all(no_trace).unwrap();
}

fn flip_alpha_7(case: &mut parity::Case) {
    let Value::List(out) = &mut case.output.value else {
        panic!("output is a list")
    };
    let names = out.names.as_ref().unwrap();
    let i = names
        .iter()
        .position(|n| n.as_deref() == Some("alpha"))
        .unwrap();
    let Value::F64 { data, .. } = &mut out.items[i].value else {
        panic!("alpha is f64")
    };
    data[7] = f64::from_bits(data[7].to_bits() ^ 1);
}

#[test]
fn a_mismatch_names_its_r_subscript() {
    let golden = fixture_dir();
    let flipped = edited("subscript", flip_alpha_7);
    let report = flipped.with_extension("json");
    let out = run(&["check", s(&golden), s(&flipped), "--report", s(&report)]);
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains("output/alpha (R subscript [3,2], flat index 7)"),
        "{stdout}"
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(json["mismatches"][0]["index"], 7);
    assert_eq!(
        json["mismatches"][0]["subscript"],
        serde_json::json!([3, 2])
    );

    std::fs::remove_dir_all(flipped).unwrap();
    std::fs::remove_file(report).unwrap();
}

fn with_progress(case: &mut parity::Case, mem: &str) {
    for text in [
        "iter          ELBO       delta   sigma2      mem      V\n".to_string(),
        format!("   1     -339.5380           -   2.7782      {mem} GB  [8.90e-01, 0 x 4]\n"),
    ] {
        case.messages.push(Message {
            class: MessageClass::Message,
            text,
        });
    }
}

#[test]
fn check_drops_verbose_progress_on_request_and_says_how_many() {
    // golden.R masks the memory figure; a run that prints progress shows a figure, and the port
    // prints none.
    let golden = edited("progress-golden", |c| with_progress(c, "<memory>"));
    let printed = edited("progress-printed", |c| with_progress(c, "0.25"));
    let silent = fixture_dir();
    for (actual, dropped) in [
        (&printed, "golden 2, actual 2"),
        (&silent, "golden 2, actual 0"),
    ] {
        assert_eq!(parity(&["check", s(&golden), s(actual)]), 1);
        let out = run(&["check", s(&golden), s(actual), "--ignore-verbose-progress"]);
        assert_eq!(out.status.code(), Some(0));
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains(&format!("messages dropped before comparing: {dropped}")),
            "{stdout}"
        );
    }

    std::fs::remove_dir_all(golden).unwrap();
    std::fs::remove_dir_all(printed).unwrap();
}

#[test]
fn each_subcommand_refuses_flags_it_does_not_use() {
    let golden = fixture_dir();
    let g = s(&golden);
    let report =
        std::env::temp_dir().join(format!("parity-cli-unused-{}.json", std::process::id()));
    let r = s(&report);
    for args in [
        vec!["bisect", g, g, "--report", r],
        vec!["bisect", g, g, "--no-trace"],
        vec!["bisect", g, g, "--ignore-message-prefix", "HINT:"],
        vec!["bisect", g, g, "--ignore-verbose-progress"],
        vec!["self-test", "--report", r],
        vec!["self-test", "--no-trace"],
        vec!["self-test", "--ignore-message-prefix", "HINT:"],
        vec!["self-test", "--ignore-verbose-progress"],
    ] {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        let flag = args.iter().find(|a| a.starts_with("--")).unwrap();
        let expected = format!("{} does not accept {flag}", args[0]);
        assert!(stderr.contains(&expected), "{args:?}: {stderr}");
        assert!(!report.exists(), "{args:?} wrote a report");
    }
}

#[test]
fn self_test_passes_on_the_sample_case() {
    let out = run(&["self-test"]);
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(out.status.code(), Some(0), "{stdout}");
    assert!(stdout.contains("PASS self-test"), "{stdout}");
}

#[test]
fn an_unknown_command_is_reported_as_one() {
    let golden = fixture_dir();
    let out = run(&["compare", s(&golden), s(&golden), "--no-trace"]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("unknown command compare"), "{stderr}");
}
