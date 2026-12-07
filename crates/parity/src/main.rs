//! `parity check | bisect | self-test`. Exit codes: 0 match, 1 mismatch, 2 usage or load error.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use parity::{
    Case, CompareOptions, Mismatch, Node, Value, bisect, compare_cases, compare_python_case,
    load_case, sample_case, write_case,
};

const USAGE: &str = "usage:
  parity check <golden-dir> <actual-dir> [--report <file.json>] [--no-trace]
               [--ignore-message-prefix <text>]... [--ignore-verbose-progress]
               [--kriging-loglr] [--python-actual]
  parity bisect <golden-dir> <actual-dir>
  parity self-test";

struct Args {
    command: String,
    dirs: Vec<PathBuf>,
    report: Option<PathBuf>,
    python_actual: bool,
    options: CompareOptions,
}

fn parse_args(raw: &[String]) -> Result<Args, String> {
    let mut iter = raw.iter();
    let command = iter.next().ok_or(USAGE)?.clone();
    if !["check", "bisect", "self-test"].contains(&command.as_str()) {
        return Err(format!("unknown command {command}\n{USAGE}"));
    }
    let mut args = Args {
        command,
        dirs: Vec::new(),
        report: None,
        python_actual: false,
        options: CompareOptions::default(),
    };
    while let Some(arg) = iter.next() {
        let mut value = || {
            iter.next()
                .cloned()
                .ok_or(format!("{arg} needs a value\n{USAGE}"))
        };
        match arg.as_str() {
            // Only `check` takes flags. `bisect` and `self-test` refuse them rather than ignore them.
            flag if flag.starts_with("--") && args.command != "check" => {
                return Err(format!("{} does not accept {flag}\n{USAGE}", args.command));
            }
            "--report" => args.report = Some(value()?.into()),
            "--ignore-message-prefix" => args.options.ignore_message_prefixes.push(value()?),
            "--no-trace" => args.options.compare_trace = false,
            "--ignore-verbose-progress" => args.options.ignore_verbose_progress = true,
            "--python-actual" => args.python_actual = true,
            "--kriging-loglr" => args.options.kriging_loglr = true,
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}\n{USAGE}")),
            dir => args.dirs.push(dir.into()),
        }
    }
    Ok(args)
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let result =
        parse_args(&raw).and_then(|args| match (args.command.as_str(), args.dirs.as_slice()) {
            ("check", [golden, actual]) if args.python_actual => {
                check_python(golden, actual, args.report.as_deref(), &args.options)
            }
            ("check", [golden, actual]) => {
                check(golden, actual, args.report.as_deref(), &args.options)
            }
            ("bisect", [golden, actual]) => run_bisect(golden, actual),
            ("self-test", []) => self_test(),
            _ => Err(USAGE.to_string()),
        });
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::from(2)
        }
    }
}

fn load(dir: &Path) -> Result<Case, String> {
    load_case(dir).map_err(|e| format!("{}: {e}", dir.display()))
}

fn check(
    golden: &Path,
    actual: &Path,
    report_path: Option<&Path>,
    options: &CompareOptions,
) -> Result<bool, String> {
    let report = compare_cases(&load(golden)?, &load(actual)?, options);
    if let Some(path) = report_path {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let filtered = options.ignore_verbose_progress || !options.ignore_message_prefixes.is_empty();
    let dropped = if filtered {
        let d = report.messages_dropped;
        format!(
            "\n  messages dropped before comparing: golden {}, actual {}",
            d.golden, d.actual
        )
    } else {
        String::new()
    };
    if report.passed {
        println!(
            "PASS {}: every field is bit-identical{dropped}",
            report.case_id
        );
        return Ok(true);
    }
    println!(
        "FAIL {}: {} fields differ{dropped}",
        report.case_id,
        report.fields.len()
    );
    for f in &report.fields {
        let ulp = f
            .max_ulp
            .map_or(String::new(), |u| format!(", max ULP {u}"));
        println!("  {}: {} mismatches{ulp}", f.path, f.mismatches);
    }
    if let Some(first) = report.mismatches.first() {
        let detail = serde_json::to_string(&first.detail).map_err(|e| e.to_string())?;
        println!("first mismatch at {}: {detail}", location(first));
    }
    Ok(false)
}

fn check_python(
    golden: &Path,
    actual: &Path,
    report_path: Option<&Path>,
    options: &CompareOptions,
) -> Result<bool, String> {
    let report = compare_python_case(golden, actual, options).map_err(|e| e.to_string())?;
    if let Some(path) = report_path {
        std::fs::write(path, report.to_string()).map_err(|e| format!("{}: {e}", path.display()))?;
    } else {
        println!("{report}");
    }
    Ok(report["passed"] == true)
}

// Where a mismatch is, as in `output/alpha (R subscript [3,2], flat index 7)`. The path keeps the
// comparator's 0-based list and trace indices, so the R subscript is labelled apart from them.
fn location(m: &Mismatch) -> String {
    let subscript = m.subscript.as_ref().map_or(String::new(), |s| {
        let s: Vec<String> = s.iter().map(ToString::to_string).collect();
        format!("R subscript [{}], ", s.join(","))
    });
    match m.index {
        Some(i) => format!("{} ({subscript}flat index {i})", m.path),
        None => m.path.clone(),
    }
}

fn run_bisect(golden_dir: &Path, actual: &Path) -> Result<bool, String> {
    let (golden, actual) = (load(golden_dir)?, load(actual)?);
    if golden.trace.is_empty() {
        return Err(format!(
            "{}: golden case {} has no trace records to bisect",
            golden_dir.display(),
            golden.case_id
        ));
    }
    match bisect(&golden, &actual, &CompareOptions::default()) {
        None => {
            println!("no divergence in {} trace records", golden.trace.len());
            Ok(true)
        }
        Some(d) => {
            let detail = serde_json::to_string(&d.first.detail).map_err(|e| e.to_string())?;
            println!(
                "first divergence at trace record {} (iter {}, l {}): {}: {detail}",
                d.record,
                d.iter,
                d.l,
                location(&d.first)
            );
            Ok(false)
        }
    }
}

// Writes the sample case, reads it back, and checks the comparator on known differences.
fn self_test() -> Result<bool, String> {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("parity-self-test-{}", std::process::id()));
    let case = sample_case();
    write_case(&dir, &case).map_err(|e| format!("{}: {e}", dir.display()))?;
    let loaded = load(&dir);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let loaded = loaded?;
    let options = CompareOptions::default();

    let mut ok = true;
    let mut expect = |label: &str, cond: bool| {
        println!("{} {label}", if cond { "ok  " } else { "FAIL" });
        ok &= cond;
    };
    expect(
        "written case reads back identical",
        compare_cases(&case, &loaded, &options).passed,
    );

    let mut flipped = loaded.clone();
    if let Value::F64 { data, .. } = &mut list_item(&mut flipped.output, 0).value {
        data[1] = f64::from_bits(data[1].to_bits() ^ 1);
    }
    let report = compare_cases(&case, &flipped, &options);
    expect(
        "one flipped low bit is reported once, 1 ULP away",
        report.mismatches.len() == 1 && report.fields[0].max_ulp == Some(1),
    );

    let mut quiet_na = loaded.clone();
    if let Value::F64 { data, .. } = &mut list_item(&mut quiet_na.output, 0).value {
        data[0] = f64::from_bits(0x7ff8_0000_0000_07a2);
    }
    expect(
        "signalling and quiet R NA compare equal",
        compare_cases(&case, &quiet_na, &options).passed,
    );

    let mut nan = loaded;
    if let Value::F64 { data, .. } = &mut list_item(&mut nan.output, 0).value {
        data[0] = f64::NAN;
    }
    expect(
        "R NA and an ordinary NaN differ",
        !compare_cases(&case, &nan, &options).passed,
    );

    println!(
        "{}",
        if ok {
            "PASS self-test"
        } else {
            "FAIL self-test"
        }
    );
    Ok(ok)
}

fn list_item(node: &mut Node, i: usize) -> &mut Node {
    match &mut node.value {
        Value::List(list) => &mut list.items[i],
        _ => panic!("sample output is a list"),
    }
}
