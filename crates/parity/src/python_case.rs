//! Compares a golden case with the output written by the Python parity harness.

use std::path::Path;

use crate::{
    CompareOptions, DirSource, LeafSource, LoadError, bisect, compare_cases, load_case, parse_case,
    read_manifest,
};

/// Leaf files of an actual case. `susie_parity` writes the output leaves under names that
/// start with `actual-` and reuses the golden manifest's `inputs`, whose leaves stay in the
/// golden directory.
struct ActualSource {
    actual: DirSource,
    golden: DirSource,
}

impl LeafSource for ActualSource {
    fn read(&self, file: &str, len: usize) -> Result<Vec<u8>, LoadError> {
        if file.starts_with("actual-") {
            self.actual.read(file, len)
        } else {
            self.golden.read(file, len)
        }
    }
}

/// Reads the actual case's output from `actual_dir` and reuses the golden case's input leaves.
/// The report includes the first mismatches and, for traced cases, the first diverging record.
pub fn compare_python_case(
    golden_dir: &Path,
    actual_dir: &Path,
    options: &CompareOptions,
) -> Result<serde_json::Value, LoadError> {
    let golden = load_case(golden_dir)?;
    let manifest = read_manifest(actual_dir)?;
    let source = ActualSource {
        actual: DirSource(actual_dir.to_path_buf()),
        golden: DirSource(golden_dir.to_path_buf()),
    };
    let actual = parse_case(&manifest, &source)?;
    let report = compare_cases(&golden, &actual, options);
    let fields: Vec<_> = report.fields.iter().filter(|f| f.mismatches > 0).collect();
    let mut json = serde_json::json!({
        "case_id": report.case_id,
        "passed": report.passed,
        "fields": fields,
        "mismatches": report.mismatches.iter().take(10).collect::<Vec<_>>(),
        "divergence": bisect(&golden, &actual, options),
        "trace_records": golden.trace.len(),
        "messages_dropped": report.messages_dropped,
    });
    if let Some(loglr) = report.loglr {
        json["loglr_max_abs_diff"] = serde_json::json!(loglr.max_abs_diff);
        json["loglr_bound"] = serde_json::json!(loglr.bound);
    }
    Ok(json)
}
