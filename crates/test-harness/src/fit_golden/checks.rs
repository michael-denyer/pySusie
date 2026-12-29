//! The assertions the corpus tests of `susie-core` share: every case of a slice matches the
//! oracle, and a one-bit change in the port's output does not.

use std::path::Path;

use parity::{Case, CompareOptions, Node, Value, compare_cases, load_case};
use susie_core::rmath::profile::OracleProfile;

use super::{actual_case, check_slice};

/// The golden case in the directory `dir`.
pub fn golden_case(dir: &Path) -> Case {
    load_case(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

/// Asserts that the port matches every case of `slices` under `base` and refuses none. Returns the
/// number of trace records those cases hold.
pub fn assert_slices_match<P: OracleProfile>(base: &Path, slices: &[impl AsRef<str>]) -> usize {
    let mut failures = Vec::new();
    let mut trace_records = 0;
    for slice in slices {
        let slice = slice.as_ref();
        let result = check_slice::<P>(base, slice);
        failures.extend(result.failures.iter().map(|f| format!("{slice}/{f}")));
        let refused = result.refused.iter();
        failures.extend(refused.map(|f| format!("{slice}/{f} (refused)")));
        trace_records += result.trace_records;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    trace_records
}

/// Asserts that the port matches `case`, a `slice/id` under `base`, and that flipping the last bit
/// of value `at` in the output leaf at `path` is then the one mismatch. Without this a pass would
/// mean little.
pub fn assert_flipped_bit_fails<P: OracleProfile>(
    base: &Path,
    case: &str,
    path: Option<&str>,
    at: usize,
) {
    let golden = golden_case(&base.join(case));
    let (mut actual, refused) = actual_case::<P>(&golden);
    assert!(refused.is_none(), "{case}: {refused:?}");
    let options = CompareOptions::default();
    assert!(compare_cases(&golden, &actual, &options).passed, "{case}");
    let leaf = output_f64(&mut actual, path);
    leaf[at] = f64::from_bits(leaf[at].to_bits() ^ 1);
    let report = compare_cases(&golden, &actual, &options);
    assert!(!report.passed, "{case}: a flipped bit in {path:?} passed");
    assert_eq!(report.mismatches.len(), 1, "{case}");
    assert_eq!(report.mismatches[0].path, report_path(path), "{case}");
}

/// The output leaf at `path`, such as `rv`, `value/b` or `lbf_grid/1`, where a list without
/// names is indexed from 0. `None` is the output itself.
pub fn output_leaf<'c>(case: &'c mut Case, path: Option<&str>) -> &'c mut Node {
    let mut node = &mut case.output;
    for step in path.into_iter().flat_map(|p| p.split('/')) {
        let Value::List(list) = &mut node.value else {
            panic!("{step}: the node is not a list")
        };
        let at = match &list.names {
            Some(names) => names
                .iter()
                .position(|n| n.as_deref() == Some(step))
                .unwrap_or_else(|| panic!("no output field {step}")),
            None => step.parse().expect("an index into a list without names"),
        };
        node = &mut list.items[at];
    }
    node
}

/// The doubles of the output leaf at `path`.
pub fn output_f64<'c>(case: &'c mut Case, path: Option<&str>) -> &'c mut Vec<f64> {
    output_leaf(case, path)
        .as_f64s_mut()
        .unwrap_or_else(|| panic!("{path:?} is not doubles"))
}

/// The path a comparison report gives the output leaf at `path`: as [`output_leaf`] takes it, but
/// with an index into a list without names written `[i]`.
fn report_path(path: Option<&str>) -> String {
    let steps = path.into_iter().flat_map(|p| p.split('/'));
    steps.fold("output".to_owned(), |at, step| {
        match step.parse::<usize>() {
            Ok(i) => format!("{at}/[{i}]"),
            Err(_) => format!("{at}/{step}"),
        }
    })
}
