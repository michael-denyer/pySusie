//! Shared kriging tier C policy, including values that no fitted fixture currently produces.

use parity::{Case, CompareOptions, Detail, List, Node, R_NA_REAL, Value, compare_cases};

fn vector(values: &[f64]) -> Node {
    Node::new(Value::F64 {
        shape: vec![values.len()],
        data: values.to_vec(),
    })
}

fn case(loglr: &[f64], z: &[f64]) -> Case {
    Case {
        case_id: "kriging".into(),
        call: "kriging_conditional_dist(z, R)".into(),
        seed: None,
        oracle: serde_json::json!({}),
        inputs: Node::new(Value::Null),
        output: Node::new(Value::List(List {
            names: Some(vec![Some("z".into()), Some("logLR".into())]),
            items: vec![vector(z), vector(loglr)],
        })),
        messages: vec![],
        trace: vec![],
    }
}

fn options() -> CompareOptions {
    CompareOptions {
        kriging_loglr: true,
        ..Default::default()
    }
}

fn column(case: &mut Case, index: usize) -> &mut Node {
    let Value::List(list) = &mut case.output.value else {
        panic!("table")
    };
    &mut list.items[index]
}

#[test]
fn matching_infinities_do_not_hide_finite_spread() {
    let golden = case(&[f64::INFINITY, f64::NEG_INFINITY, 0.0], &[0.0; 3]);
    for (difference, passed) in [(1e-9, true), (1e-5, true), (1.1e-5, false)] {
        let actual = case(&[f64::INFINITY, f64::NEG_INFINITY, difference], &[0.0; 3]);
        let report = compare_cases(&golden, &actual, &options());
        assert_eq!(report.passed, passed, "{report:?}");
        assert_eq!(report.loglr.unwrap().max_abs_diff, difference);
        if !passed {
            assert_eq!(report.mismatches[0].index, Some(2));
        }
    }
}

#[test]
fn exceptional_values_match_by_class_and_infinity_sign() {
    let na = f64::from_bits(R_NA_REAL);
    let quiet_na = f64::from_bits(R_NA_REAL | (1 << 51));
    let other_nan = f64::from_bits(0x7ff8_0000_dead_beef);
    for (golden, actual, passed) in [
        (na, quiet_na, true),
        (f64::NAN, other_nan, true),
        (na, f64::NAN, false),
        (f64::NAN, na, false),
        (na, 0.0, false),
        (0.0, f64::NAN, false),
        (f64::INFINITY, f64::INFINITY, true),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, true),
        (f64::INFINITY, f64::NEG_INFINITY, false),
        (f64::NEG_INFINITY, f64::INFINITY, false),
        (f64::INFINITY, f64::MAX, false),
        (f64::MAX, f64::INFINITY, false),
        (f64::NEG_INFINITY, -f64::MAX, false),
    ] {
        let report = compare_cases(
            &case(&[golden], &[0.0]),
            &case(&[actual], &[0.0]),
            &options(),
        );
        assert_eq!(report.passed, passed, "{golden:?}, {actual:?}: {report:?}");
        assert_eq!(report.loglr.unwrap().max_abs_diff, 0.0);
        if !passed {
            let Detail::F64 {
                golden_bits,
                actual_bits,
                ..
            } = &report.mismatches[0].detail
            else {
                panic!("original values missing")
            };
            assert_eq!(golden_bits, &format!("{:#018x}", golden.to_bits()));
            assert_eq!(actual_bits, &format!("{:#018x}", actual.to_bits()));
        }
    }
}

#[test]
fn finite_overflow_fails_and_empty_columns_match() {
    let report = compare_cases(
        &case(&[f64::MAX], &[0.0]),
        &case(&[-f64::MAX], &[0.0]),
        &options(),
    );
    assert!(!report.passed);
    assert!(report.loglr.unwrap().max_abs_diff.is_infinite());
    let report = compare_cases(&case(&[], &[]), &case(&[], &[]), &options());
    assert!(report.passed);
    assert_eq!(report.loglr.unwrap().max_abs_diff, 0.0);
}

#[test]
fn finite_tolerance_cannot_change_flagged_rows() {
    let golden = case(&[2.0, 2.0], &[3.0, -3.0]);
    for values in [[2.0 + 1e-9, 2.0], [2.0, 2.0 + 1e-9]] {
        let report = compare_cases(&golden, &case(&values, &[3.0, -3.0]), &options());
        assert!(!report.passed, "{report:?}");
    }
    // Neither z at the strict threshold nor a negative logLR flags a variant.
    let golden = case(&[2.0, -3.0], &[2.0, -3.0]);
    assert!(
        compare_cases(
            &golden,
            &case(&[2.0 + 1e-9, -3.0 + 1e-9], &[2.0, -3.0]),
            &options()
        )
        .passed
    );
}

#[test]
fn documented_case_bounds_are_shared_but_do_not_override_flags() {
    for (id, bound) in [
        ("kriging", 1e-5),
        ("k-sc1k-flip", 1e-3),
        ("k-sc-s-zero", 2.0),
    ] {
        let mut golden = case(&[0.0], &[0.0]);
        golden.case_id = id.into();
        for (difference, passed) in [(bound, true), (bound * 1.01, false)] {
            let mut actual = case(&[difference], &[0.0]);
            actual.case_id = id.into();
            let report = compare_cases(&golden, &actual, &options());
            assert_eq!(report.passed, passed, "{id}: {report:?}");
            let loglr = report.loglr.unwrap();
            assert_eq!(loglr.bound, bound);
            assert_eq!(loglr.used_exception(), passed && bound > 1e-5);
        }
    }
    let mut golden = case(&[1.5], &[3.0]);
    let mut actual = case(&[2.5], &[3.0]);
    golden.case_id = "k-sc-s-zero".into();
    actual.case_id.clone_from(&golden.case_id);
    assert!(!compare_cases(&golden, &actual, &options()).passed);
}

#[test]
fn shapes_lengths_and_other_fields_remain_exact() {
    let golden = case(&[0.0, 1.0], &[0.0, 0.0]);
    let mut reshaped = golden.clone();
    let Value::F64 { shape, .. } = &mut column(&mut reshaped, 1).value else {
        panic!()
    };
    *shape = vec![1, 2];
    let report = compare_cases(&golden, &reshaped, &options());
    assert!(!report.passed);
    assert!(matches!(report.mismatches[0].detail, Detail::Shape { .. }));

    let mut shortened = golden.clone();
    let Value::F64 { data, .. } = &mut column(&mut shortened, 1).value else {
        panic!()
    };
    data.pop();
    let report = compare_cases(&golden, &shortened, &options());
    assert!(!report.passed);
    assert!(matches!(report.mismatches[0].detail, Detail::Length { .. }));

    let shortened_z = case(&[0.0, 1.0 + 1e-9], &[0.0]);
    assert!(!compare_cases(&golden, &shortened_z, &options()).passed);
    let changed_z = case(&[0.0, 1.0 + 1e-9], &[0.0, 1e-9]);
    let report = compare_cases(&golden, &changed_z, &options());
    assert!(!report.passed);
    assert_eq!(report.fields[0].path, "output/z");
    assert_eq!(report.fields.len(), 1);
}

#[test]
fn strict_comparison_catches_one_bit_and_other_calls_never_relax() {
    let mut golden = case(&[1.0], &[0.0]);
    let mut actual = case(&[f64::from_bits(1.0f64.to_bits() ^ 1)], &[0.0]);
    assert!(compare_cases(&golden, &actual, &options()).passed);
    let report = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!report.passed);
    assert!(report.loglr.is_none());
    assert_eq!(report.fields[0].max_ulp, Some(1));
    golden.call = "kriging_conditional_dist_extra()".into();
    actual.call.clone_from(&golden.call);
    let report = compare_cases(&golden, &actual, &options());
    assert!(!report.passed);
    assert!(report.loglr.is_none());
}

#[test]
fn duplicate_column_names_cannot_relax_an_unchecked_column() {
    let mut golden = case(&[0.0], &[0.0]);
    let Value::List(table) = &mut golden.output.value else {
        panic!()
    };
    table.names.as_mut().unwrap().push(Some("logLR".into()));
    table.items.push(vector(&[1.0]));
    let mut actual = golden.clone();
    *column(&mut actual, 2) = vector(&[100.0]);
    let report = compare_cases(&golden, &actual, &options());
    assert!(!report.passed);
    assert!(report.loglr.is_none());
}
