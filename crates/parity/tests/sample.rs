use std::collections::BTreeSet;

use parity::{
    CompareOptions, F64Class, MessageClass, Node, R_NA_INT, Value, classify, compare_cases,
    load_case, sample_case, write_case,
};

#[derive(Default)]
struct Seen {
    kinds: BTreeSet<&'static str>,
    with_attrs: bool,
    named_list: bool,
    unnamed_list: bool,
    na_name: bool,
    empty_name: bool,
    matrix: bool,
    na: BTreeSet<&'static str>,
}

fn walk(node: &Node, seen: &mut Seen) {
    seen.kinds.insert(node.value.kind());
    seen.matrix |= node.value.shape().is_some_and(|s| s.len() == 2);
    match &node.value {
        Value::F64 { data, .. } => {
            for v in data {
                match classify(v.to_bits()) {
                    F64Class::Na => seen.na.insert("f64 NA"),
                    F64Class::NaN => seen.na.insert("f64 NaN"),
                    F64Class::Number => v.is_sign_negative() && *v == 0.0 && seen.na.insert("-0"),
                };
            }
        }
        Value::I32 { data, .. } if data.contains(&R_NA_INT) => {
            seen.na.insert("i32 NA");
        }
        Value::Lgl { data, .. } if data.contains(&R_NA_INT) => {
            seen.na.insert("lgl NA");
        }
        Value::Str { values, .. } if values.contains(&None) => {
            seen.na.insert("str NA");
        }
        Value::List(list) => {
            match &list.names {
                Some(names) => {
                    seen.named_list = true;
                    seen.na_name |= names.contains(&None);
                    seen.empty_name |= names.contains(&Some(String::new()));
                }
                None => seen.unnamed_list = true,
            }
            list.items.iter().for_each(|n| walk(n, seen));
        }
        _ => {}
    }
    if let Some(attrs) = &node.attrs {
        seen.with_attrs = true;
        attrs.items.iter().for_each(|n| walk(n, seen));
    }
}

#[test]
fn the_sample_case_uses_every_node_kind() {
    let case = sample_case();
    let mut seen = Seen::default();
    walk(&case.inputs, &mut seen);
    walk(&case.output, &mut seen);
    case.trace.iter().for_each(|r| walk(&r.fields, &mut seen));

    let all_kinds: BTreeSet<_> = ["null", "f64", "i32", "lgl", "str", "list"].into();
    assert_eq!(seen.kinds, all_kinds);
    let all_na: BTreeSet<_> = ["f64 NA", "f64 NaN", "-0", "i32 NA", "lgl NA", "str NA"].into();
    assert_eq!(seen.na, all_na);
    assert!(seen.with_attrs && seen.named_list && seen.unnamed_list && seen.matrix);
    assert!(seen.na_name && seen.empty_name);
    assert!(case.messages.iter().any(parity::is_verbose_progress));
    assert!(
        case.messages
            .iter()
            .any(|m| m.class == MessageClass::Warning)
    );
    assert!(case.trace.len() >= 2);
}

#[test]
fn the_sample_case_reads_back_bit_identical() {
    let case = sample_case();
    let dir = std::env::temp_dir().join(format!("parity-sample-{}", std::process::id()));
    write_case(&dir, &case).unwrap();
    let back = load_case(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let report = compare_cases(&case, &back, &CompareOptions::default());
    assert!(report.passed, "{:?}", report.mismatches);
    assert_eq!(case.oracle, back.oracle);
}
