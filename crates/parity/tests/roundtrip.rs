use parity::{
    Case, CompareOptions, F64Class, List, Message, MessageClass, Node, R_NA_INT, TraceRecord,
    Value, classify,
};
use proptest::prelude::*;

fn shape_and_len() -> impl Strategy<Value = (Vec<usize>, usize)> {
    prop_oneof![
        (0usize..6).prop_map(|n| (vec![n], n)),
        (0usize..4, 0usize..4).prop_map(|(r, c)| (vec![r, c], r * c)),
    ]
}

fn leaf() -> impl Strategy<Value = Value> {
    prop_oneof![
        Just(Value::Null),
        shape_and_len().prop_flat_map(|(shape, n)| {
            prop::collection::vec(any::<u64>().prop_map(f64::from_bits), n).prop_map(move |data| {
                Value::F64 {
                    shape: shape.clone(),
                    data,
                }
            })
        }),
        shape_and_len().prop_flat_map(|(shape, n)| {
            prop::collection::vec(any::<i32>(), n).prop_map(move |data| Value::I32 {
                shape: shape.clone(),
                data,
            })
        }),
        shape_and_len().prop_flat_map(|(shape, n)| {
            prop::collection::vec(prop_oneof![Just(0), Just(1), Just(R_NA_INT)], n).prop_map(
                move |data| Value::Lgl {
                    shape: shape.clone(),
                    data,
                },
            )
        }),
        shape_and_len().prop_flat_map(|(shape, n)| {
            prop::collection::vec(prop::option::of("[a-zA-Z0-9 ._:\"\\\\é]{0,8}"), n).prop_map(
                move |values| Value::Str {
                    shape: shape.clone(),
                    values,
                },
            )
        }),
    ]
}

fn names(n: usize) -> impl Strategy<Value = Option<Vec<Option<String>>>> {
    prop::option::of(prop::collection::vec(prop::option::of("[a-z]{0,4}"), n))
}

fn node() -> impl Strategy<Value = Node> {
    let leaf_node = leaf().prop_map(Node::new);
    leaf_node.prop_recursive(3, 24, 4, |inner| {
        (
            prop::collection::vec(inner.clone(), 0..4),
            any::<bool>(),
            prop::collection::vec(inner, 0..2),
        )
            .prop_flat_map(|(items, with_attrs, attr_items)| {
                let n = items.len();
                let k = attr_items.len();
                (
                    names(n),
                    prop::collection::vec("[a-z.]{1,6}", k),
                    Just(items),
                    Just(with_attrs),
                    Just(attr_items),
                )
            })
            .prop_map(|(names, attr_names, items, with_attrs, attr_items)| Node {
                value: Value::List(List { names, items }),
                attrs: with_attrs.then(|| List {
                    names: Some(attr_names.into_iter().map(Some).collect()),
                    items: attr_items,
                }),
            })
    })
}

fn case_of(output: Node, inputs: Node) -> Case {
    Case {
        case_id: "prop".into(),
        call: "f()".into(),
        seed: None,
        oracle: serde_json::json!({"platform": "test"}),
        inputs,
        output: output.clone(),
        messages: vec![Message {
            class: MessageClass::Warning,
            text: "w".into(),
        }],
        trace: vec![TraceRecord {
            iter: 1,
            l: 1,
            fields: output,
        }],
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn written_cases_read_back_bit_identical(output in node(), inputs in node()) {
        let case = case_of(output, inputs);
        let dir = tempdir();
        parity::write_case(&dir, &case).unwrap();
        let back = parity::load_case(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let report = parity::compare_cases(&case, &back.unwrap(), &CompareOptions::default());
        prop_assert!(report.passed, "{:?}", report.mismatches);
    }

    #[test]
    fn changing_any_one_element_fails_the_comparison(
        output in node(),
        pick in any::<prop::sample::Index>(),
    ) {
        let count = element_count(&output);
        prop_assume!(count > 0);
        let golden = case_of(output.clone(), Node::new(Value::Null));
        let mut actual = golden.clone();
        prop_assert!(change_element(&mut actual.output, &mut pick.index(count)));
        let report = parity::compare_cases(&golden, &actual, &CompareOptions::default());
        prop_assert!(!report.passed);
    }
}

fn element_count(node: &Node) -> usize {
    let own = match &node.value {
        Value::Null => 0,
        Value::F64 { data, .. } => data.len(),
        Value::I32 { data, .. } | Value::Lgl { data, .. } => data.len(),
        Value::Str { values, .. } => values.len(),
        Value::List(list) => list.items.iter().map(element_count).sum(),
    };
    own + node
        .attrs
        .as_ref()
        .map_or(0, |a| a.items.iter().map(element_count).sum())
}

// Changes the k-th element, in the order element_count counts them, to a value that differs
// under the parity rules. Returns false when the node holds k or fewer elements.
fn change_element(node: &mut Node, k: &mut usize) -> bool {
    let changed = match &mut node.value {
        Value::Null => false,
        Value::F64 { data, .. } => at(data, k).map(|v| *v = differing_f64(*v)).is_some(),
        Value::I32 { data, .. } => at(data, k).map(|v| *v = v.wrapping_add(1)).is_some(),
        Value::Lgl { data, .. } => at(data, k)
            .map(|v| *v = if *v == 0 { 1 } else { 0 })
            .is_some(),
        Value::Str { values, .. } => at(values, k)
            .map(|v| *v = Some(v.take().map_or("NA".into(), |s| s + "x")))
            .is_some(),
        Value::List(list) => list.items.iter_mut().any(|n| change_element(n, k)),
    };
    changed
        || node
            .attrs
            .as_mut()
            .is_some_and(|a| a.items.iter_mut().any(|n| change_element(n, k)))
}

fn at<'a, T>(items: &'a mut [T], k: &mut usize) -> Option<&'a mut T> {
    if *k < items.len() {
        items.get_mut(*k)
    } else {
        *k -= items.len();
        None
    }
}

fn differing_f64(v: f64) -> f64 {
    match classify(v.to_bits()) {
        F64Class::Number => f64::from_bits(v.to_bits() ^ 1),
        F64Class::Na | F64Class::NaN => 0.0,
    }
}

fn tempdir() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("parity-roundtrip-{}-{n}", std::process::id()))
}
