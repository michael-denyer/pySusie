//! One differing pair per kind of difference. Each must fail the comparison; a comparator that
//! always passes would satisfy the round-trip tests but none of these.

use parity::{
    Case, CompareOptions, Detail, List, Message, MessageClass, Node, R_NA_INT, R_NA_REAL,
    TraceRecord, Value, bisect, compare_cases, compare_nodes,
};

fn f64s(shape: &[usize], data: &[f64]) -> Node {
    Node::new(Value::F64 {
        shape: shape.to_vec(),
        data: data.to_vec(),
    })
}

fn i32s(shape: &[usize], data: &[i32]) -> Node {
    Node::new(Value::I32 {
        shape: shape.to_vec(),
        data: data.to_vec(),
    })
}

fn lgls(data: &[i32]) -> Node {
    Node::new(Value::Lgl {
        shape: vec![data.len()],
        data: data.to_vec(),
    })
}

fn strs(values: &[Option<&str>]) -> Node {
    Node::new(Value::Str {
        shape: vec![values.len()],
        values: values.iter().map(|v| v.map(String::from)).collect(),
    })
}

fn list(names: Option<&[Option<&str>]>, items: Vec<Node>) -> List {
    List {
        names: names.map(|n| n.iter().map(|s| s.map(String::from)).collect()),
        items,
    }
}

fn named(names: &[&str], items: Vec<Node>) -> Node {
    let names: Vec<Option<&str>> = names.iter().map(|n| Some(*n)).collect();
    Node::new(Value::List(list(Some(&names), items)))
}

fn with_attrs(mut node: Node, names: &[&str], items: Vec<Node>) -> Node {
    let names: Vec<Option<&str>> = names.iter().map(|n| Some(*n)).collect();
    node.attrs = Some(list(Some(&names), items));
    node
}

fn fails(golden: &Node, actual: &Node) -> bool {
    !compare_nodes(golden, actual, "x", &CompareOptions::default()).passed
}

#[test]
fn every_kind_of_node_difference_is_reported() {
    let na = f64::from_bits(R_NA_REAL);
    let pairs: Vec<(&str, Node, Node)> = vec![
        (
            "f64 data shorter than its shape",
            f64s(&[3], &[1.0, 2.0, 3.0]),
            f64s(&[3], &[1.0, 2.0]),
        ),
        (
            "f64 data empty",
            f64s(&[3], &[1.0, 2.0, 3.0]),
            f64s(&[3], &[]),
        ),
        ("i32 data shorter", i32s(&[2], &[1, 2]), i32s(&[2], &[1])),
        (
            "str values shorter",
            strs(&[Some("a")]),
            Node::new(Value::Str {
                shape: vec![1],
                values: vec![],
            }),
        ),
        ("i32 value", i32s(&[1], &[3]), i32s(&[1], &[4])),
        ("i32 against lgl", i32s(&[1], &[1]), lgls(&[1])),
        ("lgl NA against FALSE", lgls(&[R_NA_INT]), lgls(&[0])),
        (
            "vector against matrix",
            i32s(&[2], &[1, 2]),
            i32s(&[2, 1], &[1, 2]),
        ),
        ("str NA against \"NA\"", strs(&[None]), strs(&[Some("NA")])),
        ("str value", strs(&[Some("a")]), strs(&[Some("b")])),
        (
            "f64 NA against NaN",
            f64s(&[1], &[na]),
            f64s(&[1], &[f64::NAN]),
        ),
        (
            "null against list",
            Node::new(Value::Null),
            named(&[], vec![]),
        ),
        (
            "list names",
            named(&["a"], vec![Node::new(Value::Null)]),
            named(&["b"], vec![Node::new(Value::Null)]),
        ),
        (
            "NA name against empty name",
            Node::new(Value::List(list(
                Some(&[None]),
                vec![Node::new(Value::Null)],
            ))),
            Node::new(Value::List(list(
                Some(&[Some("")]),
                vec![Node::new(Value::Null)],
            ))),
        ),
        (
            "names against no names",
            named(&["a"], vec![Node::new(Value::Null)]),
            Node::new(Value::List(list(None, vec![Node::new(Value::Null)]))),
        ),
        (
            "list length",
            Node::new(Value::List(list(None, vec![Node::new(Value::Null)]))),
            Node::new(Value::List(list(
                None,
                vec![Node::new(Value::Null), Node::new(Value::Null)],
            ))),
        ),
        (
            "attrs against none",
            with_attrs(i32s(&[1], &[1]), &["class"], vec![strs(&[Some("a")])]),
            i32s(&[1], &[1]),
        ),
        (
            "attrs value",
            with_attrs(i32s(&[1], &[1]), &["class"], vec![strs(&[Some("a")])]),
            with_attrs(i32s(&[1], &[1]), &["class"], vec![strs(&[Some("b")])]),
        ),
        (
            "unnamed attrs items",
            Node {
                attrs: Some(list(None, vec![strs(&[Some("a")])])),
                ..i32s(&[1], &[1])
            },
            Node {
                attrs: Some(list(None, vec![strs(&[Some("b")])])),
                ..i32s(&[1], &[1])
            },
        ),
        (
            "nested element",
            named(&["sets"], vec![named(&["cs"], vec![i32s(&[1], &[5])])]),
            named(&["sets"], vec![named(&["cs"], vec![i32s(&[1], &[6])])]),
        ),
    ];
    let missed: Vec<&str> = pairs
        .iter()
        .filter(|(_, g, a)| !fails(g, a))
        .map(|(label, ..)| *label)
        .collect();
    assert!(missed.is_empty(), "differences not reported: {missed:?}");
}

#[test]
fn a_short_data_vector_is_a_length_mismatch() {
    let report = compare_nodes(
        &f64s(&[3], &[1.0, 2.0, 3.0]),
        &f64s(&[3], &[]),
        "x",
        &CompareOptions::default(),
    );
    assert!(matches!(
        report.mismatches[0].detail,
        Detail::Length {
            golden: 3,
            actual: 0
        }
    ));
}

#[test]
fn attribute_order_does_not_matter() {
    let class = strs(&[Some("data.frame")]);
    let rows = i32s(&[1], &[1]);
    let a = with_attrs(
        named(&["a"], vec![i32s(&[1], &[1])]),
        &["class", "row.names"],
        vec![class.clone(), rows.clone()],
    );
    let b = with_attrs(
        named(&["a"], vec![i32s(&[1], &[1])]),
        &["row.names", "class"],
        vec![rows, class],
    );
    assert!(!fails(&a, &b));
}

fn base_case() -> Case {
    let fields = named(&["alpha"], vec![f64s(&[2], &[0.25, 0.75])]);
    Case {
        case_id: "c".into(),
        call: "f()".into(),
        seed: Some(1),
        oracle: serde_json::json!({}),
        inputs: Node::new(Value::Null),
        output: fields.clone(),
        messages: vec![
            Message {
                class: MessageClass::Message,
                text: "first".into(),
            },
            Message {
                class: MessageClass::Warning,
                text: "second".into(),
            },
        ],
        trace: vec![
            TraceRecord {
                iter: 1,
                l: 1,
                fields: fields.clone(),
            },
            TraceRecord {
                iter: 1,
                l: 2,
                fields,
            },
        ],
    }
}

#[test]
fn every_kind_of_case_difference_is_reported() {
    type Edit = fn(&mut Case);
    let edits: Vec<(&str, Edit)> = vec![
        ("case_id", |c| c.case_id = "d".into()),
        ("call", |c| c.call = "g()".into()),
        ("seed", |c| c.seed = None),
        ("message order", |c| c.messages.swap(0, 1)),
        ("message class", |c| {
            c.messages[0].class = MessageClass::Warning
        }),
        ("message dropped", |c| {
            c.messages.pop();
        }),
        ("trace length", |c| {
            c.trace.pop();
        }),
        ("trace key", |c| c.trace[1].l = 3),
        ("trace field", |c| {
            c.trace[1].fields = named(&["alpha"], vec![f64s(&[2], &[0.25, 0.5])])
        }),
    ];
    let golden = base_case();
    assert!(compare_cases(&golden, &golden, &CompareOptions::default()).passed);
    let missed: Vec<&str> = edits
        .iter()
        .filter(|(_, edit)| {
            let mut actual = golden.clone();
            edit(&mut actual);
            compare_cases(&golden, &actual, &CompareOptions::default()).passed
        })
        .map(|(label, _)| *label)
        .collect();
    assert!(missed.is_empty(), "differences not reported: {missed:?}");
}

#[test]
fn bisect_reports_a_divergence_even_when_details_are_capped_at_zero() {
    let golden = base_case();
    let mut actual = golden.clone();
    actual.trace[1].l = 3;
    let options = CompareOptions {
        max_details_per_field: 0,
        ..Default::default()
    };
    assert!(!compare_cases(&golden, &actual, &options).passed);
    let d = bisect(&golden, &actual, &options).expect("divergence");
    assert_eq!((d.record, d.iter, d.l), (1, 1, 2));
}

#[test]
fn duplicate_attribute_names_fail_even_against_themselves() {
    let dup = with_attrs(
        i32s(&[1], &[1]),
        &["class", "class"],
        vec![strs(&[Some("a")]), strs(&[Some("b")])],
    );
    let report = compare_nodes(&dup, &dup, "x", &CompareOptions::default());
    assert!(
        !report.passed,
        "a node with a repeated attribute name passed"
    );
    let reported = report.mismatches.iter().any(|m| {
        matches!(&m.detail, Detail::DuplicateAttrs { golden, actual }
            if golden == &[Some("class".to_string())] && actual == &[Some("class".to_string())])
    });
    assert!(reported, "{:?}", report.mismatches);

    let na_twice = Node {
        attrs: Some(list(
            Some(&[None, None]),
            vec![strs(&[Some("a")]), strs(&[Some("b")])],
        )),
        ..i32s(&[1], &[1])
    };
    assert!(
        fails(&na_twice, &na_twice),
        "a repeated NA attribute name passed"
    );
}
