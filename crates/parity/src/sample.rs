use crate::node::{
    Case, List, Message, MessageClass, Node, R_NA_INT, R_NA_REAL, TraceRecord, Value,
};

/// A small case for tests that uses every node kind, attributes, named, unnamed, NA and empty list
/// names, every NA encoding, both message classes and two trace records. Output item 0 is a 2 x 2
/// f64 matrix whose first element is R's NA.
pub fn sample_case() -> Case {
    let x =
        Node::f64_matrix(2, 2, vec![f64::from_bits(R_NA_REAL), 1.5, -0.0, 0.1]).with_attrs(vec![(
            "dimnames".into(),
            Node::unnamed_list(vec![Node::null(), Node::strs(["a", "b"])]),
        )]);
    let frame = Node::data_frame(vec![("lbf".into(), Node::f64_scalar(f64::NAN))], 1);
    let output = list_with_opt_names(
        &[
            Some("x"),
            Some("n"),
            Some("ok"),
            Some("label"),
            Some("nothing"),
            Some("frame"),
            Some(""),
            None,
        ],
        vec![
            x.clone(),
            Node::i32_vec(vec![3, R_NA_INT]),
            Node::lgl_vec(vec![1, 0, R_NA_INT]),
            Node::str_vec(vec![Some("a".into()), None]).with_names(["first", ""]),
            Node::null(),
            frame,
            Node::unnamed_list(vec![Node::f64_vec(Vec::new())]),
            Node::i32_scalar(7),
        ],
    );
    let fields = |alpha: f64| {
        Node::named_list(vec![
            ("alpha".into(), Node::f64_vec(vec![alpha, 1.0 - alpha])),
            ("V".into(), Node::f64_scalar(0.04)),
        ])
    };
    let message = |class, text: &str| Message {
        class,
        text: text.into(),
    };
    Case {
        case_id: "sample".into(),
        call: "susie(X = x, y = y, L = 2)".into(),
        seed: Some(1),
        oracle: serde_json::json!({"platform": "sample", "sizeof_longdouble": 16, "probe": 0.1}),
        inputs: Node::named_list(vec![
            ("x".into(), x),
            ("L".into(), Node::i32_scalar(2)),
            ("var_y".into(), Node::null()),
        ]),
        output,
        messages: vec![
            message(MessageClass::Message, "HINT: sample\n"),
            message(
                MessageClass::Message,
                "iter          ELBO       delta   sigma2      mem      V\n",
            ),
            message(MessageClass::Warning, "sample warning"),
        ],
        trace: vec![
            TraceRecord {
                iter: 1,
                l: 1,
                fields: fields(0.25),
            },
            TraceRecord {
                iter: 1,
                l: 2,
                fields: fields(0.75),
            },
        ],
    }
}

fn list_with_opt_names(names: &[Option<&str>], items: Vec<Node>) -> Node {
    Node::new(Value::List(List {
        names: Some(names.iter().map(|s| s.map(String::from)).collect()),
        items,
    }))
}
