use std::path::PathBuf;

use parity::{
    CompareOptions, Detail, F64Class, LoadError, MemorySource, MessageClass, Node, Value, bisect,
    classify, compare_cases, load_case, parse_case, write_case,
};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/golden/example-rss")
}

fn fixture() -> parity::Case {
    load_case(&fixture_dir()).expect("example-rss loads")
}

fn f64s(node: &Node) -> &[f64] {
    match &node.value {
        Value::F64 { data, .. } => data,
        other => panic!("expected f64, found {}", other.kind()),
    }
}

fn ints(node: &Node) -> &[i32] {
    match &node.value {
        Value::I32 { data, .. } | Value::Lgl { data, .. } => data,
        other => panic!("expected i32 or lgl, found {}", other.kind()),
    }
}

fn strs(node: &Node) -> Vec<&str> {
    match &node.value {
        Value::Str { values, .. } => values
            .iter()
            .map(|v| v.as_deref().unwrap_or("<NA>"))
            .collect(),
        other => panic!("expected str, found {}", other.kind()),
    }
}

fn alpha_mut(case: &mut parity::Case) -> &mut Vec<f64> {
    let Value::List(out) = &mut case.output.value else {
        panic!("output is a list")
    };
    let i = out
        .names
        .as_ref()
        .unwrap()
        .iter()
        .position(|n| n.as_deref() == Some("alpha"))
        .unwrap();
    match &mut out.items[i].value {
        Value::F64 { data, .. } => data,
        _ => panic!("alpha is f64"),
    }
}

#[test]
fn example_fixture_holds_the_values_the_oracle_wrote() {
    let case = fixture();
    assert_eq!(case.case_id, "example-rss");
    assert_eq!(case.call, "susie_rss(z = z, R = R, n = n, L = 5)");
    assert_eq!(case.oracle["platform"], "x86_64-pc-linux-gnu");

    let intercept = f64s(case.output.get("intercept").unwrap())[0].to_bits();
    assert_eq!(intercept, 0x7ff8_0000_0000_07a2, "R NA after arithmetic");
    assert_eq!(classify(intercept), F64Class::Na);

    assert_eq!(ints(case.output.get("niter").unwrap()), [2]);
    assert!(matches!(
        case.output.get("converged").unwrap().value,
        Value::Lgl { .. }
    ));
    assert_eq!(ints(case.output.get("converged").unwrap()), [1]);
    assert!(matches!(
        case.inputs.get("var_y").unwrap().value,
        Value::Null
    ));
    assert!(matches!(
        case.inputs.get("n").unwrap().value,
        Value::I32 { .. }
    ));

    let alpha = case.output.get("alpha").unwrap();
    assert_eq!(alpha.value.shape(), Some(&[5, 50][..]));
    assert!(alpha.attr("dimnames").is_some());
    assert_eq!(
        strs(case.output.get("pip").unwrap().attr("names").unwrap()).len(),
        50
    );

    let cs = case.output.at("sets/cs").unwrap();
    let Value::List(cs_list) = &cs.value else {
        panic!("sets/cs is a list")
    };
    assert_eq!(
        cs_list.names.as_deref(),
        Some(&[Some("L1".to_string())][..])
    );
    let purity = case.output.at("sets/purity").unwrap();
    assert_eq!(strs(purity.attr("class").unwrap()), ["data.frame"]);

    assert_eq!(case.messages.len(), 1);
    assert_eq!(case.messages[0].class, MessageClass::Message);
    assert!(case.messages[0].text.starts_with("HINT:"));

    assert_eq!(case.trace.len(), 10);
    assert_eq!((case.trace[0].iter, case.trace[0].l), (1, 1));
    assert_eq!((case.trace[9].iter, case.trace[9].l), (2, 5));
}

#[test]
fn fixture_matches_itself_and_its_written_copy() {
    let case = fixture();
    let options = CompareOptions::default();
    assert!(compare_cases(&case, &case, &options).passed);

    let dir = std::env::temp_dir().join(format!("parity-fixture-copy-{}", std::process::id()));
    write_case(&dir, &case).unwrap();
    let copy = load_case(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(compare_cases(&case, &copy, &options).passed);
}

#[test]
fn one_flipped_low_bit_in_alpha_is_reported() {
    let golden = fixture();
    let mut actual = golden.clone();
    let alpha = alpha_mut(&mut actual);
    alpha[7] = f64::from_bits(alpha[7].to_bits() ^ 1);

    let report = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!report.passed);
    assert_eq!(report.fields.len(), 1);
    assert_eq!(report.fields[0].path, "output/alpha");
    assert_eq!(report.fields[0].mismatches, 1);
    assert_eq!(report.fields[0].max_ulp, Some(1));
    assert_eq!(report.mismatches[0].index, Some(7));
}

#[test]
fn bisect_finds_the_first_divergent_trace_record() {
    let golden = fixture();
    let mut actual = golden.clone();
    let Value::List(fields) = &mut actual.trace[4].fields.value else {
        panic!()
    };
    if let Value::F64 { data, .. } = &mut fields.items[0].value {
        data[3] = f64::from_bits(data[3].to_bits() ^ 1);
    }
    let d = bisect(&golden, &actual, &CompareOptions::default()).expect("divergence");
    assert_eq!((d.record, d.iter, d.l), (4, 1, 5));
    assert_eq!(d.first.path, "trace[4]/fields/alpha");
    assert_eq!(d.first.index, Some(3));
    assert!(bisect(&golden, &golden, &CompareOptions::default()).is_none());
}

#[test]
fn ignored_messages_are_dropped_from_both_sides() {
    let golden = fixture();
    let mut actual = golden.clone();
    actual.messages.clear();
    let strict = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!strict.passed);
    let options = CompareOptions {
        ignore_message_prefixes: vec!["HINT:".into()],
        ..Default::default()
    };
    assert!(compare_cases(&golden, &actual, &options).passed);
}

fn single_f64(bits: u64) -> Node {
    Node::new(Value::F64 {
        shape: vec![1],
        data: vec![f64::from_bits(bits)],
    })
}

fn differs(a: u64, b: u64) -> Option<Detail> {
    let r = parity::compare_nodes(
        &single_f64(a),
        &single_f64(b),
        "x",
        &CompareOptions::default(),
    );
    r.mismatches.into_iter().next().map(|m| m.detail)
}

#[test]
fn na_nan_and_zero_rules_follow_the_spec() {
    let na_signalling = 0x7ff0_0000_0000_07a2;
    let na_quiet = 0x7ff8_0000_0000_07a2;
    assert!(differs(na_signalling, na_quiet).is_none(), "both are R NA");
    assert!(
        differs(f64::NAN.to_bits(), 0x7ff8_0000_dead_beef).is_none(),
        "both are other NaN"
    );
    assert!(
        differs(na_quiet, f64::NAN.to_bits()).is_some(),
        "NA is not NaN"
    );
    match differs(0.0f64.to_bits(), (-0.0f64).to_bits()) {
        Some(Detail::F64 { ulp: Some(1), .. }) => {}
        other => panic!("signed zeros must differ by one ULP, got {other:?}"),
    }
}

fn parse(manifest: &str) -> Result<parity::Case, LoadError> {
    let source = MemorySource {
        fallback: Some(vec![0; 8]),
        ..Default::default()
    };
    parse_case(manifest, &source)
}

fn manifest_with_output(version: u32, output: &str) -> String {
    format!(
        r#"{{"format":"susie-golden","format_version":{version},"case_id":"c","call":"f()","seed":null,
            "oracle":{{}},"inputs":{{"kind":"null"}},"output":{output},"messages":[],"trace":[]}}"#
    )
}

#[test]
fn malformed_manifests_are_errors_not_panics() {
    let ok = manifest_with_output(1, r#"{"kind":"f64","shape":[1],"file":"v0001.f64"}"#);
    assert!(parse(&ok).is_ok());
    assert!(matches!(
        parse(&manifest_with_output(2, r#"{"kind":"null"}"#)),
        Err(LoadError::Format(_))
    ));
    let wrong_size = manifest_with_output(1, r#"{"kind":"f64","shape":[2],"file":"v0001.f64"}"#);
    assert!(matches!(parse(&wrong_size), Err(LoadError::Format(_))));
    let traversal = manifest_with_output(1, r#"{"kind":"f64","shape":[1],"file":"../x.f64"}"#);
    assert!(matches!(parse(&traversal), Err(LoadError::Format(_))));
    let overflow = manifest_with_output(
        1,
        r#"{"kind":"f64","shape":[4294967296,4294967296],"file":"v1.f64"}"#,
    );
    assert!(matches!(parse(&overflow), Err(LoadError::Format(_))));
    let bad_names = manifest_with_output(
        1,
        r#"{"kind":"list","names":["a","b"],"items":[{"kind":"null"}]}"#,
    );
    assert!(matches!(parse(&bad_names), Err(LoadError::Format(_))));
    let unknown_key = manifest_with_output(1, r#"{"kind":"null","extra":1}"#);
    assert!(matches!(parse(&unknown_key), Err(LoadError::Json(_))));
    let bad_logical = manifest_with_output(1, r#"{"kind":"lgl","shape":[2],"file":"v0001.lgl"}"#);
    let source = MemorySource {
        fallback: Some(vec![2, 0, 0, 0, 0, 0, 0, 0]),
        ..Default::default()
    };
    assert!(matches!(
        parse_case(&bad_logical, &source),
        Err(LoadError::Format(_))
    ));
    let nested_attrs = manifest_with_output(
        1,
        r#"{"kind":"null","attrs":{"kind":"list","names":["a"],"items":[{"kind":"null"}],
            "attrs":{"kind":"list","names":["b"],"items":[{"kind":"null"}]}}}"#,
    );
    assert!(matches!(parse(&nested_attrs), Err(LoadError::Format(_))));
    let no_dims = manifest_with_output(1, r#"{"kind":"f64","shape":[],"file":"v0001.f64"}"#);
    assert!(matches!(parse(&no_dims), Err(LoadError::Format(_))));
    let wrong_ext = manifest_with_output(1, r#"{"kind":"f64","shape":[1],"file":"v0001.i32"}"#);
    assert!(matches!(parse(&wrong_ext), Err(LoadError::Format(_))));
    let no_seed = ok.replace(r#""seed":null,"#, "");
    assert!(matches!(parse(&no_seed), Err(LoadError::Json(_))));
}

#[test]
fn duplicate_attribute_names_are_refused_but_duplicate_list_names_load() {
    let attrs = |names: &str| {
        manifest_with_output(
            1,
            &format!(
                r#"{{"kind":"null","attrs":{{"kind":"list","names":{names},
                    "items":[{{"kind":"null"}},{{"kind":"null"}}]}}}}"#
            ),
        )
    };
    match parse(&attrs(r#"["class","class"]"#)) {
        Err(LoadError::Format(msg)) => assert!(msg.contains(r#""class""#), "{msg}"),
        other => panic!("expected a format error, got {other:?}"),
    }
    match parse(&attrs("[null,null]")) {
        Err(LoadError::Format(msg)) => assert!(msg.contains("NA"), "{msg}"),
        other => panic!("expected a format error, got {other:?}"),
    }
    assert!(parse(&attrs(r#"["class","names"]"#)).is_ok());
    let list = manifest_with_output(
        1,
        r#"{"kind":"list","names":["a","a"],"items":[{"kind":"null"},{"kind":"null"}]}"#,
    );
    assert!(parse(&list).is_ok(), "an R list may repeat a name");
}

#[test]
fn oracle_floats_survive_a_write_and_reload() {
    // Doubles whose shortest decimal form serde_json misreads by one ULP without
    // `float_roundtrip`, found by a search over random bit patterns.
    let bits: [u64; 5] = [
        0x305f_050c_368d_cc74,
        0x9ad2_e144_d6e8_f2cf,
        0xddaa_4e85_b0d6_e28b,
        0x8f8e_a9d3_4942_8d8e,
        0x08f4_74ff_b8e8_ab15,
    ];
    let mut case = fixture();
    case.oracle["probe"] = serde_json::json!(bits.map(f64::from_bits));
    let dir = std::env::temp_dir().join(format!("parity-oracle-floats-{}", std::process::id()));
    write_case(&dir, &case).unwrap();
    let back = load_case(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let read: Vec<u64> = back.oracle["probe"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().to_bits())
        .collect();
    assert_eq!(read, bits, "{read:#x?}");
}
