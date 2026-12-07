//! susieR's `verbose = TRUE` progress lines are recognised and dropped only on request.
//!
//! `CAPTURED` holds every distinct line susieR 2.0.0 printed for `susie(verbose = TRUE)`, the same
//! with `convergence_method = "pip"`, and `susie_rss(verbose = TRUE)`, collected with
//! `conditionMessage`, so each ends in a newline, under R 4.5.2 on macOS arm64. `GOLDEN` holds the
//! progress lines of the committed case `tests/fixtures/m3/panels-gaps/r1-verbose`, where golden.R
//! has masked each memory figure as `<memory> GB`. The
//! installed `check_convergence.default` is identical to the 4134b03 source. `RENDERED` holds
//! lines R's `sprintf` wrote from the same format strings, for branches those runs did not reach:
//! the `extras` header, a negative delta, wide iteration and ELBO fields, a three-digit exponent,
//! a wide sigma2, the first-iteration `sigma2=` form, and the `pip` form with every part present.

use parity::{
    Case, CompareOptions, DroppedMessages, Message, MessageClass, Node, Value, compare_cases,
    is_verbose_progress,
};

const CAPTURED: [&str; 12] = [
    "iter          ELBO       delta   sigma2      mem      V\n",
    "   1     -339.5380           -   2.7782      0.13 GB  [8.90e-01, 5.51e-01, 3.09e-01, 0 x 2]\n",
    "   2     -276.0172    6.35e+01   1.0230      0.13 GB  [8.50e-01, 7.61e-01, 3.17e-01, 0 x 2]\n",
    "   3     -270.7085    5.31e+00   0.7273      0.13 GB  [8.46e-01, 7.61e-01, 3.18e-01, 0 x 2]\n",
    "   4     -270.7066    1.87e-03   0.7229      0.13 GB  [8.46e-01, 7.60e-01, 3.18e-01, 0 x 2]\n",
    "   5     -270.7066    4.01e-07   0.7228      0.13 GB  [8.46e-01, 7.60e-01, 3.18e-01, 0 x 2]  converged\n",
    "iter   2: max|d(alpha,PIP)|=1.78e-01, V=[8.50e-01, 7.61e-01, 3.17e-01, 0 x 2] [mem: 0.13 GB]\n",
    "iter   3: max|d(alpha,PIP)|=1.56e-11, V=[8.46e-01, 7.61e-01, 3.18e-01, 0 x 2] -- converged (alpha_pip_fixed_point) [mem: 0.13 GB]\n",
    "   1     -237.3576           -   1.0000      0.13 GB  [3.20e-01, 1.98e-01, 1.11e-01, 0 x 2]\n",
    "   2     -228.2757    9.08e+00   1.0000      0.13 GB  [3.03e-01, 2.71e-01, 1.11e-01, 0 x 2]\n",
    "   3     -228.2755    2.58e-04   1.0000      0.13 GB  [3.01e-01, 2.71e-01, 1.11e-01, 0 x 2]\n",
    "   4     -228.2755    1.23e-09   1.0000      0.13 GB  [3.01e-01, 2.71e-01, 1.11e-01, 0 x 2]  converged\n",
];

const GOLDEN: [&str; 5] = [
    "iter          ELBO       delta   sigma2      mem      V\n",
    "   1    -2832.4138           -   1.0000      <memory> GB  [9.03e-03, 4.79e-03, 0 x 8]\n",
    "iter   2: max|d(alpha,PIP)|=1.22e-01, V=[9.60e-03, 6.20e-03, 0 x 8] [mem: <memory> GB]\n",
    "iter   3: max|d(alpha,PIP)|=1.22e-01, V=[9.66e-03, 6.21e-03, 0 x 8] [mem: <memory> GB]\n",
    "iter   4: max|d(alpha,PIP)|=8.66e-06, V=[9.66e-03, 6.21e-03, 0 x 8] -- converged (alpha_pip_fixed_point) [mem: <memory> GB]\n",
];

const RENDERED: [&str; 6] = [
    "iter          ELBO       delta   sigma2      mem      V  extras\n",
    "12345   -123456789.1235   -3.20e-05   0.5000      12.35 GB  [1.00e+00, 0 x 4]  lambda_infl=1.2e-03 B_eff=2  converged\n",
    "   7      -12.5000   1.00e-300   123456.7000   0.00 GB  [0 x 5]\n",
    "iter   1: sigma2=1.0000, V=[3.20e-01, 0 x 4] [mem: 0.13 GB]\n",
    "iter   1: sigma2=0.7228, V=[3.20e-01, 0 x 4], chat=[0.12,0.50] lbf=[1.5,2.0] [mem: 1234.50 GB]\n",
    "iter 1000: max|d(alpha,PIP)|=0.00e+00, max|d(lambda_infl)|=1.2e-03, V=[8.50e-01, 0 x 2], lambda_infl=1.2e-03 -- converged (alpha_pip_fixed_point) [mem: 0.13 GB]\n",
];

const NOT_PROGRESS: [&str; 14] = [
    "HINT: nrow(X) = 200 >= 2 * ncol(X) = 100. Consider precomputing sufficient statistics with compute_suff_stat() and fitting with susie_ss() instead -- this avoids holding X in memory at every iteration and lets you reuse XtX across multiple y.\n",
    "HINT: Setting max_iter = 50 for the SuSiE RSS model because slow convergence is often a sign of unstable summary-statistics fitting. To disable this message, explicitly set max_iter = 50 or another value in the susie_rss() call.\n",
    "ELBO decreased by 1.23e-04 at iteration 3\n",
    "2 variables were dropped, 0.12 GB\n",
    "",
    "\n",
    // A progress line with one part changed.
    "iter          ELBO       delta   sigma2      mem      W\n",
    "iter          ELBO       delta   sigma2      mem      V extras\n",
    "   1     -339.538           -   2.7782      0.13 GB  [8.90e-01, 0 x 2]\n",
    "   1     -339.5380           -   2.7782      0.1 GB   [8.90e-01, 0 x 2]\n",
    "  1     -339.5380           -   2.7782      0.13 GB  [8.90e-01, 0 x 2]\n",
    "iter   2: max|d(alpha,PIP)|=1.78e-01, V=[8.50e-01, 0 x 2] [mem: 0.13 GB] \n",
    // A progress line with another line after it, which a single sprintf never writes.
    "   1     -339.5380           -   2.7782      0.13 GB  [8.90e-01, 0 x 2]\nHINT: more\n",
    "iter   2: max|d(alpha,PIP)|=1.78e-01, V=[8.50e-01]\nmore [mem: 0.13 GB]\n",
];

fn message(text: &str) -> Message {
    Message {
        class: MessageClass::Message,
        text: text.into(),
    }
}

#[test]
fn every_progress_line_susier_prints_is_recognised() {
    let missed: Vec<&str> = CAPTURED
        .iter()
        .chain(&GOLDEN)
        .chain(&RENDERED)
        .filter(|t| !is_verbose_progress(&message(t)))
        .copied()
        .collect();
    assert!(missed.is_empty(), "not recognised: {missed:#?}");
}

#[test]
fn other_messages_warnings_and_lines_without_their_newline_are_not() {
    let wrong: Vec<&str> = NOT_PROGRESS
        .iter()
        .filter(|t| is_verbose_progress(&message(t)))
        .copied()
        .collect();
    assert!(wrong.is_empty(), "recognised: {wrong:#?}");
    for text in CAPTURED.iter().chain(&RENDERED) {
        let warning = Message {
            class: MessageClass::Warning,
            text: text.to_string(),
        };
        assert!(!is_verbose_progress(&warning), "warning {text:?}");
        let unterminated = message(text.strip_suffix('\n').unwrap());
        assert!(
            !is_verbose_progress(&unterminated),
            "{text:?} without newline"
        );
    }
}

fn case_with(messages: Vec<Message>) -> Case {
    Case {
        case_id: "c".into(),
        call: "susie(X, y, verbose = TRUE)".into(),
        seed: None,
        oracle: serde_json::json!({}),
        inputs: Node::new(Value::Null),
        output: Node::new(Value::Null),
        messages,
        trace: Vec::new(),
    }
}

#[test]
fn progress_lines_are_dropped_only_on_request_and_counted() {
    let hint = message(NOT_PROGRESS[0]);
    let golden = case_with(
        std::iter::once(hint.clone())
            .chain(CAPTURED[..6].iter().map(|t| message(t)))
            .collect(),
    );
    // The same run with other memory figures and one row fewer.
    let actual = case_with(
        std::iter::once(hint.clone())
            .chain(
                CAPTURED[..5]
                    .iter()
                    .map(|t| message(&t.replace("0.13 GB", "0.25 GB"))),
            )
            .collect(),
    );
    let strict = compare_cases(&golden, &actual, &CompareOptions::default());
    assert!(!strict.passed);
    assert_eq!(strict.messages_dropped, DroppedMessages::default());

    let options = CompareOptions {
        ignore_verbose_progress: true,
        ..Default::default()
    };
    let report = compare_cases(&golden, &actual, &options);
    assert!(report.passed, "{:?}", report.mismatches);
    assert_eq!(
        report.messages_dropped,
        DroppedMessages {
            golden: 6,
            actual: 5
        }
    );

    let mut other_hint = actual.clone();
    other_hint.messages[0].text.push('!');
    assert!(!compare_cases(&golden, &other_hint, &options).passed);

    let both = CompareOptions {
        ignore_message_prefixes: vec!["HINT:".into()],
        ..options
    };
    let report = compare_cases(&golden, &other_hint, &both);
    assert!(report.passed, "{:?}", report.mismatches);
    assert_eq!(
        report.messages_dropped,
        DroppedMessages {
            golden: 7,
            actual: 6
        }
    );
}
