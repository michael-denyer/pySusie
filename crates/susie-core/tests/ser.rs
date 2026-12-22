//! `single_effect_regression` against every SER call traced inside real `susie()` and
//! `susie_rss()` fits (`oracle/ser/gen_ser.R`), on the x86_64 Linux oracle. Each call's alpha, mu,
//! mu2, lbf_variable, lbf, V and warnings, and its KL on the ss path, must match bit for bit.
#![cfg(all(oracle_profile, not(kani)))]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use parity::{Case, CompareOptions, List, Node, Value, compare_nodes, load_case, same_f64};
use susie_core::data::params::PriorMethod;
use susie_core::fit::prior::pre_loglik_update;
use susie_core::fit::ser::{
    Moments, PosteriorWeights, SerInput, SerOutput, compute_posterior_weights, gaussian_ser_kl,
    gaussian_ser_lbf, gaussian_ser_moments, gaussian_ser_posterior_e_loglik, lbf_stabilization,
    log_prior_weights, single_effect_regression,
};
use susie_core::rmath::profile::Host as P;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_cases(base: &Path) -> Vec<Case> {
    let mut dirs: Vec<PathBuf> = ["ser-susie", "ser-rss"]
        .iter()
        .flat_map(|slice| {
            let dir = base.join(slice);
            fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
                .map(|entry| entry.expect("directory entry").path())
                .collect::<Vec<_>>()
        })
        .collect();
    dirs.sort();
    dirs.iter()
        .map(|d| load_case(d).unwrap_or_else(|e| panic!("{}: {e}", d.display())))
        .collect()
}

fn field<'a>(node: &'a Node, name: &str) -> &'a Node {
    node.get(name).unwrap_or_else(|| panic!("no field {name}"))
}

fn f64s<'a>(node: &'a Node, name: &str) -> &'a [f64] {
    match &field(node, name).value {
        Value::F64 { data, .. } => data,
        other => panic!("{name} is {}, not f64", other.kind()),
    }
}

fn i32s<'a>(node: &'a Node, name: &str) -> &'a [i32] {
    match &field(node, name).value {
        Value::I32 { data, .. } | Value::Lgl { data, .. } => data,
        other => panic!("{name} is {}, not i32 or lgl", other.kind()),
    }
}

fn strs(node: &Node, name: &str) -> Vec<String> {
    match &field(node, name).value {
        Value::Str { values, .. } => values
            .iter()
            .map(|v| v.clone().unwrap_or_default())
            .collect(),
        other => panic!("{name} is {}, not str", other.kind()),
    }
}

fn method(name: &str) -> Option<PriorMethod> {
    match name {
        "optim" => Some(PriorMethod::Optim),
        "EM" => Some(PriorMethod::Em),
        "simple" => Some(PriorMethod::Simple),
        "none" => Some(PriorMethod::None),
        _ => None,
    }
}

fn f64_node(shape: Vec<usize>, data: Vec<f64>) -> Node {
    Node::new(Value::F64 { shape, data })
}

fn named(names: &[&str], items: Vec<Node>) -> Node {
    Node::new(Value::List(List {
        names: Some(names.iter().map(|n| Some(n.to_string())).collect()),
        items,
    }))
}

fn same_all(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| same_f64(w.to_bits(), g.to_bits()))
}

#[derive(Default)]
struct Tally {
    traced: usize,
    matched: usize,
    kl_checked: usize,
}

/// Runs the Rust SER on every traced call of `case`, counting matched calls per (entry, method)
/// in `tallies`. A call that fails a path guard counts as traced and unmatched. Returns one line
/// per failure, plus the parity report over the packed outputs when every call matched.
fn check_case(case: &Case, tallies: &mut BTreeMap<(String, String), Tally>) -> Vec<String> {
    let (inp, out) = (&case.inputs, &case.output);
    let entry = strs(field(inp, "fit"), "entry")[0].clone();
    let pw = f64s(inp, "predictor_weights");
    let p = pw.len();
    let log_pi = log_prior_weights(f64s(inp, "prior_weights"));
    let (iters, ls) = (i32s(inp, "iter"), i32s(inp, "l"));
    let (classes, methods) = (strs(inp, "data_class"), strs(inp, "method"));
    let unmappable = strs(inp, "unmappable_effects");
    let guards = [
        ("use_NIG", i32s(inp, "use_NIG"), 0),
        ("shat2_inflated", i32s(inp, "shat2_inflated"), 0),
        (
            "same_predictor_weights",
            i32s(inp, "same_predictor_weights"),
            1,
        ),
        ("same_prior_weights", i32s(inp, "same_prior_weights"), 1),
    ];
    let thresholds = f64s(inp, "check_null_threshold");
    let residuals = f64s(inp, "residuals");
    let rv = f64s(inp, "residual_variance");
    let v_init = f64s(inp, "V_init");
    let calls = iters.len();
    let mut failures = Vec::new();

    let fit = field(inp, "fit");
    let (l_count, niter) = (i32s(fit, "L")[0], i32s(fit, "niter")[0]);
    let complete = calls == (l_count * niter) as usize
        && (0..calls)
            .all(|k| ls[k] == k as i32 % l_count + 1 && iters[k] == k as i32 / l_count + 1);
    if !complete {
        failures.push(format!(
            "{}: {calls} calls traced, not L = {l_count} times niter = {niter} in order",
            case.case_id
        ));
    }

    let (want_alpha, want_mu, want_mu2) = (f64s(out, "alpha"), f64s(out, "mu"), f64s(out, "mu2"));
    let want_lbf = f64s(out, "lbf_variable");
    let (want_lbf_model, want_v, want_kl) =
        (f64s(out, "lbf_model"), f64s(out, "V"), f64s(out, "KL"));
    let warn_call = i32s(out, "warn_call");
    let warn_text = strs(out, "warn_text");

    let mut got = [vec![], vec![], vec![], vec![]];
    let (mut got_lbf_model, mut got_v, mut got_kl) = (vec![], vec![], vec![]);
    let (mut got_warn_call, mut got_warn_text) = (vec![], vec![]);

    for k in 0..calls {
        let tally = tallies
            .entry((entry.clone(), methods[k].clone()))
            .or_default();
        tally.traced += 1;
        let col = k * p..(k + 1) * p;
        let label = format!(
            "{} call {} (iter {}, l {})",
            case.case_id,
            k + 1,
            iters[k],
            ls[k]
        );

        let mut reasons: Vec<String> = guards
            .iter()
            .filter(|(_, v, want)| v[k] != *want)
            .map(|(name, v, _)| format!("guard {name} = {}", v[k]))
            .collect();
        if unmappable[k] != "none" {
            reasons.push(format!("guard unmappable_effects = {}", unmappable[k]));
        }
        let is_ss = match classes[k].as_str() {
            "ss" => true,
            "individual" => false,
            other => {
                reasons.push(format!("data class {other}"));
                false
            }
        };
        let Some(m) = method(&methods[k]) else {
            reasons.push(format!("method {}", methods[k]));
            failures.push(format!("{label}: {}", reasons.join(", ")));
            continue;
        };

        let input = SerInput {
            residuals: &residuals[col.clone()],
            predictor_weights: pw,
            residual_variance: rv[k],
            log_prior_weights: &log_pi,
            inflation: None,
        };
        let res: SerOutput =
            match single_effect_regression::<P>(&input, v_init[k], m, thresholds[k]) {
                Ok(res) => res,
                Err(e) => {
                    reasons.push(format!("stopped with '{e}' where R did not"));
                    failures.push(format!("{label}: {}", reasons.join(", ")));
                    continue;
                }
            };
        let kl = is_ss.then(|| gaussian_ser_kl::<P>(&input, &res));

        let want_warnings: Vec<&str> = warn_call
            .iter()
            .zip(&warn_text)
            .filter(|(c, _)| **c as usize == k + 1)
            .map(|(_, t)| t.as_str())
            .collect();
        let checks = [
            ("alpha", same_all(&res.alpha, &want_alpha[col.clone()])),
            ("mu", same_all(&res.mu, &want_mu[col.clone()])),
            ("mu2", same_all(&res.mu2, &want_mu2[col.clone()])),
            (
                "lbf_variable",
                same_all(&res.lbf_variable, &want_lbf[col.clone()]),
            ),
            (
                "lbf_model",
                same_all(&[res.lbf_model], &[want_lbf_model[k]]),
            ),
            ("V", same_all(&[res.v], &[want_v[k]])),
            ("KL", kl.is_none_or(|kl| same_all(&[kl], &[want_kl[k]]))),
            ("warnings", res.warnings == want_warnings),
        ];
        reasons.extend(
            checks
                .iter()
                .filter(|(_, ok)| !ok)
                .map(|(name, _)| format!("{name} differs")),
        );
        if reasons.is_empty() {
            tally.matched += 1;
        } else {
            failures.push(format!("{label}: {}", reasons.join(", ")));
        }
        tally.kl_checked += usize::from(kl.is_some());

        for (g, v) in got
            .iter_mut()
            .zip([&res.alpha, &res.mu, &res.mu2, &res.lbf_variable])
        {
            g.extend_from_slice(v);
        }
        got_lbf_model.push(res.lbf_model);
        got_v.push(res.v);
        got_kl.extend(kl);
        for w in &res.warnings {
            got_warn_call.push(k as i32 + 1);
            got_warn_text.push(Some(w.to_string()));
        }
    }

    // The same outputs through the parity comparator, packed as the oracle packs them. KL is left
    // out of the individual cases, where it is not computed here.
    if failures.is_empty() {
        let mat = |data: Vec<f64>| f64_node(vec![p, calls], data);
        let [alpha, mu, mu2, lbf] = got;
        let mut names = vec!["alpha", "mu", "mu2", "lbf_variable", "lbf_model", "V"];
        let mut items = vec![
            mat(alpha),
            mat(mu),
            mat(mu2),
            mat(lbf),
            f64_node(vec![calls], got_lbf_model),
            f64_node(vec![calls], got_v),
        ];
        if entry == "susie_rss" {
            names.push("KL");
            items.push(f64_node(vec![calls], got_kl));
        }
        names.extend(["warn_call", "warn_text"]);
        items.push(Node::new(Value::I32 {
            shape: vec![got_warn_call.len()],
            data: got_warn_call,
        }));
        items.push(Node::new(Value::Str {
            shape: vec![got_warn_text.len()],
            values: got_warn_text,
        }));
        let golden = named(
            &names,
            names.iter().map(|n| field(out, n).clone()).collect(),
        );
        let report = compare_nodes(
            &golden,
            &named(&names, items),
            "output",
            &CompareOptions::default(),
        );
        if !report.passed {
            failures.push(format!(
                "{}: parity report {}",
                case.case_id,
                serde_json::to_string(&report).expect("report serializes")
            ));
        }
    }
    failures
}

fn run(base: &Path) {
    let cases = load_cases(base);
    assert!(!cases.is_empty(), "no SER cases under {}", base.display());
    let mut tallies = BTreeMap::new();
    let failures: Vec<String> = cases
        .iter()
        .flat_map(|c| check_case(c, &mut tallies))
        .collect();
    println!(
        "SER calls matched of calls traced, {} cases under {}",
        cases.len(),
        base.display()
    );
    for ((entry, method), t) in &tallies {
        println!(
            "  {entry:<9} {method:<6} {:>6} of {:>6}   KL checked on {}",
            t.matched, t.traced, t.kl_checked
        );
    }
    let shown = failures
        .iter()
        .take(20)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    assert!(failures.is_empty(), "{} failures:\n{shown}", failures.len());
}

/// The helpers on NA, NaN, infinite, zero, subnormal and negative inputs, and the prior variance
/// update on closed-form objectives.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ser_edge_helpers() {
    let case = load_case(&repo_root().join("tests/fixtures/ser/ser-edge/ser-edge-helpers"))
        .expect("ser-edge-helpers loads");
    let (inp, out) = (&case.inputs, &case.output);
    let (betahat, shat2, vs) = (f64s(inp, "betahat"), f64s(inp, "shat2"), f64s(inp, "V"));
    let log_pi = log_prior_weights(f64s(inp, "prior_weights"));
    let p = betahat.len();

    let lbf: Vec<f64> = vs
        .iter()
        .flat_map(|&v| gaussian_ser_lbf(betahat, shat2, v))
        .collect();
    let stab = lbf_stabilization(lbf[2 * p..3 * p].to_vec(), &log_pi, shat2);
    let weights = compute_posterior_weights::<P>(stab.lpo.clone());
    let moments: Vec<Moments> = vs
        .iter()
        .map(|&v| gaussian_ser_moments(betahat, shat2, v))
        .collect();
    let e_loglik = gaussian_ser_posterior_e_loglik::<P>(
        &weights.alpha,
        &moments[2].post_mean,
        &moments[2].post_mean2,
        betahat,
        shat2,
    );
    let Value::List(lpo_cases) = &field(inp, "lpo_cases").value else {
        panic!("lpo_cases is a list");
    };
    let lpo_weights: Vec<PosteriorWeights> = lpo_cases
        .items
        .iter()
        .map(|n| match &n.value {
            Value::F64 { data, .. } => compute_posterior_weights::<P>(data.clone()),
            other => panic!("an lpo case is {}", other.kind()),
        })
        .collect();

    let vec_node = |data: Vec<f64>| f64_node(vec![data.len()], data);
    let mat_node = |data: Vec<f64>| f64_node(vec![p, vs.len()], data);
    let lpo_names: Vec<String> = lpo_cases
        .names
        .iter()
        .flatten()
        .map(|n| n.clone().expect("named"))
        .collect();
    let lpo_alpha = Node::new(Value::List(List {
        names: Some(lpo_names.iter().cloned().map(Some).collect()),
        items: lpo_weights
            .iter()
            .map(|w| vec_node(w.alpha.clone()))
            .collect(),
    }));
    let mut lpo_lbf_model = vec_node(lpo_weights.iter().map(|w| w.lbf_model).collect());
    lpo_lbf_model.attrs = Some(List {
        names: Some(vec![Some("names".to_string())]),
        items: vec![Node::new(Value::Str {
            shape: vec![lpo_names.len()],
            values: lpo_names.iter().cloned().map(Some).collect(),
        })],
    });
    // The closed-form model log Bayes factors of the generator, with the same operations.
    let lbf_model_fn = |name: &str| -> fn(f64) -> f64 {
        match name {
            "nan_above" => |v| {
                if v > 10.0 {
                    f64::NAN
                } else {
                    let t = v.ln() - 1.0;
                    -(t * t)
                }
            },
            "quad" => |v| {
                let t = v - 2.0;
                -(t * t)
            },
            "nan" => |_| f64::NAN,
            other => panic!("unknown lbf_model {other}"),
        }
    };
    let (mut prior_v, mut prior_error) = (vec![], vec![]);
    let (mut prior_warn_call, mut prior_warn_text) = (vec![], vec![]);
    let prior_cases = strs(inp, "prior_lbf_model");
    for (k, name) in prior_cases.iter().enumerate() {
        let m = method(&strs(inp, "prior_method")[k]).expect("a scalar prior method");
        let res = pre_loglik_update::<P>(
            m,
            f64s(inp, "prior_V_init")[k],
            f64s(inp, "prior_threshold")[k],
            lbf_model_fn(name),
        );
        let (v, error, warnings) = match res {
            Ok(u) => (u.v, String::new(), u.warnings),
            Err(e) => (susie_core::rmath::NA_REAL, e.to_string(), e.warnings),
        };
        prior_v.push(v);
        prior_error.push(Some(error));
        for w in warnings {
            prior_warn_call.push(k as i32 + 1);
            prior_warn_text.push(Some(w.to_string()));
        }
    }
    let str_node = |values: Vec<Option<String>>| {
        Node::new(Value::Str {
            shape: vec![values.len()],
            values,
        })
    };

    let names = [
        "prior_V",
        "prior_error",
        "prior_warn_call",
        "prior_warn_text",
        "lbf",
        "stab_lbf",
        "stab_lpo",
        "alpha",
        "lbf_model",
        "post_mean",
        "post_mean2",
        "e_loglik",
        "lpo_alpha",
        "lpo_lbf_model",
    ];
    let actual = named(
        &names,
        vec![
            vec_node(prior_v),
            str_node(prior_error),
            Node::new(Value::I32 {
                shape: vec![prior_warn_call.len()],
                data: prior_warn_call,
            }),
            str_node(prior_warn_text),
            mat_node(lbf),
            vec_node(stab.lbf),
            vec_node(stab.lpo),
            vec_node(weights.alpha),
            vec_node(vec![weights.lbf_model]),
            mat_node(moments.iter().flat_map(|m| m.post_mean.clone()).collect()),
            mat_node(moments.iter().flat_map(|m| m.post_mean2.clone()).collect()),
            vec_node(vec![e_loglik]),
            lpo_alpha,
            lpo_lbf_model,
        ],
    );
    let report = compare_nodes(out, &actual, "output", &CompareOptions::default());
    assert!(
        report.passed,
        "{}",
        serde_json::to_string_pretty(&report).expect("report serializes")
    );
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn ser_fixtures() {
    run(&repo_root().join("tests/fixtures/ser"));
}

/// The full corpus from `oracle/ser/gen.sh full`, which `oracle/ser/test-full.sh` streams in.
#[test]
#[ignore = "needs corpus/ser"]
fn ser_corpus() {
    run(&repo_root().join("corpus/ser"));
}
