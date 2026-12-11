//! mixsqp on the full likelihood matrix against R's, after the EM warm-up, after one SQP
//! iteration, and at the end with its progress table. The fixtures under
//! `tests/fixtures/m2b/mixsqp` come from `oracle/m2b/mixsqp_full_l.R`: the likelihood matrices
//! `kriging_rss` hands to mixsqp in the f00086 fuzz case and in the kriging cases of the
//! diagnostics slice, and three synthetic ones.

use std::path::{Path, PathBuf};

use parity::{Case, Node, Value, load_case};

use super::*;
use crate::rmath::profile::Host as P;

const CASES: [&str; 20] = [
    "fuzz-20261211-f00086",
    "k-fr",
    "k-fr-quiet",
    "k-mm-allele-clean",
    "k-mm-allele-flip",
    "k-mm-ld-mismatch",
    "k-mm-ser-fallback",
    "k-mm-sketch",
    "k-rd",
    "k-sc-clean",
    "k-sc-flip",
    "k-sc-no-n",
    "k-sc-s-above-1",
    "k-sc-s-given",
    "k-sc-s-zero",
    "k-sc-z-na",
    "k-sc1k-flip",
    "synthetic-disjoint",
    "synthetic-zero-column",
    "k-fr-quiet-zero-columns",
];

fn fixture(case: &str) -> Case {
    let dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/m2b/mixsqp")
        .join(case);
    load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

fn doubles(node: &Node) -> (&[usize], &[f64]) {
    match &node.value {
        Value::F64 { shape, data } => (shape, data),
        other => panic!("expected doubles, got {}", other.kind()),
    }
}

fn output<'c>(case: &'c Case, name: &str) -> &'c [f64] {
    let node = case.output.get(name);
    doubles(node.unwrap_or_else(|| panic!("no output {name}"))).1
}

fn assert_bits(case: &str, what: &str, port: &[f64], r: &[f64]) {
    assert_eq!(port.len(), r.len(), "{case} {what}: length");
    for (k, (a, b)) in port.iter().zip(r).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{case} {what}[{k}]: port {a:e}, R {b:e}"
        );
    }
}

/// A progress column: `None` where R has `NA`, the same bits elsewhere.
fn assert_column(case: &str, what: &str, port: impl Iterator<Item = Option<f64>>, r: &[f64]) {
    let port: Vec<Option<f64>> = port.collect();
    assert_eq!(port.len(), r.len(), "{case} {what}: rows");
    for (k, (a, b)) in port.iter().zip(r).enumerate() {
        match a {
            None => assert!(b.is_nan(), "{case} {what}[{k}]: port NA, R {b:e}"),
            Some(a) => assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{case} {what}[{k}]: port {a:e}, R {b:e}"
            ),
        }
    }
}

/// The likelihood matrix, row weights, start, safeguard and active-set limit that `mixsqp()`
/// hands to the compiled code.
fn prepared(case: &Case) -> (Mat, Vec<f64>, Vec<f64>, Vec<f64>, usize) {
    let (shape, l) = doubles(case.inputs.get("L").expect("input L"));
    match prepare::<P>(l, shape[0], shape[1]).unwrap() {
        Prepared::Problem {
            l,
            w,
            x0,
            e,
            maxiter_activeset,
            ..
        } => (l, w, x0, e, maxiter_activeset),
        Prepared::Trivial(_) => panic!("{} needs no optimization", case.case_id),
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn em_warm_up_matches_r() {
    for name in CASES {
        let case = fixture(name);
        let (l, w, mut x, e, _) = prepared(&case);
        let problem = Problem {
            l: l.as_ref(),
            w: &w,
            e: &e,
        };
        em::<P>(&problem, &mut x, NUMITER_EM, &mut Vec::new()).unwrap();
        assert_bits(name, "em_x", &x, output(&case, "em_x"));
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn one_sqp_iteration_matches_r() {
    for name in CASES {
        let case = fixture(name);
        for (activeset, key) in [(1, "sqp1_activeset1_x"), (20, "sqp1_activeset20_x")] {
            let (l, w, mut x, e, _) = prepared(&case);
            let problem = Problem {
                l: l.as_ref(),
                w: &w,
                e: &e,
            };
            em::<P>(&problem, &mut x, NUMITER_EM, &mut Vec::new()).unwrap();
            sqp::<P>(&problem, &mut x, 1, activeset, &mut Vec::new()).unwrap();
            assert_bits(name, key, &x, output(&case, key));
        }
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn mixsqp_matches_r_on_the_full_matrix() {
    for name in CASES {
        let case = fixture(name);
        let (shape, l) = doubles(case.inputs.get("L").expect("input L"));
        let fit = mixsqp_log::<P>(l, shape[0], shape[1]).unwrap();
        assert_bits(name, "x", &fit.x, output(&case, "x"));
        let status = &case.output.get("status").expect("status").value;
        assert!(
            matches!(status, Value::Str { values, .. }
                if values == &[Some("converged to optimal solution".to_string())]),
            "{name}: R's status is {status:?}"
        );
        assert!(fit.converged, "{name}");
        let progress = case.output.get("progress").expect("progress");
        let column = |key: &str| doubles(progress.get(key).expect(key)).1;
        let rows = &fit.progress;
        let count = |v: Option<usize>| v.map(|v| v as f64);
        let columns: [(&str, Vec<Option<f64>>); 7] = [
            (
                "objective",
                rows.iter().map(|s| Some(s.objective)).collect(),
            ),
            ("max.rdual", rows.iter().map(|s| s.max_rdual).collect()),
            ("nnz", rows.iter().map(|s| Some(s.nnz as f64)).collect()),
            ("stepsize", rows.iter().map(|s| s.stepsize).collect()),
            ("max.diff", rows.iter().map(|s| s.max_diff).collect()),
            ("nqp", rows.iter().map(|s| count(s.nqp)).collect()),
            ("nls", rows.iter().map(|s| count(s.nls)).collect()),
        ];
        for (key, port) in columns {
            assert_column(name, key, port.into_iter(), column(key));
        }
    }
}

/// With two components whose likelihoods are each 1 on their own rows and 0 on the other's,
/// the weights are the shares of the rows.
#[test]
fn mixsqp_recovers_the_row_shares_of_two_disjoint_components() {
    let (n, m) = (10, 2);
    let mut loglik = vec![f64::NEG_INFINITY; n * m];
    for i in 0..n {
        let j = usize::from(i >= 7);
        loglik[i + j * n] = 0.0;
    }
    let fit = mixsqp_log::<P>(&loglik, n, m).unwrap();
    assert!(fit.converged);
    assert!((fit.x[0] - 0.7).abs() < 1e-6, "{:?}", fit.x);
    assert!((fit.x[1] - 0.3).abs() < 1e-6, "{:?}", fit.x);
}

/// The solution satisfies the optimality conditions of the problem mixsqp solves: every
/// gradient entry is at least -1, with equality where the weight is positive.
#[test]
fn mixsqp_solution_meets_the_optimality_conditions() {
    let (n, m) = (40, 6);
    let mut loglik = vec![0.0; n * m];
    for i in 0..n {
        let x = (i as f64 * 0.37).sin() * 3.0;
        let mut max = f64::NEG_INFINITY;
        for j in 0..m {
            let sd = 0.5 * 1.6f64.powi(j as i32);
            let v = -0.5 * (x / sd) * (x / sd) - sd.ln();
            loglik[i + j * n] = v;
            max = max.max(v);
        }
        for j in 0..m {
            loglik[i + j * n] -= max;
        }
    }
    let fit = mixsqp_log::<P>(&loglik, n, m).unwrap();
    assert!(fit.converged);
    assert!((reduce::sum::<P>(&fit.x, false) - 1.0).abs() < 1e-12);
    let l = Mat::from_vec(n, m, loglik.iter().map(|v| v.exp()).collect()).unwrap();
    let w = vec![1.0 / n as f64; n];
    let e = vec![EPS; n];
    let problem = Problem {
        l: l.as_ref(),
        w: &w,
        e: &e,
    };
    let (mut g, mut h, mut z) = (vec![0.0; m], Mat::zeros(m, m), Mat::zeros(n, m));
    problem.gradient::<P>(&fit.x, &mut g, &mut h, &mut z);
    for (j, &gj) in g.iter().enumerate() {
        assert!(gj >= -1.0 - 1e-6, "column {j}: {gj}");
        if fit.x[j] > 1e-6 {
            assert!((gj + 1.0).abs() < 1e-6, "column {j}: {gj}");
        }
    }
}
