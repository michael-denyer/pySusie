//! `diag::irlba::irlba` against irlba 2.3.7 on the x86_64 Linux oracle: every call under
//! `tests/fixtures/irlba`, replayed from R's random-number state before it, must return R's
//! `d`, `u`, `v`, `iter` and `mprod` bit for bit, or stop with R's first condition, and leave
//! the stream where R left it. `oracle/m2b/irlba_capture.R` writes the dumps. The same holds
//! for `diag::tsvd::tsvd` against mixsqp 0.3-54's `tsvd` under `tests/fixtures/tsvd`, which
//! `oracle/m2b/tsvd_capture.R` writes.
#![cfg(all(oracle_profile, not(kani)))]

use std::fs;
use std::path::{Path, PathBuf};

use susie_core::diag::irlba::irlba;
use susie_core::diag::tsvd::tsvd;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::random::rnorm;
use susie_core::rmath::rng::MersenneTwister;
use susie_test_harness::support::ctor_golden::repo_root;

fn bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn f64s(path: &Path) -> Vec<f64> {
    bytes(path)
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn i32s(path: &Path) -> Vec<i32> {
    bytes(path)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

/// `.Random.seed` without its leading kind code, as `MersenneTwister::state` returns it.
fn seed(path: &Path) -> Vec<i32> {
    let s = i32s(path);
    assert_eq!(s.len(), 626, "{}", path.display());
    s[1..].to_vec()
}

/// The values whose bits differ, as a count and the first one.
fn diff(what: &str, ours: &[f64], theirs: &[f64], failures: &mut Vec<String>) {
    if ours.len() != theirs.len() {
        failures.push(format!(
            "{what}: {} values against R's {}",
            ours.len(),
            theirs.len()
        ));
        return;
    }
    let differ: Vec<usize> = (0..ours.len())
        .filter(|&i| ours[i].to_bits() != theirs[i].to_bits())
        .collect();
    if let Some(&i) = differ.first() {
        failures.push(format!(
            "{what}: {} of {} differ, first [{i}] {:e} against R's {:e}",
            differ.len(),
            ours.len(),
            ours[i],
            theirs[i]
        ));
    }
}

fn check_case(dir: &Path, failures: &mut Vec<String>) -> usize {
    let case = dir
        .file_name()
        .expect("a name")
        .to_string_lossy()
        .into_owned();
    let dim = i32s(&dir.join("dim.i32"));
    let data = f64s(&dir.join("a.f64"));
    let a = MatRef::new(dim[0] as usize, dim[1] as usize, &data).expect("nrow * ncol values");
    let mut calls: Vec<(usize, PathBuf)> = fs::read_dir(dir)
        .expect("a readable case directory")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.is_dir())
        .map(|p| {
            let k = p.file_name().expect("a name").to_string_lossy()[1..]
                .parse()
                .expect("c<k>");
            (k, p)
        })
        .collect();
    calls.sort();
    for (k, call) in &calls {
        let what = format!("{case}/c{k}");
        let args = f64s(&call.join("args.f64"));
        let mut rng =
            MersenneTwister::from_state(&seed(&call.join("seed_before.i32"))).expect("a state");
        let got = irlba::<P>(a, args[0] as usize, args[1], args[2], &mut rng);
        let condition = call.join("condition.txt");
        match got {
            Err(stop) if condition.exists() => {
                let theirs = fs::read_to_string(&condition).expect("readable");
                if stop.to_string() != theirs.trim_end() {
                    failures.push(format!("{what}: stopped with {stop:?}, R with {theirs:?}"));
                }
            }
            Err(stop) => failures.push(format!("{what}: stopped with {stop:?}, R returned")),
            Ok(_) if condition.exists() => {
                failures.push(format!("{what}: returned, R stopped"));
            }
            Ok(svd) => {
                diff(
                    &format!("{what} d"),
                    &svd.d,
                    &f64s(&call.join("d.f64")),
                    failures,
                );
                diff(
                    &format!("{what} u"),
                    svd.u.data(),
                    &f64s(&call.join("u.f64")),
                    failures,
                );
                diff(
                    &format!("{what} v"),
                    svd.v.data(),
                    &f64s(&call.join("v.f64")),
                    failures,
                );
                let counts = i32s(&call.join("iter_mprod.i32"));
                if [svd.iter, svd.mprod] != counts[..] {
                    failures.push(format!(
                        "{what}: iter, mprod {:?} against R's {counts:?}",
                        [svd.iter, svd.mprod]
                    ));
                }
            }
        }
        if rng.state() != seed(&call.join("seed_after.i32")) {
            failures.push(format!(
                "{what}: the random-number state differs from R's after"
            ));
        }
    }
    calls.len()
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's irlba 2.3.7; macOS has 2.4.1"
)]
fn irlba_matches_the_oracle_bit_for_bit() {
    let root = repo_root().join("tests/fixtures/irlba");
    let mut cases: Vec<PathBuf> = fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.join("dim.i32").exists())
        .collect();
    cases.sort();
    let mut failures = Vec::new();
    let mut total = 0;
    for case in &cases {
        total += check_case(case, &mut failures);
    }
    assert!(total > 0, "no irlba calls under {}", root.display());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{total} irlba calls in {} cases match R", cases.len());
}

/// The start vector: `set.seed(s); rnorm(n)` under `tests/fixtures/irlba/rnorm`, drawn bit for
/// bit, with the stream left where R leaves it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's rnorm"
)]
fn rnorm_start_vectors_match_the_oracle() {
    let dir = repo_root().join("tests/fixtures/irlba/rnorm");
    let mut failures = Vec::new();
    let mut checked = 0;
    for seed_value in [1, 1_911_057_921, -7] {
        for n in [41usize, 84, 500] {
            let stem = format!("s{seed_value}-n{n}");
            let mut rng = MersenneTwister::set_seed(seed_value);
            let ours: Vec<f64> = (0..n).map(|_| rnorm::<P>(&mut rng, 0.0, 1.0)).collect();
            diff(
                &stem,
                &ours,
                &f64s(&dir.join(format!("{stem}.f64"))),
                &mut failures,
            );
            if rng.state() != seed(&dir.join(format!("{stem}.seed.i32"))) {
                failures.push(format!(
                    "{stem}: the random-number state differs from R's after"
                ));
            }
            checked += 1;
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{checked} rnorm draws match R");
}

/// One `tsvd` call: R's `U` and `V`, or `NULL`, and the stream after it.
fn check_tsvd_call(what: &str, call: &Path, failures: &mut Vec<String>) {
    let dim = i32s(&call.join("dim.i32"));
    let (m, n) = (dim[0] as usize, dim[1] as usize);
    let data = f64s(&call.join("x.f64"));
    let x = MatRef::new(m, n, &data).expect("nrow * ncol values");
    let tol = f64s(&call.join("tol.f64"))[0];
    let mut rng =
        MersenneTwister::from_state(&seed(&call.join("seed_before.i32"))).expect("a state");
    let rank = i32s(&call.join("rank.i32"))[0];
    match tsvd::<P>(x, tol, &mut rng) {
        Err(stop) => failures.push(format!("{what}: stopped with {stop:?}")),
        Ok(None) if rank >= 0 => failures.push(format!("{what}: NULL, R kept rank {rank}")),
        Ok(Some(fit)) if rank < 0 => {
            failures.push(format!("{what}: rank {}, R returned NULL", fit.u.ncol()));
        }
        Ok(None) => {}
        Ok(Some(fit)) => {
            diff(
                &format!("{what} U"),
                fit.u.data(),
                &f64s(&call.join("u.f64")),
                failures,
            );
            diff(
                &format!("{what} V"),
                fit.v.data(),
                &f64s(&call.join("v.f64")),
                failures,
            );
        }
    }
    if rng.state() != seed(&call.join("seed_after.i32")) {
        failures.push(format!(
            "{what}: the random-number state differs from R's after"
        ));
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's irlba 2.3.7; macOS has 2.4.1"
)]
fn tsvd_matches_the_oracle_bit_for_bit() {
    let root = repo_root().join("tests/fixtures/tsvd");
    let mut calls: Vec<PathBuf> = fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .flat_map(|case| fs::read_dir(case.expect("an entry").path()).expect("a case directory"))
        .map(|e| e.expect("an entry").path())
        .collect();
    calls.sort();
    let mut failures = Vec::new();
    for call in &calls {
        let what = call
            .strip_prefix(&root)
            .expect("under root")
            .display()
            .to_string();
        check_tsvd_call(&what, call, &mut failures);
    }
    assert!(!calls.is_empty(), "no tsvd calls under {}", root.display());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} tsvd calls match R", calls.len());
}
