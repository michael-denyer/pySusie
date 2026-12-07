//! The PR9j kernel gate from Rust: `rmath::lapack::{chol, chol2inv, backsolve_cols}`,
//! `rmath::cov2cor::cov2cor` and `post::purity::safe_cov2cor` against the dumps of R's `chol()`,
//! `chol2inv()`, `backsolve()`, `cov2cor()` and susieR's `safe_cov2cor()` that
//! `oracle/probes/potrf-gate/gen.R` writes.
//!
//! `SUSIE_POTRF_GATE_DIR` names the dump directory. The test writes `result_rust_<kernel>.tsv`
//! there and fails unless every input matches bit for bit, with R's stop message or warnings. It
//! is ignored by default because the dumps are generated, not committed;
//! `oracle/probes/potrf-gate/run-gate.sh` runs it.
#![cfg(oracle_profile)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use susie_core::post::Messages;
use susie_core::post::purity::safe_cov2cor;
use susie_core::rmath::cov2cor::cov2cor;
use susie_core::rmath::lapack::{backsolve_cols, chol, chol2inv};
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::Host as P;

fn read_f64(path: &Path, count: usize) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len(), 8 * count, "{}", path.display());
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

/// Values whose bits differ, and the largest absolute difference among them.
fn mismatches(ours: &[f64], theirs: &[f64], worst: &mut f64) -> usize {
    assert_eq!(ours.len(), theirs.len());
    let mut count = 0;
    for (a, b) in ours.iter().zip(theirs) {
        if a.to_bits() != b.to_bits() {
            count += 1;
            *worst = worst.max((a - b).abs());
        }
    }
    count
}

struct Gate {
    dir: PathBuf,
    failed: Vec<String>,
}

impl Gate {
    fn rows(&self, manifest: &str) -> Vec<Vec<String>> {
        let text = fs::read_to_string(self.dir.join(manifest)).expect(manifest);
        let rows: Vec<Vec<String>> = text
            .lines()
            .skip(1)
            .map(|l| l.split('\t').map(str::to_string).collect())
            .collect();
        assert!(!rows.is_empty(), "{manifest} lists no input");
        rows
    }

    fn file(&self, kernel: &str, id: &str, kind: &str) -> PathBuf {
        self.dir.join("m").join(kernel).join(format!("{id}.{kind}"))
    }

    /// Compares one result with R's: the bits when R returned, the message when it stopped.
    fn compare(
        &mut self,
        what: String,
        result: Result<Vec<f64>, String>,
        want: impl FnOnce() -> Vec<f64>,
        r_message: &str,
    ) -> (bool, usize, f64) {
        let mut worst = 0.0;
        let (ok, bad) = match &result {
            Ok(v) if r_message.is_empty() => {
                let bad = mismatches(v, &want(), &mut worst);
                (bad == 0, bad)
            }
            Ok(_) => (false, 0),
            Err(m) => (m == r_message, 0),
        };
        if !ok {
            let got = result
                .err()
                .unwrap_or_else(|| format!("{bad} values differ"));
            self.failed
                .push(format!("{what}: port {got:?} against R \"{r_message}\""));
        }
        (ok, bad, worst)
    }

    fn square(&mut self, kernel: &str) -> String {
        let mut table = String::from("id\tn\tr_status\tmatched\tmismatched\tmax_abs_diff\n");
        let rows = self.rows(&format!("{kernel}.tsv"));
        let (mut matched, mut stops) = (0, 0);
        for f in &rows {
            let (id, n) = (f[0].clone(), f[1].parse::<usize>().expect("n"));
            let r_message = f[3].as_str();
            let a = read_f64(&self.file(kernel, &id, "A.f64"), n * n);
            let m = MatRef::new(n, n, &a).expect("n by n");
            let result = if kernel == "chol" {
                chol(m)
            } else {
                chol2inv(m)
            };
            let want_path = self.file(kernel, &id, "R.f64");
            let (ok, bad, worst) = self.compare(
                format!("{kernel} {id} (order {n})"),
                result.map(|r| r.into_vec()),
                || read_f64(&want_path, n * n),
                r_message,
            );
            writeln!(
                table,
                "{id}\t{n}\t{}\t{}\t{bad}\t{worst:.3e}",
                f[2],
                u8::from(ok)
            )
            .expect("a string takes writes");
            matched += usize::from(ok);
            stops += usize::from(f[2] != "0");
        }
        fs::write(self.dir.join(format!("result_rust_{kernel}.tsv")), table).expect("result");
        format!(
            "{kernel} gate, Rust: {matched} of {} matrices bit-identical to R's {kernel}(), with R's stop message (R stops on {stops})",
            rows.len()
        )
    }

    fn backsolve(&mut self) -> String {
        let mut table = String::from("id\tk\tncx\tr_status\tmatched\tmismatched\tmax_abs_diff\n");
        let rows = self.rows("backsolve.tsv");
        let (mut matched, mut stops) = (0, 0);
        for f in &rows {
            let id = f[0].clone();
            let n: Vec<usize> = f[1..5].iter().map(|v| v.parse().expect("size")).collect();
            let (nrr, k, nrx, ncx) = (n[0], n[1], n[2], n[3]);
            let (upper, trans, r_message) = (f[5] == "1", f[6] == "1", f[8].as_str());
            let r = read_f64(&self.file("backsolve", &id, "r.f64"), nrr * k);
            let x = read_f64(&self.file("backsolve", &id, "x.f64"), nrx * ncx);
            let result = backsolve_cols::<P>(
                MatRef::new(nrr, k, &r).expect("nrr by k"),
                &x,
                nrx,
                ncx,
                upper,
                trans,
            );
            let want_path = self.file("backsolve", &id, "R.f64");
            let (ok, bad, worst) = self.compare(
                format!("backsolve {id} (k {k}, {ncx} columns)"),
                result,
                || read_f64(&want_path, k * ncx),
                r_message,
            );
            writeln!(
                table,
                "{id}\t{k}\t{ncx}\t{}\t{}\t{bad}\t{worst:.3e}",
                f[7],
                u8::from(ok)
            )
            .expect("a string takes writes");
            matched += usize::from(ok);
            stops += usize::from(f[7] != "0");
        }
        fs::write(self.dir.join("result_rust_backsolve.tsv"), table).expect("result");
        format!(
            "backsolve gate, Rust: {matched} of {} systems bit-identical to R's backsolve(), with R's stop message (R stops on {stops})",
            rows.len()
        )
    }

    fn cov2cor(&mut self) -> String {
        let mut table = String::from("id\tp\tkind\tmatched\tmismatched\twarnings_matched\n");
        let rows = self.rows("cov2cor.tsv");
        let (mut matched, mut warned) = (0, 0);
        for f in &rows {
            let (id, p, kind) = (
                f[0].clone(),
                f[1].parse::<usize>().expect("p"),
                f[2].as_str(),
            );
            let r_warnings = f[3].as_str();
            let v = read_f64(&self.file("cov2cor", &id, "V.f64"), p * p);
            let m = MatRef::new(p, p, &v).expect("p by p");
            let (r, warnings) = if kind == "safe" {
                let mut msgs = Messages::new();
                let r = safe_cov2cor(m, &mut msgs);
                let text: Vec<String> = msgs.into_iter().map(|m| m.text).collect();
                (r, text.join(" | "))
            } else {
                let (r, w) = cov2cor(m).expect("square");
                let text = if w {
                    susie_core::rmath::cov2cor::NON_POSITIVE_DIAGONAL
                } else {
                    ""
                };
                (r, text.to_string())
            };
            let mut worst = 0.0;
            let bad = mismatches(
                r.data(),
                &read_f64(&self.file("cov2cor", &id, "R.f64"), p * p),
                &mut worst,
            );
            let warnings_ok = warnings == r_warnings;
            let ok = bad == 0 && warnings_ok;
            writeln!(
                table,
                "{id}\t{p}\t{kind}\t{}\t{bad}\t{}",
                u8::from(ok),
                u8::from(warnings_ok)
            )
            .expect("a string takes writes");
            if !ok {
                self.failed.push(format!(
                    "{kind} cov2cor {id} (order {p}): {bad} values differ (worst {worst:.3e}), warnings {warnings:?} against R {r_warnings:?}"
                ));
            }
            matched += usize::from(ok);
            warned += usize::from(!r_warnings.is_empty());
        }
        fs::write(self.dir.join("result_rust_cov2cor.tsv"), table).expect("result");
        format!(
            "cov2cor gate, Rust: {matched} of {} matrices bit-identical to R's cov2cor() and safe_cov2cor(), with the warnings (R warns on {warned})",
            rows.len()
        )
    }
}

/// The port's `chol` on the gate's positive definite inputs above order 64, timed as
/// `oracle/probes/potrf-gate/time-chol.R` times R's: the median seconds per call of seven rounds
/// of enough calls to take about 0.2 s.
#[test]
#[ignore = "a timing; see oracle/probes/potrf-gate/time-chol.sh"]
fn chol_timing_above_order_64() {
    let dir = PathBuf::from(std::env::var("SUSIE_POTRF_GATE_DIR").expect("SUSIE_POTRF_GATE_DIR"));
    for n in [129, 513, 1025] {
        let a = read_f64(&dir.join(format!("m/chol/pd_{n}.A.f64")), n * n);
        let m = MatRef::new(n, n, &a).expect("n by n");
        let once = std::time::Instant::now();
        chol(m).expect("positive definite");
        let calls = (0.2 / once.elapsed().as_secs_f64().max(1e-4)).max(1.0) as usize;
        let mut per_call: Vec<f64> = (0..7)
            .map(|_| {
                let start = std::time::Instant::now();
                for _ in 0..calls {
                    std::hint::black_box(chol(m).expect("positive definite"));
                }
                start.elapsed().as_secs_f64() / calls as f64
            })
            .collect();
        per_call.sort_by(f64::total_cmp);
        println!(
            "port chol order {n}: median {:.3e} s per call over 7 rounds of {calls} calls",
            per_call[3]
        );
    }
}

#[test]
#[ignore = "needs the generated dumps; see oracle/probes/potrf-gate/run-gate.sh"]
fn potrf_gate_dumps_match_bit_for_bit() {
    let dir = std::env::var("SUSIE_POTRF_GATE_DIR").expect("SUSIE_POTRF_GATE_DIR is not set");
    let mut gate = Gate {
        dir: PathBuf::from(dir),
        failed: Vec::new(),
    };
    let lines = [
        gate.square("chol"),
        gate.square("chol2inv"),
        gate.backsolve(),
        gate.cov2cor(),
    ];
    for line in &lines {
        println!("{line}");
    }
    assert!(gate.failed.is_empty(), "{}", gate.failed.join("\n"));
}
