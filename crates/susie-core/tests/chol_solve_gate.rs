//! The PR9i kernel gate from Rust: `rmath::chol_pivot`, `rmath::solve` and
//! `rmath::logsumexp` against the dumps of R's `chol(pivot = TRUE)`, `solve()` and
//! `matrixStats::logSumExp()` that `oracle/probes/chol-solve-gate/gen.R` writes.
//!
//! `SUSIE_CHOL_SOLVE_GATE_DIR` names the dump directory (`chol.tsv`, `solve.tsv`, `lse.tsv` and
//! `m/`). The test writes `result_rust_chol.tsv`, `result_rust_solve.tsv` and
//! `result_rust_lse.tsv` there and fails unless every input matches bit for bit, with R's pivot,
//! rank, warning, reciprocal condition number and stop message. For `logSumExp` it also runs a
//! control that accumulates in x87 `long double`, the type the C source names, and requires it to
//! differ from R somewhere. It is ignored by default because the dumps are generated, not
//! committed; `oracle/probes/chol-solve-gate/run-gate.sh` runs it.
#![cfg(target_arch = "x86_64")]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use susie_core::rmath::lapack::chol_pivot;
use susie_core::rmath::lapack::solve;
use susie_core::rmath::logsumexp::log_sum_exp;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::LongDouble;
use susie_core::rmath::x87::F80;

fn read_bytes(path: &Path, size: usize, count: usize) -> Vec<u8> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len(), size * count, "{}", path.display());
    bytes
}

fn read_f64(path: &Path, count: usize) -> Vec<f64> {
    read_bytes(path, 8, count)
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn read_i32(path: &Path, count: usize) -> Vec<i32> {
    read_bytes(path, 4, count)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")))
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
        text.lines()
            .skip(1)
            .map(|l| l.split('\t').map(str::to_string).collect())
            .collect()
    }

    fn file(&self, kernel: &str, id: &str, kind: &str) -> PathBuf {
        self.dir.join("m").join(kernel).join(format!("{id}.{kind}"))
    }

    fn chol(&mut self) -> String {
        let mut table = String::from(
            "id\tn\tr_rank\trank\tr_warned\twarned\tch_mismatched\tpiv_mismatched\tmax_abs_diff\n",
        );
        let rows = self.rows("chol.tsv");
        assert!(!rows.is_empty(), "chol.tsv lists no matrix");
        let (mut matched, mut warned) = (0, 0);
        for f in &rows {
            let (id, n) = (&f[0], f[1].parse::<usize>().expect("n"));
            let tol: f64 = f[2].parse().expect("tol");
            let (r_rank, r_warned): (usize, bool) = (f[3].parse().expect("rank"), f[4] == "1");
            let a = read_f64(&self.file("chol", id, "A.f64"), n * n);
            let c = chol_pivot(MatRef::new(n, n, &a).expect("n by n"), tol).expect("chol");
            let mut worst = 0.0;
            let bch = mismatches(
                c.r.data(),
                &read_f64(&self.file("chol", id, "R.ch.f64"), n * n),
                &mut worst,
            );
            let r_piv = read_i32(&self.file("chol", id, "R.piv.i32"), n);
            let bpiv = c.pivot.iter().zip(&r_piv).filter(|(a, b)| a != b).count();
            writeln!(
                table,
                "{id}\t{n}\t{r_rank}\t{}\t{}\t{}\t{bch}\t{bpiv}\t{worst:.3e}",
                c.rank,
                u8::from(r_warned),
                u8::from(c.warned)
            )
            .expect("a string takes writes");
            if bch == 0 && bpiv == 0 && c.rank == r_rank && c.warned == r_warned {
                matched += 1;
            } else {
                self.failed.push(format!(
                    "chol {id} (order {n}): {bch} values and {bpiv} pivots differ, rank {} against {r_rank}, warned {} against {r_warned}",
                    c.rank, c.warned
                ));
            }
            warned += usize::from(r_warned);
        }
        fs::write(self.dir.join("result_rust_chol.tsv"), table).expect("result_rust_chol.tsv");
        format!(
            "chol gate, Rust: {matched} of {} matrices bit-identical to R's chol(pivot = TRUE), with pivot, rank and warning (R warns on {warned})",
            rows.len()
        )
    }

    fn solve(&mut self) -> String {
        let mut table = String::from(
            "id\tn\tp\tr_status\tstatus\tx_mismatched\tmessage_matched\tmax_abs_diff\n",
        );
        let rows = self.rows("solve.tsv");
        assert!(!rows.is_empty(), "solve.tsv lists no system");
        let (mut matched, mut stops, mut max_n) = (0, 0, 0);
        for f in &rows {
            let id = &f[0];
            let (n, p): (usize, usize) = (f[1].parse().expect("n"), f[2].parse().expect("p"));
            let tol: f64 = f[3].parse().expect("tol");
            let (r_status, r_message) = (f[4].as_str(), f[5].as_str());
            let nrhs = p.max(1);
            let a = read_f64(&self.file("solve", id, "A.f64"), n * n);
            let b = read_f64(&self.file("solve", id, "B.f64"), n * nrhs);
            let result = solve(
                MatRef::new(n, n, &a).expect("n by n"),
                MatRef::new(n, nrhs, &b).expect("n by nrhs"),
                tol,
            );
            let mut worst = 0.0;
            let (status, bx, message_ok) = match &result {
                Ok(x) if r_status == "0" => {
                    let r_x = read_f64(&self.file("solve", id, "R.x.f64"), n * nrhs);
                    ("0", mismatches(x.data(), &r_x, &mut worst), true)
                }
                Ok(_) => ("0", 0, false),
                Err(m) => {
                    let status = if m.contains("exactly singular") {
                        "1"
                    } else {
                        "2"
                    };
                    (status, 0, m == r_message)
                }
            };
            writeln!(
                table,
                "{id}\t{n}\t{p}\t{r_status}\t{status}\t{bx}\t{}\t{worst:.3e}",
                u8::from(message_ok)
            )
            .expect("a string takes writes");
            if status == r_status && bx == 0 && message_ok {
                matched += 1;
            } else {
                self.failed.push(format!(
                    "solve {id} (order {n}): status {status} against R's {r_status}, {bx} values differ, port {result:?} against R \"{r_message}\""
                ));
            }
            stops += usize::from(r_status != "0");
            max_n = max_n.max(n);
        }
        fs::write(self.dir.join("result_rust_solve.tsv"), table).expect("result_rust_solve.tsv");
        format!(
            "solve gate, Rust: {matched} of {} systems bit-identical to R's solve(), with R's stop message (largest order {max_n}; R stops on {stops})",
            rows.len()
        )
    }

    fn lse(&mut self) -> (String, String) {
        let mut table = String::from("id\tlength\tmatched\tx87_control_matched\n");
        let rows = self.rows("lse.tsv");
        assert!(!rows.is_empty(), "lse.tsv lists no vector");
        let (mut matched, mut control) = (0, 0);
        for f in &rows {
            let (id, len) = (&f[0], f[1].parse::<usize>().expect("length"));
            let x = read_f64(&self.file("lse", id, "x.f64"), len);
            let r = read_f64(&self.file("lse", id, "R.v.f64"), 1)[0];
            let ours = log_sum_exp(&x);
            let ok = ours.to_bits() == r.to_bits();
            let ctl = x87_log_sum_exp(&x).to_bits() == r.to_bits();
            writeln!(table, "{id}\t{len}\t{}\t{}", u8::from(ok), u8::from(ctl))
                .expect("a string takes writes");
            if ok {
                matched += 1;
            } else {
                self.failed.push(format!(
                    "logSumExp {id} (length {len}): {:#018x} against R's {:#018x}",
                    ours.to_bits(),
                    r.to_bits()
                ));
            }
            control += usize::from(ctl);
        }
        fs::write(self.dir.join("result_rust_lse.tsv"), table).expect("result_rust_lse.tsv");
        if control == rows.len() {
            self.failed
                .push("the x87 control matches R on every vector, so the set cannot tell the accumulators apart".into());
        }
        (
            format!(
                "logSumExp gate, Rust: {matched} of {} vectors bit-identical to matrixStats::logSumExp()",
                rows.len()
            ),
            format!(
                "logSumExp control, x87 long double accumulator: {control} of {} vectors bit-identical",
                rows.len()
            ),
        )
    }
}

/// The same loop with the sum in x87 `long double`, converted to double before `log1p` as C
/// converts it: what the template computes when `HAVE_LONG_DOUBLE` is defined.
fn x87_log_sum_exp(x: &[f64]) -> f64 {
    let plain = log_sum_exp(x);
    if x.len() < 2 || !plain.is_finite() {
        return plain;
    }
    let (mut i_max, mut x_max) = (0, x[0]);
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > x_max {
            i_max = i;
            x_max = v;
        }
    }
    let mut sum = F80::from_f64(0.0);
    for (i, &v) in x.iter().enumerate() {
        if i != i_max {
            sum = sum.add_f64((v - x_max).exp());
        }
    }
    x_max + sum.to_f64().ln_1p()
}

#[test]
#[ignore = "needs the generated dumps; see oracle/probes/chol-solve-gate/run-gate.sh"]
fn chol_solve_gate_dumps_match_bit_for_bit() {
    let dir =
        std::env::var("SUSIE_CHOL_SOLVE_GATE_DIR").expect("SUSIE_CHOL_SOLVE_GATE_DIR is not set");
    let mut gate = Gate {
        dir: PathBuf::from(dir),
        failed: Vec::new(),
    };
    let chol = gate.chol();
    let solve = gate.solve();
    let (lse, control) = gate.lse();
    for line in [&chol, &solve, &lse, &control] {
        println!("{line}");
    }
    assert!(gate.failed.is_empty(), "{}", gate.failed.join("\n"));
}
