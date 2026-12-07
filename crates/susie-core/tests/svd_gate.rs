//! The PR9 svd gate from Rust: `rmath::lapack::svd` against the dumps of R's `La.svd(x)` that
//! `oracle/probes/svd-gate/gen.R` writes.
//!
//! `SUSIE_SVD_GATE_DIR` names the dump directory (`manifest.tsv` and `m/`). The test writes
//! `result_rust.tsv` there, in the columns of the C probe's tables, and fails unless every matrix
//! matches: the singular values, `u` and `v = t(vt)` bit for bit, or R's error code where R stops.
//! It is ignored by default because the dumps are generated, not committed;
//! `oracle/probes/svd-gate/run-gate.sh` runs it.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use susie_core::rmath::lapack::svd;
use susie_core::rmath::mat::MatRef;

fn read_f64(path: &Path, count: usize) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len(), 8 * count, "{}", path.display());
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

/// How many values differ in their bits, the largest absolute difference among them, and the
/// first one as `index: ours theirs` in hex.
#[derive(Default)]
struct Diff {
    count: usize,
    worst: f64,
    first: Option<String>,
}

fn diff(what: &str, ours: &[f64], theirs: &[f64], into: &mut Diff) -> usize {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    let mut count = 0;
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        if a.to_bits() != b.to_bits() {
            count += 1;
            into.worst = into.worst.max((a - b).abs());
            into.first.get_or_insert_with(|| {
                format!(
                    "{what}[{i}]: {:#018x} against R's {:#018x}",
                    a.to_bits(),
                    b.to_bits()
                )
            });
        }
    }
    into.count += count;
    count
}

#[test]
#[ignore = "needs the generated dumps; see oracle/probes/svd-gate/run-gate.sh"]
fn svd_gate_dumps_match_bit_for_bit() {
    let dir = std::env::var("SUSIE_SVD_GATE_DIR").expect("SUSIE_SVD_GATE_DIR is not set");
    let dir = Path::new(&dir);
    let manifest = fs::read_to_string(dir.join("manifest.tsv")).expect("manifest.tsv");
    let mut table = String::from(
        "id\tn\tp\tr_info\tinfo\td_mismatched\tu_mismatched\tvt_mismatched\tmax_abs_diff\n",
    );
    let (mut total, mut errors, mut max_n, mut max_p) = (0, 0, 0, 0);
    let mut failed = Vec::new();
    for line in manifest.lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        let id = fields[0];
        let n: usize = fields[1].parse().expect("n");
        let p: usize = fields[2].parse().expect("p");
        let r_info: i32 = fields[3].parse().expect("r_info");
        let np = n.min(p);
        let file = |kind: &str, count: usize| {
            read_f64(&dir.join("m").join(format!("{id}.{kind}.f64")), count)
        };
        let a = file("A", n * p);
        let result = svd(MatRef::new(n, p, &a).expect("n by p"), np, np);
        let mut d = Diff::default();
        let (info, counts) = match (&result, r_info) {
            (Ok(s), 0) => {
                let r_vt = file("R.vt", np * p);
                // R's v is t(vt): column k of v is row k of vt.
                let r_v: Vec<f64> = (0..np)
                    .flat_map(|k| (0..p).map(move |j| (k, j)))
                    .map(|(k, j)| r_vt[k + j * np])
                    .collect();
                let counts = [
                    diff("d", &s.d, &file("R.d", np), &mut d),
                    diff(
                        "u",
                        s.u.as_ref().expect("u").data(),
                        &file("R.u", n * np),
                        &mut d,
                    ),
                    diff("v", s.v.as_ref().expect("v").data(), &r_v, &mut d),
                ];
                (0, counts)
            }
            (Ok(_), code) => {
                d.count += 1;
                d.first = Some(format!("R stops with error code {code}, the port returns"));
                (0, [0; 3])
            }
            (Err(message), code) => {
                let expected = format!("error code {code} from Lapack routine 'dgesdd'");
                let info = message
                    .strip_prefix("error code ")
                    .and_then(|rest| rest.split(' ').next())
                    .and_then(|c| c.parse().ok())
                    .unwrap_or(-1);
                if code == 0 || *message != expected {
                    d.count += 1;
                    d.first = Some(format!(
                        "the port stops with \"{message}\", R with code {code}"
                    ));
                }
                (info, [0; 3])
            }
        };
        writeln!(
            table,
            "{id}\t{n}\t{p}\t{r_info}\t{info}\t{}\t{}\t{}\t{:.3e}",
            counts[0], counts[1], counts[2], d.worst
        )
        .expect("a string takes writes");
        if d.count > 0 {
            failed.push(format!(
                "{id} ({n} by {p}): {} values differ; first {}",
                d.count,
                d.first.unwrap_or_default()
            ));
        }
        total += 1;
        errors += usize::from(r_info != 0);
        max_n = max_n.max(n);
        max_p = max_p.max(p);
    }
    fs::write(dir.join("result_rust.tsv"), table).expect("result_rust.tsv");
    println!(
        "svd gate, Rust: {} of {total} matrices bit-identical to R's La.svd() (largest n {max_n}, \
         largest p {max_p}; R stops with an error code on {errors}, which count when the port \
         stops with the same message)",
        total - failed.len()
    );
    assert!(total > 0, "the manifest lists no matrix");
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The svd step of PR9h's perf probe from Rust: the median of three calls of
/// `svd(standardize_X(X), nu = 0)` on the dump `oracle/m3/perf-lambda-x.R <dir>` writes, which
/// `SUSIE_SVD_TIMING_DIR` names. `oracle/m3/perf-lambda-x.sh` runs it.
#[test]
#[ignore = "needs the perf dump; see oracle/m3/perf-lambda-x.sh"]
fn svd_step_timing() {
    let dir = std::env::var("SUSIE_SVD_TIMING_DIR").expect("SUSIE_SVD_TIMING_DIR is not set");
    let dir = Path::new(&dir);
    let dims = fs::read_to_string(dir.join("dims.txt")).expect("dims.txt");
    let dims: Vec<usize> = dims
        .split_whitespace()
        .map(|d| d.parse().expect("a size"))
        .collect();
    let (n, p) = (dims[0], dims[1]);
    let x = read_f64(&dir.join("Xs.f64"), n * p);
    let x = MatRef::new(n, p, &x).expect("n by p");
    let mut seconds: Vec<f64> = (0..3)
        .map(|_| {
            let start = std::time::Instant::now();
            let s = svd(x, 0, n.min(p)).expect("a decomposition");
            assert_eq!(s.d.len(), n.min(p));
            start.elapsed().as_secs_f64()
        })
        .collect();
    seconds.sort_by(f64::total_cmp);
    println!("rust_svd_seconds {:.4}", seconds[1]);
}
