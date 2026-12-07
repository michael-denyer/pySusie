//! The PR8 eigen gate from Rust: `eigen_symmetric` against the dumps of R's
//! `eigen(symmetric = TRUE)` that `oracle/probes/eigen-gate/gen.R` writes.
//!
//! `SUSIE_EIGEN_GATE_DIR` names the dump directory (`manifest.tsv` and `m/`). The test is ignored
//! by default because the dumps are generated, not committed; `oracle/probes/eigen-gate/run-gate.sh`
//! runs it.

use std::fs;
use std::path::Path;

use susie_core::rmath::lapack::eigen_symmetric;
use susie_core::rmath::mat::MatRef;

fn read_f64(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn mismatches(ours: &[f64], theirs: &[f64]) -> usize {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

#[test]
#[ignore = "needs the generated dumps; see oracle/probes/eigen-gate/run-gate.sh"]
fn eigen_gate_dumps_match_bit_for_bit() {
    let dir = std::env::var("SUSIE_EIGEN_GATE_DIR").expect("SUSIE_EIGEN_GATE_DIR is not set");
    let dir = Path::new(&dir);
    let manifest = fs::read_to_string(dir.join("manifest.tsv")).expect("manifest.tsv");
    let mut total = 0;
    let mut failed = Vec::new();
    let mut largest = 0;
    for line in manifest.lines().skip(1) {
        let mut fields = line.split('\t');
        let id = fields.next().expect("an id");
        let n: usize = fields
            .next()
            .expect("an order")
            .parse()
            .expect("an integer");
        let file = |kind: &str| read_f64(&dir.join("m").join(format!("{id}.{kind}.f64")));
        let a = file("A");
        let eigen = eigen_symmetric(MatRef::new(n, n, &a).expect("n by n")).expect(id);
        let bad = mismatches(&eigen.values, &file("R.values"))
            + mismatches(eigen.vectors.data(), &file("R.vectors"));
        if bad > 0 {
            failed.push(format!("{id} (n = {n}): {bad} values differ"));
        }
        total += 1;
        largest = largest.max(n);
    }
    println!(
        "eigen gate, Rust: {} of {total} matrices bit-identical to R's eigen() (largest n {largest})",
        total - failed.len()
    );
    assert!(total > 0, "the manifest lists no matrix");
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
