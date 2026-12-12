//! `%*%`, `crossprod` and `tcrossprod` through R's dispatch and the reference-BLAS replicas,
//! against the x86_64 Linux oracle, and bit-identical across thread counts.
#![cfg(all(oracle_profile, not(kani)))]

use susie_core::rmath::blas;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::matprod::{Operand, Product, Route, Scanned, product};
use susie_core::rmath::profile::{FusedSite, Host as P, NanPropagation, OracleProfile};
use susie_test_harness::common::{
    self, Case, KernelNode, Node, Report, corpus_cases, fixture_cases,
};

fn operand(node: &Node) -> Operand<'_> {
    match node.dims() {
        [_] => Operand::Vector(node.f64s()),
        [n, p] => Operand::Matrix(MatRef::new(*n, *p, node.f64s()).unwrap()),
        s => panic!("unexpected shape {s:?}"),
    }
}

/// `o` with its scan done up front, as a fit holds its `X` or `XtX`.
fn scanned(o: Operand<'_>) -> Operand<'_> {
    match o {
        Operand::Matrix(m) => Operand::Scanned(Scanned::new(m)),
        o => o,
    }
}

/// `(field, product, x, y)`; `y = None` is the symmetric one-argument form.
const PRODUCTS: &[(&str, Product, &str, Option<&str>)] = &[
    ("Xb", Product::MatProd, "X", Some("b")),
    ("yX", Product::MatProd, "y", Some("X")),
    ("XZ", Product::MatProd, "X", Some("Z")),
    ("yy", Product::MatProd, "y", Some("y")),
    ("Xty", Product::CrossProd, "X", Some("y")),
    ("ytX", Product::CrossProd, "y", Some("X")),
    ("XtYq", Product::CrossProd, "X", Some("Yq")),
    ("XtX2", Product::CrossProd, "X", Some("X")),
    ("XWt", Product::TCrossProd, "X", Some("W")),
    ("ycross", Product::CrossProd, "y", None),
    ("XtX", Product::CrossProd, "X", None),
    ("XXt", Product::TCrossProd, "X", None),
];

fn check(cases: &[Case], threads: &[usize], what: &str) {
    let mut r = Report::default();
    let mut routes = std::collections::BTreeMap::<String, usize>::new();
    let mut checked = std::collections::BTreeMap::<&str, usize>::new();
    for c in cases {
        for &(field, op, x, y) in PRODUCTS {
            let Some(want) = c.output.get(field) else {
                continue;
            };
            if want.is_null() {
                continue;
            }
            let x = operand(c.inputs.req(x));
            let y = y.map(|y| operand(c.inputs.req(y)));
            let first = product::<P>(op, x, y, threads[0]).expect("conformable, as in R");
            *routes
                .entry(format!("{field} {:?}", first.route))
                .or_default() += 1;
            // Finite inputs whose neighbours cannot overflow must reach the BLAS replicas, not
            // R's NaN loops, or a dispatch bug could hide behind equal values.
            let finite = c.case_id.ends_with("-mixed") || c.case_id.ends_with("-zeros");
            if finite && matches!(first.route, Route::Simple | Route::Zero) {
                r.fail(format!(
                    "{} {field}: took {:?} on finite inputs",
                    c.case_id, first.route
                ));
            }
            *checked.entry(field).or_default() += 1;
            let label = format!("{field} ({:?}, {} threads)", first.route, threads[0]);
            r.f64s(&c.case_id, &label, first.z.data(), want.f64s());
            let shape = [first.z.nrow(), first.z.ncol()];
            if want.dims() != shape {
                r.fail(format!(
                    "{} {field}: shape {shape:?}, oracle {:?}",
                    c.case_id,
                    want.dims()
                ));
            }
            let held = product::<P>(op, scanned(x), y.map(scanned), threads[0]).unwrap();
            if held.route != first.route {
                r.fail(format!(
                    "{} {field}: scanned took {:?}, plain {:?}",
                    c.case_id, held.route, first.route
                ));
            }
            r.f64s(
                &c.case_id,
                &format!("{field} scanned"),
                held.z.data(),
                first.z.data(),
            );
            for &t in &threads[1..] {
                let again = product::<P>(op, x, y, t).unwrap();
                r.f64s(
                    &c.case_id,
                    &format!("{field} on {t} threads"),
                    again.z.data(),
                    first.z.data(),
                );
            }
        }
    }
    println!("{what}: routes taken {routes:?}");
    for &(field, ..) in PRODUCTS {
        if checked.get(field).copied().unwrap_or(0) == 0 {
            r.fail(format!("{what}: no case checked {field}"));
        }
    }
    r.finish(what);
}

/// The oracle's profile with every BLAS and `simple_*` update fused, as arm64 builds compile them.
struct FusedBlas;
impl OracleProfile for FusedBlas {
    type LongDouble = <P as OracleProfile>::LongDouble;
    const FUSED_SITES: &'static [FusedSite] = &[FusedSite::RefBlasUpdate, FusedSite::SimpleMatprod];
    const NAN_PROPAGATION: NanPropagation = <P as OracleProfile>::NAN_PROPAGATION;
}

/// The control for the oracle tests: fused updates must miss the oracle, or the fixtures could
/// not tell an unfused build from a fused one.
#[test]
fn blas_fixtures_separate_unfused_from_fused() {
    let (mut missed, mut total) = (0usize, 0usize);
    for c in &fixture_cases("blas") {
        for &(field, op, x, y) in PRODUCTS {
            let Some(want_node) = c.output.get(field) else {
                continue;
            };
            if want_node.is_null() {
                continue;
            }
            let x = operand(c.inputs.req(x));
            let y = y.map(|y| operand(c.inputs.req(y)));
            let got = product::<FusedBlas>(op, x, y, 1).unwrap();
            let want = want_node.f64s();
            total += want.len();
            missed += got
                .z
                .data()
                .iter()
                .zip(want)
                .filter(|(g, w)| !common::same_f64(**g, **w))
                .count();
        }
    }
    println!("fused updates miss the oracle on {missed} of {total} values");
    assert!(
        missed > 0,
        "fused and unfused products agree on every fixture"
    );
}

/// A deterministic stand-in for random draws, so this test needs no oracle and no dependency.
fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 10f64.powi((*seed % 13) as i32 - 6)
}

/// The register-blocked, threaded `dgemv_n` equals the reference column sweep bit for bit at
/// every row count around the block size and every thread count.
#[test]
fn blas_blocked_dgemv_n_equals_reference_loop() {
    let mut seed = 7;
    for m in 0..=40 {
        for n in (0..=3 * blas::DGEMV_N_COL_BLOCK + 1).chain([64]) {
            let a: Vec<f64> = (0..m * n).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let a = MatRef::new(m, n, &a).unwrap();
            let mut want = vec![f64::NAN; m];
            blas::dgemv_n_reference::<P>(a, &x, &mut want);
            for threads in 1..=5 {
                let mut got = vec![f64::NAN; m];
                blas::dgemv_n::<P>(a, &x, &mut got, threads);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits());
                assert!(same, "m={m} n={n} threads={threads}");
            }
        }
    }
}

/// The column-blocked, threaded `dgemv_t` equals one dot product per column bit for bit at
/// every column count around the block size and every thread count.
#[test]
fn blas_blocked_dgemv_t_equals_reference_loop() {
    let mut seed = 11;
    for m in (0..=20).chain([100]) {
        for n in (0..=3 * blas::DGEMV_T_COL_BLOCK + 1).chain([64]) {
            let a: Vec<f64> = (0..m * n).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f64> = (0..m).map(|_| lcg(&mut seed)).collect();
            let a = MatRef::new(m, n, &a).unwrap();
            let mut want = vec![f64::NAN; n];
            blas::dgemv_t_reference::<P>(a, &x, &mut want);
            for threads in 1..=5 {
                let mut got = vec![f64::NAN; n];
                blas::dgemv_t::<P>(a, &x, &mut got, threads);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits());
                assert!(same, "m={m} n={n} threads={threads}");
            }
        }
    }
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "compares with the Linux oracle's committed fixtures"
)]
fn blas_products_match_oracle_fixtures() {
    check(
        &fixture_cases("blas"),
        &[1, 4, 8],
        "products, committed fixtures",
    );
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn blas_products_match_oracle_corpus() {
    check(
        &corpus_cases("blas"),
        &[1, 4, 8],
        "products, generated corpus",
    );
}
