//! Every threaded or blocked kernel equals its one-thread reference for arbitrary shapes,
//! arbitrary f64 bit patterns (NaN, Inf, signed zero, subnormal) and 1 to 8 threads: bit for bit
//! wherever the reference is not NaN, and NaN wherever it is. The BLAS replicas leave the NaN
//! payload to the compiler (`rmath::blas`), because R never passes them a NaN.
#![no_main]

use libfuzzer_sys::fuzz_target;
use susie_core::rmath::blas;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::matprod::{Operand, Product, product};
use susie_core::rmath::profile::{FusedSite, OracleProfile};

/// The BLAS replicas never touch the `long double` type, so this runs on any host.
struct Unfused;
impl OracleProfile for Unfused {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[];
    const NAN_PROPAGATION: susie_core::rmath::profile::NanPropagation = susie_core::rmath::profile::NanPropagation::FirstOperand;
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let (m, n, k) = (
        data[0] as usize % 40,
        data[1] as usize % 40,
        data[2] as usize % 6 + 1,
    );
    let threads = data[3] as usize % 8 + 1;
    let mut words = data[4..]
        .chunks(8)
        .map(|c| {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            f64::from_bits(u64::from_le_bytes(b))
        })
        .cycle();
    let mut take = |len: usize| -> Vec<f64> {
        if data.len() < 12 {
            vec![0.0; len]
        } else {
            (0..len).map(|_| words.next().unwrap()).collect()
        }
    };
    let a = take(m * n);
    let b = take(n * k);
    let c = take(m * k);
    let x = take(n);
    let z = take(m);
    let am = MatRef::new(m, n, &a).unwrap();
    let bm = MatRef::new(n, k, &b).unwrap();
    let cm = MatRef::new(m, k, &c).unwrap();

    let mut want = vec![0.0; m];
    let mut got = vec![0.0; m];
    blas::dgemv_n_reference::<Unfused>(am, &x, &mut want);
    blas::dgemv_n::<Unfused>(am, &x, &mut got, threads);
    assert!(same(&got, &want), "dgemv_n blocked on {threads} threads");

    let mut t1 = vec![0.0; n];
    let mut tt = vec![0.0; n];
    blas::dgemv_t_reference::<Unfused>(am, &z, &mut t1);
    blas::dgemv_t::<Unfused>(am, &z, &mut tt, threads);
    assert!(same(&tt, &t1), "dgemv_t blocked on {threads} threads");

    let pairs: [(&str, Box<dyn Fn(usize) -> Vec<f64>>); 5] = [
        (
            "dgemm_nn",
            Box::new(|t| blas::dgemm_nn::<Unfused>(am, bm, t).into_vec()),
        ),
        (
            "dgemm_tn",
            Box::new(|t| blas::dgemm_tn::<Unfused>(am, cm, t).into_vec()),
        ),
        (
            "dgemm_nt",
            Box::new(|t| blas::dgemm_nt::<Unfused>(cm, bm, t).into_vec()),
        ),
        (
            "dsyrk_ut",
            Box::new(|t| blas::dsyrk_ut::<Unfused>(am, t).into_vec()),
        ),
        (
            "dsyrk_un",
            Box::new(|t| blas::dsyrk_un::<Unfused>(am, t).into_vec()),
        ),
    ];
    for (name, f) in &pairs {
        assert!(same(&f(threads), &f(1)), "{name} on {threads} threads");
    }

    for op in [Product::MatProd, Product::CrossProd, Product::TCrossProd] {
        let x = Operand::Matrix(am);
        let y = match op {
            Product::MatProd => Operand::Matrix(bm),
            Product::CrossProd => Operand::Matrix(cm),
            Product::TCrossProd => Operand::Matrix(am),
        };
        let one = product::<Unfused>(op, x, Some(y), 1).unwrap();
        let many = product::<Unfused>(op, x, Some(y), threads).unwrap();
        assert!(
            one.route == many.route && same(one.z.data(), many.z.data()),
            "{op:?} on {threads} threads"
        );
    }
});
