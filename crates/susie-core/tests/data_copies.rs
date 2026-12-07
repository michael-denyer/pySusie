//! The constructors' memory: a counting allocator measures the peak bytes allocated during each
//! call. The sufficient-statistics paths may hold one p by p working copy of `XtX` and no second,
//! where R holds several; the individual path copies `X` only to add the null
//! column.
#![cfg(all(oracle_profile, not(kani)))]
// A global allocator is `unsafe impl GlobalAlloc`; it only forwards to `System` and counts.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use susie_core::data::{
    CommonOptions, IndividualOptions, Matrix, RNum, RssInput, RssOptions, SsOptions, Vector,
    individual_data_constructor, sufficient_stats_constructor, summary_stats_constructor,
};
use susie_core::rmath::profile::Host as P;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to `System` with the caller's arguments; only counters change.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc` holds for `System.alloc`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(now, Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above, so from `System`, with this layout.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most bytes allocated at once during `f`, above what was allocated before it.
fn peak_extra<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let base = CURRENT.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let out = f();
    (PEAK.load(Ordering::SeqCst) - base, out)
}

/// A p by p correlation-like matrix, symmetric unless `asym`. The asymmetry is large enough to
/// survive `susie_rss`'s scaling by `n - 1`.
fn corr(p: usize, asym: bool) -> Vec<f64> {
    let mut r = vec![0.0; p * p];
    for j in 0..p {
        for i in 0..p {
            let d = i.abs_diff(j) as f64;
            r[i + j * p] = 0.9f64.powf(d);
        }
    }
    if asym {
        r[1] *= 1.0 + 1e-6;
    }
    r
}

// One test, so no other test allocates while it measures.
#[test]
fn data_constructors_keep_one_working_copy() {
    let p = 400;
    let copy = ((p + 1) * (p + 1) * 8) as f64;
    let z: Vec<f64> = (0..p).map(|j| ((j % 17) as f64 - 8.0) / 3.0).collect();
    let mut report = Vec::new();
    let mut check = |what: &str, peak: usize, budget: f64| {
        report.push(format!(
            "{what}: peak {peak} bytes, {:.2} copies",
            peak as f64 / copy
        ));
        assert!(
            (peak as f64) < budget * copy,
            "{what}: peak {peak} bytes is {:.2} working copies",
            peak as f64 / copy
        );
    };

    let asym = corr(p, true);
    let nw = SsOptions {
        common: CommonOptions {
            null_weight: 0.1,
            ..CommonOptions::susie_ss()
        },
        ..SsOptions::default()
    };
    let (peak, built) = peak_extra(|| {
        let m = Matrix::new(p, p, asym.as_slice(), None).unwrap();
        sufficient_stats_constructor::<P>(
            m,
            Vector::new(z.as_slice()),
            100.0,
            RNum::Int(500).into(),
            &nw,
            &mut Vec::new(),
        )
    });
    assert!(built.is_ok());
    drop(built);
    check(
        "susie_ss, asymmetric XtX, null weight, standardize",
        peak,
        1.2,
    );

    let sym = corr(p, false);
    let n = Some(RNum::Dbl(5000.0));
    for (what, n, null_weight, r) in [
        ("susie_rss, z and n, null weight", n, 0.1, &sym),
        ("susie_rss, z without n, null weight", None, 0.1, &sym),
        ("susie_rss, z and n", n, 0.0, &sym),
        (
            "susie_rss, z and n, asymmetric R, null weight",
            n,
            0.1,
            &asym,
        ),
        ("susie_rss, z and n, asymmetric R", n, 0.0, &asym),
    ] {
        let opts = RssOptions {
            common: CommonOptions {
                null_weight,
                max_iter: Some(50.0),
                ..CommonOptions::susie_rss()
            },
            ..RssOptions::default()
        };
        let mut log = Vec::new();
        let (peak, built) = peak_extra(|| {
            let input = RssInput {
                z: Some(Vector::new(z.as_slice()).into()),
                r: Some(Matrix::new(p, p, r.as_slice(), None).unwrap().into()),
                n: n.map(Into::into),
                ..RssInput::default()
            };
            summary_stats_constructor::<P>(input, &opts, &mut log)
        });
        assert!(built.is_ok(), "{what}");
        drop(built);
        let symmetrized = log.iter().any(|m| m.text.contains("XtX is not symmetric"));
        assert_eq!(symmetrized, std::ptr::eq(r, &asym), "{what}: {log:?}");
        check(what, peak, 1.2);
    }

    let shat: Vec<f64> = (0..p).map(|j| 0.05 + (j % 5) as f64 * 0.01).collect();
    let opts = RssOptions {
        common: CommonOptions {
            null_weight: 0.1,
            max_iter: Some(50.0),
            ..CommonOptions::susie_rss()
        },
        ..RssOptions::default()
    };
    let (peak, built) = peak_extra(|| {
        let input = RssInput {
            bhat: Some(Vector::new(z.as_slice()).into()),
            shat: Some(Vector::new(shat.as_slice()).into()),
            r: Some(Matrix::new(p, p, sym.as_slice(), None).unwrap().into()),
            n: Some(RNum::Dbl(5000.0).into()),
            var_y: Some(2.0),
            ..RssInput::default()
        };
        summary_stats_constructor::<P>(input, &opts, &mut Vec::new())
    });
    assert!(built.is_ok());
    drop(built);
    check("susie_rss, bhat, shat and var_y, null weight", peak, 1.2);

    // X is n by p_x; the budget is in units of one copy of X.
    let (n, px) = (2000, 200);
    let x: Vec<f64> = (0..n * px)
        .map(|k| ((k * 7919) % 1000) as f64 / 250.0)
        .collect();
    let y: Vec<f64> = (0..n).map(|i| (i % 13) as f64).collect();
    let x_copy = (n * (px + 1) * 8) as f64;
    for (what, null_weight, budget) in [
        ("susie, no null weight (X borrowed)", 0.0, 0.25),
        ("susie, null weight (X copied once)", 0.1, 1.25),
    ] {
        let mut opts = IndividualOptions::default();
        opts.common.null_weight = null_weight;
        let (peak, built) = peak_extra(|| {
            let xm = Matrix::new(n, px, x.as_slice(), None).unwrap();
            individual_data_constructor::<P>(xm, Vector::new(y.as_slice()), &opts, &mut Vec::new())
        });
        let built = built.unwrap();
        assert_eq!(built.data.x.is_borrowed(), null_weight == 0.0, "{what}");
        drop(built);
        report.push(format!(
            "{what}: peak {peak} bytes, {:.2} copies of X",
            peak as f64 / x_copy
        ));
        assert!((peak as f64) < budget * x_copy, "{what}: peak {peak} bytes");
    }
    println!("{}", report.join("\n"));
}
