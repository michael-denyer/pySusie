//! Original work: Kani verification harnesses for rmath/linpack.rs.

// The harnesses in `proofs` check that R's least-squares QR in this file never panics, indexes
// out of bounds or wraps a `usize` on any small shape, empty and rank-deficient ones included,
// and that it returns the lengths, rank and pivot its callers read. Those harnesses stub the
// BLAS, so they say nothing of values. Separate harnesses check values: on a few fixed inputs
// the real code returns the bits R returns there, `dqrls` gives each response its own solve,
// `lm_fit` passes on the caller's `tol`, and `QrJob::from_code` reads each digit of `job`.
//
// Source read at 54f560b6, which added the column guard to `dqrls` (:296) and
// `lm_fit` (:352-354): `dqrdc2` (linpack.rs:19-115), `QrJob::from_code` (:129-137), `dqrsl`
// (:152-272), `dqrls` (:293-339), `lm_fit` (:344-375) and `pivoted` (:378-380), each called
// through this module. The shipped callers are `stats/univariate.rs:181` and `:305`, which
// fit `n` by 2 designs with one response, and `:387`, which fits the covariates `Z` of any shape
// with `check = TRUE`. They read `residuals` (:183, :257, :389), `coefficients[1]` (:184),
// `coefficients[..rank]` (:283), `qr[i + j * n]` for `i, j < rank` (:275), and `rank` in
// `n - rank` (:256), which only `rank <= n` keeps from wrapping. Python reaches `:181` and
// `:305` through `susie(compute_univariate_zscore=True)` (fit/finalize.rs:450, `calc_z`); only
// Rust tests set `Z`.
//
// Bounds and caller constraints, each an assumption of the model:
// - Shapes are constants, looped over. Symbolic extents passed 5 GB in symex on the `blas.rs`
//   harness, and a `dqrls` harness whose rank came from the real `dqrdc2` held 4.3 GB in symex
//   for 10 minutes on shapes up to 2 by 2 without reaching the solver. `dqrdc2` runs on every
//   `n, p <= 3`. `dqrls` runs at every rank `0..=min(n, p)` on every `n, p <= 2` with 0, 1 or 2
//   responses. `dqrsl` runs on every `n <= 3` and rank `k <= n` with all 32 job codes of 0/1
//   digits, split at 3 rows to keep each run small. `lm_fit` runs on every `n` and `p` in
//   `usize`, with `x` and `y` of at most 4 entries each.
// - The value harnesses run the real code and the real BLAS on constant inputs: `dqrdc2` on the
//   intercept design `[1, 1; 1, 3]` and on `[0, 3; 0, 4]`, whose zero first column moves right;
//   `dqrsl` as `dqrls` calls it on R's factorizations of `[1, 1; 1, 3]` with `y = (-3, 2)` and of
//   `[1, -2; 1, 3; 1, 1]` with `y = (1, 3, 2)`, on `r = [2, 5; 0, 0]` with `qraux` 0 and
//   `y = (1, 3)`, and with every output at rank 0 on 0, 1 and 2 rows. Each expected value from
//   `dqrdc2`, the factorizations, and the `dqrsl` outputs on them and on the zero diagonal is
//   one R 4.5.2 printed with `sprintf("%a", ...)` from `qr`, `.lm.fit` and
//   `.Fortran(.F_dqrcf, ...)`. The zero-diagonal `rsd` and the rank-0 outputs are copies and
//   zeros that the Fortran makes without arithmetic. R ran on macOS arm64, whose BLAS updates and
//   norm downdate fuse, while Kani runs the x86_64 Linux arithmetic (`Binary64`, matching
//   `Host` on x86_64 Linux). A scratch binary64 transliteration of the Fortran gives these inputs the
//   same bits fused and unfused, and its fused run and the port run natively on macOS both print
//   R's bits. The Linux oracle itself was not run on them.
// - The routing harness runs `dqrls` on `[1, 1; 1, 3]` with the responses `(1, 2)` and `(3, 4)`
//   at ranks 1 and 2.
// - `QrJob::from_code` runs on every `u32`. The tolerance harness gives `lm_fit` a 1 by 1
//   design and any finite `tol`.
// - `tol` is 1e-7, `LM_TOL` (univariate.rs:27), the only value any caller passes. The `dqrls`
//   harness instead passes as `tol` the rank its `dqrdc2` stub returns; `dqrls` hands `tol` only
//   to `dqrdc2` (:298). A stub that read the rank from a `static` instead made Kani report a
//   `__rust_dealloc` of an invalid pointer at n = p = 1, no response and rank 1, which neither a
//   constant rank nor the rank through `tol` shows, and which a native run does not reproduce.
// - `dqrdc2`, `dqrls` and `dqrsl` get finite entries, as `lm_fit` lets through
//   (linpack.rs:368-373). `lm_fit` gets any `f64`.
// - `dqrdc2` gets the zero `qraux` and the identity `jpvt` that `dqrls` passes (:295-297).
// - `dqrsl` gets buffers of exactly the lengths it may touch: `x` n by k, `qraux` and `b` of k,
//   and `y` and the other outputs of n, asked for or not. An output not asked for must come
//   back unchanged. A separate harness calls it as `dqrls` does (:304-321), with job 1110 and
//   empty `qy` and `xb`, on up to 2 rows, the range the `dqrls` harness covers. Empty slices
//   under a symbolic job made symbolic pointers that held 5.7 GB in symex within two minutes.
//   The longer `x`, `qraux` and `b` that `dqrls` passes only add room, as no index in `dqrsl`
//   depends on a slice's length.
//
// Stubs:
// - The reference BLAS, refblas.rs:39-45 `ddot`, :49-57 `daxpy`, :60-67 `dscal` and :82-133
//   `dnrm2`, is replaced by routines that assert the condition under which the real one stays in
//   bounds (`(n - 1) * inc` inside the slice, and `daxpy`'s equal lengths at :50), then return or
//   write arbitrary finite values: `dnrm2` a non-negative one, and 0 for no elements as `ddot`
//   and `dnrm2` do. The real float chains would stay in the formula whole, because Kani's
//   `--nan-check` asserts on each operation. That the real routines stay in bounds when the
//   asserted condition holds is read from refblas.rs, not checked here.
// - The values left out are the non-finite ones the real routines can make from finite input,
//   such as a denormal column whose reciprocal norm overflows. Every comparison in this file
//   that a NaN or an infinity decides, a finite value decides the same way, so no branch is cut
//   off.
// - `ddot`'s stub never returns 0 for a non-empty sum. Its value reaches only `daxpy`'s
//   multiplier, which the `daxpy` stub ignores. A 0 over the stubbed diagonal at linpack.rs:92
//   would be a 0/0 that the real diagonal, 1 + x(l,l) / nrmxl >= 1 with nrmxl signed as x(l,l),
//   cannot make.
// - The `dqrls` harness replaces `dqrdc2` with a routine that asserts `dqrls` passes an n by p
//   `x` and p entries of `qraux` and `jpvt`, makes `qraux` arbitrary, leaves `x`, already
//   arbitrary, and `jpvt` alone, and returns the rank the harness chose. The `dqrdc2` harnesses
//   prove that the real rank lies in `0..=min(n, p)`, the range the `dqrls` harness walks, and
//   that the pivot is a permutation. It replaces `dqrsl` with a routine that asserts `dqrls`
//   calls it as the job-1110 `dqrsl` harness does, with buffers at least as long, makes the
//   outputs job 1110 asks for arbitrary, and returns an arbitrary `info` of at most `k`, which
//   `dqrls` ignores. With the real `dqrsl` that harness held 15.3 GB after 12 minutes and was
//   stopped.
// - The `lm_fit` harness replaces `dqrls` with a routine that asserts its operands conform (`x`
//   n by p, `y` n by ny) and returns `ny` in `rank`, and `std::fmt::format` with one that returns
//   an empty string, so no error message is formatted from symbolic integers. It therefore
//   proves `lm_fit`'s own checks, not the real `dqrls` on what they let through. With `n = 0`
//   they let through any `p` up to `i32::MAX`, and the real `dqrls` then allocates `p` entries
//   in `qraux`, `pivot` and `dqrdc2`'s two work vectors (linpack.rs:295-297, :28-29). A larger
//   `p`, which no R matrix has, `lm_fit` refuses (:352-354), and the stub asserts it never
//   arrives. The shipped callers pass `p = 2` or the columns of `Z`.
// - The tolerance harness replaces `dqrls` with a routine that returns the `tol` it was handed
//   as the only entry of `qraux`.
// - The value harnesses stub nothing. A real `lm_fit` on `[1, 1; 1, 3]` with two responses
//   reached 770,000 symex steps and its cbmc held 26.9 GB when it was stopped. With `dqrdc2`
//   replaced by R's recorded output, that harness and one on the 3 by 2 design each peaked at
//   12.2 GB in their largest process, which was not identified. `dqrsl` alone on the 2 by 2
//   factorization peaks at 1.9 GB, so `dqrls`'s values are checked in two parts: `dqrsl` on R's
//   factorization, and the routing harness. The 2 by 2 `dqrdc2` harness hands the solver 3.2
//   million variables.
// - The routing harness replaces `dqrdc2` with the `dqrls` harness's stub and `dqrsl` with one
//   that asserts `dqrls` calls it as the job-1110 `dqrsl` harness does and writes outputs that
//   only `y` decides: `-y` in `qty`, `y` reversed in `rsd` and `-y` reversed in the first `k`
//   entries of `b`. It shows where `dqrls` puts each response's solve, not what the solve is.
//
// Unchecked: shapes past these bounds; the panic `dqrls` raises for `p > i32::MAX` (:296),
// which only a direct call can reach; `tol` other than 1e-7 inside `dqrdc2`; non-finite entries reaching
// `dqrdc2`, `dqrls` or `dqrsl` directly; the BLAS bodies, except on the fixed inputs; the values
// on every other input; the real `dqrdc2` on the 3 by 2 design; `dqrls` and `lm_fit` end to end
// with the real `dqrdc2` and `dqrsl`; the Linux oracle's own bits for the fixed inputs; and the
// fused BLAS updates and downdate (refblas.rs:21, linpack.rs:97), because the Kani harnesses
// run under `Binary64` (`OracleProfile` with no fused sites).

use super::super::profile::{Binary64, OracleProfile};
use super::*;

/// An arbitrary finite `f64`.
fn finite() -> f64 {
    let v: f64 = kani::any();
    kani::assume(v.is_finite());
    v
}

// Written out rather than looped: one unwind bound covers every loop, and a loop of 9 would
// raise it to 10.
fn finite3() -> [f64; 3] {
    [finite(), finite(), finite()]
}

fn finite4() -> [f64; 4] {
    [finite(), finite(), finite(), finite()]
}

fn finite9() -> [f64; 9] {
    [
        finite(),
        finite(),
        finite(),
        finite(),
        finite(),
        finite(),
        finite(),
        finite(),
        finite(),
    ]
}

/// Whether two slices hold the same bits.
fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits())
}

/// Whether `n` elements `inc` apart, from the first, lie inside a slice of `len`.
fn strided_fits(n: usize, inc: usize, len: usize) -> bool {
    n == 0 || (n - 1) * inc < len
}

fn ddot_any<P: OracleProfile>(n: usize, dx: &[f64], incx: usize, dy: &[f64], incy: usize) -> f64 {
    assert!(strided_fits(n, incx, dx.len()) && strided_fits(n, incy, dy.len()));
    if n == 0 {
        return 0.0;
    }
    let v = finite();
    kani::assume(v != 0.0);
    v
}

fn daxpy_any<P: OracleProfile>(_da: f64, dx: &[f64], dy: &mut [f64]) {
    assert!(dx.len() == dy.len());
    for v in dy.iter_mut() {
        *v = finite();
    }
}

fn dscal_any(n: usize, _da: f64, dx: &mut [f64], incx: usize) {
    assert!(strided_fits(n, incx, dx.len()));
    for i in 0..n {
        dx[i * incx] = finite();
    }
}

fn dnrm2_any<P: OracleProfile>(n: usize, x: &[f64], incx: usize) -> f64 {
    assert!(strided_fits(n, incx, x.len()));
    if n == 0 {
        return 0.0;
    }
    let v = finite();
    kani::assume(v >= 0.0);
    v
}

fn dqrls_conformable<P: OracleProfile>(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    ny: usize,
    _tol: f64,
) -> Dqrls {
    assert!(n.checked_mul(p) == Some(x.len()), "dqrls gets an n by p x");
    assert!(
        i32::try_from(p).is_ok(),
        "dqrls gets a p that R's integer holds"
    );
    assert!(
        n.checked_mul(ny) == Some(y.len()),
        "dqrls gets n by ny responses"
    );
    Dqrls {
        qr: Vec::new(),
        coefficients: Vec::new(),
        residuals: Vec::new(),
        effects: Vec::new(),
        rank: ny,
        pivot: Vec::new(),
        qraux: Vec::new(),
    }
}

fn no_message(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

/// `dqrdc2` on one constant shape, with finite entries, the callers' `tol`, and the zero
/// `qraux` and identity `jpvt` that `dqrls` passes. The rank is at most `min(n, p)`, and
/// `jpvt` stays a permutation of `1..=p` that moves a column only when the rank falls short
/// of `p`. Returns the rank and whether a column moved.
fn checked_dqrdc2(n: usize, p: usize) -> (usize, bool) {
    let mut x = finite9();
    let (mut qraux, mut jpvt) = ([0.0; 3], [1, 2, 3]);
    let rank = dqrdc2::<Binary64>(&mut x[..n * p], n, p, 1e-7, &mut qraux[..p], &mut jpvt[..p]);
    let jpvt = &jpvt[..p];
    assert!(rank <= n.min(p));
    for column in 1..=p as i32 {
        assert!(jpvt.iter().filter(|&&c| c == column).count() == 1);
    }
    let moved = pivoted(jpvt);
    assert!(!moved || rank < p);
    (rank, moved)
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(crate::rmath::refblas::ddot, ddot_any)]
#[kani::stub(crate::rmath::refblas::daxpy, daxpy_any)]
#[kani::stub(crate::rmath::refblas::dscal, dscal_any)]
#[kani::stub(crate::rmath::refblas::dnrm2, dnrm2_any)]
fn dqrdc2_ranks_and_pivots_every_shape_to_2_by_2() {
    for n in 0..=2 {
        for p in 0..=2 {
            let (rank, moved) = checked_dqrdc2(n, p);
            kani::cover!(n > 0 && p > 0 && rank == 0, "every column negligible");
            kani::cover!(
                n == 2 && p == 2 && rank == 1 && moved,
                "first column moved right"
            );
            kani::cover!(p > n && n > 0 && rank == n, "wide at full row rank");
            kani::cover!(n == 2 && p == 2 && rank == 2, "square at full rank");
        }
    }
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(crate::rmath::refblas::ddot, ddot_any)]
#[kani::stub(crate::rmath::refblas::daxpy, daxpy_any)]
#[kani::stub(crate::rmath::refblas::dscal, dscal_any)]
#[kani::stub(crate::rmath::refblas::dnrm2, dnrm2_any)]
fn dqrdc2_ranks_and_pivots_every_shape_with_a_side_of_3() {
    for n in 0..=3 {
        for p in 0..=3 {
            if n == 3 || p == 3 {
                let (rank, moved) = checked_dqrdc2(n, p);
                kani::cover!(n == 3 && p == 3 && rank == 3, "square at full rank");
                kani::cover!(n == 3 && p == 3 && rank == 1, "two of three negligible");
                kani::cover!(p == 3 && moved, "three columns, one moved right");
                kani::cover!(n == 2 && p == 3 && rank == 2, "wide at full row rank");
            }
        }
    }
}

/// Stands in for `dqrdc2` in the `dqrls` harness: `dqrls` must pass an `n` by `p` matrix and
/// `p` entries of `qraux` and `jpvt`. Leaves `x`, already arbitrary, and `jpvt` alone, makes
/// `qraux` arbitrary, and returns as the rank the `tol` the harness gave `dqrls`, which hands
/// it here untouched (linpack.rs:297) and reads it nowhere else.
fn dqrdc2_ranked<P: OracleProfile>(
    x: &mut [f64],
    n: usize,
    p: usize,
    tol: f64,
    qraux: &mut [f64],
    jpvt: &mut [i32],
) -> usize {
    assert!(x.len() == n * p && qraux.len() == p && jpvt.len() == p);
    for q in qraux.iter_mut() {
        *q = finite();
    }
    tol as usize
}

/// Stands in for `dqrsl` in the `dqrls` harness. It asserts that `dqrls` calls it as the
/// job-1110 `dqrsl` harness does: job 1110, rank `k <= n`, an `x` of at least `n` by `k`, at
/// least `k` of `qraux` and `b`, `y`, `qty` and `rsd` of `n`, and empty `qy` and `xb`. It
/// makes the outputs it was asked for arbitrary and returns an arbitrary `info` of at most
/// `k`.
fn dqrsl_1110<P: OracleProfile>(
    x: &mut [f64],
    n: usize,
    k: usize,
    qraux: &[f64],
    y: &[f64],
    job: QrJob,
    out: QrSolve<'_>,
) -> usize {
    assert!(job == QrJob::from_code(1110));
    assert!(k <= n && x.len() >= n * k && qraux.len() >= k && out.b.len() >= k);
    assert!(y.len() == n && out.qty.len() == n && out.rsd.len() == n);
    assert!(out.qy.is_empty() && out.xb.is_empty());
    for v in out.qty.iter_mut() {
        *v = finite();
    }
    for v in out.rsd.iter_mut() {
        *v = finite();
    }
    for v in out.b[..k].iter_mut() {
        *v = finite();
    }
    let info: usize = kani::any();
    kani::assume(info <= k);
    info
}

/// `dqrls` on one constant shape and rank with finite entries. The outputs have the lengths
/// the callers index, coefficients past the rank are 0, and a rank of 0 leaves the
/// responses as the residuals and the effects.
fn checked_dqrls(n: usize, p: usize, ny: usize, rank: usize) {
    let (x, y) = (finite9(), finite4());
    let y = &y[..n * ny];
    let fit = dqrls::<Binary64>(&x[..n * p], n, p, y, ny, rank as f64);
    assert!(fit.qr.len() == n * p && fit.qraux.len() == p && fit.pivot.len() == p);
    assert!(fit.coefficients.len() == p * ny && fit.rank == rank);
    assert!(fit.residuals.len() == n * ny && fit.effects.len() == n * ny);
    for r in 0..ny {
        for j in rank..p {
            assert!(fit.coefficients[r * p + j] == 0.0);
        }
    }
    if rank == 0 {
        for ((r, e), v) in fit.residuals.iter().zip(&fit.effects).zip(y) {
            assert!(r.to_bits() == v.to_bits() && e.to_bits() == v.to_bits());
        }
    }
    kani::cover!(rank == 0 && n > 0 && ny > 0, "rank 0 keeps the responses");
    kani::cover!(ny == 0 && rank > 0, "a rank but no response");
    kani::cover!(ny == 2 && rank == 2, "two responses at full rank");
    kani::cover!(p > n && rank == n && n > 0, "wide at full row rank");
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::dqrdc2, dqrdc2_ranked)]
#[kani::stub(super::dqrsl, dqrsl_1110)]
fn dqrls_solves_every_rank_of_every_shape_to_2_by_2_with_up_to_2_responses() {
    for n in 0..=2 {
        for p in 0..=2 {
            for ny in 0..=2 {
                for rank in 0..=n.min(p) {
                    checked_dqrls(n, p, ny, rank);
                }
            }
        }
    }
}

/// `dqrsl` on `n` rows at rank `k`, with an arbitrary job of 0/1 digits and finite entries,
/// stays inside the buffers it is given, leaves `x` and every output it was not asked for as
/// they were, returns an `info` of at most `k` only when `b` was asked for, and at rank 0
/// applies no transformation: `qy`, `qty` and `rsd` are `y` and `xb` is 0. Returns the job
/// and `info`.
fn checked_dqrsl(n: usize, k: usize) -> (QrJob, usize) {
    // One 0/1 draw per decimal digit of `job`.
    let digit = || kani::any::<bool>() as u32;
    let job =
        QrJob::from_code(10000 * digit() + 1000 * digit() + 100 * digit() + 10 * digit() + digit());
    let mut x = finite9();
    let (qraux, y) = (finite3(), finite3());
    let (mut qy, mut qty, mut b) = (finite3(), finite3(), finite3());
    let (mut rsd, mut xb) = (finite3(), finite3());
    let (x0, qy0, qty0, b0, rsd0, xb0) = (x, qy, qty, b, rsd, xb);
    let info = dqrsl::<Binary64>(
        &mut x[..n * k],
        n,
        k,
        &qraux[..k],
        &y[..n],
        job,
        QrSolve {
            qy: &mut qy[..n],
            qty: &mut qty[..n],
            b: &mut b[..k],
            rsd: &mut rsd[..n],
            xb: &mut xb[..n],
        },
    );
    assert!(info <= k && (info == 0 || job.b));
    for j in 0..k {
        assert!(same(&x[j * n..(j + 1) * n], &x0[j * n..(j + 1) * n]));
    }
    assert!(job.qy || same(&qy, &qy0));
    assert!(job.qty || same(&qty, &qty0));
    assert!(job.b || same(&b, &b0));
    assert!(job.rsd || same(&rsd, &rsd0));
    assert!(job.xb || same(&xb, &xb0));
    if k == 0 {
        for i in 0..n {
            assert!(!job.qy || qy[i].to_bits() == y[i].to_bits());
            assert!(!job.qty || qty[i].to_bits() == y[i].to_bits());
            assert!(!job.rsd || rsd[i].to_bits() == y[i].to_bits());
            assert!(!job.xb || xb[i] == 0.0);
        }
    }
    (job, info)
}

/// [`checked_dqrsl`] on every `n <= 2` and `k <= n`.
#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(crate::rmath::refblas::ddot, ddot_any)]
#[kani::stub(crate::rmath::refblas::daxpy, daxpy_any)]
fn dqrsl_stays_in_bounds_for_every_rank_and_job_up_to_2_rows() {
    for n in 0..=2 {
        for k in 0..=n {
            let (job, info) = checked_dqrsl(n, k);
            kani::cover!(
                n == 0 && job == QrJob::from_code(11111),
                "every output, no rows"
            );
            kani::cover!(k == 0 && n == 2 && job.rsd && job.xb, "rank 0 on two rows");
            kani::cover!(n == 1 && k == 1 && info == 1, "one row, zero diagonal");
            kani::cover!(k == 2 && info == 1, "back-substitution stops inside r");
        }
    }
}

/// `dqrsl` called as `dqrls` calls it (linpack.rs:303-320), on every `n <= 2` and
/// `0 < k <= n` with finite entries: job 1110 with empty `qy` and `xb` stays inside the
/// buffers and returns an `info` of at most `k`.
#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(crate::rmath::refblas::ddot, ddot_any)]
#[kani::stub(crate::rmath::refblas::daxpy, daxpy_any)]
fn dqrsl_answers_job_1110_with_empty_qy_and_xb_up_to_2_rows() {
    for n in 1..=2 {
        for k in 1..=n {
            let mut x = finite9();
            let (qraux, y) = (finite3(), finite3());
            let (mut qty, mut b, mut rsd) = (finite3(), finite3(), finite3());
            let info = dqrsl::<Binary64>(
                &mut x[..n * k],
                n,
                k,
                &qraux[..k],
                &y[..n],
                QrJob::from_code(1110),
                QrSolve {
                    qy: &mut [],
                    qty: &mut qty[..n],
                    b: &mut b[..k],
                    rsd: &mut rsd[..n],
                    xb: &mut [],
                },
            );
            assert!(info <= k);
            kani::cover!(n == 2 && k == 2 && info == 0, "full rank on two rows");
            kani::cover!(n == 2 && k == 1 && info == 1, "zero diagonal at rank 1");
        }
    }
}

/// [`checked_dqrsl`] on 3 rows at every rank.
#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(crate::rmath::refblas::ddot, ddot_any)]
#[kani::stub(crate::rmath::refblas::daxpy, daxpy_any)]
fn dqrsl_stays_in_bounds_for_every_rank_and_job_on_3_rows() {
    for k in 0..=3 {
        let (job, info) = checked_dqrsl(3, k);
        kani::cover!(k == 0 && job.rsd && job.xb, "rank 0");
        kani::cover!(k == 3 && info == 2, "back-substitution stops inside r");
        kani::cover!(
            k == 3 && job == QrJob::from_code(11111),
            "every output at full rank"
        );
    }
}

/// `QrJob::from_code` reads `job = abcde` as R's `dqrsl` documents it, on every `u32`: `qy`
/// when `a`, the code divided by 10000, is not 0; `qty` when any of `b`, `c`, `d` and `e` is
/// not 0; `b`, `rsd` and `xb` when `c`, `d` and `e` are not 0. Each digit is taken on its
/// own here, by place.
#[kani::proof]
#[kani::unwind(2)]
fn qrjob_reads_each_digit_of_every_job_code() {
    let job: u32 = kani::any();
    let digit = |place: u32| job / place % 10;
    let (b, c, d, e) = (digit(1000), digit(100), digit(10), digit(1));
    let want = QrJob {
        qy: job >= 10000,
        qty: b != 0 || c != 0 || d != 0 || e != 0,
        b: c != 0,
        rsd: d != 0,
        xb: e != 0,
    };
    assert!(QrJob::from_code(job) == want);
    kani::cover!(job == 1110, "the job dqrls asks for");
    kani::cover!(job > 99999, "more than five digits");
}

/// `dqrsl` at rank 0 on 0, 1 and 2 rows, asked for every output, transforms nothing:
/// `qy`, `qty` and `rsd` come back as `y` and `xb` as 0, and `info` is 0, as R's `dqrsl` does
/// when `ju = min(k, n - 1)` is 0 without `n = k = 1` (linpack.rs:171).
#[kani::proof]
#[kani::unwind(4)]
fn dqrsl_at_rank_0_returns_y_untransformed() {
    for n in 0..=2 {
        let y = &[1.0, 2.0][..n];
        let (mut qy, mut qty, mut rsd, mut xb) = ([9.0; 2], [9.0; 2], [9.0; 2], [9.0; 2]);
        let info = dqrsl::<Binary64>(
            &mut [],
            n,
            0,
            &[],
            y,
            QrJob::from_code(11111),
            QrSolve {
                qy: &mut qy[..n],
                qty: &mut qty[..n],
                b: &mut [],
                rsd: &mut rsd[..n],
                xb: &mut xb[..n],
            },
        );
        assert!(info == 0);
        assert!(same(&qy[..n], y) && same(&qty[..n], y) && same(&rsd[..n], y));
        assert!(same(&xb[..n], &[0.0, 0.0][..n]));
        kani::cover!(n == 2, "two rows at rank 0");
    }
}

/// `dqrsl` stops back-substituting at the first zero diagonal entry of `r` from the bottom,
/// as R's does. On `r = [2, 5; 0, 0]` with no Householder transformation (`qraux` 0) and
/// `y = (1, 3)`, job 1110 returns `info = 2` and leaves `b` as `Q**T y = y`: R 4.5.2's
/// `.Fortran(.F_dqrcf, ...)`, which calls `dqrsl` with job 100, prints `b = (1, 3)`,
/// `qty = (1, 3)` and `info = 2`. `rsd` is 0 in its first `k` entries, here all of them, as
/// the Fortran sets it and no transformation changes it.
#[kani::proof]
#[kani::unwind(3)]
fn dqrsl_stops_back_substitution_at_a_zero_diagonal() {
    let mut x = [2.0, 0.0, 5.0, 0.0];
    let (mut qty, mut b, mut rsd) = ([9.0; 2], [9.0; 2], [9.0; 2]);
    let info = dqrsl::<Binary64>(
        &mut x,
        2,
        2,
        &[0.0, 0.0],
        &[1.0, 3.0],
        QrJob::from_code(1110),
        QrSolve {
            qy: &mut [],
            qty: &mut qty,
            b: &mut b,
            rsd: &mut rsd,
            xb: &mut [],
        },
    );
    assert!(info == 2);
    assert!(same(&b, &[1.0, 3.0]) && same(&qty, &[1.0, 3.0]) && same(&rsd, &[0.0, 0.0]));
    kani::cover!(info == 2, "zero diagonal at the bottom of r");
}

/// The intercept design `[1, 1; 1, 3]`, column-major, the shape `univariate.rs:181` fits.
const X_2_BY_2: [f64; 4] = [1.0, 1.0, 1.0, 3.0];
/// R 4.5.2's `qr(X_2_BY_2)$qr`: R in the upper triangle, the Householder vector below it.
const QR_2_BY_2: [f64; 4] = [
    -1.4142135623730951,
    0.7071067811865475,
    -2.8284271247461903,
    1.4142135623730951,
];
/// R 4.5.2's `qr(X_2_BY_2)$qraux`.
const QRAUX_2_BY_2: [f64; 2] = [1.7071067811865475, 1.4142135623730954];
/// R 4.5.2's `.lm.fit(x, y)$qr` for the 3 by 2 intercept design `x = [1, -2; 1, 3; 1, 1]`,
/// which does not depend on `y`.
const QR_3_BY_2: [f64; 6] = [
    -1.7320508075688772,
    0.5773502691896258,
    0.5773502691896258,
    -1.154700538379252,
    -3.5590260840104366,
    0.36790994104854197,
];
/// R 4.5.2's `.lm.fit(x, y)$qraux` for the same `x`.
const QRAUX_3_BY_2: [f64; 2] = [1.5773502691896257, 1.9298614279975583];

/// `dqrdc2` with the real BLAS on [`X_2_BY_2`] returns R 4.5.2's `qr(x)` bits: `x` is `$qr`,
/// R in its upper triangle with the sign R gives its diagonal, `qraux` is `$qraux`, whose
/// second entry is the downdated norm of the last column, which no transformation replaces,
/// the rank is 2 and nothing moves.
#[kani::proof]
#[kani::unwind(5)]
fn dqrdc2_matches_r_on_an_intercept_design() {
    let mut x = X_2_BY_2;
    let (mut qraux, mut jpvt) = ([0.0; 2], [1, 2]);
    let rank = dqrdc2::<Binary64>(&mut x, 2, 2, 1e-7, &mut qraux, &mut jpvt);
    assert!(same(&x, &QR_2_BY_2));
    assert!(same(&qraux, &QRAUX_2_BY_2));
    assert!(rank == 2 && jpvt[0] == 1 && jpvt[1] == 2);
    kani::cover!(rank == 2, "full rank");
}

/// `dqrdc2` with the real BLAS on `[0, 3; 0, 4]` moves the zero first column to the right
/// edge and leaves it 0 there, as R 4.5.2's `qr(x)` does: `$qr` is `[-5, 0; 0.8, 0]`,
/// `$qraux` is `(1.6, 0)`, the rank is 1 and the pivot `(2, 1)`.
#[kani::proof]
#[kani::unwind(5)]
fn dqrdc2_matches_r_when_it_moves_a_zero_column() {
    let mut x = [0.0, 0.0, 3.0, 4.0];
    let (mut qraux, mut jpvt) = ([0.0; 2], [1, 2]);
    let rank = dqrdc2::<Binary64>(&mut x, 2, 2, 1e-7, &mut qraux, &mut jpvt);
    assert!(same(&x, &[-5.0, 0.8, 0.0, 0.0]));
    assert!(same(&qraux, &[1.6, 0.0]));
    assert!(rank == 1 && jpvt[0] == 2 && jpvt[1] == 1);
    kani::cover!(rank == 1, "the zero column moved right");
}

/// `dqrsl` called as `dqrls` calls it (job 1110, empty `qy` and `xb`) on R's factorization
/// of [`X_2_BY_2`], which `dqrdc2_matches_r_on_an_intercept_design` proves the real `dqrdc2`
/// writes, with `y = (-3, 2)`, returns R 4.5.2's `.lm.fit(X_2_BY_2, y)` bits: the effects in
/// `qty`, the coefficients in `b`, the slope second, zero residuals in `rsd`, and `x` back as
/// it was.
#[kani::proof]
#[kani::unwind(5)]
fn dqrsl_matches_r_on_the_2_by_2_factorization() {
    let mut x = QR_2_BY_2;
    let (mut qty, mut b, mut rsd) = ([9.0; 2], [9.0; 2], [9.0; 2]);
    let info = dqrsl::<Binary64>(
        &mut x,
        2,
        2,
        &QRAUX_2_BY_2,
        &[-3.0, 2.0],
        QrJob::from_code(1110),
        QrSolve {
            qy: &mut [],
            qty: &mut qty,
            b: &mut b,
            rsd: &mut rsd,
            xb: &mut [],
        },
    );
    assert!(same(&qty, &[0.707106781186547, 3.5355339059327373]));
    assert!(same(&b, &[-5.499999999999999, 2.4999999999999996]));
    assert!(same(&rsd, &[0.0, 0.0]) && same(&x, &QR_2_BY_2) && info == 0);
    kani::cover!(info == 0, "full rank on two rows");
}

/// `dqrsl` called as `dqrls` calls it on R's factorization of the 3 by 2 intercept design
/// `[1, -2; 1, 3; 1, 1]` ([`QR_3_BY_2`], [`QRAUX_3_BY_2`]), with `y = (1, 3, 2)`, returns R
/// 4.5.2's `.lm.fit(x, y)` bits: nonzero residuals in `rsd`, which `dqrsl` makes by
/// transforming the tail of `Q**T y` back, the effects in `qty` and the coefficients in `b`.
/// No harness checks that the real `dqrdc2` writes this factorization.
#[kani::proof]
#[kani::unwind(7)]
fn dqrsl_matches_r_on_the_3_by_2_factorization() {
    let mut x = QR_3_BY_2;
    let (mut qty, mut b, mut rsd) = ([9.0; 3], [9.0; 2], [9.0; 3]);
    let info = dqrsl::<Binary64>(
        &mut x,
        3,
        2,
        &QRAUX_3_BY_2,
        &[1.0, 3.0, 2.0],
        QrJob::from_code(1110),
        QrSolve {
            qy: &mut [],
            qty: &mut qty,
            b: &mut b,
            rsd: &mut rsd,
            xb: &mut [],
        },
    );
    let residuals = [
        0.0526315789473685,
        0.07894736842105275,
        -0.13157894736842124,
    ];
    assert!(same(&rsd, &residuals));
    let effects = [
        -3.4641016151377553,
        -1.4048787173725403,
        -0.16222142113076277,
    ];
    assert!(same(&qty, &effects));
    assert!(same(&b, &[1.7368421052631584, 0.39473684210526305]));
    assert!(same(&x, &QR_3_BY_2) && info == 0);
    kani::cover!(info == 0, "full rank with nonzero residuals");
}

/// Stands in for `dqrsl` in the routing harness. It asserts that `dqrls` calls it as the
/// job-1110 `dqrsl` harness does, and writes outputs that only `y` decides and that differ
/// from each other and from `y`: `-y` in `qty`, `y` reversed in `rsd`, and `-y` reversed in
/// the first `k` entries of `b`. It only copies and flips signs, so no float formula grows.
fn dqrsl_traced<P: OracleProfile>(
    x: &mut [f64],
    n: usize,
    k: usize,
    qraux: &[f64],
    y: &[f64],
    job: QrJob,
    out: QrSolve<'_>,
) -> usize {
    assert!(job == QrJob::from_code(1110));
    assert!(k <= n && x.len() >= n * k && qraux.len() >= k && out.b.len() >= k);
    assert!(y.len() == n && out.qty.len() == n && out.rsd.len() == n);
    assert!(out.qy.is_empty() && out.xb.is_empty());
    for i in 0..n {
        out.qty[i] = -y[i];
        out.rsd[i] = y[n - 1 - i];
    }
    for j in 0..k {
        out.b[j] = -y[n - 1 - j];
    }
    0
}

/// `dqrls` on [`X_2_BY_2`] at ranks 1 and 2 with two responses, `(1, 2)` and `(3, 4)`,
/// hands each response's own column of `y` to `dqrsl` and returns, for that response, what
/// `dqrsl` wrote: `qty` as the effects, `rsd` as the residuals, and the first `rank` entries
/// of `b` as the coefficients, with 0 past the rank. `dqrdc2` and `dqrsl` are the stubs
/// `dqrdc2_ranked` and `dqrsl_traced`.
#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::dqrdc2, dqrdc2_ranked)]
#[kani::stub(super::dqrsl, dqrsl_traced)]
fn dqrls_hands_each_response_its_own_solve() {
    let y = [1.0, 2.0, 3.0, 4.0];
    for rank in 1..=2 {
        let fit = dqrls::<Binary64>(&X_2_BY_2, 2, 2, &y, 2, rank as f64);
        for r in 0..2 {
            let (col, out) = (&y[2 * r..2 * r + 2], 2 * r);
            assert!(fit.effects[out] == -col[0] && fit.effects[out + 1] == -col[1]);
            assert!(fit.residuals[out] == col[1] && fit.residuals[out + 1] == col[0]);
            assert!(fit.coefficients[out] == -col[1]);
            assert!(fit.coefficients[out + 1] == if rank == 2 { -col[0] } else { 0.0 });
        }
        kani::cover!(rank == 2 && fit.rank == 2, "full rank, two responses");
    }
}

/// Stands in for `dqrls` in the tolerance harness: returns the `tol` it was handed as the
/// only entry of `qraux`.
fn dqrls_echoes_tol<P: OracleProfile>(
    _x: &[f64],
    _n: usize,
    _p: usize,
    _y: &[f64],
    _ny: usize,
    tol: f64,
) -> Dqrls {
    Dqrls {
        qr: Vec::new(),
        coefficients: Vec::new(),
        residuals: Vec::new(),
        effects: Vec::new(),
        rank: 0,
        pivot: Vec::new(),
        qraux: vec![tol],
    }
}

/// `lm_fit` hands `dqrls` the caller's `tol` untouched, for every finite `tol`, on a 1 by 1
/// design that passes its checks.
#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(super::dqrls, dqrls_echoes_tol)]
fn lm_fit_hands_dqrls_the_callers_tol() {
    let tol = finite();
    let fit = lm_fit::<Binary64>(&[1.0], 1, 1, &[2.0], tol, true);
    assert!(matches!(&fit, Ok(f) if same(&f.qraux, &[tol])));
    kani::cover!(tol == 1e-7, "the callers' LM_TOL");
}

/// `lm_fit`'s own checks never panic, for any `n` and `p`: with `dqrls` stubbed, it returns
/// `Ok` exactly when `p` fits R's integer, `x` is `n` by `p`, `check` is off or `y` holds
/// whole columns, and every entry is finite, and then it hands `dqrls` R's `ny`,
/// `length(y) / n` or 0 when `n` is 0, with `y` cut to `n * ny` entries. The real `dqrls` on
/// what passes is not checked here.
#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::dqrls, dqrls_conformable)]
#[kani::stub(std::fmt::format, no_message)]
fn lm_fit_hands_dqrls_only_conformable_finite_data() {
    let (n, p): (usize, usize) = (kani::any(), kani::any());
    let (xs, ys): ([f64; 4], [f64; 4]) = (kani::any(), kani::any());
    let (xlen, ylen): (usize, usize) = (kani::any(), kani::any());
    kani::assume(xlen <= 4 && ylen <= 4);
    let check: bool = kani::any();
    let (x, y) = (&xs[..xlen], &ys[..ylen]);
    let fit = lm_fit::<Binary64>(x, n, p, y, 1e-7, check);
    // R's `ny`: `length(y) / n`, or 0 when `n` is 0.
    let ny = ylen.checked_div(n).unwrap_or(0);
    let conformable =
        i32::try_from(p).is_ok() && n.checked_mul(p) == Some(xlen) && (!check || n * ny == ylen);
    let finite = x.iter().all(|v| v.is_finite()) && y.iter().all(|v| v.is_finite());
    assert!(fit.is_ok() == (conformable && finite));
    if let Ok(fit) = &fit {
        assert!(fit.rank == ny);
    }
    kani::cover!(n.checked_mul(p).is_none(), "n * p overflows usize");
    kani::cover!(fit.is_ok() && n == 0 && p > 0, "no rows");
    kani::cover!(
        fit.is_err() && n == 0 && i32::try_from(p).is_err(),
        "no rows and more columns than R's integer holds"
    );
    kani::cover!(
        fit.is_ok() && !check && n * ny < ylen,
        "a partial column of y dropped"
    );
    kani::cover!(fit.is_ok() && ny == 2, "two responses");
    kani::cover!(fit.is_err() && conformable, "a non-finite entry rejected");
}
