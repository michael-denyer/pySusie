//! Original work: Kani verification harnesses for rmath/blas.rs.

// Source read at be81a025. The harnesses in `proofs` call these items of this file: `threads_for`
// (lines 59-61), `for_each_chunk` (105-127), `dgemv_n` (137-167), `dgemv_n_reference` (171-180),
// `dot` (184-190) through `dgemv_t_reference`, `dgemm_tn` and `dsyrk_ut`, `dgemv_t` (198-222),
// `dgemv_t_reference` (226-232), and `dgemm_nn`, `dgemm_tn`, `dgemm_nt`, `dsyrk_ut` and `dsyrk_un`
// (235-336), at zero output rows and on one small shape each. `max_threads`, `with_thread_budget`
// and `hardware_threads` are not covered.
//
// Threads: under Kani the `thread` module at lines 23-35 stands in for `std::thread`. Its `spawn`
// runs each chunk at once, so the harnesses run the same lines of `for_each_chunk` the threads
// run, one chunk after another. The hardware cap at lines 110-111 is left out under Kani, and no
// test guards it: it only keeps a kernel from starting more threads than the machine has, which
// changes no output, and no test counts the threads a kernel starts.
//
// Stub: the nine harnesses that compare operand chains replace `update` with `update_in_order`,
// so they prove which operands meet in which order, not the float arithmetic; `update` is
// deterministic, so equal chains give equal bits. The stub also tells `a * b` from `b * a`, which
// is stricter than the bits need, and the kernels and the loop nests both keep the Fortran's
// operand order. `zero_row_products_return_empty_matrices` reaches no `update`, so no harness in
// the default run executes the real one (42-44). `dgemv_n_partitioned_equals_sequential` does,
// behind `cfg(kani_heavy)`, but its doc records no finished run. The oracle tests check it:
// `tests/blas.rs` `blas_products_match_oracle_fixtures` checks the unfused `acc + a * b` on every
// kernel against the x86_64 Linux oracle, and runs only on x86_64 Linux.
// `blas_products_match_oracle_corpus` is ignored until `oracle/kernels/gen.sh full`
// writes its corpus. `tests/fused.rs` `fused_reference_blas_matches_the_macos_oracle` checks the
// fused `mul_add` through `dgemv_t`, `dgemv_n`, `dgemm_nn` and `dsyrk_ut` against the macOS arm64
// oracle, on macOS arm64 only.
//
// Oracle: each of the nine compares a kernel with a reference chain: `dgemv_n_reference` for
// `dgemv_n`, `dgemv_t_reference` for `dgemv_t`, and for the `dgemm` and `dsyrk` kernels the loop nests written out in `proofs`, which
// follow the kernels' doc comments, `DSYRK`'s zero skip included. Nothing in Kani ties either to
// R's `blas.f`; the oracle tests above tie the shipped kernels to R on the fixtures' shapes. No
// test compares `dgemv_n_reference` with an oracle: it meets R only through `dgemv_n`, which the
// `dgemv_n` harnesses and `tests/blas.rs` `blas_blocked_dgemv_n_equals_reference_loop` hold equal
// to it. The same holds for `dgemv_t_reference`, through `dgemv_t`,
// `dgemv_t_blocks_keep_operand_order` and `blas_blocked_dgemv_t_equals_reference_loop`.
//
// Caller constraint: `chunks_never_outnumber_threads` assumes `out` holds whole units, as at
// every shipped call site (`dgemv_n`, `dgemv_t` and `sparse::xty` pass unit 1; the `dgemm` and
// `dsyrk` kernels and `sparse::xm` pass `k` columns in units of `n`).

use super::*;

struct Unfused;
impl OracleProfile for Unfused {
    type LongDouble = f64;
    const FUSED_SITES: &'static [FusedSite] = &[];
    const NAN_PROPAGATION: crate::rmath::profile::NanPropagation =
        crate::rmath::profile::NanPropagation::FirstOperand;
}

/// Three rows on one, two and three workers (row chunks `[3]`, `[2, 1]` and `[1, 1, 1]`) and
/// five columns, one whole block plus a tail: every path through the partition and the
/// blocking. The blocked `dgemv_n` gives each output element the same operands in the same
/// order as the reference column sweep, so the bits agree. Entries are bounded by 1e150, so
/// no product or sum overflows and CBMC's NaN checks hold: the module promises bits for
/// finite inputs only.
///
/// The shape and thread counts are constants, so every index is too and both kernels share
/// one circuit per product. Symbolic extents turn the indices into guarded selects, and a
/// loop over every shape up to this one passed 5 GB before reaching the solver.
///
/// Behind `cfg(kani_heavy)`, outside the default and CI runs: CBMC builds 1.6M variables
/// and 6.0M clauses in seconds, but CaDiCaL has to prove two identical float-adder chains
/// equal and had not finished after 20 minutes at 3.9 GB.
/// [`dgemv_n_partitions_keep_operand_order`] proves the operand order by default. Run this
/// one from `crates/susie-core` with
/// `RUSTFLAGS="--cfg kani_heavy" cargo kani --harness dgemv_n_partitioned_equals_sequential`.
#[cfg(kani_heavy)]
#[kani::proof]
#[kani::unwind(16)]
fn dgemv_n_partitioned_equals_sequential() {
    const M: usize = 3;
    const N: usize = DGEMV_N_COL_BLOCK + 1;
    let a: [f64; M * N] = kani::any();
    let x: [f64; N] = kani::any();
    for v in &a {
        kani::assume(v.abs() <= 1e150);
    }
    for v in &x {
        kani::assume(v.abs() <= 1e150);
    }
    let am = MatRef::new(M, N, &a).unwrap();
    let mut want = [0.0; M];
    dgemv_n_reference::<Unfused>(am, &x, &mut want);
    for threads in 1..=M {
        let mut got = [0.0; M];
        dgemv_n::<Unfused>(am, &x, &mut got, threads);
        for i in 0..M {
            assert!(got[i].to_bits() == want[i].to_bits());
        }
    }
}

/// A stand-in for [`update`] built from rotations and xors, which CBMC encodes without
/// float circuits. Each step rotates the accumulator, so an operand's contribution depends on
/// its position in the chain and `b` is rotated against `a`: two kernels agree under this
/// for every input only when each output element gets the same pairs in the same order.
fn update_in_order<P: OracleProfile>(acc: f64, a: f64, b: f64) -> f64 {
    f64::from_bits(acc.to_bits().rotate_left(1) ^ a.to_bits() ^ b.to_bits().rotate_left(17))
}

/// The row-partitioned, column-blocked `dgemv_n` hands every output element the same operand
/// pairs in the same order as the reference column sweep, from the same `+0`. The shapes are
/// 3 by 5 (one whole column block and a tail), 2 by 4 (a block alone) and 3 by 1 (a tail
/// alone), each on every thread count up to its row count. `update` is deterministic, so
/// equal operand chains give equal bits.
///
/// The shapes are constants because symbolic extents passed 5 GB in symex even with the
/// float arithmetic stubbed out.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(7)]
fn dgemv_n_partitions_keep_operand_order() {
    const MAX_M: usize = 3;
    const MAX_N: usize = DGEMV_N_COL_BLOCK + 1;
    let a: [f64; MAX_M * MAX_N] = kani::any();
    let x: [f64; MAX_N] = kani::any();
    for (m, n) in [(3, 5), (2, 4), (3, 1)] {
        let am = MatRef::new(m, n, &a[..m * n]).unwrap();
        let mut want = [0.0; MAX_M];
        dgemv_n_reference::<Unfused>(am, &x[..n], &mut want[..m]);
        for threads in 1..=m {
            let mut got = [0.0; MAX_M];
            dgemv_n::<Unfused>(am, &x[..n], &mut got[..m], threads);
            for i in 0..m {
                assert!(got[i].to_bits() == want[i].to_bits());
            }
            kani::cover!(
                n == MAX_N && threads == m && got[m - 1].to_bits() != 0,
                "a block and a tail reach a nonzero last row on the third one-row chunk"
            );
        }
    }
}

/// [`dgemv_n_partitions_keep_operand_order`] on 1 by 9: two whole column blocks and a tail, so
/// the tail reads its column only if the column offset advanced past both blocks. One row
/// runs on one thread. It has a harness of its own because the 9-column reference loop needs
/// unwind 10, and at unwind 10 the four shapes together took Kani's driver to 9.6 GB.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(10)]
fn dgemv_n_two_blocks_advance_the_column_offset() {
    const N: usize = 2 * DGEMV_N_COL_BLOCK + 1;
    let a: [f64; N] = kani::any();
    let x: [f64; N] = kani::any();
    let am = MatRef::new(1, N, &a).unwrap();
    let mut want = [0.0];
    dgemv_n_reference::<Unfused>(am, &x, &mut want);
    let mut got = [0.0];
    dgemv_n::<Unfused>(am, &x, &mut got, 1);
    assert!(got[0].to_bits() == want[0].to_bits());
    kani::cover!(
        got[0].to_bits() != 0,
        "two whole blocks and a tail reach a nonzero row"
    );
}

/// The column-partitioned, blocked `dgemv_t` gives every output the same operand pairs in the
/// same order as one dot product per column, from the same `+0`. On 2 by 9 on one thread: one
/// whole block of [`DGEMV_T_COL_BLOCK`] columns and a tail. On 1 by 17 on two threads: the
/// second chunk is a whole block starting at column 9, so it must start its column offset there.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(18)]
fn dgemv_t_blocks_keep_operand_order() {
    const MAX_N: usize = 2 * DGEMV_T_COL_BLOCK + 1;
    let a: [f64; 2 * (DGEMV_T_COL_BLOCK + 1)] = kani::any();
    let x: [f64; 2] = kani::any();
    for (m, n, threads) in [(2, DGEMV_T_COL_BLOCK + 1, 1), (1, MAX_N, 2)] {
        let am = MatRef::new(m, n, &a[..m * n]).unwrap();
        let mut want = [0.0; MAX_N];
        dgemv_t_reference::<Unfused>(am, &x[..m], &mut want[..n]);
        let mut got = [0.0; MAX_N];
        dgemv_t::<Unfused>(am, &x[..m], &mut got[..n], threads);
        for j in 0..n {
            assert!(got[j].to_bits() == want[j].to_bits());
        }
        kani::cover!(
            threads == 2 && got[n - 1].to_bits() != 0,
            "the second chunk's whole block reaches a nonzero last column"
        );
    }
}

/// `for_each_chunk` hands every element to exactly one call, at the unit offset it reports.
#[kani::proof]
#[kani::unwind(10)]
fn chunks_cover_every_element_once() {
    let len: usize = kani::any();
    let unit: usize = kani::any();
    let threads: usize = kani::any();
    kani::assume(len <= 8 && unit <= 4 && threads <= 5);
    let mut out = [0.0f64; 8];
    let seen = std::sync::atomic::AtomicUsize::new(0);
    let base = out.as_ptr() as usize;
    for_each_chunk(&mut out[..len], unit, threads, |first, chunk| {
        let start = (chunk.as_ptr() as usize - base) / 8;
        assert!(first * unit == start);
        kani::cover!(
            unit == 2 && first > 0 && chunk.len() == 3,
            "a later chunk holds a whole unit and the element past the last one"
        );
        // Counts in the bits: a float add through these symbolic offsets peaked at 9.6 GB.
        for v in chunk.iter_mut() {
            *v = f64::from_bits(v.to_bits() + 1);
        }
        seen.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed);
    });
    assert!(seen.into_inner() == len);
    for v in &out[..len] {
        assert!(v.to_bits() == 1);
    }
}

/// `for_each_chunk` makes at most `threads` calls, one when `threads` is 0, so a kernel never
/// starts more threads than it was given. The bounds are those of
/// [`chunks_cover_every_element_once`], and `out` holds whole units, as the header says.
#[kani::proof]
#[kani::unwind(10)]
fn chunks_never_outnumber_threads() {
    let len: usize = kani::any();
    let unit: usize = kani::any();
    let threads: usize = kani::any();
    kani::assume(len <= 8 && unit <= 4 && threads <= 5);
    kani::assume(unit == 0 || len % unit == 0);
    let mut out = [0.0f64; 8];
    let calls = std::sync::atomic::AtomicUsize::new(0);
    for_each_chunk(&mut out[..len], unit, threads, |_, _| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    let calls = calls.into_inner();
    kani::cover!(calls == 5, "five units on five threads");
    kani::cover!(calls > 1 && calls < threads, "fewer units than threads");
    assert!(calls <= threads.max(1));
}

/// `threads_for` returns a count from 1 to `max_threads` (1 when `max_threads` is 0) without
/// panicking, and more than one thread only when each takes at least `MIN_WORK_PER_THREAD`
/// multiply-adds. Both inputs range over every `usize`.
#[kani::proof]
#[kani::unwind(2)]
fn threads_for_stays_within_the_budget() {
    let work: usize = kani::any();
    let max_threads: usize = kani::any();
    let t = threads_for(work, max_threads);
    kani::cover!(
        max_threads == 0 && work / MIN_WORK_PER_THREAD > 1,
        "a zero budget with work for two threads"
    );
    kani::cover!(
        work == 2 * MIN_WORK_PER_THREAD && t == 2,
        "exactly enough work for two threads"
    );
    kani::cover!(
        t > 1 && t == max_threads && work / MIN_WORK_PER_THREAD > t,
        "the budget caps the count below the work"
    );
    assert!(1 <= t && t <= max_threads.max(1));
    assert!(t == 1 || t * MIN_WORK_PER_THREAD <= work);
}

/// Every product with no output rows returns an empty matrix of its shape instead of
/// panicking in `chunks_exact_mut(0)`, for other extents up to 2 and thread counts up to 4.
/// No entry is read, so the operands are zeros.
#[kani::proof]
#[kani::unwind(4)]
fn zero_row_products_return_empty_matrices() {
    let k: usize = kani::any();
    let w: usize = kani::any();
    let threads: usize = kani::any();
    kani::assume(k <= 2 && w <= 2 && threads <= 4);
    let zeros = [0.0; 4];
    let flat = MatRef::new(0, k, &[]).unwrap();
    let tall = MatRef::new(k, 0, &[]).unwrap();
    let b = MatRef::new(k, w, &zeros[..k * w]).unwrap();
    let bt = MatRef::new(w, k, &zeros[..k * w]).unwrap();
    let products = [
        dgemm_nn::<Unfused>(flat, b, threads),
        dgemm_tn::<Unfused>(tall, b, threads),
        dgemm_nt::<Unfused>(flat, bt, threads),
    ];
    let squares = [
        dsyrk_ut::<Unfused>(tall, threads),
        dsyrk_un::<Unfused>(flat, threads),
    ];
    kani::cover!(
        k == 2 && w == 2 && threads == 4,
        "every kernel returns on four threads"
    );
    for c in &products {
        assert!(c.nrow() == 0 && c.ncol() == w);
    }
    for c in &squares {
        assert!(c.nrow() == 0 && c.ncol() == 0);
    }
}

/// [`dgemv_n_partitions_keep_operand_order`] over `y` holding any values beforehand, on shapes
/// whose tails step across two and three columns: 2 by 6 (a block and a two-column tail) and
/// 1 by 3 (a three-column tail alone), each on every thread count up to its row count.
/// `dgemv_n` overwrites `y`, so each element's chain starts from `+0` as the reference's does.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(8)]
fn dgemv_n_overwrites_stale_output_in_reference_order() {
    const MAX_M: usize = 2;
    const MAX_N: usize = DGEMV_N_COL_BLOCK + 2;
    let a: [f64; MAX_M * MAX_N] = kani::any();
    let x: [f64; MAX_N] = kani::any();
    let stale: [f64; MAX_M] = kani::any();
    for (m, n) in [(2, 6), (1, 3)] {
        let am = MatRef::new(m, n, &a[..m * n]).unwrap();
        let mut want = [0.0; MAX_M];
        dgemv_n_reference::<Unfused>(am, &x[..n], &mut want[..m]);
        for threads in 1..=m {
            let mut got = stale;
            dgemv_n::<Unfused>(am, &x[..n], &mut got[..m], threads);
            for i in 0..m {
                assert!(got[i].to_bits() == want[i].to_bits());
            }
            kani::cover!(
                n == MAX_N && threads == 2 && stale[1].to_bits() != 0,
                "a two-column tail on the second chunk over a nonzero stale y"
            );
        }
    }
}

/// Asserts that `c` is `nrow` by `ncol` and holds the bits of `want`, element by element.
fn assert_bits(c: &Mat, nrow: usize, ncol: usize, want: &[f64]) {
    assert!(c.nrow() == nrow && c.ncol() == ncol && c.data().len() == want.len());
    for (got, want) in c.data().iter().zip(want) {
        assert!(got.to_bits() == want.to_bits());
    }
}

// The `dgemm` and `dsyrk` harnesses below compare each kernel with its `DGEMM` or `DSYRK`
// loop nest, written out with `alpha = 1` and `beta = 0`, on three output columns. The `dsyrk`
// ones run on one, two and three threads: column chunks `[3]`, `[2, 1]` and `[1, 1, 1]`. The
// `dgemm` ones run on two threads alone, chunks `[2, 1]`, because on all three Kani's driver
// for `dgemm_nt` reached 6.9 GB. Two threads still give a chunk of two columns and a chunk
// that starts past column 0. The row, inner and column extents differ, so a kernel that reads
// one extent for another reads the wrong operands. `update` is stubbed as in the `dgemv_n`
// harnesses.

/// `dgemm_nn` gives every element of `A B` the chain of `DGEMM` with `'N', 'N'`: column `j`
/// starts at `+0` and takes `C(i, j) + B(l, j) * A(i, l)` for each `l` in turn. `A` is 2 by 4
/// and `B` 4 by 3.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(7)]
fn dgemm_nn_partitions_keep_operand_order() {
    const M: usize = 2;
    const K: usize = 4;
    const N: usize = 3;
    let a: [f64; M * K] = kani::any();
    let b: [f64; K * N] = kani::any();
    let am = MatRef::new(M, K, &a).unwrap();
    let bm = MatRef::new(K, N, &b).unwrap();
    let mut want = [0.0; M * N];
    for j in 0..N {
        for l in 0..K {
            let temp = bm.get(l, j);
            for i in 0..M {
                want[i + j * M] = update::<Unfused>(want[i + j * M], temp, am.get(i, l));
            }
        }
    }
    let c = dgemm_nn::<Unfused>(am, bm, 2);
    assert_bits(&c, M, N, &want);
    kani::cover!(
        c.data()[M * N - 1].to_bits() != 0,
        "the second chunk, past column 0, reaches a nonzero element"
    );
}

/// `dgemm_tn` gives every element of `A^T B` the chain of `DGEMM` with `'T', 'N'`: `TEMP`
/// starts at `+0`, takes `TEMP + A(l, i) * B(l, j)` for each `l` in turn and is stored as
/// `C(i, j)`. `A` is 4 by 2 and `B` 4 by 3.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(7)]
fn dgemm_tn_partitions_keep_operand_order() {
    const M: usize = 2;
    const K: usize = 4;
    const N: usize = 3;
    let a: [f64; K * M] = kani::any();
    let b: [f64; K * N] = kani::any();
    let am = MatRef::new(K, M, &a).unwrap();
    let bm = MatRef::new(K, N, &b).unwrap();
    let mut want = [0.0; M * N];
    for j in 0..N {
        for i in 0..M {
            let mut temp = 0.0;
            for l in 0..K {
                temp = update::<Unfused>(temp, am.get(l, i), bm.get(l, j));
            }
            want[i + j * M] = temp;
        }
    }
    let c = dgemm_tn::<Unfused>(am, bm, 2);
    assert_bits(&c, M, N, &want);
    kani::cover!(
        c.data()[M * N - 1].to_bits() != 0,
        "the second chunk, past column 0, reaches a nonzero element"
    );
}

/// `dgemm_nt` gives every element of `A B^T` the chain of `DGEMM` with `'N', 'T'`: column `j`
/// starts at `+0` and takes `C(i, j) + B(j, l) * A(i, l)` for each `l` in turn. `A` is 2 by 4
/// and `B` 3 by 4.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(7)]
fn dgemm_nt_partitions_keep_operand_order() {
    const M: usize = 2;
    const K: usize = 4;
    const N: usize = 3;
    let a: [f64; M * K] = kani::any();
    let b: [f64; N * K] = kani::any();
    let am = MatRef::new(M, K, &a).unwrap();
    let bm = MatRef::new(N, K, &b).unwrap();
    let mut want = [0.0; M * N];
    for j in 0..N {
        for l in 0..K {
            let temp = bm.get(j, l);
            for i in 0..M {
                want[i + j * M] = update::<Unfused>(want[i + j * M], temp, am.get(i, l));
            }
        }
    }
    let c = dgemm_nt::<Unfused>(am, bm, 2);
    assert_bits(&c, M, N, &want);
    kani::cover!(
        c.data()[M * N - 1].to_bits() != 0,
        "the second chunk, past column 0, reaches a nonzero element"
    );
}

/// `dsyrk_ut` gives every element of the upper triangle of `A^T A`, the diagonal included, the
/// chain of `DSYRK` with `UPLO = 'U'`, `TRANS = 'T'`: for `i <= j`, `TEMP` starts at `+0`,
/// takes `TEMP + A(l, i) * A(l, j)` for each `l` in turn and is stored as `C(i, j)`. The strict
/// lower triangle stays `+0`. `A` is 2 by 3.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(10)]
fn dsyrk_ut_partitions_keep_operand_order() {
    const K: usize = 2;
    const N: usize = 3;
    let a: [f64; K * N] = kani::any();
    let am = MatRef::new(K, N, &a).unwrap();
    let mut want = [0.0; N * N];
    for j in 0..N {
        for i in 0..=j {
            let mut temp = 0.0;
            for l in 0..K {
                temp = update::<Unfused>(temp, am.get(l, i), am.get(l, j));
            }
            want[i + j * N] = temp;
        }
    }
    for threads in 1..=N {
        let c = dsyrk_ut::<Unfused>(am, threads);
        assert_bits(&c, N, N, &want);
        kani::cover!(
            threads == N && c.data()[N * N - 1].to_bits() != 0,
            "the third one-column chunk reaches a nonzero diagonal element"
        );
    }
}

/// `dsyrk_un` gives every element of the upper triangle of `A A^T`, the diagonal included, the
/// chain of `DSYRK` with `UPLO = 'U'`, `TRANS = 'N'`: for each `l` in turn with `A(j, l)`
/// nonzero, `C(i, j) + A(j, l) * A(i, l)` for `i <= j`, from `+0`. The strict lower triangle
/// stays `+0`. `A` is 3 by 2. The zero skip changes no bits for finite operands, as the module
/// says, but it changes the chain, so the loop nest keeps it.
#[kani::proof]
#[kani::stub(super::update, update_in_order)]
#[kani::unwind(10)]
fn dsyrk_un_partitions_keep_operand_order() {
    const K: usize = 2;
    const N: usize = 3;
    let a: [f64; N * K] = kani::any();
    let am = MatRef::new(N, K, &a).unwrap();
    let mut want = [0.0; N * N];
    for j in 0..N {
        for l in 0..K {
            let temp = am.get(j, l);
            if temp != 0.0 {
                for i in 0..=j {
                    want[i + j * N] = update::<Unfused>(want[i + j * N], temp, am.get(i, l));
                }
            }
        }
    }
    for threads in 1..=N {
        let c = dsyrk_un::<Unfused>(am, threads);
        assert_bits(&c, N, N, &want);
        kani::cover!(
            threads == 2 && am.get(N - 1, 0) == 0.0 && c.data()[N * N - 1].to_bits() != 0,
            "the second chunk skips a zero A(j, l) and still reaches a nonzero diagonal element"
        );
    }
}
