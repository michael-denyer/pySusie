//! Reference BLAS routines as R calls them: `alpha = 1`, `beta = 0`, unit strides and leading
//! dimensions equal to the row counts.
//!
//! Derived from: R 4.5.2 `src/extra/blas/blas.f` (`DGEMV`, `DGEMM`, `DSYRK`), the reference BLAS
//! of LAPACK 3.12.0 that the oracle's Ubuntu `libblas3` is built from.
//!
//! Every output element is one chain of `acc + a * b` updates in the reference loop order,
//! starting from `+0`. Blocking and threads only change which elements run together, never the
//! order inside one element, so results are identical for every block size and thread count.
//! The reference `DSYRK` skips a column update when `A(J,L)` is zero. That cannot change a
//! result unless an operand is NaN or infinite, and R never passes those to the BLAS. For the
//! same reason the replicas promise bits only for finite inputs: given NaN they return NaN in
//! the same places, but which payload survives where two NaNs meet is left to the compiler,
//! because fixing it costs a factor of 3 to 5 on the matrix-vector product.

#[cfg(not(kani))]
use std::thread;

/// Kani has no threads. Under Kani [`for_each_chunk`] runs on this stand-in for `std::thread`,
/// whose `spawn` runs the closure at once on the calling thread, so the harnesses check the lines
/// the threads run.
#[cfg(kani)]
mod thread {
    pub struct Scope;

    impl Scope {
        pub fn spawn(&self, f: impl FnOnce()) {
            f();
        }
    }

    pub fn scope<T>(f: impl FnOnce(&Scope) -> T) -> T {
        f(&Scope)
    }
}

use super::mat::{Mat, MatRef};
use super::profile::{FusedSite, OracleProfile};

/// `acc + a * b`, fused when the profile fuses reference BLAS updates.
#[inline(always)]
fn update<P: OracleProfile>(acc: f64, a: f64, b: f64) -> f64 {
    P::add_mul(FusedSite::RefBlasUpdate, acc, a, b)
}

/// Columns per register block in [`dgemv_n`].
pub const DGEMV_N_COL_BLOCK: usize = 4;

/// Columns whose dot products [`dgemv_t`] runs side by side.
pub const DGEMV_T_COL_BLOCK: usize = 8;

/// Multiply-adds an extra thread must take on before starting it pays for itself.
pub const MIN_WORK_PER_THREAD: usize = 1 << 17;

/// The thread count worth passing to a kernel for a product of `work` multiply-adds, from 1 to
/// `max_threads` (1 when it is 0). Every kernel here starts its threads per call, so a caller in
/// a loop picks its count with this rather than passing one global count: a 64 by 64 product on
/// 8 threads costs hundreds of times its single-thread time. The result never changes the bits.
pub fn threads_for(work: usize, max_threads: usize) -> usize {
    (work / MIN_WORK_PER_THREAD).clamp(1, max_threads.max(1))
}

thread_local! {
    /// The calling thread's thread budget, when [`with_thread_budget`] set one.
    static THREAD_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The most threads a kernel started from this thread may use: the budget [`with_thread_budget`]
/// set, or the machine's parallelism. Read it on the thread that runs the fit, because a scoped
/// worker does not inherit the budget.
pub fn max_threads() -> usize {
    THREAD_BUDGET
        .get()
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Runs `f` with this thread's kernels limited to `threads` threads (at least one), then
/// restores the previous budget, also when `f` panics. Concurrent fits each set their own, so
/// their kernel threads sum to one total. The thread count never changes a result's bits.
pub fn with_thread_budget<T>(threads: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_BUDGET.set(self.0);
        }
    }
    let _restore = Restore(THREAD_BUDGET.replace(Some(threads.max(1))));
    f()
}

/// The machine's parallelism, so a request for more threads than cores starts no extra ones.
#[cfg(not(kani))]
fn hardware_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Splits `out` into at most `threads` chunks of whole `unit`-sized pieces and runs
/// `f(first_unit, chunk)` on each, the first on the calling thread and the rest on scoped
/// threads. When the pieces do not divide evenly the last chunk is shorter. Every caller passes
/// a whole number of units; elements past the last whole unit would make one chunk more than
/// `threads` when the whole units divide evenly. Under Kani, which has no threads, the chunks run
/// in turn, the later ones as they are spawned and then the first, and the thread count is not
/// capped by the hardware.
pub(super) fn for_each_chunk<F>(out: &mut [f64], unit: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    let units = out.len().checked_div(unit).unwrap_or(0);
    #[cfg(not(kani))]
    let threads = threads.min(hardware_threads());
    let threads = threads.clamp(1, units.max(1));
    if threads == 1 {
        f(0, out);
        return;
    }
    let per = units.div_ceil(threads);
    let mut chunks = out.chunks_mut(per * unit).enumerate();
    let (_, first) = chunks.next().expect("two or more units give a first chunk");
    thread::scope(|s| {
        for (k, chunk) in chunks {
            let f = &f;
            s.spawn(move || f(k * per, chunk));
        }
        f(0, first);
    });
}

/// `y := A x` (`DGEMV` with `TRANS = 'N'`): for each column `j`, `y(i) = y(i) + x(j) * A(i, j)`.
///
/// Each thread owns a range of rows. It sweeps that range once per block of
/// [`DGEMV_N_COL_BLOCK`] columns, holding each `y(i)` in a register across the block's updates,
/// so the columns stream contiguously and `y` is read and written once per block rather than
/// once per column. A block of rows held across every column measured 5.5 times slower than
/// the reference loop on a 5000 by 5000 matrix, because each column then advances by a whole
/// column stride.
pub fn dgemv_n<P: OracleProfile>(a: MatRef<'_>, x: &[f64], y: &mut [f64], threads: usize) {
    assert_eq!(x.len(), a.ncol(), "dgemv_n: x length");
    assert_eq!(y.len(), a.nrow(), "dgemv_n: y length");
    const CB: usize = DGEMV_N_COL_BLOCK;
    let m = a.nrow();
    let data = a.data();
    for_each_chunk(y, 1, threads, |i0, rows| {
        rows.fill(0.0);
        let len = rows.len();
        let seg = |j: usize| &data[j * m + i0..j * m + i0 + len];
        let mut blocks = x.chunks_exact(CB);
        let mut j = 0;
        for t in blocks.by_ref() {
            let cols: [&[f64]; CB] = std::array::from_fn(|c| seg(j + c));
            for (i, yi) in rows.iter_mut().enumerate() {
                let mut acc = *yi;
                for c in 0..CB {
                    acc = update::<P>(acc, t[c], cols[c][i]);
                }
                *yi = acc;
            }
            j += CB;
        }
        for &t in blocks.remainder() {
            for (yi, &aij) in rows.iter_mut().zip(seg(j)) {
                *yi = update::<P>(*yi, t, aij);
            }
            j += 1;
        }
    });
}

/// The reference loop of [`dgemv_n`], one column sweep at a time. Kept as the order the
/// blocked kernel must reproduce.
pub fn dgemv_n_reference<P: OracleProfile>(a: MatRef<'_>, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), a.ncol(), "dgemv_n_reference: x length");
    assert_eq!(y.len(), a.nrow(), "dgemv_n_reference: y length");
    y.fill(0.0);
    for (j, &t) in x.iter().enumerate() {
        for (yi, &aij) in y.iter_mut().zip(a.col(j)) {
            *yi = update::<P>(*yi, t, aij);
        }
    }
}

/// `sum_l u[l] * v[l]` from `+0`, as the reference `TEMP = TEMP + A(L,I)*B(L,J)` loop.
#[inline(always)]
fn dot<P: OracleProfile>(u: &[f64], v: &[f64]) -> f64 {
    let mut t = 0.0;
    for (&a, &b) in u.iter().zip(v) {
        t = update::<P>(t, a, b);
    }
    t
}

/// `y := A^T x` (`DGEMV` with `TRANS = 'T'`): `y(j) = 0 + dot(A(:, j), x)`.
///
/// Each thread owns a range of columns and runs the dot products of [`DGEMV_T_COL_BLOCK`] of
/// them side by side, each sum in the reference order. One column's sum is a single chain of
/// dependent adds, which runs at the latency of an add; independent chains overlap, which
/// measured 2.4 to 2.6 times faster than one column at a time on x86_64.
pub fn dgemv_t<P: OracleProfile>(a: MatRef<'_>, x: &[f64], y: &mut [f64], threads: usize) {
    assert_eq!(x.len(), a.nrow(), "dgemv_t: x length");
    assert_eq!(y.len(), a.ncol(), "dgemv_t: y length");
    const CB: usize = DGEMV_T_COL_BLOCK;
    for_each_chunk(y, 1, threads, |j0, out| {
        let mut blocks = out.chunks_exact_mut(CB);
        let mut j = j0;
        for block in blocks.by_ref() {
            let cols: [&[f64]; CB] = std::array::from_fn(|c| a.col(j + c));
            let mut t = [0.0; CB];
            for (i, &xi) in x.iter().enumerate() {
                for c in 0..CB {
                    t[c] = update::<P>(t[c], cols[c][i], xi);
                }
            }
            for (yj, t) in block.iter_mut().zip(t) {
                *yj = 0.0 + t;
            }
            j += CB;
        }
        for (k, yj) in blocks.into_remainder().iter_mut().enumerate() {
            *yj = 0.0 + dot::<P>(a.col(j + k), x);
        }
    });
}

/// The reference loop of [`dgemv_t`], one dot product at a time. Kept as the order the blocked
/// kernel must reproduce.
pub fn dgemv_t_reference<P: OracleProfile>(a: MatRef<'_>, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), a.nrow(), "dgemv_t_reference: x length");
    assert_eq!(y.len(), a.ncol(), "dgemv_t_reference: y length");
    for (j, yj) in y.iter_mut().enumerate() {
        *yj = 0.0 + dot::<P>(a.col(j), x);
    }
}

/// `C := A B` (`DGEMM` with `'N', 'N'`): for each `l`, `C(i, j) = C(i, j) + B(l, j) * A(i, l)`.
pub fn dgemm_nn<P: OracleProfile>(a: MatRef<'_>, b: MatRef<'_>, threads: usize) -> Mat {
    assert_eq!(a.ncol(), b.nrow(), "dgemm_nn: inner dimensions");
    let m = a.nrow();
    let mut c = Mat::zeros(m, b.ncol());
    if m == 0 {
        return c;
    }
    for_each_chunk(c.data_mut(), m, threads, |j0, cols| {
        for (k, cj) in cols.chunks_exact_mut(m).enumerate() {
            for (l, &t) in b.col(j0 + k).iter().enumerate() {
                for (cij, &ail) in cj.iter_mut().zip(a.col(l)) {
                    *cij = update::<P>(*cij, t, ail);
                }
            }
        }
    });
    c
}

/// `C := A^T B` (`DGEMM` with `'T', 'N'`): `C(i, j) = dot(A(:, i), B(:, j))`.
pub fn dgemm_tn<P: OracleProfile>(a: MatRef<'_>, b: MatRef<'_>, threads: usize) -> Mat {
    assert_eq!(a.nrow(), b.nrow(), "dgemm_tn: inner dimensions");
    let m = a.ncol();
    let mut c = Mat::zeros(m, b.ncol());
    if m == 0 {
        return c;
    }
    for_each_chunk(c.data_mut(), m, threads, |j0, cols| {
        for (k, cj) in cols.chunks_exact_mut(m).enumerate() {
            let bj = b.col(j0 + k);
            for (i, cij) in cj.iter_mut().enumerate() {
                *cij = dot::<P>(a.col(i), bj);
            }
        }
    });
    c
}

/// `C := A B^T` (`DGEMM` with `'N', 'T'`): for each `l`, `C(i, j) = C(i, j) + B(j, l) * A(i, l)`.
pub fn dgemm_nt<P: OracleProfile>(a: MatRef<'_>, b: MatRef<'_>, threads: usize) -> Mat {
    assert_eq!(a.ncol(), b.ncol(), "dgemm_nt: inner dimensions");
    let m = a.nrow();
    let mut c = Mat::zeros(m, b.nrow());
    if m == 0 {
        return c;
    }
    for_each_chunk(c.data_mut(), m, threads, |j0, cols| {
        for (k, cj) in cols.chunks_exact_mut(m).enumerate() {
            for l in 0..a.ncol() {
                let t = b.get(j0 + k, l);
                for (cij, &ail) in cj.iter_mut().zip(a.col(l)) {
                    *cij = update::<P>(*cij, t, ail);
                }
            }
        }
    });
    c
}

/// The upper triangle of `C := A^T A` (`DSYRK` with `UPLO = 'U'`, `TRANS = 'T'`):
/// `C(i, j) = dot(A(:, i), A(:, j))` for `i <= j`. The strict lower triangle is left at zero.
pub fn dsyrk_ut<P: OracleProfile>(a: MatRef<'_>, threads: usize) -> Mat {
    let n = a.ncol();
    let mut c = Mat::zeros(n, n);
    if n == 0 {
        return c;
    }
    for_each_chunk(c.data_mut(), n, threads, |j0, cols| {
        for (k, cj) in cols.chunks_exact_mut(n).enumerate() {
            let j = j0 + k;
            let aj = a.col(j);
            for (i, cij) in cj[..=j].iter_mut().enumerate() {
                *cij = dot::<P>(a.col(i), aj);
            }
        }
    });
    c
}

/// The upper triangle of `C := A A^T` (`DSYRK` with `UPLO = 'U'`, `TRANS = 'N'`): for each `l`,
/// `C(i, j) = C(i, j) + A(j, l) * A(i, l)` for `i <= j`. The strict lower triangle is left at zero.
pub fn dsyrk_un<P: OracleProfile>(a: MatRef<'_>, threads: usize) -> Mat {
    let n = a.nrow();
    let mut c = Mat::zeros(n, n);
    if n == 0 {
        return c;
    }
    for_each_chunk(c.data_mut(), n, threads, |j0, cols| {
        for (k, cj) in cols.chunks_exact_mut(n).enumerate() {
            let j = j0 + k;
            for l in 0..a.ncol() {
                let t = a.get(j, l);
                if t != 0.0 {
                    for (cij, &ail) in cj[..=j].iter_mut().zip(a.col(l)) {
                        *cij = update::<P>(*cij, t, ail);
                    }
                }
            }
        }
    });
    c
}

#[cfg(kani)]
mod proofs;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmath::profile::Binary64 as Unfused;

    #[test]
    fn blas_thread_budget_is_scoped_to_the_call_and_the_thread() {
        let machine = max_threads();
        assert!(machine >= 1);
        assert_eq!(with_thread_budget(3, max_threads), 3);
        assert_eq!(with_thread_budget(0, max_threads), 1);
        // A nested budget ends with its call, and the outer one comes back.
        let nested = with_thread_budget(5, || (with_thread_budget(2, max_threads), max_threads()));
        assert_eq!(nested, (2, 5));
        assert_eq!(max_threads(), machine);
        // A panic inside the call restores the budget too.
        let caught = std::panic::catch_unwind(|| with_thread_budget(7, || panic!("stop")));
        assert!(caught.is_err());
        assert_eq!(max_threads(), machine);
        // Another thread never sees this thread's budget.
        with_thread_budget(9, || {
            let other = thread::spawn(max_threads).join().expect("the thread ran");
            assert_eq!(other, machine);
        });
    }

    #[test]
    fn threads_for_keeps_small_products_on_one_thread() {
        assert_eq!(threads_for(64 * 64, 8), 1);
        assert_eq!(threads_for(0, 8), 1);
        assert_eq!(threads_for(5000 * 5000, 8), 8);
        assert_eq!(threads_for(3 * MIN_WORK_PER_THREAD, 8), 3);
        assert_eq!(threads_for(usize::MAX, 0), 1);
    }

    /// Outputs with no rows once panicked in `chunks_exact_mut(0)`; R itself never calls the
    /// BLAS with a zero extent, but the replicas are public.
    #[test]
    fn zero_row_outputs_return_empty_matrices() {
        let empty = MatRef::new(0, 3, &[]).unwrap();
        let wide = MatRef::new(0, 2, &[]).unwrap();
        let tall = MatRef::new(3, 0, &[]).unwrap();
        let some = MatRef::new(3, 2, &[1.0; 6]).unwrap();
        for threads in [1, 4] {
            assert_eq!(
                dgemm_nn::<Unfused>(empty, MatRef::new(3, 2, &[1.0; 6]).unwrap(), threads).nrow(),
                0
            );
            assert_eq!(
                dgemm_tn::<Unfused>(tall, MatRef::new(3, 2, &[1.0; 6]).unwrap(), threads).nrow(),
                0
            );
            assert_eq!(dgemm_nt::<Unfused>(wide, some, threads).nrow(), 0);
            assert_eq!(dsyrk_ut::<Unfused>(tall, threads).nrow(), 0);
            assert_eq!(dsyrk_un::<Unfused>(empty, threads).nrow(), 0);
        }
    }
}
