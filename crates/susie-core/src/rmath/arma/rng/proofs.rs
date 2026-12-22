//! Original work: Kani verification harnesses for rmath/arma/rng.rs.

// The harnesses in `proofs` check the `std::mt19937_64` port (`from_seed`, `refill` and
// `next_u64`, lines 43-92), `randi` (lines 96-99), `randperm` and `random_order` (lines 104-124)
// and the `std::sort` port that `randperm` runs (lines 127-299). Line numbers are of this file.
// Source read at 4c8c2940.
//
// Bounded properties over symbolic inputs:
// - `sort_of_16_tied_values_is_a_stable_ordered_permutation`: `sort` (lines 145-152) on 16
//   packets valued in `0..3`, which `introsort_loop` (lines 154-165) leaves to
//   `final_insertion_sort` (lines 235-244), `insertion_sort` (lines 221-231) and
//   `unguarded_linear_insert` (lines 210-218).
// - `sort_body_of_17_tied_values_is_an_ordered_permutation`: `introsort_loop`, `partition_pivot`
//   (lines 169-207) and `final_insertion_sort` on 17 packets valued in `0..2`, called as `sort`
//   calls them but with a depth limit of 1 where `sort` passes 8 (line 149).
// - `sort_of_17_tied_values_is_an_ordered_permutation`: `sort` on the same input at depth 8,
//   behind `cfg(kani_heavy)`. No run of it has finished, so it is not checked.
// - `sort_of_8_values_is_a_stable_ordered_permutation`: `sort` on 8 packets of any `i32` value.
// - `heap_sort_of_8_and_9_tied_values_is_an_ordered_permutation`: `heap_sort` (lines 277-299)
//   and `adjust_heap` (lines 248-273) on 8 and on 9 packets valued in `0..3`.
// - `randi_truncates_a_product_below_two_to_the_31`: `randi` and `next_u64` (lines 80-92).
// - `tempering_is_injective`: `next_u64` on two states that differ in the word it reads.
// - `next_u64_refills_a_spent_buffer_in_bounds`: `next_u64` and `refill` on any 312 words with
//   `at <= NN`.
//
// Exact outputs on concrete inputs, against values recorded from libstdc++ and Armadillo:
// - `sort_of_17_leaves_ties_where_libstdcxx_does`: `sort` on seven inputs of 17 packets, one per
//   outcome of the median of three (lines 173-187).
// - `sort_of_34_leaves_ties_where_libstdcxx_does`: `sort` on two inputs of 34 packets, where the
//   recursion (line 162) partitions a range that does not start at packet 0.
// - `sort_falls_back_to_heap_sort_where_libstdcxx_does`: `sort` on 37 packets that reach the
//   depth limit (lines 156-159), whose last 17 tie among three values.
// - `heap_sort_leaves_ties_where_libstdcxx_partial_sort_does`: `heap_sort` on 17 and 18 packets.
// - `from_seed_gives_libstdcxx_default_state`: `ArmaRng::new()`'s 312 words and position.
// - `mt19937_64_draws_match_libstdcxx`: `next_u64` tempering eight crafted words, then `refill`
//   and three draws from the seeded state, with all 312 refilled words.
// - `randperm_and_random_order_match_armadillo_and_susier`: `random_order`, `randperm` and `randi`
//   on the default stream, from the refilled state.
// A concrete input checks that one run of the real code, not a range of inputs. The tie order is
// libstdc++'s on those inputs only; over all inputs the symbolic harnesses prove order and
// permutation, and stability at 8 and 16 packets. In these harnesses a cover holds or fails as
// the checks do; each shows its checks are reached.
//
// The exact-output harnesses are laid out for Kani's memory. Kani adds a reachability check to
// every assertion it compiles, std's and the bounds and overflow checks included, and CBMC
// writes a trace from the start of the harness to the first place each one is reached. The Kani
// driver holds those traces in memory: a version of these harnesses that started each engine
// from `ArmaRng::new()` and checked through many `assert!`s wrote 7.5 GB of traces for the
// `randperm` harness, and the driver passed 27 GB. So each harness checks through one `assert!`
// in `check`, with comparison helpers that take slices so one copy serves every length; checks
// facts about the recorded data first; reaches the check sites of the code under test with a
// short first case; spells out repeated cases rather than looping or indexing in its own body,
// whose check sites would first be reached at the end; and starts the engine from the recorded
// seeded or refilled state rather than seeding and refilling first. A 64-packet case was dropped
// for the same reason: with it, its harness's process tree passed 7.6 GB.
//
// How the recorded values were made. A C++ program, kept outside the repository, built with
// GCC 16.2.0 (`g++-16 -std=c++17 -O1`) against Armadillo 14.2.2's headers (cpp11armadillo's
// copy, `ARMA_DONT_WARMUP_PRODUCER` because Armadillo drops the producer's first draw only on
// `__APPLE__`, and `ARMA_DONT_USE_LAPACK`/`ARMA_DONT_USE_BLAS`):
// - engine values: a default-constructed `std::mt19937_64`'s words as `operator<<` writes them,
//   before and after its first draw, and its draws; and draws 1 to 8 of one whose words 0 to 7
//   were read in through `operator>>` with the rest 0 and the position 0;
// - `random_order`, `randperm` and `randi`: susieR's `random_order_impl` (src/mr_ash.h at
//   4134b03d, copied verbatim), `arma::randperm` and `arma::arma_rng::randi<int>` on the
//   default producer, called in the harness's order, and again on a producer loaded through
//   `operator>>` with the refilled words at position 0, which gave the same results and ended
//   at position 39. Its `random_order(10, 2)` and `randperm(7)` equal what R gave on the Linux
//   oracle (`tests::a_fresh_stream_gives_the_oracles_first_orders`), and its 10000th default
//   draw is the standard's 9981545732273789042;
// - tie orders: `std::sort`, or `std::partial_sort(first, last, last)` for `heap_sort`, over
//   `arma_sort_index_packet<int>` with `arma_sort_index_helper_ascend<int>`, the packet index
//   being the position. Inputs are values `draw % k` from a `std::mt19937_64` with a fixed seed.
//   The seven 17-packet ones were picked from 20000 such inputs so that each takes a different
//   median-of-three outcome, measured on an instrumented copy of lines 127-299. The 37-packet
//   one is McIlroy's adversary ("A killer adversary for quicksort", 1999) run against the real
//   `std::sort`, freezing values only up to the comparison where `std::sort` and
//   `std::__introsort_loop` at depth 37 plus `std::__final_insertion_sort` first differ (the
//   fallback), then with its unfrozen values spread over 37, 38 and 39, which keeps every
//   comparison before the fallback.
// The port follows libstdc++ 13, and the values are GCC 16.2.0's. The two agree on this code as
// far as these checks reach: the GitHub history of `stl_algo.h`, `stl_heap.h` and `random.tcc`
// from the gcc-13 branch to GCC 16 shows commits touching these functions only to drop the
// `__gnu_cxx::__ops` iterator wrappers (aaeca77a), to use `difference_type` arithmetic (7b99d184)
// and to write `*(first + n)` for `first[n]` (76ad28b1), and a function-by-function comparison of
// the gcc-13 branch's `__move_median_to_first`, `__unguarded_partition(_pivot)`,
// `__introsort_loop`, `__sort`, `__final_insertion_sort`, `__insertion_sort`,
// `__unguarded_linear_insert`, `__partial_sort`, `__heap_select`, the heap functions, `__lg` and
// `mersenne_twister_engine` against GCC 16.2.0's found no other difference. That comparison was
// read through a summarizing fetch tool, not a byte diff. The engine is also fixed by the C++
// standard, [rand.eng.mers]. As a native check outside Kani, a copy of lines 127-299 matched
// GCC 16.2.0's `std::sort` and `std::partial_sort(first, last, last)` on 20038 inputs: 20000 of
// 0 to 299 packets valued in `0..k` for `k` in 1 to 8, and 38 adversary inputs of 37 to 296
// packets that reach the depth limit.
//
// Packets are built as `randperm` builds them (lines 105-110): an `i32` value and a `usize`
// index equal to the position. The symbolic lengths 8, 9, 16 and 17 and the value ranges `0..3`
// and `0..2` are bounds of this model. `random_order` (lines 118-124) sorts `p` packets with
// values in `[0, i32::MAX]`, and its callers, `mr_ash` (mrash/mod.rs line 614) and
// `_arma_random_order` (crates/susie-py/src/mrash.rs line 454), pass any `p`. The two older
// generator harnesses take any 312 `u64` state words and assume `at < NN`, which skips `refill`;
// `next_u64_refills_a_spent_buffer_in_bounds` assumes `at <= NN`, which every `ArmaRng` keeps,
// and so runs `refill`. `drawn` starts at 0. The symbolic harnesses on 16 and 17 packets stub
// `heap_sort` with `depth_limit_unreachable`, which panics, so a pass also shows
// `introsort_loop` never reaches its depth limit at that length and the stub never changes what
// `sort` does. The concrete harnesses that run `sort` (the two `sort_of_*`, the fallback and the
// `randperm` ones) replace `core::ptr::swap` with `swap_by_value` and
// `core::intrinsics::copy` with `copy_by_value`, typed loops with the semantics std documents
// for them (swap two values; copy `count` values, overlap allowed, as memmove). std's versions
// move bytes through a `MaybeUninit` buffer, which CBMC does not fold back to constants, so a
// concrete `sort` of 17 packets ran as if symbolic. Those stubs change how values move, not
// which comparisons `sort` makes. No harness stubs anything else.
//
// Not checked: the tie order at inputs other than the recorded ones, and so under Kani a
// recursion (line 162) two levels deep, as the dropped 64-packet case ran (the native check
// above reaches it, at up to 299 packets); `sort` at its real depth
// limit over symbolic inputs of 17 packets or more; `from_seed` (lines 43-57) for seeds other
// than 5489; `refill` under Kani on any state but the seeded one and the free words of
// `next_u64_refills_a_spent_buffer_in_bounds`, whose words it does not compare (the unit test
// checks the 10000th draw natively, across 32 refills); `discard` (lines 65-69); the port's
// `introsort_loop` at a depth limit of 37 on the fallback input, which only a native copy of the
// harnesses ran against libstdc++'s order.

use super::*;

/// Packets `0..N` carrying `vals`, as `randperm` builds them (lines 105-110): the index is
/// the position, so only the values are free.
fn packets<const N: usize>(vals: &[i32; N]) -> [Packet; N] {
    std::array::from_fn(|index| Packet {
        val: vals[index],
        index,
    })
}

/// `N` free values in `0..values`, so that most of them tie.
fn tied_values<const N: usize>(values: i32) -> [i32; N] {
    let vals: [i32; N] = kani::any();
    for &x in &vals {
        kani::assume((0..values).contains(&x));
    }
    vals
}

/// `out` is non-decreasing by `val` and holds every input packet exactly once. For a free
/// `k < N`, exactly one slot holds index `k`, and it carries `vals[k]`. Each of the `N`
/// indices is then in exactly one of the `N` slots, so the indices are a permutation of `0..N`.
fn assert_ordered_permutation<const N: usize>(vals: &[i32; N], out: &[Packet; N]) {
    for i in 1..N {
        assert!(out[i - 1].val <= out[i].val, "out of order");
    }
    let k: usize = kani::any();
    kani::assume(k < N);
    let mut slots = 0;
    for p in out {
        if p.index == k {
            slots += 1;
            assert!(p.val == vals[k], "a packet changed its value");
        }
    }
    assert!(slots == 1, "a packet was lost or duplicated");
}

/// Whether two adjacent equal values are in the opposite order to their indices.
fn ties_reordered<const N: usize>(out: &[Packet; N]) -> bool {
    (1..N).any(|i| out[i - 1].val == out[i].val && out[i - 1].index > out[i].index)
}

/// Stands in for `heap_sort` in the `sort` harnesses: a pass proves `introsort_loop` never
/// reaches its depth limit (lines 156-159) at that length, so the stub never changes what
/// `sort` does there.
fn depth_limit_unreachable(_v: &mut [Packet]) {
    panic!("introsort_loop reached its depth limit");
}

/// `sort` (lines 145-152) on 16 packets with values in `0..3`. This is the longest input
/// `std::sort` leaves to the insertion sort alone: 16 is not above `THRESHOLD`, so
/// `introsort_loop` returns at once and `final_insertion_sort` takes its short branch. Every
/// unguarded scan of `unguarded_linear_insert` (lines 210-218) stops in bounds, and the
/// output is ordered and a permutation. The insertion sort moves a packet only past larger
/// ones, so equal values also keep their input order. The narrow range forces ties, where a
/// `<` written as `<=` lets a scan walk past its sentinel.
///
/// `heap_sort` is replaced by [`depth_limit_unreachable`], so the pass also proves that
/// `sort` never falls back at 16. The longest loop builds or checks the 16 packets, so the
/// unwind bound is 17.
#[kani::proof]
#[kani::stub(super::heap_sort, depth_limit_unreachable)]
#[kani::unwind(17)]
fn sort_of_16_tied_values_is_a_stable_ordered_permutation() {
    const N: usize = 16;
    let vals = tied_values::<N>(3);
    let mut out = packets(&vals);
    sort(&mut out);
    assert_ordered_permutation(&vals, &out);
    assert!(!ties_reordered(&out), "insertion sort reordered ties");
    kani::cover!(vals.iter().all(|&x| x == vals[0]), "every value ties");
    kani::cover!(
        out[0].index == N - 1 && out[0].val < out[1].val,
        "the last packet is the smallest and moves to the front"
    );
    kani::cover!(
        out[1].index == N - 1 && out[1].val == out[0].val,
        "the last packet's unguarded scan stops on the equal first packet"
    );
}

/// What `sort` does to 17 packets with values in `0..2`, the shortest input that runs the
/// introsort. `introsort_loop` (lines 154-165) splits the range with `partition_pivot`
/// (lines 169-207), whose two scans have no bound of their own. `final_insertion_sort`
/// (lines 235-244) then sorts the first 16 and inserts the 17th without a bound, relying on
/// what the partition left to its left. No index leaves the slice, no subtraction wraps,
/// and the output is ordered and a permutation. The partition swaps equal values, so ties
/// may come out in any order; [`sort_of_17_leaves_ties_where_libstdcxx_does`] checks
/// libstdc++'s order on fixed inputs.
///
/// The harness runs `sort`'s two steps (lines 149-151) itself, with the depth limit lowered
/// from 8 to 1 and `heap_sort` replaced by [`depth_limit_unreachable`]. The depth only feeds
/// `introsort_loop`'s `depth == 0` test, and every such test the pass shows false at depth
/// 1 is false at depth 8 too, so `sort` takes the same branches. At depth 8 CBMC unrolls
/// the recursion into about 2^8 copies of the partition whether or not a side can pass 16
/// packets (see [`sort_of_17_tied_values_is_an_ordered_permutation`]); at depth 1 it
/// unrolls one. Values in `0..3` had not finished after 30 minutes at 5 GB, in the solver,
/// so they are in `0..2`. The longest loop is one of the 17 packets, so the unwind bound is
/// 18.
#[kani::proof]
#[kani::stub(super::heap_sort, depth_limit_unreachable)]
#[kani::unwind(18)]
fn sort_body_of_17_tied_values_is_an_ordered_permutation() {
    const N: usize = 17;
    const DEPTH: usize = 1;
    assert!(DEPTH <= 2 * N.ilog2() as usize);
    let vals = tied_values::<N>(2);
    let mut out = packets(&vals);
    introsort_loop(&mut out, 0, N, DEPTH);
    let tail = out[THRESHOLD].index;
    final_insertion_sort(&mut out);
    assert_ordered_permutation(&vals, &out);
    kani::cover!(ties_reordered(&out), "the partition reorders equal values");
    kani::cover!(
        out[..THRESHOLD].iter().any(|p| p.index == tail),
        "the unguarded tail moves a packet into the front 16"
    );
}

/// `sort` itself on 17 packets with values in `0..2`, at the real depth limit of 8, with
/// `heap_sort` replaced as in [`sort_body_of_17_tied_values_is_an_ordered_permutation`].
///
/// Behind `cfg(kani_heavy)`, outside the default and CI runs, and never completed: CBMC
/// unrolls the recursion into about 2^8 copies of the partition, whether or not a side can
/// pass 16 packets. It had unrolled about 15 of them in a minute at 2.8 GB, and a run
/// stopped at 10 GB after about 5 minutes, before reaching the solver. Run it from
/// `crates/susie-core` with
/// `RUSTFLAGS="--cfg kani_heavy" cargo kani --harness sort_of_17_tied_values_is_an_ordered_permutation`.
#[cfg(kani_heavy)]
#[kani::proof]
#[kani::stub(super::heap_sort, depth_limit_unreachable)]
#[kani::unwind(18)]
fn sort_of_17_tied_values_is_an_ordered_permutation() {
    const N: usize = 17;
    let vals = tied_values::<N>(2);
    let mut out = packets(&vals);
    sort(&mut out);
    assert_ordered_permutation(&vals, &out);
    kani::cover!(ties_reordered(&out), "the partition reorders equal values");
}

/// `sort` on 8 packets with any `i32` values, the insertion sort alone again. Distinct
/// values reach orders the tied harnesses cannot, such as a strictly decreasing input that
/// sends every packet to the front, and the comparison meets the extremes of `i32`.
/// `randi` only gives values in `[0, i32::MAX]`, so the whole range is a superset of what
/// `randperm` sorts. The output is ordered, a permutation and stable.
///
/// Half of 16 keeps the 32-bit comparisons cheap: this takes under a minute where the 16
/// tied packets take about 6. The longest loop builds or checks the 8 packets, so the unwind
/// bound is 9.
#[kani::proof]
#[kani::unwind(9)]
fn sort_of_8_values_is_a_stable_ordered_permutation() {
    const N: usize = 8;
    let vals: [i32; N] = kani::any();
    let mut out = packets(&vals);
    sort(&mut out);
    assert_ordered_permutation(&vals, &out);
    assert!(!ties_reordered(&out), "insertion sort reordered ties");
    kani::cover!(
        (1..N).all(|i| vals[i - 1] > vals[i]),
        "a strictly decreasing input"
    );
    kani::cover!(
        vals.contains(&i32::MIN) && vals.contains(&i32::MAX),
        "both extremes of i32"
    );
}

/// `heap_sort` on `N` packets with values in `0..3`: ordered and a permutation.
fn check_heap_sort<const N: usize>() {
    let vals = tied_values::<N>(3);
    let mut out = packets(&vals);
    heap_sort(&mut out);
    assert_ordered_permutation(&vals, &out);
    kani::cover!(ties_reordered(&out), "the heap reorders equal values");
}

/// `heap_sort` (lines 277-299), the fallback `introsort_loop` runs at its depth limit
/// (lines 156-159), on 8 and on 9 packets with values in `0..3`. `heap_sort` assumes
/// nothing of its slice, so these are calls of the code `sort` falls back to. No index
/// leaves the slice in `adjust_heap` (lines 248-273), and the output is ordered and a
/// permutation. The two lengths give `__make_heap` both parities: at an even length the
/// last parent has a lone left child, which `adjust_heap`'s second branch handles. The pop
/// phase passes every shorter length.
///
/// `introsort_loop` only falls back on more than 16 packets, and those lengths do not fit:
/// at 17 CBMC passed 12 GB while building the formula, and at 12 it built 15.7M clauses and
/// passed 8 GB. So over symbolic inputs the fallback at the lengths `sort` uses is not
/// checked, and no symbolic `sort` harness reaches it: they prove it unreachable at 16
/// packets and, valued 0 or 1, at 17.
/// [`sort_falls_back_to_heap_sort_where_libstdcxx_does`] runs it on one concrete input of 37
/// packets. Even at 8 and 9 CBMC peaks near 8 GB. The longest loop is one of the 9 packets,
/// so the unwind bound is 10.
#[kani::proof]
#[kani::unwind(10)]
fn heap_sort_of_8_and_9_tied_values_is_an_ordered_permutation() {
    check_heap_sort::<8>();
    check_heap_sort::<9>();
}

/// `(2^31 - 1) * 2^-64`, the scale `arma_rng::randi<int>` multiplies by, written exactly:
/// `double(UINT64_MAX)` rounds to `2^64`.
const RANDI_SCALE: f64 = 2_147_483_647.0 / 18_446_744_073_709_551_616.0;

/// `randi` (lines 96-99) for every engine state with a value left in its buffer: the
/// product of the draw and the scale lies in `[0, 2^31 - 1]`, so `as i32` only truncates
/// and never saturates, and `randi` returns that truncation. C++'s `(int)` cast is undefined
/// above `INT_MAX`, so bit agreement with Armadillo needs the product below `2^31`. The
/// largest product, at a draw that rounds to `2^64`, is `2^31 - 1` itself.
///
/// `as i32` saturates silently, so the result alone cannot show this: the harness takes the
/// same draw from a clone and forms the product itself. The state is free and `at < NN`,
/// so the draw reads `state[at]` without a refill, and
/// [`tempering_is_injective`] shows that it then takes every `u64`. `drawn` starts at 0: it
/// counts draws and never nears `u64::MAX`. No loop runs (the refill needs `at >= NN`), so
/// an unwind bound of 2 is enough.
#[kani::proof]
#[kani::unwind(2)]
fn randi_truncates_a_product_below_two_to_the_31() {
    let mut rng = ArmaRng {
        state: kani::any(),
        at: kani::any(),
        drawn: 0,
    };
    kani::assume(rng.at < NN);
    let x = rng.clone().next_u64();
    let r = rng.randi();
    let p = x as f64 * RANDI_SCALE;
    assert!(
        (0.0..=2_147_483_647.0).contains(&p),
        "the product leaves [0, 2^31 - 1]"
    );
    assert!(r == p as i32, "randi is not the truncated product");
    kani::cover!(r == i32::MAX, "the largest value");
    kani::cover!(r == 0, "zero");
}

/// `next_u64`'s tempering (lines 87-90) is injective, so it is a bijection of `u64`: with
/// `state[at]` free, a draw takes every `u64`. Two states that differ only in `state[at]`
/// draw different values. No loop runs, as in
/// [`randi_truncates_a_product_below_two_to_the_31`].
#[kani::proof]
#[kani::unwind(2)]
fn tempering_is_injective() {
    let mut a = ArmaRng {
        state: kani::any(),
        at: kani::any(),
        drawn: 0,
    };
    kani::assume(a.at < NN);
    let mut b = a.clone();
    let w: u64 = kani::any();
    kani::assume(w != a.state[a.at]);
    b.state[b.at] = w;
    kani::cover!(a.at == NN - 1, "the last word before a refill");
    kani::cover!(
        (a.state[a.at] ^ w) == 1u64 << 63,
        "the two words differ only in the top bit"
    );
    assert!(a.next_u64() != b.next_u64(), "two words temper alike");
}

mod data;
use data::*;

/// Panics with `what` unless `ok`. Every exact-output harness below checks through this one
/// `assert!`, so Kani gives it one reachability check, reached at the harness's first check
/// (see the module header on why that matters).
fn check(ok: bool, what: &str) {
    assert!(ok, "{}", what);
}

/// Whether `got` and `want` hold the same indices. One function for every length, so its
/// checks are one site each for Kani; `==` on slices would also call `memcmp`, whose loop
/// over bytes needs an unwind bound eight times the length.
fn same_indices(got: &[usize], want: &[usize]) -> bool {
    if got.len() != want.len() {
        return false;
    }
    let mut i = 0;
    while i < got.len() {
        if got[i] != want[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `got` and `want` hold the same words, as [`same_indices`] compares indices.
fn same_words(got: &[u64], want: &[u64]) -> bool {
    if got.len() != want.len() {
        return false;
    }
    let mut i = 0;
    while i < got.len() {
        if got[i] != want[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Packets carrying `vals` in the first `vals.len()` places, as `randperm` builds them
/// (lines 105-110): the index is the position. The buffer holds 64 packets, more than the
/// longest input of 37, so one function serves every length.
fn packets_of(vals: &[i32]) -> [Packet; 64] {
    let mut v = [Packet { val: 0, index: 0 }; 64];
    let mut i = 0;
    while i < vals.len() {
        v[i] = Packet {
            val: vals[i],
            index: i,
        };
        i += 1;
    }
    v
}

/// Whether the packets of `v` carry the indices `want`, in order.
fn indices_are(v: &[Packet], want: &[usize]) -> bool {
    if v.len() != want.len() {
        return false;
    }
    let mut i = 0;
    while i < v.len() {
        if v[i].index != want[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `sort` (lines 145-152) leaves the packets of `vals` with the indices `want`.
fn sort_gives(vals: &[i32], want: &[usize]) -> bool {
    let mut v = packets_of(vals);
    let v = &mut v[..vals.len()];
    sort(v);
    indices_are(v, want)
}

/// Whether `heap_sort` (lines 277-299) leaves the packets of `vals` with the indices `want`.
fn heap_sort_gives(vals: &[i32], want: &[usize]) -> bool {
    let mut v = packets_of(vals);
    let v = &mut v[..vals.len()];
    heap_sort(v);
    indices_are(v, want)
}

/// Whether `vals` read in the order `order` has two adjacent equal values whose indices are
/// reversed, which a stable sort never leaves.
fn reverses_ties(vals: &[i32], order: &[usize]) -> bool {
    let mut i = 1;
    while i < order.len() {
        if vals[order[i - 1]] == vals[order[i]] && order[i - 1] > order[i] {
            return true;
        }
        i += 1;
    }
    false
}

/// `sort` leaves equal values exactly where GCC 16.2.0's `std::sort` does on seven fixed
/// inputs of 17 packets with ties, the shortest length at which `introsort_loop` (lines
/// 154-165) partitions. Each takes a different one of the seven ways
/// `__move_median_to_first` (lines 173-187) can choose: `a` for `b <= a < c` and for
/// `c <= a < b`, `b` for `a < b < c` and for `c <= b <= a`, `c` for `a < b == c`, for
/// `a < c < b` and for `b < c <= a`. The recorded orders are `std::sort`'s, not a stable or
/// merely sorted order, so this checks the tie order `randperm` hands `mr.ash`.
///
/// The harness first checks that the first recorded order puts some equal values out of
/// position order, so a stable sort fails it, then sorts the seven inputs one by one (see the
/// module header). The inputs are concrete: runs of the real code, not a bound over inputs.
/// The packet buffer holds 64, so the unwind bound is 65. [`swap_by_value`] and
/// [`copy_by_value`] stand in for std's byte-level moves so that CBMC keeps the values
/// constant.
#[kani::proof]
#[kani::stub(core::ptr::swap, swap_by_value)]
#[kani::stub(core::intrinsics::copy, copy_by_value)]
#[kani::unwind(65)]
fn sort_of_17_leaves_ties_where_libstdcxx_does() {
    let [c0, c1, c2, c3, c4, c5, c6] = &SORT_17;
    check(
        reverses_ties(&c0.0, &c0.1),
        "the recorded order keeps equal values in position order",
    );
    let ok = sort_gives(&c0.0, &c0.1);
    kani::cover!(ok, "17 packets come out in std::sort's order");
    check(ok, "17 packets: not std::sort's order");
    check(
        sort_gives(&c1.0, &c1.1),
        "17 packets: not std::sort's order",
    );
    check(
        sort_gives(&c2.0, &c2.1),
        "17 packets: not std::sort's order",
    );
    check(
        sort_gives(&c3.0, &c3.1),
        "17 packets: not std::sort's order",
    );
    check(
        sort_gives(&c4.0, &c4.1),
        "17 packets: not std::sort's order",
    );
    check(
        sort_gives(&c5.0, &c5.1),
        "17 packets: not std::sort's order",
    );
    check(
        sort_gives(&c6.0, &c6.1),
        "17 packets: not std::sort's order",
    );
}

/// As [`sort_of_17_leaves_ties_where_libstdcxx_does`], on two inputs of 34 packets, where
/// the recursion at line 162 gets a range of more than 16 packets that does not start at
/// packet 0 and partitions it too. The harness first checks that the first recorded order
/// puts some equal values out of position order, then sorts the first 17-packet input, so
/// that `sort`'s check sites are reached early (see the module header).
#[kani::proof]
#[kani::stub(core::ptr::swap, swap_by_value)]
#[kani::stub(core::intrinsics::copy, copy_by_value)]
#[kani::unwind(65)]
fn sort_of_34_leaves_ties_where_libstdcxx_does() {
    let [a, b] = &SORT_34;
    check(
        reverses_ties(&a.0, &a.1),
        "the recorded order keeps equal values in position order",
    );
    let (vals, want) = &SORT_17[0];
    check(sort_gives(vals, want), "17 packets: not std::sort's order");
    let ok = sort_gives(&a.0, &a.1);
    kani::cover!(ok, "34 packets come out in std::sort's order");
    check(ok, "34 packets: not std::sort's order");
    check(sort_gives(&b.0, &b.1), "34 packets: not std::sort's order");
}

/// `sort` on the 37 packets of [`FALLBACK`], which reach `introsort_loop`'s depth limit
/// (lines 156-159), leaves them exactly where GCC 16.2.0's `std::sort` does. The input is
/// McIlroy's quicksort adversary run against the real `std::sort`: ten partitions in a row
/// split off two packets each, so with `sort`'s limit of `2 * floor(log2 37) = 10` the last
/// 17 packets go to `heap_sort` (lines 277-299). Those 17 hold the values 37, 38 and 39, with
/// ties, above every other value. libstdc++'s own two steps at a depth limit of 37, which no
/// 37 packets reach, leave them in [`FALLBACK_NEVER`], another order, so a `sort` that falls
/// back at another depth or not at all is caught; the port's copy of those two steps
/// gives [`FALLBACK_NEVER`] too, natively (see the module header).
///
/// The harness first checks that the two recorded orders differ, then heap-sorts the
/// 17-packet input of [`heap_sort_leaves_ties_where_libstdcxx_partial_sort_does`] and sorts
/// the first one of [`sort_of_17_leaves_ties_where_libstdcxx_does`], so that the check sites
/// of `heap_sort` and `sort` are reached early (see the module header). The inputs are
/// concrete; the packet buffer holds 64, so the unwind bound is 65. [`swap_by_value`] and
/// [`copy_by_value`] stand in for std's byte-level moves so that CBMC keeps the values
/// constant.
#[kani::proof]
#[kani::stub(core::ptr::swap, swap_by_value)]
#[kani::stub(core::intrinsics::copy, copy_by_value)]
#[kani::unwind(65)]
fn sort_falls_back_to_heap_sort_where_libstdcxx_does() {
    check(
        !same_indices(&FALLBACK_SORTED, &FALLBACK_NEVER),
        "the fallback does not decide where equal values land",
    );
    let (vals, want) = &HEAP_17;
    check(
        heap_sort_gives(vals, want),
        "17 packets: not std::partial_sort's order",
    );
    let (vals, want) = &SORT_17[0];
    check(sort_gives(vals, want), "17 packets: not std::sort's order");
    let ok = sort_gives(&FALLBACK, &FALLBACK_SORTED);
    kani::cover!(ok, "37 packets come out in std::sort's order");
    check(ok, "37 packets: not std::sort's order");
}

/// `heap_sort` (lines 277-299) leaves equal values exactly where GCC 16.2.0's
/// `std::partial_sort(first, last, last)` does, which is the call `__introsort_loop` makes at
/// its depth limit. Two concrete inputs: 17 packets valued in `0..3` and 18 packets valued in
/// `0..4`, so `__make_heap` meets both parities and `adjust_heap` (lines 248-273) meets equal
/// children and equal parents. [`heap_sort_of_8_and_9_tied_values_is_an_ordered_permutation`]
/// proves order and permutation over all inputs of 8 and 9 packets; this checks the tie order
/// it leaves open. The harness first checks that the 17-packet order puts some equal values
/// out of position order. The packet buffer holds 64, so the unwind bound is 65.
#[kani::proof]
#[kani::unwind(65)]
fn heap_sort_leaves_ties_where_libstdcxx_partial_sort_does() {
    let (vals, want) = &HEAP_17;
    check(
        reverses_ties(vals, want),
        "the recorded order keeps equal values in position order",
    );
    let ok = heap_sort_gives(vals, want);
    kani::cover!(ok, "17 packets come out in std::partial_sort's order");
    check(ok, "17 packets: not std::partial_sort's order");
    let (vals, want) = &HEAP_18;
    check(
        heap_sort_gives(vals, want),
        "18 packets: not std::partial_sort's order",
    );
}

/// `ArmaRng::new()` (lines 39-57) holds the words and position of a default-seeded
/// `std::mt19937_64`, which [rand.eng.mers] of the C++ standard fixes: [`SEED_STATE`] at
/// position 312, so the first draw refills. With
/// [`mt19937_64_draws_match_libstdcxx`], which starts from [`SEED_STATE`], and
/// [`randperm_and_random_order_match_armadillo_and_susier`], which starts from
/// [`REFILLED_STATE`], this chains a fresh generator to the values `randperm` draws.
///
/// The seeding loop runs 311 times and the comparison 312, so the unwind bound is 313.
#[kani::proof]
#[kani::unwind(313)]
fn from_seed_gives_libstdcxx_default_state() {
    let rng = ArmaRng::new();
    let ok = rng.at == NN && rng.drawn() == 0 && same_words(&rng.state, &SEED_STATE);
    kani::cover!(ok, "a fresh generator holds libstdc++'s seeded state");
    check(
        ok,
        "ArmaRng::new() differs from a default-seeded std::mt19937_64",
    );
}

/// `next_u64` (lines 80-92) and `refill` (lines 71-78) give the values of `std::mt19937_64`,
/// which [rand.eng.mers] fixes for a given state. First, from a state holding 0,
/// `u64::MAX`, `1 << 63`, 1, `1 << 29`, `1 << 43`, `0x5555...` and `0xAAAA...` at positions
/// 0 to 7 with the position at 0, as libstdc++'s `operator>>` sets one, draws 1 to 8 temper
/// those words without a refill. Then, from [`SEED_STATE`] at position 312, draw 1 refills:
/// draws 1 to 3 are libstdc++'s, and all 312 words after the refill equal
/// [`REFILLED_STATE`], which takes in the wrap-around reads of words `(k + 1) % 312` and
/// `(k + 156) % 312`. Draw 10000 of a default-seeded generator is the standard's
/// 9981545732273789042, which `tests::the_ten_thousandth_value_is_the_standards` checks
/// natively, across 32 refills.
///
/// The first eight draws reach `next_u64`'s check sites before the refill (see the module
/// header). Everything is concrete. The refill's loop runs 312 times, so the unwind bound is
/// 313.
#[kani::proof]
#[kani::unwind(313)]
fn mt19937_64_draws_match_libstdcxx() {
    let mut crafted = ArmaRng {
        state: [0; NN],
        at: 0,
        drawn: 0,
    };
    let mut i = 0;
    while i < CRAFTED_WORDS.len() {
        crafted.state[i] = CRAFTED_WORDS[i];
        i += 1;
    }
    let mut words = [0u64; 8];
    let mut k = 0;
    while k < words.len() {
        words[k] = crafted.next_u64();
        k += 1;
    }
    check(
        same_words(&words, &CRAFTED_FIRST),
        "draws 1-8 of the crafted state differ from std::mt19937_64",
    );

    let mut rng = ArmaRng {
        state: SEED_STATE,
        at: NN,
        drawn: 0,
    };
    let first = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
    kani::cover!(rng.at == 3, "draw 1 refilled the spent buffer");
    check(
        same_words(&first, &ENGINE_FIRST),
        "draws 1-3 differ from std::mt19937_64",
    );
    check(
        same_words(&rng.state, &REFILLED_STATE),
        "the refilled words differ from std::mt19937_64's",
    );
    check(rng.drawn() == 3, "draws not counted");
}

/// `next_u64` (lines 80-92) stays inside the state for every state with `at <= NN`, which
/// every `ArmaRng` has: `from_seed` sets `NN`, `refill` sets 0 and a draw adds 1 after
/// reading `state[at]` with `at < NN`. A spent buffer (`at == NN`) is refilled before the
/// read, and the position afterwards is in `1..=NN`, so the step keeps the invariant. The
/// 312 words are free, so `refill` (lines 71-78) runs on every state. The refill's loop
/// runs 312 times, so the unwind bound is 313.
#[kani::proof]
#[kani::unwind(313)]
fn next_u64_refills_a_spent_buffer_in_bounds() {
    let mut rng = ArmaRng {
        state: kani::any(),
        at: kani::any(),
        drawn: 0,
    };
    kani::assume(rng.at <= NN);
    let start = rng.at;
    rng.next_u64();
    let want = if start == NN { 1 } else { start + 1 };
    assert!(rng.at == want, "the position moved wrongly");
    assert!(rng.drawn() == 1, "the draw was not counted");
    kani::cover!(start == NN, "a spent buffer is refilled");
    kani::cover!(start == NN - 1, "the last word before a refill");
}

/// `randperm` (lines 104-115), `random_order` (lines 118-124) and `randi` (lines 96-99) on
/// the default stream give what Armadillo 14.2.2's `arma::randperm` and
/// `arma_rng::randi<int>` and susieR's `random_order_impl` give, in this order of calls:
/// `random_order(10, 2)`, `random_order(3, 0)`, `randperm(7)`, four times `randperm(2)`,
/// `randperm(1)`, `randperm(0)`, then three `randi`. The generator starts from
/// [`REFILLED_STATE`] at position 0, which gives the default stream from draw 1 on: a fresh
/// producer and one loaded with those words at position 0 gave the same results, and
/// [`from_seed_gives_libstdcxx_default_state`] with [`mt19937_64_draws_match_libstdcxx`]
/// show `ArmaRng::new()` reaches those words. The first two results are also what
/// `susieR:::random_order(10L, 2L)` then `random_order(7L, 1L)` gave in a fresh R process on
/// the Linux oracle (`tests::a_fresh_stream_gives_the_oracles_first_orders`). The first
/// `randperm(2)` draws a larger value first, so only the sort puts its indices in the
/// recorded order; `random_order(3, 0)` and `randperm(0)` draw nothing.
///
/// Before that sequence, a second generator from the same state runs `random_order(2, 2)`,
/// `randperm(3)`, `random_order(3, 0)`, `randperm(0)` and `randperm(1)`, which Armadillo and
/// susieR give as `[1, 0, 0, 1]`, `[0, 2, 1]`, `[]`, `[]` and `[0]` on a fresh stream. The
/// first pair is drawn larger first and the second smaller first, and `randperm(3)` moves its
/// last packet one place, so both branches of `insertion_sort` (lines 221-231), the loop of
/// `unguarded_linear_insert` (lines 210-218), `random_order`'s loop, the empty and
/// one-packet paths, `randperm` and `randi` are all reached within eight draws (see the
/// module header).
///
/// Everything is concrete. The 39 draws never reach the end of the buffer, so no refill
/// runs; the longest loop compares the 20 indices of `random_order(10, 2)`, so the unwind
/// bound is 21. [`swap_by_value`] and [`copy_by_value`] stand in for std's byte-level moves
/// so that CBMC keeps the values constant.
#[kani::proof]
#[kani::stub(core::ptr::swap, swap_by_value)]
#[kani::stub(core::intrinsics::copy, copy_by_value)]
#[kani::unwind(21)]
fn randperm_and_random_order_match_armadillo_and_susier() {
    let mut warm = ArmaRng {
        state: REFILLED_STATE,
        at: 0,
        drawn: 0,
    };
    let pairs = warm.random_order(2, 2);
    kani::cover!(
        same_indices(&pairs, &[1, 0, 0, 1]),
        "one two-packet sort swaps and the next does not"
    );
    check(
        same_indices(&pairs, &[1, 0, 0, 1]),
        "random_order(2, 2) differs from susieR's",
    );
    check(
        same_indices(&warm.randperm(3), &[0, 2, 1]),
        "randperm(3) differs",
    );
    check(
        warm.random_order(3, 0).is_empty(),
        "random_order(3, 0) drew",
    );
    check(warm.randperm(0).is_empty(), "randperm(0) differs");
    check(same_indices(&warm.randperm(1), &[0]), "randperm(1) differs");
    let mut rng = ArmaRng {
        state: REFILLED_STATE,
        at: 0,
        drawn: 0,
    };
    check(
        same_indices(&rng.random_order(10, 2), &ORDER_10_2),
        "random_order(10, 2) differs from susieR's",
    );
    check(rng.random_order(3, 0).is_empty(), "random_order(3, 0) drew");
    check(
        same_indices(&rng.randperm(7), &[3, 5, 0, 4, 1, 6, 2]),
        "randperm(7) differs",
    );
    check(
        same_indices(&rng.randperm(2), &[1, 0]),
        "the first randperm(2) differs",
    );
    check(
        same_indices(&rng.randperm(2), &[0, 1]),
        "the second randperm(2) differs",
    );
    check(
        same_indices(&rng.randperm(2), &[0, 1]),
        "the third randperm(2) differs",
    );
    check(
        same_indices(&rng.randperm(2), &[0, 1]),
        "the fourth randperm(2) differs",
    );
    check(same_indices(&rng.randperm(1), &[0]), "randperm(1) differs");
    check(rng.randperm(0).is_empty(), "randperm(0) differs");
    check(
        rng.drawn() == 36,
        "the perms drew the wrong number of values",
    );
    let [r0, r1, r2] = RANDI_AFTER;
    check(
        rng.randi() == r0,
        "randi 1 differs from arma_rng::randi<int>",
    );
    check(
        rng.randi() == r1,
        "randi 2 differs from arma_rng::randi<int>",
    );
    check(
        rng.randi() == r2,
        "randi 3 differs from arma_rng::randi<int>",
    );
}

/// Stands in for `core::ptr::swap` in the concrete `sort` harnesses: the two values change
/// places through typed reads and writes. `ptr::swap` moves the same values through a
/// `MaybeUninit` buffer with byte copies, which CBMC does not fold back to constants, so with
/// it a concrete input still makes every comparison after a swap symbolic and the recursion
/// unrolls as for a free input. `slice::swap` passes two element pointers, equal or disjoint.
#[allow(unsafe_code)]
unsafe fn swap_by_value<T>(x: *mut T, y: *mut T) {
    // SAFETY: `x` and `y` are valid for reads and writes of a `T`, as `ptr::swap` requires.
    unsafe {
        let t = std::ptr::read(x);
        std::ptr::write(x, std::ptr::read(y));
        std::ptr::write(y, t);
    }
}

/// Stands in for `core::intrinsics::copy`, which `copy_within` calls: `memmove` of `count`
/// values, one typed value at a time, in the direction that reads each value before it is
/// overwritten.
#[allow(unsafe_code)]
unsafe fn copy_by_value<T>(src: *const T, dst: *mut T, count: usize) {
    // SAFETY: `src` and `dst` are valid for `count` values, as `ptr::copy` requires.
    unsafe {
        if dst.cast_const() <= src {
            for i in 0..count {
                dst.add(i).write(src.add(i).read());
            }
        } else {
            for i in (0..count).rev() {
                dst.add(i).write(src.add(i).read());
            }
        }
    }
}
