//! Armadillo's own random generator and `randperm`, which `mr.ash(update.order = "random")`
//! draws its update order from.
//!
//! Derived from: Armadillo 14.2.2 `arma_rng.hpp` (`arma_rng::get_producer`, `arma_rng::randi`)
//! and `fn_randperm.hpp` (`internal_randperm_helper`); libstdc++ 13 `bits/random.tcc`
//! (`mersenne_twister_engine`), `bits/stl_algo.h` (`std::sort`) and `bits/stl_heap.h`;
//! susieR 2.0.0 `src/mr_ash.h` (`random_order_impl`).
//!
//! The generator is a `std::mt19937_64` that lives for the whole R process. It starts from the
//! engine's default seed 5489 on R's main thread, R's `set.seed` never reaches it, and every
//! `randperm` call continues it. So the order `mr.ash` gets depends on how many values the
//! process drew before. [`ArmaRng`] is that stream as a value: a new one is a new R process.

const NN: usize = 312;
const MM: usize = 156;
const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
const UPPER: u64 = 0xFFFF_FFFF_8000_0000;
const LOWER: u64 = 0x7FFF_FFFF;

/// `std::mt19937_64`, the 64-bit Mersenne Twister.
#[derive(Clone, Debug)]
pub struct ArmaRng {
    state: [u64; NN],
    at: usize,
    drawn: u64,
}

impl Default for ArmaRng {
    fn default() -> ArmaRng {
        ArmaRng::new()
    }
}

impl ArmaRng {
    /// `std::mt19937_64::default_seed`, which Armadillo seeds the first thread's generator with.
    pub const DEFAULT_SEED: u64 = 5489;

    /// The generator as a fresh R process holds it.
    pub fn new() -> ArmaRng {
        ArmaRng::from_seed(ArmaRng::DEFAULT_SEED)
    }

    pub fn from_seed(seed: u64) -> ArmaRng {
        let mut state = [0u64; NN];
        state[0] = seed;
        for i in 1..NN {
            let prev = state[i - 1];
            state[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        ArmaRng {
            state,
            at: NN,
            drawn: 0,
        }
    }

    /// How many values the generator has produced, which is its position in the stream.
    pub fn drawn(&self) -> u64 {
        self.drawn
    }

    /// Moves the stream on by `n` values, as `n` draws would.
    pub fn discard(&mut self, n: u64) {
        for _ in 0..n {
            self.next_u64();
        }
    }

    fn refill(&mut self) {
        for k in 0..NN {
            let y = (self.state[k] & UPPER) | (self.state[(k + 1) % NN] & LOWER);
            let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
            self.state[k] = self.state[(k + MM) % NN] ^ (y >> 1) ^ mag;
        }
        self.at = 0;
    }

    pub fn next_u64(&mut self) -> u64 {
        if self.at >= NN {
            self.refill();
        }
        let mut x = self.state[self.at];
        self.at += 1;
        self.drawn += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^= x >> 43;
        x
    }

    /// `arma_rng::randi<int>()`: the engine's value scaled into `[0, INT_MAX]` in double
    /// precision and truncated.
    pub fn randi(&mut self) -> i32 {
        const SCALE: f64 = i32::MAX as f64 / u64::MAX as f64;
        (self.next_u64() as f64 * SCALE) as i32
    }

    /// `arma::randperm(n)`: one `randi` per position, then the positions in ascending order of
    /// their values by `std::sort`, which is not stable, so equal values land as libstdc++'s
    /// introsort leaves them.
    pub fn randperm(&mut self, n: usize) -> Vec<usize> {
        let mut packets: Vec<Packet> = (0..n)
            .map(|index| Packet {
                val: self.randi(),
                index,
            })
            .collect();
        if n >= 2 {
            sort(&mut packets);
        }
        packets.into_iter().map(|p| p.index).collect()
    }

    /// susieR's `random_order(p, numiter)`: `numiter` permutations of `0..p`, end to end.
    pub fn random_order(&mut self, p: usize, numiter: usize) -> Vec<usize> {
        let mut order = Vec::with_capacity(p * numiter);
        for _ in 0..numiter {
            order.extend(self.randperm(p));
        }
        order
    }
}

/// `arma_sort_index_packet<int>`.
#[derive(Clone, Copy, Debug)]
struct Packet {
    val: i32,
    index: usize,
}

/// `arma_sort_index_helper_ascend<int>`.
#[inline(always)]
fn less(a: Packet, b: Packet) -> bool {
    a.val < b.val
}

/// `_S_threshold` of `bits/stl_algo.h`: ranges this short are left to the insertion sort.
const THRESHOLD: usize = 16;

/// `std::sort`: `__introsort_loop` with a depth limit of `2 * floor(log2(n))`, then
/// `__final_insertion_sort`.
fn sort(v: &mut [Packet]) {
    if v.is_empty() {
        return;
    }
    let depth = 2 * v.len().ilog2() as usize;
    introsort_loop(v, 0, v.len(), depth);
    final_insertion_sort(v);
}

fn introsort_loop(v: &mut [Packet], first: usize, mut last: usize, mut depth: usize) {
    while last - first > THRESHOLD {
        if depth == 0 {
            heap_sort(&mut v[first..last]);
            return;
        }
        depth -= 1;
        let cut = partition_pivot(v, first, last);
        introsort_loop(v, cut, last, depth);
        last = cut;
    }
}

/// `__unguarded_partition_pivot`: the median of the second, middle and last elements goes to
/// the front as the pivot, then `__unguarded_partition` splits the rest around it.
fn partition_pivot(v: &mut [Packet], first: usize, last: usize) -> usize {
    let mid = first + (last - first) / 2;
    let (a, b, c) = (first + 1, mid, last - 1);
    // `__move_median_to_first`.
    let median = if less(v[a], v[b]) {
        if less(v[b], v[c]) {
            b
        } else if less(v[a], v[c]) {
            c
        } else {
            a
        }
    } else if less(v[a], v[c]) {
        a
    } else if less(v[b], v[c]) {
        c
    } else {
        b
    };
    v.swap(first, median);

    let pivot = v[first];
    let mut lo = first + 1;
    let mut hi = last;
    loop {
        while less(v[lo], pivot) {
            lo += 1;
        }
        hi -= 1;
        while less(pivot, v[hi]) {
            hi -= 1;
        }
        if lo >= hi {
            return lo;
        }
        v.swap(lo, hi);
        lo += 1;
    }
}

/// `__unguarded_linear_insert`: the caller guarantees an element not above `v[at]` to its left.
fn unguarded_linear_insert(v: &mut [Packet], at: usize) {
    let val = v[at];
    let mut hole = at;
    while less(val, v[hole - 1]) {
        v[hole] = v[hole - 1];
        hole -= 1;
    }
    v[hole] = val;
}

/// `__insertion_sort`.
fn insertion_sort(v: &mut [Packet]) {
    for i in 1..v.len() {
        if less(v[i], v[0]) {
            let val = v[i];
            v.copy_within(0..i, 1);
            v[0] = val;
        } else {
            unguarded_linear_insert(v, i);
        }
    }
}

/// `__final_insertion_sort`: past the first 16 elements the smallest so far is already to the
/// left of each element, so the inner loop runs without a bound.
fn final_insertion_sort(v: &mut [Packet]) {
    if v.len() > THRESHOLD {
        insertion_sort(&mut v[..THRESHOLD]);
        for i in THRESHOLD..v.len() {
            unguarded_linear_insert(v, i);
        }
    } else {
        insertion_sort(v);
    }
}

/// `__adjust_heap`: sifts the hole at `hole` down to a leaf, then `__push_heap` carries `value`
/// back up from there.
fn adjust_heap(v: &mut [Packet], mut hole: usize, len: usize, value: Packet) {
    let top = hole;
    let mut child = hole;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if less(v[child], v[child - 1]) {
            child -= 1;
        }
        v[hole] = v[child];
        hole = child;
    }
    if len & 1 == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        v[hole] = v[child - 1];
        hole = child - 1;
    }
    while hole > top {
        let parent = (hole - 1) / 2;
        if !less(v[parent], value) {
            break;
        }
        v[hole] = v[parent];
        hole = parent;
    }
    v[hole] = value;
}

/// `__partial_sort(first, last, last)`, the fallback of `__introsort_loop` at depth 0:
/// `__make_heap`, then `__sort_heap`.
fn heap_sort(v: &mut [Packet]) {
    let len = v.len();
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[parent];
        adjust_heap(v, parent, len, value);
        if parent == 0 {
            break;
        }
        parent -= 1;
    }
    let mut last = len;
    while last > 1 {
        last -= 1;
        // `__pop_heap(first, last, last)`.
        let value = v[last];
        v[last] = v[0];
        adjust_heap(v, 0, last, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 10000th value of a default `std::mt19937_64`, which the C++ standard fixes.
    #[test]
    fn the_ten_thousandth_value_is_the_standards() {
        let mut rng = ArmaRng::new();
        rng.discard(9999);
        assert_eq!(rng.next_u64(), 9_981_545_732_273_789_042);
        assert_eq!(rng.drawn(), 10_000);
    }

    /// `susieR:::random_order(10L, 2L)` then `random_order(7L, 1L)` in a fresh R process on the
    /// oracle.
    #[test]
    fn a_fresh_stream_gives_the_oracles_first_orders() {
        let mut rng = ArmaRng::new();
        assert_eq!(
            rng.random_order(10, 2),
            [4, 7, 1, 6, 9, 5, 8, 2, 0, 3, 2, 9, 0, 7, 6, 4, 3, 1, 8, 5]
        );
        assert_eq!(rng.randperm(7), [3, 5, 0, 4, 1, 6, 2]);
    }

    fn packets(vals: &[i32]) -> Vec<Packet> {
        vals.iter()
            .enumerate()
            .map(|(index, &val)| Packet { val, index })
            .collect()
    }

    #[test]
    fn sort_orders_every_length_and_keeps_every_index() {
        let mut rng = ArmaRng::from_seed(7);
        for n in [0usize, 1, 2, 15, 16, 17, 33, 100, 1000] {
            // Few distinct values, so ties are everywhere.
            let vals: Vec<i32> = (0..n).map(|_| rng.randi() % 5).collect();
            let mut v = packets(&vals);
            sort(&mut v);
            assert!(v.windows(2).all(|w| w[0].val <= w[1].val), "n = {n}");
            let mut seen: Vec<usize> = v.iter().map(|p| p.index).collect();
            seen.sort_unstable();
            assert!(seen.iter().copied().eq(0..n), "n = {n}");
            assert!(v.iter().all(|p| vals[p.index] == p.val), "n = {n}");
        }
    }

    #[test]
    fn the_heap_fallback_sorts() {
        let mut rng = ArmaRng::from_seed(11);
        for n in [2usize, 3, 4, 17, 18, 101] {
            let vals: Vec<i32> = (0..n).map(|_| rng.randi() % 9).collect();
            let mut v = packets(&vals);
            heap_sort(&mut v);
            assert!(v.windows(2).all(|w| w[0].val <= w[1].val), "n = {n}");
        }
    }
}

#[cfg(kani)]
mod proofs;
