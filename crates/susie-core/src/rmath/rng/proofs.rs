//! Original work: Kani verification harnesses for rmath/rng.rs.

// The harnesses in `proofs` check R's random-number helpers in this file.
// Source read at 9fc0ebdf, which made the position-625 fix in `from_state` (line 66) and
// `genrand` (lines 75-77).
//
// No harness checks the stream itself: `MATRIX_A`, the tempering masks and `set_seed`'s
// scrambling rest on the oracle tests in `tests/rng.rs`, which compare draws and `.Random.seed`
// with R 4.5.2. No harness calls `from_state` (63-71), `sgenrand` (150-159) or the `sample2`
// hash-set branch of `sample_int` (240-254) either. The oracle fixtures pin the hash-set branch:
// a harness of it, with `unif_index` stubbed and a fixed-key hasher, drove cbmc past 28 GB within
// three minutes and was stopped. `seed_positions_past_the_end_draw_as_r_does` pins the
// position-625 fix's `from_state` half and the value position 625 draws: four harnesses that ran
// `sgenrand` and asserted that value were stopped with kani-driver at 23 to 90 GB, for a cause
// not established.
//
// - `rbits_keeps_the_low_bits_of_its_chunks`: `rbits` (lines 115-123) through `unif_rand`
//   (102-111), `genrand` (73-99), `chunk16` (162-164), `combine_chunk` (168-170) and `mask_bits`
//   (173-176), from any 624 words at position 0, for `bits: u32 <= 52`. That bound is an
//   assumption: `unif_index` (131-145) returns before drawing for a NaN bound or one above 2^52
//   (135-137), and `index_bits` (179-181) then gives at most 52 only if the system `log2` is
//   exact at 2^52. The expected value applies `chunk16` to the same draws from a clone.
// - `mask_bits_never_panics_at_any_width`: `mask_bits` (173-176) for any `i64` value and any
//   `u32` width, the widths above 52 included, which ac5069c5 made it take without overflow.
// - `chunk16_of_an_open_unit_draw_fits_16_bits`: `chunk16` (162-164) for any `f64` strictly
//   between 0 and 1, the draws `unif_rand_draws_inside_the_open_unit_interval` checks.
// - `unif_rand_draws_inside_the_open_unit_interval`: `unif_rand` (102-111) and `genrand` from any
//   word at position 0. The tempering (94-97) maps only the zero word to 0, and `genrand` tops
//   out at 1 - 2^-32, so the clamp at 1 (106-107) is unreachable and has no cover.
// - `unif_index_returns_the_first_draw_below_a_whole_bound`: `unif_index` (131-145) and `rbits`
//   for a whole bound `dn`, 1 to 2^52, from any 624 words at position 0. Two assumptions: one of
//   the stream's first two `rbits` draws is below `dn`, which bounds the rejection loop (139-144)
//   to two rounds; and `index_bits` is stubbed by `index_bits_exact`, the exact `ceil(log2(dn))`,
//   so the check does not rest on Kani's model of `log2`. The system `log2` can round that count
//   down for a bound just above a power of two past 2^48; the result stays below `dn` at any count.
// - `unif_index_draws_nothing_for_a_bound_it_rejects`: `unif_index` (132-137) for any `f64` that
//   is NaN, at most 0 or above 2^52. `rbits` is stubbed by `rbits_never_runs`, which panics, so a
//   pass proves no such bound draws. ac5069c5 added the guard for NaN and bounds above 2^52.
// - `partial_shuffle_emits_distinct_values_in_draw_order`: `shuffle_into` (216-224) on a pool of
//   the values `0..n`, as `partial_shuffle` (207-212) builds it, with `n <= 6`, a bound of this
//   model, and `size <= n`, which `sample_int` checks before it shuffles (255-257). Each draw is
//   any `usize` below the values left. That range is an assumption: `sample_int` draws with
//   `unif_index` (259-261), which `unif_index_returns_the_first_draw_below_a_whole_bound` checks.
// - `genrand_indexes_inside_the_state`: `genrand` (73-99) from any 624 `u32` words and any
//   position up to `i32::MAX`. `set_seed` (33-49) sets 624, `from_state` (63-71) keeps a position
//   from 1 to `i32::MAX`, and `genrand` leaves one from 1 to 624, so the assumed range is wider
//   than any of them gives. `sgenrand` (150-159) is stubbed by `any_words`, which records its seed
//   and returns any 624 words, the ones `sgenrand(4357)` writes included. The harness checks that
//   `genrand` seeds with 4357 at position 625 (75-77) and nowhere else, not that the seeded words
//   replace the state before regeneration; the oracle test above pins that. An unstubbed version
//   without the seed check passed once in 1017 s, with 13.5 GB resident at peak; this one passed
//   in 105 to 135 s, and mutate.py runs it three times.

use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// `rbits`, R's `for (n = 0; n <= bits; n += 16)`, takes `bits / 16 + 1` draws, so 16 bits
/// take two, and returns the low `bits` bits of their 16-bit chunks read as base-65536 digits,
/// the first draw most significant.
#[kani::proof]
#[kani::unwind(5)]
fn rbits_keeps_the_low_bits_of_its_chunks() {
    let mut rng = MersenneTwister {
        mt: kani::any(),
        mti: 0,
    };
    let bits: u32 = kani::any();
    kani::assume(bits <= 52);
    let mut draws = rng.clone();
    let r = rng.rbits(bits);
    let chunks = bits as usize / 16 + 1;
    assert!(rng.mti == chunks, "rbits took the wrong number of draws");
    let mut digits = 0u64;
    let mut first = 0;
    for i in 0..chunks {
        let c = chunk16(draws.unif_rand());
        if i == 0 {
            first = c;
        }
        digits = (digits << 16) | c as u64;
    }
    assert!(
        r == (digits & ((1u64 << bits) - 1)) as f64,
        "rbits kept the wrong bits"
    );
    kani::cover!(bits == 16 && rng.mti == 2, "16 bits take two draws");
    kani::cover!(
        chunks == 4 && first >= 0x8000,
        "four chunks wrap past i64::MAX"
    );
    kani::cover!(
        bits == 52 && r == ((1u64 << 52) - 1) as f64,
        "the widest mask keeps all 52 bits"
    );
}

/// `mask_bits` at every width, past the 52 bits `unif_index` asks for: it never panics, and
/// the result is non-negative and at most `2^bits`. Past 53 bits the conversion to `f64` can
/// round the largest masked value up to `2^bits` itself, so the bound is not strict.
#[kani::proof]
#[kani::unwind(1)]
fn mask_bits_never_panics_at_any_width() {
    let v: i64 = kani::any();
    let bits: u32 = kani::any();
    let r = mask_bits(v, bits);
    assert!(r >= 0.0);
    if bits < 64 {
        assert!(r <= (1u64 << bits) as f64);
    }
    kani::cover!(bits == 63, "the widest mask that clears a bit");
    kani::cover!(bits >= 64, "a width that clears no bit");
}

/// Every draw `unif_rand` can return maps to a 16-bit chunk.
#[kani::proof]
#[kani::unwind(1)]
fn chunk16_of_an_open_unit_draw_fits_16_bits() {
    let u: f64 = kani::any();
    kani::assume(u > 0.0 && u < 1.0);
    assert!((0..65536).contains(&chunk16(u)));
    kani::cover!(chunk16(u) == 0, "the smallest draws take chunk 0");
    kani::cover!(chunk16(u) == 65535, "the largest draws take the top chunk");
}

/// `unif_rand` draws inside the open interval (0, 1) from any word: the zero word, the only
/// one the tempering maps to 0, draws R's `fixup` value `0.5 * i2_32m1`.
#[kani::proof]
#[kani::unwind(2)]
fn unif_rand_draws_inside_the_open_unit_interval() {
    let mut rng = MersenneTwister {
        mt: kani::any(),
        mti: 0,
    };
    let word = rng.mt[0];
    let u = rng.unif_rand();
    assert!(u > 0.0 && u < 1.0, "a draw left (0, 1)");
    if word == 0 {
        assert!(
            u == 0.5 * I2_32M1,
            "the zero word did not draw 0.5 * i2_32m1"
        );
    }
    kani::cover!(word == 0, "the zero word draws 0.5 * i2_32m1");
    kani::cover!(
        u == 1.0 - TWO_POW_M32,
        "the largest draw, 1 - 2^-32, stays below 1"
    );
}

/// Stands in for `index_bits`, which takes `ceil(log2(dn))` from the system libm: the same
/// count for a whole `dn >= 1`, computed exactly as the bit length of `dn - 1`. It is 0 at
/// `dn = 1` and `k` at `dn = 2^k`.
fn index_bits_exact(dn: f64) -> u32 {
    u64::BITS - (dn as u64).saturating_sub(1).leading_zeros()
}

/// `unif_index` returns the first `rbits` draw below a whole bound, after exactly the draws
/// up to it. A draw equal to the bound is rejected, so the result lies in `[0, dn)`.
#[kani::proof]
#[kani::stub(super::index_bits, index_bits_exact)]
#[kani::unwind(5)]
fn unif_index_returns_the_first_draw_below_a_whole_bound() {
    let k: u64 = kani::any();
    kani::assume(k >= 1 && k <= 1 << 52);
    let dn = k as f64;
    let mut rng = MersenneTwister {
        mt: kani::any(),
        mti: 0,
    };
    let bits = index_bits(dn);
    let mut draws = rng.clone();
    let first = draws.rbits(bits);
    let after_first = draws.mti;
    let second = draws.rbits(bits);
    let after_second = draws.mti;
    kani::assume(first < dn || second < dn);
    let r = rng.unif_index(dn);
    let (want, taken) = if first < dn {
        (first, after_first)
    } else {
        (second, after_second)
    };
    assert!(
        r == want && rng.mti == taken,
        "unif_index did not stop at the first draw below the bound"
    );
    assert!(0.0 <= r && r < dn, "unif_index left [0, dn)");
    kani::cover!(first == dn, "a draw equal to the bound is rejected");
    kani::cover!(k == 1 << 52, "the largest bound draws four chunks");
}

/// Stands in for `rbits` where a draw is the failure.
fn rbits_never_runs(_: &mut MersenneTwister, _: u32) -> f64 {
    panic!("unif_index drew for a bound it rejects")
}

/// `unif_index` returns without drawing for a bound it rejects: 0 for a bound of zero or
/// less, as R does, and NaN for a NaN bound or one above 2^52. Before ac5069c5 a NaN bound
/// drew forever.
#[kani::proof]
#[kani::stub(super::MersenneTwister::rbits, rbits_never_runs)]
#[kani::unwind(2)]
fn unif_index_draws_nothing_for_a_bound_it_rejects() {
    let dn: f64 = kani::any();
    kani::assume(dn.is_nan() || dn <= 0.0 || dn > (1u64 << 52) as f64);
    let mut rng = MersenneTwister { mt: [0; N], mti: 0 };
    let r = rng.unif_index(dn);
    if dn <= 0.0 {
        assert!(r == 0.0, "a bound of zero or less did not return 0");
    } else {
        assert!(
            r.is_nan(),
            "a NaN bound or one above 2^52 did not return NaN"
        );
    }
    kani::cover!(dn.is_nan(), "a NaN bound");
    kani::cover!(dn == f64::INFINITY, "an infinite bound");
    kani::cover!(
        dn == (1u64 << 52) as f64 + 1.0,
        "the first whole bound above 2^52"
    );
    kani::cover!(dn == 0.0, "a bound of zero");
}

/// `sample`'s draw loop, R's `y[i] = x[j] + 1; x[j] = x[--n]`: with every draw in range,
/// indexing never panics, the result holds `size` distinct values below `n`, and each value
/// comes out at the step that drew it: a slot no earlier step drew still holds its own value.
#[kani::proof]
#[kani::unwind(8)]
fn partial_shuffle_emits_distinct_values_in_draw_order() {
    const MAX: usize = 6;
    let n: usize = kani::any();
    let size: usize = kani::any();
    kani::assume(n <= MAX && size <= n);
    let mut pool = [0usize; MAX];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = i;
    }
    let mut out = [usize::MAX; MAX];
    let mut drawn = [usize::MAX; MAX];
    let mut draws = 0;
    shuffle_into(&mut pool[..n], &mut out[..size], |left| {
        let j: usize = kani::any();
        kani::assume(j < left);
        drawn[draws] = j;
        draws += 1;
        j
    });
    assert!(draws == size, "one draw per value");
    for i in 0..size {
        assert!(out[i] < n);
        for k in 0..i {
            assert!(out[k] != out[i]);
        }
        if !drawn[..i].contains(&drawn[i]) {
            assert!(out[i] == drawn[i], "a value came out at another step");
        }
    }
    kani::cover!(
        n == MAX && size == MAX,
        "every value of the largest pool is drawn"
    );
    kani::cover!(
        n >= 3 && size >= 2 && out[0] == 0 && out[1] == n - 1,
        "the last value, moved into a drawn slot, is drawn from there"
    );
}

/// The seed `any_words` was called with: 0 until it runs, a seed `genrand` never passes.
static SEED: AtomicU32 = AtomicU32::new(0);

/// Stands in for `sgenrand` in the `genrand` harness: records the seed and returns any 624
/// words, which include the ones `sgenrand(4357)` writes.
fn any_words(seed: u32) -> [u32; N] {
    SEED.store(seed, Ordering::Relaxed);
    kani::any()
}

/// The state regeneration and tempering index `mt` only inside its 624 words, from any
/// state and any position R's `.Random.seed` can hold, and R's `mt[mti++]` leaves the
/// position one word on, or at 1 after regenerating, having tempered word 0. Only position
/// 625, which `MT_genrand` reads as never seeded, seeds the words, with `MT_sgenrand(4357)`.
#[kani::proof]
#[kani::stub(super::sgenrand, any_words)]
#[kani::unwind(626)]
fn genrand_indexes_inside_the_state() {
    let mut rng = MersenneTwister {
        mt: kani::any(),
        mti: kani::any(),
    };
    kani::assume(rng.mti <= i32::MAX as usize);
    let start = rng.mti;
    let u = rng.genrand();
    assert!(
        rng.mti == if start >= N { 1 } else { start + 1 },
        "genrand left the wrong position"
    );
    assert!(
        SEED.load(Ordering::Relaxed) == if start == N + 1 { 4357 } else { 0 },
        "genrand seeded where R does not, or not with 4357"
    );
    assert!((0.0..1.0).contains(&u));
    kani::cover!(start == N, "a spent state is regenerated");
    kani::cover!(
        start == N + 1,
        "an unseeded state is seeded, then regenerated"
    );
    kani::cover!(start > N + 1, "a position further past the end is spent");
    kani::cover!(
        start == N - 1,
        "the last word is tempered without regenerating"
    );
}
