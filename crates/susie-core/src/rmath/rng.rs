//! R's default generator, `RNGkind("Mersenne-Twister", "Inversion", "Rejection")`, and
//! `sample()` without replacement.
//!
//! Derived from: R 4.5.2 `src/main/RNG.c` (`RNG_Init`, `FixupSeeds`, `MT_genrand`, `fixup`,
//! `unif_rand`, `rbits`, `R_unif_index`), `src/main/random.c` (`do_sample`),
//! `src/main/unique.c` (`do_sample2`) and `src/library/base/R/sample.R`.

use std::collections::HashSet;
use std::fmt;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;
/// `i2_32m1`, approximately `1 / (2^32 - 1)`.
const I2_32M1: f64 = 2.328_306_437_080_797e-10;
/// `2^-32`, which `MT_genrand` scales its 32-bit output by.
const TWO_POW_M32: f64 = 2.328_306_436_538_696_3e-10;

/// The Mersenne-Twister state R keeps in `.Random.seed`.
#[derive(Clone)]
pub struct MersenneTwister {
    mt: [u32; N],
    /// R's `mti`, stored as `dummy[0]`: the next word of `mt` to temper, `N` or more when spent,
    /// and `N + 1` when the words were never seeded.
    mti: usize,
}

impl MersenneTwister {
    /// `set.seed(seed)`: fifty rounds of `seed = 69069 * seed + 1`, then one more round per
    /// state word, with `mti` set so the first draw regenerates the state.
    pub fn set_seed(seed: i32) -> MersenneTwister {
        let lcg = |s: u32| s.wrapping_mul(69069).wrapping_add(1);
        let mut s = seed as u32;
        for _ in 0..50 {
            s = lcg(s);
        }
        // RNG_Init fills dummy[0..625]; dummy[0] (mti) is then reset to 624 by FixupSeeds.
        s = lcg(s);
        let mut mt = [0u32; N];
        for w in &mut mt {
            s = lcg(s);
            *w = s;
        }
        // FixupSeeds would reseed from the clock if every word were zero, which no seed reaches:
        // consecutive LCG outputs are never both zero.
        MersenneTwister { mt, mti: N }
    }

    /// `.Random.seed[-1]`: `mti` followed by the 624 state words, as R's signed integers.
    pub fn state(&self) -> Vec<i32> {
        std::iter::once(self.mti as i32)
            .chain(self.mt.iter().map(|&w| w as i32))
            .collect()
    }

    /// The generator at a state [`MersenneTwister::state`] returned, or `None` when `state`
    /// is not a position and 624 words. R keeps a positive position as given, and `MT_genrand`
    /// reads one past the end as spent, except 625, which makes it seed the words with 4357
    /// first. `FixupSeeds` turns a position of zero into 624. R reads a negative position before
    /// the state, which is undefined; here it means spent.
    pub fn from_state(state: &[i32]) -> Option<MersenneTwister> {
        let (&mti, words) = state.split_first()?;
        let words: &[i32; N] = words.try_into().ok()?;
        let mti = usize::try_from(mti).ok().filter(|&m| m >= 1).unwrap_or(N);
        Some(MersenneTwister {
            mt: words.map(|s| s as u32),
            mti,
        })
    }

    fn genrand(&mut self) -> f64 {
        let mag01 = |y: u32| if y & 1 == 0 { 0 } else { MATRIX_A };
        if self.mti == N + 1 {
            self.mt = sgenrand(4357);
        }
        let mt = &mut self.mt;
        if self.mti >= N {
            for kk in 0..N - M {
                let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01(y);
            }
            for kk in N - M..N - 1 {
                let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ mag01(y);
            }
            let y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01(y);
            self.mti = 0;
        }
        let mut y = mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        f64::from(y) * TWO_POW_M32
    }

    /// `unif_rand()`: a draw in the open interval (0, 1).
    pub fn unif_rand(&mut self) -> f64 {
        let x = self.genrand();
        if x <= 0.0 {
            0.5 * I2_32M1
        } else if 1.0 - x <= 0.0 {
            1.0 - 0.5 * I2_32M1
        } else {
            x
        }
    }

    /// `rbits(bits)`: a uniform integer below `2^bits`, built from 16-bit chunks. The loop runs
    /// while `n <= bits`, so `bits = 16` takes two chunks.
    fn rbits(&mut self, bits: u32) -> f64 {
        let mut v = 0i64;
        let mut n = 0;
        while n <= bits {
            v = combine_chunk(v, chunk16(self.unif_rand()));
            n += 16;
        }
        mask_bits(v, bits)
    }

    /// `R_unif_index(dn)` under `sample.kind = "Rejection"`: a uniform integer in `[0, dn)`,
    /// drawn from the integers below the next power of two and rejected until it lands.
    ///
    /// R's callers pass whole numbers. For `0 < dn < 1` R's C shifts by a negative bit count,
    /// which is undefined; this returns 0 after one draw.
    /// A missing bound or a bound above R's maximum vector length returns NaN without drawing.
    pub fn unif_index(&mut self, dn: f64) -> f64 {
        if dn <= 0.0 {
            return 0.0;
        }
        if dn.is_nan() || dn > (1u64 << 52) as f64 {
            return f64::NAN;
        }
        let bits = index_bits(dn);
        loop {
            let dv = self.rbits(bits);
            if dn > dv {
                return dv;
            }
        }
    }
}

/// `MT_sgenrand(seed)`: each word takes the high halves of two successive `69069 * seed + 1`
/// values.
fn sgenrand(mut seed: u32) -> [u32; N] {
    let mut mt = [0u32; N];
    for w in &mut mt {
        *w = seed & 0xffff_0000;
        seed = seed.wrapping_mul(69069).wrapping_add(1);
        *w |= (seed & 0xffff_0000) >> 16;
        seed = seed.wrapping_mul(69069).wrapping_add(1);
    }
    mt
}

/// `(int) floor(u * 65536)` for a draw `u` in (0, 1).
pub fn chunk16(u: f64) -> i32 {
    (u * 65536.0).floor() as i32
}

/// `v = 65536 * v + v1` in `int_least64_t`. Four chunks can pass `i64::MAX`, where gcc's code
/// wraps, so this wraps too; the mask then keeps only the low bits.
pub fn combine_chunk(v: i64, v1: i32) -> i64 {
    v.wrapping_mul(65536).wrapping_add(i64::from(v1))
}

/// `(double) (v & ((1 << bits) - 1))`. `bits` is at most 52 for any `dn` R accepts.
pub fn mask_bits(v: i64, bits: u32) -> f64 {
    let mask = 1u64.checked_shl(bits).unwrap_or(0).wrapping_sub(1);
    (v as u64 & mask) as f64
}

/// `(int) ceil(log2(dn))` for `dn >= 1`, through the system libm as in R.
pub fn index_bits(dn: f64) -> u32 {
    dn.log2().ceil() as u32
}

/// An argument `sample.int` rejects, with R's error text as its `Display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleError {
    InvalidFirstArgument,
    LargerThanPopulation,
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            SampleError::InvalidFirstArgument => "invalid first argument",
            SampleError::LargerThanPopulation => {
                "cannot take a sample larger than the population when 'replace = FALSE'"
            }
        })
    }
}

impl std::error::Error for SampleError {}

/// The draw loop of `do_sample` without replacement: take index `j` from `draw(remaining)`,
/// emit the value stored there, and move the last remaining value into its slot.
///
/// `draw(n)` must return an integer in `[0, n)`.
pub fn partial_shuffle(n: usize, size: usize, draw: impl FnMut(usize) -> usize) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    let mut out = vec![0; size];
    shuffle_into(&mut pool, &mut out, draw);
    out
}

/// The loop of [`partial_shuffle`] over caller-owned storage: `pool` holds `0..n` and receives
/// the shuffled remainder, `out` receives one value per draw.
fn shuffle_into(pool: &mut [usize], out: &mut [usize], mut draw: impl FnMut(usize) -> usize) {
    let mut left = pool.len();
    for o in out.iter_mut() {
        let j = draw(left);
        *o = pool[j];
        left -= 1;
        pool[j] = pool[left];
    }
}

/// `sample.int(n, size)` without replacement and without weights, as 0-based indices: R's
/// result minus one.
///
/// Above 1e7, with `size <= n / 2`, R draws with a hash set instead (`sample2`) and gets a
/// different stream from the same seed; this follows it.
pub fn sample_int(
    rng: &mut MersenneTwister,
    n: f64,
    size: usize,
) -> Result<Vec<usize>, SampleError> {
    let k = size as f64;
    if !(0.0..=4.5e15).contains(&n) || (size > 0 && n == 0.0) {
        return Err(SampleError::InvalidFirstArgument);
    }
    if n > 1e7 && k <= n / 2.0 {
        let mut seen = HashSet::with_capacity(size);
        let mut out = Vec::with_capacity(size);
        for _ in 0..size {
            let mut v = 0.0;
            for _ in 0..100 {
                v = rng.unif_index(n) + 1.0;
                if seen.insert(v.to_bits()) {
                    break;
                }
            }
            out.push(v as usize - 1);
        }
        return Ok(out);
    }
    if k > n {
        return Err(SampleError::LargerThanPopulation);
    }
    let whole = n as usize;
    Ok(partial_shuffle(whole, size, |left| {
        rng.unif_index(left as f64) as usize
    }))
}

/// `sample(x, size)` for a vector of length other than one: `x[sample.int(length(x), size)]`.
/// R reads a single number `x >= 1` as `1:x`; callers holding one call [`sample_int`].
pub fn sample<T: Copy>(
    rng: &mut MersenneTwister,
    x: &[T],
    size: usize,
) -> Result<Vec<T>, SampleError> {
    Ok(sample_int(rng, x.len() as f64, size)?
        .into_iter()
        .map(|i| x[i])
        .collect())
}

#[cfg(kani)]
mod proofs;
