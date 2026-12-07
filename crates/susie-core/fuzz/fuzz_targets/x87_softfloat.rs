//! The asm `F80` primitives against a pure-Rust 80-bit softfloat (`rustc_apfloat`), on arbitrary
//! f64 bit patterns and operation sequences. Runs on x86_64 only.
//!
//! Numbers compare by bit pattern. NaN results follow the x87 rules (Intel SDM vol. 1, table
//! 4-7), which IEEE leaves open: one NaN operand propagates quietened, two NaNs give the one
//! with the larger significand, and an invalid operation on numbers gives the real indefinite.
#![no_main]

use libfuzzer_sys::fuzz_target;
use rustc_apfloat::ieee::{Double, X87DoubleExtended as X};
use rustc_apfloat::{Float, FloatConvert};
use susie_core::rmath::profile::LongDouble;
use susie_core::rmath::x87::F80;

const SIGN: u128 = 1 << 79;
const QUIET: u128 = 1 << 62;
const SIG_MASK: u128 = (1 << 64) - 1;
const INDEFINITE: u128 = SIGN | (0x7fff << 64) | (0b11 << 62);

fn is_nan80(b: u128) -> bool {
    (b >> 64) & 0x7fff == 0x7fff && b & ((1 << 63) - 1) != 0
}

fn bits(f: F80) -> u128 {
    let mut w = [0u8; 16];
    w[..10].copy_from_slice(&f.to_bytes());
    u128::from_le_bytes(w)
}

fn f80(b: u128) -> F80 {
    F80::from_bytes(b.to_le_bytes()[..10].try_into().unwrap())
}

/// An f64 memory operand as an arithmetic instruction sees it: exact for numbers; a NaN keeps
/// its payload in the top fraction bits and stays signalling if it was.
fn operand(v: f64) -> u128 {
    if v.is_nan() {
        let b = v.to_bits() as u128;
        let sign = (b >> 63) << 79;
        return sign | (0x7fff << 64) | (1 << 63) | ((b & ((1 << 52) - 1)) << 11);
    }
    let mut lossy = false;
    let x: X = Double::from_bits(v.to_bits() as u128)
        .convert(&mut lossy)
        .value;
    x.to_bits()
}

/// `fld qword`: the operand, with a signalling NaN quietened.
fn widen(v: f64) -> u128 {
    let b = operand(v);
    if v.is_nan() { b | QUIET } else { b }
}

/// `fstp qword`: round to nearest even; a NaN keeps the top 52 fraction bits.
fn narrow(b: u128) -> u64 {
    if is_nan80(b) {
        let sign = ((b >> 79) as u64) << 63;
        return sign | (0x7ff << 52) | ((b >> 11) as u64 & ((1 << 52) - 1)) | (1 << 51);
    }
    let mut lossy = false;
    let d: Double = X::from_bits(b).convert(&mut lossy).value;
    d.to_bits() as u64
}

#[derive(Clone, Copy)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

/// The x87 result of `a op b` on 80-bit patterns, or `None` when two NaNs tie and either sign
/// may come back.
fn reference(a: u128, b: u128, op: Op) -> Option<u128> {
    let (an, bn) = (is_nan80(a), is_nan80(b));
    if an || bn {
        return match (an, bn) {
            (true, false) => Some(a | QUIET),
            (false, true) => Some(b | QUIET),
            _ => {
                let (qa, qb) = (a & QUIET != 0, b & QUIET != 0);
                if qa != qb {
                    Some(if qa { a } else { b })
                } else if (a & SIG_MASK) != (b & SIG_MASK) {
                    Some(if (a & SIG_MASK) > (b & SIG_MASK) {
                        a | QUIET
                    } else {
                        b | QUIET
                    })
                } else {
                    None
                }
            }
        };
    }
    let (x, y) = (X::from_bits(a), X::from_bits(b));
    let r = match op {
        Op::Add => x + y,
        Op::Sub => x - y,
        Op::Mul => x * y,
        Op::Div => x / y,
    }
    .value;
    Some(if r.is_nan() { INDEFINITE } else { r.to_bits() })
}

fn check(got: F80, want: Option<u128>, ctx: &str) {
    let g = bits(got);
    match want {
        Some(w) => assert_eq!(g, w, "{ctx}: got {g:#022x}, softfloat {w:#022x}"),
        None => assert!(is_nan80(g), "{ctx}: expected a NaN, got {g:#022x}"),
    }
}

/// Checks one result and returns it with the bits the reference now tracks: the softfloat's, or
/// the hardware's own NaN when two NaNs tied.
fn step(got: F80, want: Option<u128>, ctx: &str) -> (F80, u128) {
    check(got, want, ctx);
    (got, want.unwrap_or_else(|| bits(got)))
}

fuzz_target!(|data: &[u8]| {
    let mut a = (F80::from_f64(0.0), widen(0.0));
    let mut b = (F80::from_f64(1.0), widen(1.0));
    for chunk in data.chunks_exact(9) {
        let v = f64::from_bits(u64::from_le_bytes(chunk[1..].try_into().unwrap()));
        let w = operand(v);
        let op = chunk[0] % 13;
        let ctx = format!("op {op} with {v:e} ({:#018x})", v.to_bits());
        match op {
            0 => a = step(F80::from_f64(v), Some(widen(v)), &ctx),
            1 => a = step(a.0.add_f64(v), reference(a.1, w, Op::Add), &ctx),
            2 => a = step(a.0.sub_f64(v), reference(a.1, w, Op::Sub), &ctx),
            3 => a = step(F80::f64_sub(v, a.0), reference(w, a.1, Op::Sub), &ctx),
            4 => a = step(a.0.mul_f64(v), reference(a.1, w, Op::Mul), &ctx),
            5 => a = step(a.0.div_f64(v), reference(a.1, w, Op::Div), &ctx),
            6 => a = step(a.0.add(b.0), reference(a.1, b.1, Op::Add), &ctx),
            7 => a = step(a.0.mul(b.0), reference(a.1, b.1, Op::Mul), &ctx),
            8 => std::mem::swap(&mut a, &mut b),
            9 => {
                assert_eq!(a.0.to_f64().to_bits(), narrow(a.1), "{ctx}: to_f64");
            }
            10 => {
                let (x, y) = (X::from_bits(a.1), X::from_bits(w));
                let (gt, lt) = if is_nan80(a.1) || v.is_nan() {
                    (false, false)
                } else {
                    (x > y, x < y)
                };
                assert_eq!(a.0.gt_f64(v), gt, "{ctx}: gt_f64");
                assert_eq!(a.0.lt_f64(v), lt, "{ctx}: lt_f64");
                assert_eq!(a.0.is_nan(), is_nan80(a.1), "{ctx}: is_nan");
            }
            11 => {
                // The slice loops against their element-at-a-time definitions.
                let xs = [v, -v, v * 0.5, 1.0 / v, v - 1.0];
                let mut sum = a.1;
                let mut prod = a.1;
                let mut cum = [0u64; 5];
                for (k, &x) in xs.iter().enumerate() {
                    sum = reference(sum, operand(x), Op::Add).unwrap_or(sum);
                    prod = reference(prod, operand(x), Op::Mul).unwrap_or(prod);
                    cum[k] = narrow(sum);
                }
                if !xs.iter().any(|x| x.is_nan()) && !is_nan80(a.1) {
                    check(a.0.add_slice(&xs), Some(sum), &format!("{ctx}: add_slice"));
                    check(a.0.mul_slice(&xs), Some(prod), &format!("{ctx}: mul_slice"));
                    let mut out = [0.0; 5];
                    check(
                        a.0.cumsum_slice(&xs, &mut out),
                        Some(sum),
                        &format!("{ctx}: cumsum_slice"),
                    );
                    assert_eq!(out.map(f64::to_bits), cum, "{ctx}: cumsum_slice outputs");
                }
                let mut acc = [a.0, b.0];
                F80::add_elementwise(&mut acc, &[v, -v]);
                check(
                    acc[0],
                    reference(a.1, w, Op::Add),
                    &format!("{ctx}: add_elementwise[0]"),
                );
                check(
                    acc[1],
                    reference(b.1, operand(-v), Op::Add),
                    &format!("{ctx}: add_elementwise[1]"),
                );
            }
            _ => {
                let r = f80(a.1);
                assert_eq!(bits(r), a.1, "{ctx}: from_bytes round trip");
            }
        }
    }
});
