//! The x87 80-bit extended type that gcc uses for `long double` on x86_64 Linux.
//!
//! Original work: x87 instruction wrappers in Rust inline assembly; the operations they model come
//! from gcc's code for R's `LDOUBLE` (`src/include/Defn.h`), not from translated source.
//!
//! Each operation is the one x87 instruction gcc emits for the matching C expression, run with
//! the default control word (64-bit significand, round to nearest even). An `F80` in memory holds
//! every bit an x87 register holds, so storing between operations changes no result.
//!
//! The operations read the x87 control word as they find it. Linux starts every process at
//! 0x037F (64-bit significand); other systems may not (Windows uses 53 bits), which is why only
//! the Linux profile uses this type. Every block clobbers all eight x87 registers, so Rust
//! guarantees an empty x87 stack on entry.
#![allow(unsafe_code)]

use std::arch::asm;

use super::profile::LongDouble;

/// Runs an inline `asm!` block with all eight x87 stack registers marked clobbered and `nostack`.
macro_rules! x87_asm {
    ($($tt:tt)*) => {
        asm!(
            $($tt)*,
            out("st(0)") _,
            out("st(1)") _,
            out("st(2)") _,
            out("st(3)") _,
            out("st(4)") _,
            out("st(5)") _,
            out("st(6)") _,
            out("st(7)") _,
            options(nostack),
        )
    };
}

macro_rules! x87_binop {
    ($a:expr, $b:expr, $op:literal) => {{
        let mut r = $a;
        let other = $b;
        // SAFETY: both pointers address live 16-byte `F80` slots; two x87 registers are pushed
        // and popped, leaving the x87 stack empty as the ABI requires.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{a}]",
                "fld tbyte ptr [{b}]",
                $op,
                "fstp tbyte ptr [{a}]",
                a = in(reg) r.0.as_mut_ptr(),
                b = in(reg) other.0.as_ptr()
            );
        }
        r
    }};
}

macro_rules! x87_f64op {
    ($a:expr, $x:expr, $op:literal) => {{
        let mut r = $a;
        let x: f64 = $x;
        // SAFETY: `r` is a live `F80` slot and `x` a live f64; one register is pushed and popped.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{a}]",
                concat!($op, " qword ptr [{x}]"),
                "fstp tbyte ptr [{a}]",
                a = in(reg) r.0.as_mut_ptr(),
                x = in(reg) &x
            );
        }
        r
    }};
}

macro_rules! x87_fold_slice {
    ($acc:expr, $xs:expr, $op:literal) => {{
        let mut r = $acc;
        let xs: &[f64] = $xs;
        if xs.is_empty() {
            return r;
        }
        // SAFETY: the loop reads `xs.len()` f64s from `xs.as_ptr()`; one register is held across
        // the loop and popped at the end.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{acc}]",
                "2:",
                concat!($op, " qword ptr [{p}]"),
                "add {p}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{acc}]",
                acc = in(reg) r.0.as_mut_ptr(),
                p = inout(reg) xs.as_ptr() => _,
                n = inout(reg) xs.len() => _
            );
        }
        r
    }};
}

/// An x87 extended-precision value, stored as the 10-byte `tbyte` format in a 16-byte slot.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct F80([u8; 16]);

impl F80 {
    /// The 10-byte encoding: 64-bit significand with explicit integer bit, then sign and 15-bit
    /// exponent, little-endian.
    pub fn to_bytes(self) -> [u8; 10] {
        let mut b = [0u8; 10];
        b.copy_from_slice(&self.0[..10]);
        b
    }

    pub fn from_bytes(bytes: [u8; 10]) -> F80 {
        let mut r = F80([0; 16]);
        r.0[..10].copy_from_slice(&bytes);
        r
    }

    fn significand(self) -> u64 {
        u64::from_le_bytes(self.0[..8].try_into().expect("8 bytes"))
    }

    fn sign_exponent(self) -> u16 {
        u16::from_le_bytes([self.0[8], self.0[9]])
    }

    /// `self > x` as `fcomip` decides it. Unordered compares false.
    fn above(self, x: f64) -> bool {
        let above: u8;
        // SAFETY: two registers are pushed; `fcomip` pops one and `fstp st(0)` the other.
        unsafe {
            x87_asm!(
                "fld qword ptr [{x}]",
                "fld tbyte ptr [{a}]",
                "fcomip st, st(1)",
                "fstp st(0)",
                "seta {r}",
                a = in(reg) self.0.as_ptr(),
                x = in(reg) &x,
                r = out(reg_byte) above
            );
        }
        above != 0
    }

    /// `x > self` as `fcomip` decides it. Unordered compares false.
    fn below(self, x: f64) -> bool {
        let below: u8;
        // SAFETY: as in `above`.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{a}]",
                "fld qword ptr [{x}]",
                "fcomip st, st(1)",
                "fstp st(0)",
                "seta {r}",
                a = in(reg) self.0.as_ptr(),
                x = in(reg) &x,
                r = out(reg_byte) below
            );
        }
        below != 0
    }
}

impl LongDouble for F80 {
    fn from_f64(x: f64) -> F80 {
        let mut r = F80([0; 16]);
        // SAFETY: one register pushed by `fld`, popped by `fstp`.
        unsafe {
            x87_asm!(
                "fld qword ptr [{x}]",
                "fstp tbyte ptr [{r}]",
                x = in(reg) &x,
                r = in(reg) r.0.as_mut_ptr()
            );
        }
        r
    }

    fn to_f64(self) -> f64 {
        let mut o = 0f64;
        // SAFETY: one register pushed by `fld`, popped by `fstp`.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{a}]",
                "fstp qword ptr [{o}]",
                a = in(reg) self.0.as_ptr(),
                o = in(reg) &mut o
            );
        }
        o
    }

    fn add(self, other: F80) -> F80 {
        x87_binop!(self, other, "faddp st(1), st")
    }
    fn mul(self, other: F80) -> F80 {
        x87_binop!(self, other, "fmulp st(1), st")
    }
    fn add_f64(self, x: f64) -> F80 {
        x87_f64op!(self, x, "fadd")
    }
    fn sub_f64(self, x: f64) -> F80 {
        x87_f64op!(self, x, "fsub")
    }
    fn f64_sub(x: f64, s: F80) -> F80 {
        x87_f64op!(s, x, "fsubr")
    }
    fn mul_f64(self, x: f64) -> F80 {
        x87_f64op!(self, x, "fmul")
    }
    fn div_f64(self, x: f64) -> F80 {
        x87_f64op!(self, x, "fdiv")
    }
    fn f64_div(x: f64, s: F80) -> F80 {
        x87_f64op!(s, x, "fdivr")
    }

    fn is_nan(self) -> bool {
        self.sign_exponent() & 0x7fff == 0x7fff && self.significand() << 1 != 0
    }

    fn sqrt(self) -> F80 {
        let mut r = self;
        // SAFETY: one register pushed by `fld`, popped by `fstp`.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{a}]",
                "fsqrt",
                "fstp tbyte ptr [{a}]",
                a = in(reg) r.0.as_mut_ptr()
            );
        }
        r
    }

    fn gt_f64(self, x: f64) -> bool {
        self.above(x)
    }
    fn lt_f64(self, x: f64) -> bool {
        self.below(x)
    }

    fn add_slice(self, xs: &[f64]) -> F80 {
        x87_fold_slice!(self, xs, "fadd")
    }

    fn mul_slice(self, xs: &[f64]) -> F80 {
        x87_fold_slice!(self, xs, "fmul")
    }

    fn cumsum_slice(self, xs: &[f64], out: &mut [f64]) -> F80 {
        let mut r = self;
        let n = xs.len().min(out.len());
        if n == 0 {
            return r;
        }
        // SAFETY: reads `n` f64s from `xs` and writes `n` f64s to `out`, both at least `n` long;
        // one register is held across the loop and popped at the end.
        unsafe {
            x87_asm!(
                "fld tbyte ptr [{acc}]",
                "2:",
                "fadd qword ptr [{p}]",
                "fst qword ptr [{o}]",
                "add {p}, 8",
                "add {o}, 8",
                "dec {n}",
                "jnz 2b",
                "fstp tbyte ptr [{acc}]",
                acc = in(reg) r.0.as_mut_ptr(),
                p = inout(reg) xs.as_ptr() => _,
                o = inout(reg) out.as_mut_ptr() => _,
                n = inout(reg) n => _
            );
        }
        r
    }

    fn add_elementwise(acc: &mut [F80], xs: &[f64]) {
        let n = acc.len().min(xs.len());
        if n == 0 {
            return;
        }
        // SAFETY: `F80` is 16 bytes, so the block steps `acc` by 16 and `xs` by 8 for `n`
        // elements of each; each iteration pushes and pops one register.
        unsafe {
            x87_asm!(
                "2:",
                "fld tbyte ptr [{a}]",
                "fadd qword ptr [{p}]",
                "fstp tbyte ptr [{a}]",
                "add {a}, 16",
                "add {p}, 8",
                "dec {n}",
                "jnz 2b",
                a = inout(reg) acc.as_mut_ptr() => _,
                p = inout(reg) xs.as_ptr() => _,
                n = inout(reg) n => _
            );
        }
    }
}

/// The x87 control word in effect, as `fnstcw` reads it. The operations above assume 0x037F.
pub fn control_word() -> u16 {
    let mut cw = 0u16;
    // SAFETY: `fnstcw` stores two bytes to a live u16 and touches no x87 register.
    unsafe {
        asm!("fnstcw word ptr [{p}]", p = in(reg) &mut cw, options(nostack));
    }
    cw
}
