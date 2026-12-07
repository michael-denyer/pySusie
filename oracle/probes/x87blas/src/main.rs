use std::arch::asm;
use std::collections::HashMap;
use std::fs;

// An x87 80-bit extended value in memory. Each operation loads it, applies one x87
// instruction and stores it back, which is what gcc emits for `long double s += x`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct F80([u8; 16]);

impl F80 {
    fn from_f64(x: f64) -> F80 {
        let mut r = F80([0; 16]);
        unsafe {
            asm!("fld qword ptr [{x}]", "fstp tbyte ptr [{r}]",
                 x = in(reg) &x, r = in(reg) r.0.as_mut_ptr(), out("st(0)") _, options(nostack));
        }
        r
    }
    fn add_f64(&mut self, x: f64) {
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fadd qword ptr [{x}]", "fstp tbyte ptr [{a}]",
                 a = in(reg) self.0.as_mut_ptr(), x = in(reg) &x, out("st(0)") _, options(nostack));
        }
    }
    fn mul_f64(&mut self, x: f64) {
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fmul qword ptr [{x}]", "fstp tbyte ptr [{a}]",
                 a = in(reg) self.0.as_mut_ptr(), x = in(reg) &x, out("st(0)") _, options(nostack));
        }
    }
    fn div_f64(&mut self, x: f64) {
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fdiv qword ptr [{x}]", "fstp tbyte ptr [{a}]",
                 a = in(reg) self.0.as_mut_ptr(), x = in(reg) &x, out("st(0)") _, options(nostack));
        }
    }
    fn add80(&mut self, o: &F80) {
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fld tbyte ptr [{o}]", "faddp st(1), st", "fstp tbyte ptr [{a}]",
                 a = in(reg) self.0.as_mut_ptr(), o = in(reg) o.0.as_ptr(),
                 out("st(0)") _, out("st(1)") _, options(nostack));
        }
    }
    // x - s computed in extended precision, as (-s) + x, which rounds identically.
    fn f64_minus(x: f64, s: &F80) -> F80 {
        let mut r = *s;
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fchs", "fadd qword ptr [{x}]", "fstp tbyte ptr [{a}]",
                 a = in(reg) r.0.as_mut_ptr(), x = in(reg) &x, out("st(0)") _, options(nostack));
        }
        r
    }
    fn to_f64(&self) -> f64 {
        let mut o = 0f64;
        unsafe {
            asm!("fld tbyte ptr [{a}]", "fstp qword ptr [{o}]",
                 a = in(reg) self.0.as_ptr(), o = in(reg) &mut o, out("st(0)") _, options(nostack));
        }
        o
    }
}

fn sum80(x: &[f64]) -> F80 {
    let mut s = F80::from_f64(0.0);
    for v in x {
        s.add_f64(*v);
    }
    s
}

fn mean_r(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mut s = sum80(x);
    s.div_f64(n);
    if s.to_f64().is_finite() {
        let mut t = F80::from_f64(0.0);
        for v in x {
            t.add80(&F80::f64_minus(*v, &s));
        }
        t.div_f64(n);
        s.add80(&t);
    }
    s.to_f64()
}

fn h(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

// Returns the mismatch count. Labels ending in "(control)" are expected to mismatch and never fail the run.
fn report(label: &str, got: &[f64], want: &[f64]) -> usize {
    let bad = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("{label:<44} {bad:>5} of {:<5} bit mismatches", want.len());
    if label.ends_with("(control)") { 0 } else { bad }
}

#[derive(Clone, Copy)]
struct Fuse { init: bool, tol1: bool, stop: bool, p: u8 }

fn brent(ax: f64, bx: f64, tol: f64, fz: Fuse, f: &mut dyn FnMut(f64) -> f64) -> f64 {
    let c = (3.0 - 5f64.sqrt()) * 0.5;
    let eps = f64::EPSILON.sqrt();
    let (mut a, mut b) = (ax, bx);
    let mut v = if fz.init { c.mul_add(b - a, a) } else { a + c * (b - a) };
    let (mut w, mut x) = (v, v);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(x);
    let (mut fv, mut fw) = (fx, fx);
    let tol3 = tol / 3.0;
    loop {
        let xm = (a + b) * 0.5;
        let tol1 = if fz.tol1 { eps.mul_add(x.abs(), tol3) } else { eps * x.abs() + tol3 };
        let t2 = tol1 * 2.0;
        let lim = if fz.stop { (-(b - a)).mul_add(0.5, t2) } else { t2 - (b - a) * 0.5 };
        if (x - xm).abs() <= lim {
            break;
        }
        let (mut p, mut q, mut r) = (0.0f64, 0.0f64, 0.0f64);
        if e.abs() > tol1 {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = match fz.p {
                0 => (x - v) * q - (x - w) * r,
                _ => (x - v).mul_add(q, -((x - w) * r)),
            };
            q = (q - r) * 2.0;
            if q > 0.0 { p = -p } else { q = -q }
            r = e;
            e = d;
        }
        if p.abs() >= (q * 0.5 * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
            e = if x < xm { b - x } else { a - x };
            d = c * e;
        } else {
            d = p / q;
            let uu = x + d;
            if uu - a < t2 || b - uu < t2 {
                d = if x >= xm { -tol1 } else { tol1 };
            }
        }
        let u = if d.abs() >= tol1 { x + d } else if d > 0.0 { x + tol1 } else { x - tol1 };
        let fu = f(u);
        if fu <= fx {
            if u < x { b = x } else { a = x }
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if u < x { a = u } else { b = u }
            if fu <= fw || w == x {
                v = w; fv = fw; w = u; fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u; fv = fu;
            }
        }
    }
    x
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "data.txt".into());
    let text = fs::read_to_string(path).unwrap();
    let mut failures = 0usize;
    let mut kv: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut brent_cases = Vec::new();
    for l in text.lines() {
        let mut it = l.split(' ');
        let k = it.next().unwrap();
        let rest: Vec<&str> = it.collect();
        if k == "brent" { brent_cases.push(rest) } else { kv.insert(k, rest); }
    }
    let vec_of = |k: &str, skip: usize| -> Vec<f64> { kv[k][skip..].iter().map(|s| h(s)).collect() };
    let x = vec_of("x", 1);
    let (nr, nc): (usize, usize) = (kv["X"][0].parse().unwrap(), kv["X"][1].parse().unwrap());
    let xm = vec_of("X", 2);
    let pv = vec_of("pv", 1);

    let plain_sum = x.iter().fold(0.0, |s, v| s + v);
    failures += report("sum, 80-bit accumulator", &[sum80(&x).to_f64()], &vec_of("sum", 0));
    failures += report("sum, f64 accumulator (control)", &[plain_sum], &vec_of("sum", 0));
    failures += report("mean, R two-pass in 80-bit", &[mean_r(&x)], &vec_of("mean", 0));
    failures += report("mean, R two-pass in f64 (control)", &[{
        let n = x.len() as f64; let m = plain_sum / n;
        m + x.iter().fold(0.0, |t, v| t + (v - m)) / n }], &vec_of("mean", 0));
    let cols = |f: &dyn Fn(&[f64]) -> f64| -> Vec<f64> { (0..nc).map(|j| f(&xm[j * nr..(j + 1) * nr])).collect() };
    failures += report("colSums, 80-bit", &cols(&|c| sum80(c).to_f64()), &vec_of("colSums", 0));
    failures += report("colSums, f64 (control)", &cols(&|c| c.iter().fold(0.0, |s, v| s + v)), &vec_of("colSums", 0));
    failures += report("colMeans, 80-bit sum then /n in 80-bit", &cols(&|c| { let mut s = sum80(c); s.div_f64(c.len() as f64); s.to_f64() }), &vec_of("colMeans", 0));
    failures += report("colMeans, f64 (control)", &cols(&|c| c.iter().fold(0.0, |s, v| s + v) / c.len() as f64), &vec_of("colMeans", 0));
    let mut s = F80::from_f64(0.0);
    let cs80: Vec<f64> = x.iter().map(|v| { s.add_f64(*v); s.to_f64() }).collect();
    failures += report("cumsum, 80-bit", &cs80, &vec_of("cumsum", 0));
    let mut acc = 0.0;
    let csf: Vec<f64> = x.iter().map(|v| { acc += v; acc }).collect();
    failures += report("cumsum, f64 (control)", &csf, &vec_of("cumsum", 0));
    let mut p80 = F80::from_f64(1.0);
    for v in &pv { p80.mul_f64(*v); }
    failures += report("prod, 80-bit", &[p80.to_f64()], &vec_of("prod", 0));
    failures += report("prod, f64 (control)", &[pv.iter().fold(1.0, |p, v| p * v)], &vec_of("prod", 0));

    let (n2, p2): (usize, usize) = (kv["X2"][0].parse().unwrap(), kv["X2"][1].parse().unwrap());
    let x2 = vec_of("X2", 2);
    let y2 = vec_of("y2", 1);
    let b2 = vec_of("b2", 1);
    let col2 = |j: usize| &x2[j * n2..(j + 1) * n2];
    let xty: Vec<f64> = (0..p2).map(|j| col2(j).iter().zip(&y2).fold(0.0, |t, (a, b)| t + a * b)).collect();
    failures += report("dgemv T crossprod(X, y), unfused", &xty, &vec_of("Xty", 0));
    let xty_fma: Vec<f64> = (0..p2).map(|j| col2(j).iter().zip(&y2).fold(0.0, |t, (a, b)| a.mul_add(*b, t))).collect();
    failures += report("dgemv T crossprod(X, y), fused (control)", &xty_fma, &vec_of("Xty", 0));
    let mut xb = vec![0.0; n2];
    for j in 0..p2 {
        for (yi, aij) in xb.iter_mut().zip(col2(j)) {
            *yi += b2[j] * aij;
        }
    }
    failures += report("dgemv N X %*% b, unfused", &xb, &vec_of("Xb", 0));
    let mut xtx = vec![0.0; p2 * p2];
    for j in 0..p2 {
        for i in 0..=j {
            let v = col2(i).iter().zip(col2(j)).fold(0.0, |t, (a, b)| t + a * b);
            xtx[j * p2 + i] = v;
            xtx[i * p2 + j] = v;
        }
    }
    failures += report("dsyrk crossprod(X), unfused", &xtx, &vec_of("XtX", 0));

    for (label, fz) in [
        ("Brent, no fused sites (gcc x86-64)", Fuse { init: false, tol1: false, stop: false, p: 0 }),
        ("Brent, arm64 fused sites (control)", Fuse { init: true, tol1: true, stop: true, p: 1 }),
    ] {
        let mut exact = 0;
        for c in &brent_cases {
            let (a, s, m, b, tol, want) = (h(c[0]), h(c[1]), h(c[2]), h(c[3]), h(c[4]), h(c[5]));
            let n: usize = c[6].parse().unwrap();
            let want_xs: Vec<f64> = c[7..7 + n].iter().map(|v| h(v)).collect();
            let mut xs = Vec::new();
            let got = brent(-30.0, 15.0, tol, fz, &mut |x| {
                xs.push(x);
                let (d, e) = (x - a, x - b);
                d * d * s + e * e * e * e * m * 1e-3
            });
            xs.push(got);
            exact += (got.to_bits() == want.to_bits() && xs.len() == want_xs.len()
                && xs.iter().zip(&want_xs).all(|(g, w)| g.to_bits() == w.to_bits())) as usize;
        }
        println!("{label:<44} {exact:>5} of {:<5} evaluation sequences bit-identical", brent_cases.len());
        if !label.ends_with("(control)") { failures += brent_cases.len() - exact; }
    }
    if failures > 0 {
        eprintln!("FAIL {failures} mismatches in checks that must match");
        std::process::exit(1);
    }
    println!("PASS every check that must match is bit-identical");
}
