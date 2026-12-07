//! C printf-style floating-point formatting used to reproduce R's error and status strings.
//!
//! Derived from: C99 7.19.6.1 (`%g` conversion) and R 4.5.2 `src/modules/lapack/Lapack.c`
//! (`La_solve`).

/// C's `printf("%.*e", prec, x)`: fixed-precision scientific notation with a signed exponent of
/// at least two digits.
pub fn format_exp(x: f64, prec: usize) -> String {
    let text = format!("{x:.prec$e}");
    let Some((mantissa, exponent)) = text.split_once('e') else {
        return text;
    };
    let exponent: i32 = exponent.parse().expect("a decimal exponent");
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// C's `printf("%g", x)`: six significant digits, the shorter of fixed and scientific notation
/// by C's rule (scientific when the exponent is below -4 or at least 6), trailing zeros removed,
/// and an exponent of at least two digits.
pub fn format_g(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan" } else { "nan" }.into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    const P: i32 = 6;
    // The exponent after rounding to P significant digits, from Rust's exact rounding.
    let sci = format!("{:.*e}", (P - 1) as usize, x);
    let (_, e) = sci.split_once('e').expect("an exponent");
    let exp: i32 = e.parse().expect("an integer exponent");
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if !(-4..P).contains(&exp) {
        let (mantissa, _) = sci.split_once('e').expect("an exponent");
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    } else {
        trim(&format!("{:.*}", (P - 1 - exp) as usize, x))
    }
}

#[cfg(test)]
mod tests {
    use super::format_g;

    #[test]
    fn format_g_follows_c() {
        let cases = [
            (0.3125, "0.3125"),
            (1.0, "1"),
            (100000.0, "100000"),
            (1000000.0, "1e+06"),
            (1.0e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1.2345678e-17, "1.23457e-17"),
            (5.551115123125783e-17, "5.55112e-17"),
            (9.9999996e-5, "0.0001"),
            (123456.7, "123457"),
            (1.5e300, "1.5e+300"),
            (-2.5e-7, "-2.5e-07"),
        ];
        for (x, want) in cases {
            assert_eq!(format_g(x), want, "{x:e}");
        }
    }
}
