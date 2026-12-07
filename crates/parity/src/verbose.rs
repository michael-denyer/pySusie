//! Recognises the progress lines susieR 2.0.0 prints under `verbose = TRUE`: the table header,
//! and the three line formats that embed `mem_used_gb()`, which differs from run to run. Each
//! pattern below is a format string copied from `R/model_methods.R` at 4134b03, with the `%s`
//! arguments it is given there. A golden case holds these lines with each memory figure replaced
//! by `<memory> GB` (`oracle/R/golden.R`), and either form is recognised.

use crate::node::{Message, MessageClass};

// What a `%s` conversion is given.
#[derive(Clone, Copy)]
enum Arg {
    Lit(&'static str),
    // The output of another format string that has no `%s` of its own.
    Fmt(&'static str),
    OneOf(&'static [Arg]),
    // Any text on one line: the shortest that lets the literal after the conversion follow it.
    Any,
}

use Arg::{Any, Fmt, Lit, OneOf};

struct Pattern {
    format: &'static str,
    args: &'static [Arg],
}

const PATTERNS: [Pattern; 4] = [
    // :207, the table header, with "  extras" when a model adds extra columns.
    Pattern {
        format: "%-4s   %11s   %9s   %-9s   %-7s  %s%s",
        args: &[
            Lit("iter"),
            Lit("ELBO"),
            Lit("delta"),
            Lit("sigma2"),
            Lit("mem"),
            Lit("V"),
            OneOf(&[Lit(""), Lit("  extras")]),
        ],
    },
    // :206, a table row (:218, :290). delta is "-" on the first iteration and `%.2e` after it,
    // sigma2 is `format_sigma2_summary.default`'s `%.4f` (:160), mem is `%.2f GB` (:220, :294),
    // then V, extras and the converged tag.
    Pattern {
        format: "%4d   %11.4f   %9s   %-9s   %-7s  %s%s%s",
        args: &[
            OneOf(&[Lit("-"), Fmt("%.2e")]),
            Fmt("%.4f"),
            Fmt("%.2f GB"),
            Any,
            Any,
            Any,
        ],
    },
    // :225, the first iteration when its ELBO is not finite.
    Pattern {
        format: "iter %3d: sigma2=%s, V=%s%s [mem: %.2f GB]",
        args: &[Fmt("%.4f"), Any, Any],
    },
    // :265, an iteration under `convergence_method = "pip"` or with a non-finite ELBO.
    Pattern {
        format: "iter %3d: max|d(alpha,PIP)|=%.2e%s, V=%s%s%s%s [mem: %.2f GB]",
        args: &[Any, Any, Any, Any, Any],
    },
];

/// Whether `message` is one of susieR's `verbose = TRUE` progress lines: the table header, a
/// table row, or an `iter N: ... [mem: X GB]` line. The text must end in the newline R's
/// `message()` appends, and warnings never match.
pub fn is_verbose_progress(message: &Message) -> bool {
    message.class == MessageClass::Message
        && message.text.strip_suffix('\n').is_some_and(|line| {
            // golden.R masks each `%.2f GB` figure as `<memory> GB`. Any figure stands in for the
            // mask: the shortest, `0.00 GB`, fills the `%-7s` field without padding, as every
            // figure does.
            let line = line.replace(MEMORY_MASK, "0.00 GB");
            PATTERNS
                .iter()
                .any(|p| prefix(p.format, p.args, &line, true) == Some(""))
        })
}

// What `oracle/R/golden.R` writes in place of a memory figure.
const MEMORY_MASK: &str = "<memory> GB";

// A `%[-][width][.precision]<conversion>` specification.
#[derive(Clone, Copy)]
struct Spec {
    left: bool,
    width: usize,
    precision: Option<usize>,
    conversion: u8,
}

// Splits the specification after a `%` off `format`.
fn parse_spec(format: &str) -> Option<(Spec, &str)> {
    let (left, rest) = match format.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, format),
    };
    let (width, rest) = leading_number(rest);
    let (precision, rest) = match rest.strip_prefix('.') {
        Some(rest) => {
            let (p, rest) = leading_number(rest);
            (Some(p), rest)
        }
        None => (None, rest),
    };
    let conversion = *rest.as_bytes().first()?;
    let spec = Spec {
        left,
        width,
        precision,
        conversion,
    };
    Some((spec, &rest[1..]))
}

fn leading_number(s: &str) -> (usize, &str) {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    (s[..digits].parse().unwrap_or(0), &s[digits..])
}

// Matches `format`, with `args` for its `%s` conversions, against the start of `text` and
// returns the text after the match. With `whole`, the match must use all of `text`.
fn prefix<'t>(format: &str, args: &[Arg], text: &'t str, whole: bool) -> Option<&'t str> {
    let Some(pct) = format.find('%') else {
        let rest = text.strip_prefix(format)?;
        return (!whole || rest.is_empty()).then_some(rest);
    };
    let text = text.strip_prefix(&format[..pct])?;
    let (spec, format) = parse_spec(&format[pct + 1..])?;
    // The literal that follows this conversion, which `Any` stops before.
    let follow = &format[..format.find('%').unwrap_or(format.len())];
    let at_end = format.is_empty() && whole;
    if spec.conversion != b's' {
        let rest = field(spec, text, |t| number(spec, t))?;
        return prefix(format, args, rest, whole);
    }
    let (arg, args) = args.split_first()?;
    let alternatives = match arg {
        OneOf(alternatives) => alternatives,
        other => std::slice::from_ref(other),
    };
    alternatives.iter().find_map(|alt| {
        let rest = field(spec, text, |t| string(*alt, t, follow, at_end))?;
        prefix(format, args, rest, whole)
    })
}

// Matches `content` padded with spaces to `spec.width`, as R's `sprintf` pads it. No
// right-aligned content here starts with a space, so the leading spaces of a field are padding.
fn field<'t>(
    spec: Spec,
    text: &'t str,
    content: impl Fn(&'t str) -> Option<&'t str>,
) -> Option<&'t str> {
    if spec.width == 0 {
        content(text)
    } else if spec.left {
        let rest = content(text)?;
        let pad = spec.width.saturating_sub(text.len() - rest.len());
        let spaces = rest.get(..pad)?;
        spaces.bytes().all(|b| b == b' ').then(|| &rest[pad..])
    } else {
        let pad = text
            .bytes()
            .take(spec.width)
            .take_while(|&b| b == b' ')
            .count();
        let body = &text[pad..];
        let rest = content(body)?;
        (pad == spec.width.saturating_sub(body.len() - rest.len())).then_some(rest)
    }
}

fn string<'t>(arg: Arg, text: &'t str, follow: &str, at_end: bool) -> Option<&'t str> {
    match arg {
        Lit(s) => text.strip_prefix(s),
        Fmt(format) => prefix(format, &[], text, false),
        OneOf(_) => None,
        Any if at_end => (!text.contains('\n')).then_some(""),
        Any => {
            let i = text.find(follow)?;
            (!text[..i].contains('\n')).then(|| &text[i..])
        }
    }
}

// `%d`, `%f` or `%e` as C's printf writes a finite number, six decimals unless a precision is
// given.
fn number(spec: Spec, text: &str) -> Option<&str> {
    let text = text.strip_prefix('-').unwrap_or(text);
    let precision = spec.precision.unwrap_or(6);
    match spec.conversion {
        b'd' => digits(text, 1..),
        b'f' => {
            let rest = digits(text, 1..)?;
            fraction(rest, precision)
        }
        b'e' => {
            let rest = digits(text, 1..=1)?;
            let rest = fraction(rest, precision)?.strip_prefix('e')?;
            let rest = rest.strip_prefix(['+', '-'])?;
            digits(rest, 2..)
        }
        _ => None,
    }
}

fn fraction(text: &str, precision: usize) -> Option<&str> {
    if precision == 0 {
        return Some(text);
    }
    digits(text.strip_prefix('.')?, precision..=precision)
}

fn digits(text: &str, count: impl std::ops::RangeBounds<usize>) -> Option<&str> {
    let n = text.bytes().take_while(u8::is_ascii_digit).count();
    count.contains(&n).then(|| &text[n..])
}
