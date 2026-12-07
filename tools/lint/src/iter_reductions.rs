//! Lint `iter-reductions`: no iterator reductions in the core outside `rmath/`.
//!
//! R accumulates in a fixed order, in `long double` on x86_64 Linux. `Iterator::sum` adds in f64 in
//! iterator order, which can differ in the last bit, so every reduction goes through the R-order
//! kernels in `rmath/`.
//!
//! The scan is type-blind: syn and the lexer know no types, so `.sum()` over `f64` looks the same as
//! over `usize`. The rule is therefore to ban the reduction methods and carve out only what the
//! tokens prove is integer, or what a reviewer approved in writing:
//!
//! - `.sum::<usize>()` and other integer turbofish types pass.
//! - `.fold(0, ...)` with an integer literal start passes, because an integer literal cannot be f64.
//! - `// lint-allow(iter-reductions): <reason>` on the same line, or on a
//!   comment-only line above, passes.
//!
//! A hand-written `for` loop that accumulates an f64 is not detectable here. `clippy` and review
//! cover that, and the parity corpus catches it when the bits move.

use crate::rust_tokens::{Kind, MethodCall, Tok, method_calls, tokenize};
use crate::text::{Comment, Lines};
use crate::{Repo, Violation, unreadable};
use regex::Regex;
use std::sync::OnceLock;

pub const NAME: &str = "iter-reductions";

pub use crate::fused_math::{SCOPE, in_scope};

const REDUCERS: &[&str] = &[
    "sum",
    "product",
    "fold",
    "rfold",
    "try_fold",
    "try_rfold",
    "reduce",
    "scan",
    "fold1",
    "tree_fold1",
    "sum1",
    "product1",
    "fold_while",
    "fold_ok",
    "fold_options",
    "reduce_with",
    "try_reduce",
    "fold_with",
    "try_fold_with",
];

/// Reducers whose first argument is the starting value.
const HAS_INIT: &[&str] = &["fold", "rfold", "try_fold", "try_rfold"];

const INT_TYPES: &[&str] = &[
    "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
];

pub fn check(repo: &Repo) -> Vec<Violation> {
    let mut out = Vec::new();
    for path in repo.files().iter().filter(|p| in_scope(p)) {
        let Some(src) = repo.read(path) else {
            out.push(unreadable(NAME, path));
            continue;
        };
        let toks = match tokenize(&src) {
            Ok(t) => t,
            Err(e) => {
                out.push(Violation::new(
                    NAME,
                    path,
                    0,
                    format!("cannot tokenize, so cannot be checked: {e}"),
                ));
                continue;
            }
        };
        let lines = Lines::new(&src, Comment::Slash);
        for call in method_calls(&toks) {
            if REDUCERS.contains(&call.name.as_str())
                && !is_integer_reduction(&call)
                && !lines.allowed(call.line, NAME)
            {
                out.push(Violation::new(NAME, path, call.line, message(&call.name)));
            }
        }
        scan_paths(path, &toks, &lines, &mut out);
    }
    out
}

fn message(name: &str) -> String {
    format!(
        "`.{name}()` reduces in iterator order, not R's order; use the kernels in crates/susie-core/src/rmath, \
         or for a proven integer reduction add `// lint-allow({NAME}): <reason>`"
    )
}

fn is_integer_reduction(call: &MethodCall) -> bool {
    if let Some(ty) = &call.turbofish {
        return ty.len() == 1 && INT_TYPES.contains(&ty[0].as_str());
    }
    if HAS_INIT.contains(&call.name.as_str()) {
        return matches!(
            (&call.first_arg, &call.second_after_first),
            (Some(Kind::Literal(lit)), Some(Kind::Punct(','))) if is_int_literal(lit)
        );
    }
    false
}

fn is_int_literal(lit: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|[0-9][0-9_]*)([iu](8|16|32|64|128|size))?$")
            .expect("static regex")
    })
    .is_match(lit)
}

/// Path segments that name the sanctioned kernels: `rmath::sum(x)`, `reduce::sum(x)`.
const KERNEL_SEGMENTS: &[&str] = &["rmath", "reduce"];

/// True when the path ending at `toks[i]` has a kernel segment, as in `crate::rmath::reduce::sum`.
fn is_kernel_path(toks: &[Tok], mut i: usize) -> bool {
    while i >= 3
        && matches!(toks[i - 1].kind, Kind::Punct(':'))
        && matches!(toks[i - 2].kind, Kind::Punct(':'))
    {
        match &toks[i - 3].kind {
            Kind::Ident(segment) if KERNEL_SEGMENTS.contains(&segment.as_str()) => return true,
            Kind::Ident(_) => i -= 3,
            _ => return false,
        }
    }
    false
}

/// Path forms: `Iterator::sum(it)`, `I::sum(it)`, `<_ as Iterator>::sum::<f64>(it)`, `iter::Sum`,
/// `impl Product for ...`. Any reducer reached through a path is flagged unless the path runs
/// through `rmath` or `reduce`, because the lint cannot tell which trait a generic path means.
fn scan_paths(path: &str, toks: &[Tok], lines: &Lines, out: &mut Vec<Violation>) {
    for (i, tok) in toks.iter().enumerate() {
        let Kind::Ident(name) = &tok.kind else {
            continue;
        };
        if (name == "Sum" || name == "Product") && !lines.allowed(tok.line, NAME) {
            out.push(Violation::new(
                NAME,
                path,
                tok.line,
                format!("`{name}` is the iterator reduction trait; reduce through crates/susie-core/src/rmath instead"),
            ));
            continue;
        }
        let after_path_sep = i >= 2
            && matches!(toks[i - 1].kind, Kind::Punct(':'))
            && matches!(toks[i - 2].kind, Kind::Punct(':'));
        if after_path_sep
            && REDUCERS.contains(&name.as_str())
            && !is_kernel_path(toks, i)
            && !lines.allowed(tok.line, NAME)
        {
            out.push(Violation::new(NAME, path, tok.line, message(name)));
        }
    }
}
