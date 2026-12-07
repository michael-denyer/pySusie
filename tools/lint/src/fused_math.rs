//! Lint `fused-math`: no fused multiply-add or fast-math intrinsic in the core outside `rmath/`.
//!
//! R's results depend on where its compilers fused `a*b + c`. On the x86_64 Linux oracle the baseline
//! instruction set has no FMA, so nothing is fused, and each profile in `rmath/` decides where a
//! fused operation is allowed. Anywhere else a stray `mul_add` changes bits silently.
//!
//! The scan runs on tokens, so it also sees calls inside macro bodies and ignores comments and
//! strings. It also refuses the ways to hide a fused call from a token scan: a `#[path]` module or
//! an `include!` that pulls code from outside the scanned files, and a `link_name` that renames an
//! imported symbol to `fma`. There is no allow marker: fused math belongs in `rmath/`, not behind an
//! exception.

use crate::rust_tokens::{self, Kind, Tok, tokenize};
use crate::text::under;
use crate::{Repo, Violation, unreadable};
use regex::Regex;

pub const NAME: &str = "fused-math";

/// Roots whose Rust files are checked. Add a crate here when it starts doing floating-point math.
pub const SCOPE: &[&str] = &["crates/susie-core/src"];

/// Where fused operations are allowed.
const EXEMPT: &[&str] = &[
    "crates/susie-core/src/rmath",
    "crates/susie-core/src/rmath.rs",
];

/// Identifiers that fuse or reassociate floating-point operations.
const FORBIDDEN: &[&str] = &[
    "mul_add",
    "mul_add_assign",
    "fma",
    "fmaf",
    "fmal",
    "fmaf32",
    "fmaf64",
    "fmuladd",
    "fmuladdf32",
    "fmuladdf64",
    "fadd_fast",
    "fsub_fast",
    "fmul_fast",
    "fdiv_fast",
    "frem_fast",
    "fadd_algebraic",
    "fsub_algebraic",
    "fmul_algebraic",
    "fdiv_algebraic",
    "frem_algebraic",
    "algebraic_add",
    "algebraic_sub",
    "algebraic_mul",
    "algebraic_div",
    "algebraic_rem",
];

/// Identifier shapes: x86 and ARM FMA intrinsics (`_mm256_fmadd_pd`, `vfmaq_f64`, `vfmad_lane_f64`).
const FORBIDDEN_SHAPES: &str = r"(?i)f(n)?m(add|sub)|^vfm[as]|^vfnm[as]";

/// FMA mnemonics inside inline assembly, including `vfmaddsub231pd` and `vfmsubadd132ps`.
const ASM_MNEMONICS: &str = r"(?i)\bv?f(n)?m(add|sub)\w*|\bfmla\b|\bfmls\b";

const ASM_MACROS: &[&str] = &["asm", "global_asm", "naked_asm", "llvm_asm"];

pub fn in_scope(path: &str) -> bool {
    path.ends_with(".rs")
        && SCOPE.iter().any(|root| under(path, root))
        && !EXEMPT.iter().any(|ex| under(path, ex))
}

pub fn check(repo: &Repo) -> Vec<Violation> {
    let shapes = Regex::new(FORBIDDEN_SHAPES).expect("static regex");
    let mnemonics = Regex::new(ASM_MNEMONICS).expect("static regex");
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
        scan(path, &toks, &shapes, &mnemonics, &mut out);
    }
    out
}

fn forbidden(name: &str, shapes: &Regex) -> bool {
    FORBIDDEN.contains(&name) || shapes.is_match(name)
}

fn scan(path: &str, toks: &[Tok], shapes: &Regex, mnemonics: &Regex, out: &mut Vec<Violation>) {
    for (i, tok) in toks.iter().enumerate() {
        let Kind::Ident(name) = &tok.kind else {
            continue;
        };
        if forbidden(name, shapes) {
            out.push(Violation::new(
                NAME,
                path,
                tok.line,
                format!("`{name}` fuses or reassociates floating-point math; only crates/susie-core/src/rmath may do that"),
            ));
        }
        let next = toks.get(i + 1);
        if ASM_MACROS.contains(&name.as_str())
            && rust_tokens::is_punct(next, '!')
            && matches!(
                toks.get(i + 2),
                Some(Tok {
                    kind: Kind::Open(_),
                    ..
                })
            )
        {
            scan_asm(path, toks, i + 2, mnemonics, out);
        }
        if (name == "link_name" || name == "export_name")
            && rust_tokens::is_punct(next, '=')
            && let Some(Tok {
                kind: Kind::Literal(lit),
                line,
            }) = toks.get(i + 2)
            && syn::parse_str::<syn::LitStr>(lit).is_ok_and(|s| forbidden(&s.value(), shapes))
        {
            out.push(Violation::new(
                NAME,
                path,
                *line,
                format!("`{name} = {lit}` binds a fused-math symbol; only crates/susie-core/src/rmath may do that"),
            ));
        }
        let in_attribute = i >= 2
            && rust_tokens::is_open(toks.get(i - 1), '[')
            && rust_tokens::is_punct(toks.get(i - 2), '#');
        if (name == "path"
            && rust_tokens::is_punct(next, '=')
            && (in_attribute || cfg_attr_argument(toks, i)))
            || (name == "include" && rust_tokens::is_punct(next, '!'))
        {
            out.push(Violation::new(
                NAME,
                path,
                tok.line,
                format!("`{name}` pulls in code from a file this lint does not scan; declare a normal `mod`"),
            ));
        }
    }
}

/// A conditional attribute follows a comma at the top level of `cfg_attr(...)`.
fn cfg_attr_argument(toks: &[Tok], i: usize) -> bool {
    if i == 0 || !rust_tokens::is_punct(toks.get(i - 1), ',') {
        return false;
    }
    let mut depth = 0;
    for j in (0..i).rev() {
        match toks[j].kind {
            Kind::Open('(') if depth == 0 => {
                return j > 0 && rust_tokens::is_ident(toks.get(j - 1), "cfg_attr");
            }
            Kind::Open(_) if depth == 0 => return false,
            Kind::Open(_) => depth -= 1,
            Kind::Close(_) => depth += 1,
            _ => {}
        }
    }
    false
}

fn scan_asm(path: &str, toks: &[Tok], open: usize, mnemonics: &Regex, out: &mut Vec<Violation>) {
    let mut depth = 0usize;
    for tok in &toks[open..] {
        match &tok.kind {
            Kind::Open(_) => depth += 1,
            Kind::Close(_) => {
                depth -= 1;
                if depth == 0 {
                    return;
                }
            }
            Kind::Literal(text) if mnemonics.is_match(text) => out.push(Violation::new(
                NAME,
                path,
                tok.line,
                "inline assembly contains an FMA instruction; only crates/susie-core/src/rmath may fuse",
            )),
            _ => {}
        }
    }
}
