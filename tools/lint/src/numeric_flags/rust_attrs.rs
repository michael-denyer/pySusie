//! Rust `#[target_feature(enable = "...")]` checking for `numeric-flags`.

use super::NAME;
use super::line_scan::{FMA, is_fma_feature};
use crate::Violation;
use crate::rust_tokens::{Kind, is_ident, is_open, is_punct, tokenize};
use crate::text::{Lines, extension};

pub(super) fn check_target_features(
    path: &str,
    text: &str,
    lines: &Lines,
    out: &mut Vec<Violation>,
) {
    if extension(path) != "rs" || !text.contains("target_feature") {
        return;
    }
    let toks = match tokenize(text) {
        Ok(toks) => toks,
        Err(err) => {
            out.push(Violation::new(
                NAME,
                path,
                0,
                format!("cannot check target features: {err}"),
            ));
            return;
        }
    };
    for (at, tok) in toks.iter().enumerate() {
        if !is_ident(Some(tok), "target_feature") || !is_open(toks.get(at + 1), '(') {
            continue;
        }
        let args = &toks[at + 2..];
        let end = args
            .iter()
            .position(|t| t.kind == Kind::Close(')'))
            .unwrap_or(args.len());
        for arg in args[..end].windows(3) {
            if is_ident(arg.first(), "enable")
                && is_punct(arg.get(1), '=')
                && matches!(&arg[2].kind, Kind::Literal(lit) if names_fma(lit))
                && !lines.allowed(tok.line, NAME)
                && !lines.allowed(arg[0].line, NAME)
            {
                out.push(Violation::new(NAME, path, arg[0].line, FMA));
            }
        }
    }
}

fn names_fma(lit: &str) -> bool {
    syn::parse_str::<syn::LitStr>(lit).is_ok_and(|s| {
        s.value()
            .split(',')
            .any(|feature| is_fma_feature(feature.trim(), false))
    })
}
