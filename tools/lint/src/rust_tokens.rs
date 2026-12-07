//! A flat token view of a Rust file, built on the same lexer rustc exposes to proc macros.
//!
//! Comments never appear, string literals are single tokens, and macro bodies are tokens like any
//! other code. That is what the numeric lints need and what a line grep or a syn visitor lacks:
//! `assert!(v.iter().sum::<f64>() > 0.0)` is invisible to a visitor, and `// don't .sum()` is a hit
//! for a grep.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::str::FromStr;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Ident(String),
    Punct(char),
    Literal(String),
    Open(char),
    Close(char),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tok {
    pub kind: Kind,
    /// 1-based line of the token's first character.
    pub line: usize,
}

pub fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let stream = TokenStream::from_str(src).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    flatten(stream, &mut out);
    Ok(out)
}

fn flatten(stream: TokenStream, out: &mut Vec<Tok>) {
    for tree in stream {
        match tree {
            TokenTree::Ident(i) => {
                out.push(Tok {
                    line: i.span().start().line,
                    kind: Kind::Ident(i.to_string().trim_start_matches("r#").to_owned()),
                });
            }
            TokenTree::Punct(p) => {
                out.push(Tok {
                    line: p.span().start().line,
                    kind: Kind::Punct(p.as_char()),
                });
            }
            TokenTree::Literal(l) => {
                out.push(Tok {
                    line: l.span().start().line,
                    kind: Kind::Literal(l.to_string()),
                });
            }
            TokenTree::Group(g) => {
                let (open, close) = match g.delimiter() {
                    Delimiter::Parenthesis => (Some('('), Some(')')),
                    Delimiter::Brace => (Some('{'), Some('}')),
                    Delimiter::Bracket => (Some('['), Some(']')),
                    Delimiter::None => (None, None),
                };
                let (start, end) = (g.span_open().start().line, g.span_close().start().line);
                if let Some(c) = open {
                    out.push(Tok {
                        line: start,
                        kind: Kind::Open(c),
                    });
                }
                flatten(g.stream(), out);
                if let Some(c) = close {
                    out.push(Tok {
                        line: end,
                        kind: Kind::Close(c),
                    });
                }
            }
        }
    }
}

pub fn is_ident(tok: Option<&Tok>, name: &str) -> bool {
    matches!(tok, Some(Tok { kind: Kind::Ident(i), .. }) if i == name)
}

pub fn is_punct(tok: Option<&Tok>, c: char) -> bool {
    matches!(tok, Some(Tok { kind: Kind::Punct(p), .. }) if *p == c)
}

pub fn is_open(tok: Option<&Tok>, c: char) -> bool {
    matches!(tok, Some(Tok { kind: Kind::Open(o), .. }) if *o == c)
}

/// A call of the form `.name(...)` or `.name::<T>(...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodCall {
    pub name: String,
    pub line: usize,
    /// Token texts between the turbofish angle brackets, when present.
    pub turbofish: Option<Vec<String>>,
    /// Kind of the first token inside the call parentheses and the token after it.
    pub first_arg: Option<Kind>,
    pub second_after_first: Option<Kind>,
}

pub fn method_calls(toks: &[Tok]) -> Vec<MethodCall> {
    let mut calls = Vec::new();
    for (i, tok) in toks.iter().enumerate() {
        if !is_punct(Some(tok), '.') || is_punct(toks.get(i + 1), '.') {
            continue;
        }
        let Some(Tok {
            kind: Kind::Ident(name),
            line,
        }) = toks.get(i + 1)
        else {
            continue;
        };
        let mut j = i + 2;
        let mut turbofish = None;
        if is_punct(toks.get(j), ':')
            && is_punct(toks.get(j + 1), ':')
            && is_punct(toks.get(j + 2), '<')
        {
            let mut depth = 0usize;
            let mut inner = Vec::new();
            j += 2;
            while let Some(t) = toks.get(j) {
                match &t.kind {
                    Kind::Punct('<') => depth += 1,
                    Kind::Punct('>') if !is_punct(toks.get(j - 1), '-') => {
                        depth -= 1;
                        if depth == 0 {
                            j += 1;
                            break;
                        }
                    }
                    Kind::Ident(s) | Kind::Literal(s) if depth >= 1 => inner.push(s.clone()),
                    Kind::Punct(c) if depth >= 1 => inner.push(c.to_string()),
                    _ => {}
                }
                j += 1;
            }
            turbofish = Some(inner);
        }
        if !is_open(toks.get(j), '(') {
            continue;
        }
        calls.push(MethodCall {
            name: name.clone(),
            line: *line,
            turbofish,
            first_arg: toks.get(j + 1).map(|t| t.kind.clone()),
            second_after_first: toks.get(j + 2).map(|t| t.kind.clone()),
        });
    }
    calls
}
