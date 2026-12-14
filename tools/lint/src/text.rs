//! Helpers shared by the text lints: file classes, comment stripping, and the allow marker.

use regex::Regex;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Comment {
    /// `# ...` in shell, YAML, TOML, Dockerfile and Makefile.
    Hash,
    /// `// ...` and `/* ... */` in Rust and C.
    Slash,
    /// `# ...` and `dnl ...` in autoconf's `configure.ac`.
    M4,
}

/// The line with a trailing comment removed. Quotes are tracked per line, so a `#` inside a quoted
/// string is not a comment. A `#`, or autoconf's `dnl`, only starts a comment at the start of a line
/// or after whitespace.
/// A `/* ... */` that code follows stays in the line, so no code is lost. One pass, so a line of
/// many inline comments costs no more than its length.
pub fn strip_comment(line: &str, style: Comment) -> &str {
    let bytes = line.as_bytes();
    let (mut single, mut double, mut escaped) = (false, false, false);
    // Where the block comments that end the line start, while only comments and whitespace follow.
    let mut trailing: Option<usize> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        let quoted = single || double;
        match b {
            b'\\' if !single => escaped = true,
            // A Rust `'` is a lifetime or a char literal, so it never opens a string.
            b'\'' if !double && style != Comment::Slash && (single || !is_apostrophe(bytes, i)) => {
                single = !single;
            }
            b'"' if !single => double = !double,
            b'#' if style != Comment::Slash
                && !quoted
                && (i == 0 || bytes[i - 1].is_ascii_whitespace()) =>
            {
                return &line[..i];
            }
            b'd' if style == Comment::M4
                && !quoted
                && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                && line[i..].starts_with("dnl")
                && bytes.get(i + 3).is_none_or(u8::is_ascii_whitespace) =>
            {
                return &line[..i];
            }
            b'/' if style == Comment::Slash && !quoted && bytes.get(i + 1) == Some(&b'/') => {
                return &line[..trailing.unwrap_or(i)];
            }
            b'/' if style == Comment::Slash && !quoted && bytes.get(i + 1) == Some(&b'*') => {
                let start = trailing.unwrap_or(i);
                match line[i + 2..].find("*/") {
                    Some(end) => {
                        trailing = Some(start);
                        i += 2 + end + 2;
                        continue;
                    }
                    None => return &line[..start],
                }
            }
            _ => {}
        }
        if !b.is_ascii_whitespace() {
            trailing = None;
        }
        i += 1;
    }
    &line[..trailing.unwrap_or(line.len())]
}

/// True for the `'` in `don't`: between two letters, so a YAML name or an English phrase does not
/// open a quote that hides the comment after it. A Python string prefix of one or two letters, as
/// in `r'...'` or `rb'...'`, still opens one.
fn is_apostrophe(bytes: &[u8], i: usize) -> bool {
    let word = bytes[..i]
        .iter()
        .rev()
        .take_while(|b| b.is_ascii_alphabetic())
        .count();
    let prefix = word <= 2 && bytes[i - word..i].iter().all(|b| b"rRbBfFuU".contains(b));
    word > 0 && !prefix && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
}

fn marker_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"lint-allow\(([a-z0-9-]+)\)\s*:\s*(\S.*)").expect("static regex"))
}

/// A file's lines in its comment style, so the allow marker can tell a comment line from code.
/// It reads as the slice of lines.
pub struct Lines<'a> {
    lines: Vec<&'a str>,
    style: Comment,
}

impl<'a> Lines<'a> {
    pub fn new(text: &'a str, style: Comment) -> Self {
        Self {
            lines: text.lines().collect(),
            style,
        }
    }

    pub fn style(&self) -> Comment {
        self.style
    }

    /// True when line `line`, counted from 1, carries `lint-allow(<rule>): <reason>`, or the line
    /// above it carries one and holds nothing but comments, so a reason beside one line's code never
    /// covers the next line. Each line is read on its own, so a line inside a `/* */` comment that
    /// an earlier line opened does not count as a comment line. A line that starts with `;`, an INI
    /// comment, counts as a comment in `Hash` style. The reason is required.
    pub fn allowed(&self, line: usize, rule: &str) -> bool {
        let has_marker = |idx: usize| {
            self.lines
                .get(idx)
                .is_some_and(|l| marker_re().captures_iter(l).any(|c| &c[1] == rule))
        };
        let only_comment = |idx: usize| {
            let code = strip_comment(self.lines[idx], self.style).trim();
            code.is_empty() || (self.style == Comment::Hash && code.starts_with(';'))
        };
        line >= 1
            && (has_marker(line - 1)
                || (line >= 2 && has_marker(line - 2) && only_comment(line - 2)))
    }
}

impl<'a> std::ops::Deref for Lines<'a> {
    type Target = [&'a str];

    fn deref(&self) -> &Self::Target {
        &self.lines
    }
}

pub fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

pub fn extension(path: &str) -> &str {
    let name = file_name(path);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext,
        _ => "",
    }
}

/// Dockerfile, Makefile, justfile and friends: files whose type is the whole name.
pub fn is_build_script_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "dockerfile"
        || lower.starts_with("dockerfile.")
        || lower.ends_with(".dockerfile")
        || lower == "containerfile"
        || lower.starts_with("containerfile.")
        || lower.ends_with(".containerfile")
        || lower == "makefile"
        || lower == "justfile"
        || lower.starts_with("makevars")
        || lower == "makeconf"
}

/// Scripts, workflows and tool configuration: the files where a command line can hide a flag.
pub fn is_command_file(path: &str) -> bool {
    matches!(
        extension(path),
        "sh" | "bash" | "yml" | "yaml" | "mk" | "py" | "toml" | "cfg" | "ini"
    ) || is_build_script_name(file_name(path))
}

pub fn under(path: &str, prefix: &str) -> bool {
    path == prefix
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// Third-party sources and the lint's own pattern tables are not ours to scan.
pub fn is_vendored(path: &str) -> bool {
    under(path, "oracle/vendor") || under(path, "tools/lint/src") || under(path, "tools/lint/tests")
}
