//! Line-by-line and multi-line string-concatenation flag scanning and CPU/FMA feature
//! classification rules for `numeric-flags`.

use super::{NAME, is_c_family};
use crate::Violation;
use crate::text::{Comment, Lines, extension, strip_comment};
use regex::Regex;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::OnceLock;

pub(super) const FMA: &str = "enabling FMA, or a feature that implies it, invites fused arithmetic";
const CPU_TUNED: &str = "a CPU-tuned build can turn FMA on; name `x86-64` or `x86-64-v2` on x86_64, `armv8-a` on aarch64, or `generic`";
pub(super) const CPU_COMPUTED: &str = "a CPU named by a variable or computed by the build cannot be checked; name a baseline or give a reason";

/// Sub-flags of fast-math (GCC, Clang, MSVC, Intel, and GCC `optimize` attributes/pragmas).
const FAST_MATH_PARTS: &[&str] = &[
    r"-f(associative|reciprocal)-math",
    r"-ffinite-math-only",
    r"-fno-signed-zeros",
    r"-fno-honor-(nans|infinities)",
    r"-menable-no-(nans|infs)",
    r"-fapprox-func",
    r"-ffp-model=(fast|aggressive)",
    r"(^|[^\w-])[/-]fp:fast\b",
    r#"(^|[^\w-])-fp-model["'\s=:,]+fast\b"#,
    r"(?:\boptimize\s*\(|\bGCC\s+optimize\b)[^)]*[^\w-](associative-math|reciprocal-math|finite-math-only|no-signed-zeros)\b",
];

/// Compiler flags enabling FMA or a feature that implies it (`target-feature`, `-m*`, `-mattr`).
const FMA_FLAG_PARTS: &[&str] = &[
    r"target[-_]feature[^\n]*\+(fma4?\b|avx512[\w-]*|avx10(?:[\w.-]*\w)?)",
    r"(^|[^\w-])-m(fma4?\b|xop\b|(?:amx-)?avx512[\w-]*|avx10(?:[\w.-]*\w)?)",
    r#"-mattr[\s=]+\\?["']?(?:[^\s"',]*,)*\+?(fma4?\b|avx512|avx10|xop\b)"#,
    r#"-mattr=[^\s"']*\+(fma4?\b|avx512|avx10|xop\b)"#,
];

const SIMPLE_PATTERNS: &[(&str, &str)] = &[
    (
        r"(?i)fast[-_]?math",
        "fast-math reassociates and drops IEEE checks",
    ),
    // GCC's `optimize` attribute and pragma take options without `-f`, and the pragma takes its
    // strings without parentheses.
    (
        r"(?i)(^|[^\w])-Ofast\b|(?:\boptimize\s*\(|\bGCC\s+optimize\b)[^)]*\bOfast\b",
        "-Ofast enables fast-math",
    ),
    (
        r"(?i)unsafe-?(fp-)?math",
        "unsafe math optimizations change results",
    ),
    (
        r"(?i)\bfloat_control\s*\(\s*precise\s*,\s*off\b[^)]*\)?|\bclang\s+fp\s+(reassociate|reciprocal)\s*\(\s*on\s*\)?",
        "this pragma lets the compiler reassociate, approximate or fuse the arithmetic after it",
    ),
    (
        r#"(?i)target[-_]cpu(?:["'\s=:\\]|-Xclang){0,4}native\b|-m(arch|cpu)=\\?["']?native\b|\barch=native\b"#,
        "a host-tuned build is not reproducible across machines",
    ),
    // MSVC's `/arch`, and clang-cl's `-arch:` spelling of it. Case matters.
    (
        r"(?:/|(?:^|[^\w-])-)arch:(?:CORE-|COMMON-|MIC-)?AVX(?:2|512\w*|10(?:[\w.-]*\w)?)",
        FMA,
    ),
    (
        r"(?i)fp[_\s]contract\s*[\s(]\s*(on|fast)\b",
        "FP_CONTRACT lets the compiler fuse multiply-add",
    ),
];

/// Spellings that turn the risky behaviour off. They are safe, and they contain a banned word.
const SAFE: &str = r"(?i)-fno-(fast-math|unsafe-math-optimizations)";
const CONTRACT: &str = r#"(?i)fp-contract\s*=\s*["']?([A-Za-z0-9_-]+)"#;

/// The ways a build names a CPU: rustc's `target-cpu` / `target_cpu`, `-march`/`-mcpu`, llc's
/// `--mcpu`, and clang `-cc1`'s `-target-cpu`.
const CPU_FLAGS: &[(&str, &str)] = &[
    (r#"(?:^|[\s"'=\x1f]|-C|\\x1f)"#, r#"target-cpu=\\?["']?"#),
    (
        r#"(?:-C\s*|--codegen[=\s]|["'\x1f]|\\x1f)"#,
        r#"target_cpu=\\?["']?"#,
    ),
    (r"(?:^|[^\w-])", r#"--?m(?:arch|cpu)=\\?["']?"#),
    (
        r"(?:^|[^\w-])",
        r#"-target-cpu[\s"',]+(?:-Xclang[\s"',]+)?"#,
    ),
];

/// Shared variable/placeholder sub-pattern for computed CPU names.
const SHARED_VAR_EXPR: &str = r"\$\{\{[^}]*\}\}|\$\([^)]*\)|\$\{[^}]*\}|\{[^}]*\}|@\w+@";

/// Intel's `-x`, `-ax`, `/Qx`, and `/Qax` codes, comma-separated, in any case.
const INTEL: &str = r"(?:^|[^\w-])(?P<flag>(?:-|/Q)a?x(?P<codes>[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9](?:,[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9])*)\b)";

/// The Intel codes that turn FMA on, matched in any case.
const INTEL_FMA: &[&str] = &[
    "HOST",
    "KNL",
    "KNM",
    "CORE-AVX2",
    "CORE-AVX512",
    "COMMON-AVX512",
    "MIC-AVX512",
    "HASWELL",
    "BROADWELL",
    "SKYLAKE",
    "SKYLAKE-AVX512",
    "AMBERLAKE",
    "COFFEELAKE",
    "KABYLAKE",
    "WHISKEYLAKE",
    "CANNONLAKE",
    "CASCADELAKE",
    "COOPERLAKE",
    "ICELAKE",
    "ICELAKE-CLIENT",
    "ICELAKE-SERVER",
    "TIGERLAKE",
    "ROCKETLAKE",
    "ALDERLAKE",
    "SAPPHIRERAPIDS",
    "RAPTORLAKE",
    "METEORLAKE",
    "ARROWLAKE",
    "LUNARLAKE",
    "PANTHERLAKE",
    "EMERALDRAPIDS",
    "GRANITERAPIDS",
    "DIAMONDRAPIDS",
    "SIERRAFOREST",
    "GRANDRIDGE",
    "CLEARWATERFOREST",
];

/// The Intel codes that do not turn FMA on.
const INTEL_WITHOUT_FMA: &[&str] = &[
    "SSE2",
    "SSE3",
    "SSSE3",
    "SSE4.1",
    "SSE4.2",
    "AVX",
    "CORE-AVX-I",
    "ATOM_SSE4.2",
    "ATOM_SSSE3",
];

/// Baseline CPUs that do not turn FMA on.
const BASELINE_CPUS: &[&str] = &["x86-64", "x86-64-v2", "armv8-a", "generic"];

struct CompiledRules {
    patterns: Vec<(Regex, &'static str)>,
    safe: Regex,
    contract: Regex,
    cpu_flags: Vec<Regex>,
    intel: Regex,
    c_adjacent: Regex,
    py_adjacent: Regex,
    concat: Regex,
    literal: Regex,
}

fn compiled() -> &'static CompiledRules {
    static RULES: OnceLock<CompiledRules> = OnceLock::new();
    RULES.get_or_init(|| {
        let mut patterns: Vec<(Regex, &'static str)> = SIMPLE_PATTERNS
            .iter()
            .map(|(p, why)| (Regex::new(p).expect("static regex"), *why))
            .collect();
        patterns.push((
            Regex::new(&format!("(?i){}", FAST_MATH_PARTS.join("|"))).expect("static regex"),
            "this flag is part of fast-math",
        ));
        patterns.push((
            Regex::new(&format!("(?i){}", FMA_FLAG_PARTS.join("|"))).expect("static regex"),
            FMA,
        ));
        let cpu_name = format!(
            r#"(?:(?P<cpu>[A-Za-z0-9_+-](?:[A-Za-z0-9_.+-]*[A-Za-z0-9_+-])?)(?P<tail>{SHARED_VAR_EXPR}|\$\w+|%\w+%?|["']+\$|["']\s*\+|["']+[\w-][\w.+-]*)?|(?P<var>{SHARED_VAR_EXPR}|\$[\w.+-]*|%\w*%?|`[^`]*`?))?"#
        );
        let cpu_flags = CPU_FLAGS
            .iter()
            .map(|(before, flag)| {
                Regex::new(&format!("(?i){before}(?P<flag>{flag}{cpu_name})"))
                    .expect("static regex")
            })
            .collect();
        CompiledRules {
            patterns,
            safe: Regex::new(SAFE).expect("static regex"),
            contract: Regex::new(CONTRACT).expect("static regex"),
            cpu_flags,
            intel: Regex::new(INTEL).expect("static regex"),
            c_adjacent: Regex::new(r#""\s*""#).expect("static regex"),
            py_adjacent: Regex::new(r#"["']\s*["']"#).expect("static regex"),
            concat: Regex::new(
                r#"concat!\s*\(\s*((?:"(?:[^"\\]|\\.)*"\s*,\s*)*"(?:[^"\\]|\\.)*")\s*,?\s*\)"#,
            )
            .expect("static regex"),
            literal: Regex::new(r#""((?:[^"\\]|\\.)*)""#).expect("static regex"),
        }
    })
}

fn intel_code_turns_fma_on(code: &str) -> bool {
    let lower = code.to_ascii_lowercase();
    INTEL_FMA.iter().any(|c| code.eq_ignore_ascii_case(c))
        || lower.contains("avx2")
        || lower.contains("avx512")
        || (code.len() >= 5
            && !code.bytes().any(|b| b.is_ascii_lowercase())
            && !INTEL_WITHOUT_FMA.contains(&code))
}

/// Why a build may not name this CPU, or `None` for a baseline and for `native`, which `patterns`
/// reports.
pub(super) fn refused_cpu(name: &str) -> Option<&'static str> {
    // aarch64's `+crc` and the like add extensions to a CPU without changing which.
    let base = name.split('+').next().unwrap_or(name);
    let allowed = name.eq_ignore_ascii_case("native")
        || BASELINE_CPUS.iter().any(|b| base.eq_ignore_ascii_case(b));
    (!allowed).then_some(CPU_TUNED)
}

/// Whether a CPU feature turns FMA on. With `include_clang_only`, also matches C/clang features
/// (`xop`, `amx-avx512`) that rustc does not treat as enabling FMA.
pub(super) fn is_fma_feature(item: &str, include_clang_only: bool) -> bool {
    matches!(item, "fma" | "fma4")
        || (include_clang_only && matches!(item, "xop" | "amx-avx512"))
        || item.starts_with("avx512")
        || item.starts_with("avx10")
}

/// A matched flag as a message quotes it: without the leading delimiter or quotes/escapes.
fn shown(flag: &str) -> String {
    let last = flag
        .to_ascii_lowercase()
        .replace('_', "-")
        .rfind("target-feature")
        .unwrap_or(0);
    flag[last..]
        .trim_start_matches(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '+' | '/')))
        .replace(['"', '\'', '\\'], "")
        .trim()
        .to_owned()
}

pub(super) fn scan_lines(path: &str, lines: &Lines, style: Comment, out: &mut Vec<Violation>) {
    let rules = compiled();
    let is_c = is_c_family(path);
    let is_rs = extension(path) == "rs";
    let adjacent: Option<(&Regex, &[char])> = match extension(path) {
        "py" => Some((&rules.py_adjacent, &['"', '\''])),
        _ if is_c => Some((&rules.c_adjacent, &['"'])),
        _ => None,
    };

    // Strip comments and safe `-fno-*` spellings once per line.
    let cleaned: Vec<Cow<'_, str>> = lines
        .iter()
        .map(|l| rules.safe.replace_all(strip_comment(l, style), " "))
        .collect();

    let mut idx = 0;
    while idx < cleaned.len() {
        // A line that ends in a string literal goes on in a line that starts with one.
        let mut chain = cleaned[idx].as_ref().to_owned();
        let mut end = idx;
        while let Some((_, ends)) = adjacent
            && chain.trim_end().ends_with(ends)
            && end + 1 < cleaned.len()
            && cleaned[end + 1].trim_start().starts_with(ends)
        {
            end += 1;
            chain.push_str(&cleaned[end]);
        }
        // Each line reports its own flags under its own marker. A flag that only the joined lines
        // spell reports at the first of them, under that line's marker.
        let mut seen: HashSet<String> = HashSet::new();
        for (offset, line) in cleaned[idx..=end].iter().enumerate() {
            let at = idx + offset;
            let hits = hits_in(&join_literals(line, adjacent, is_rs, rules), is_c);
            if !hits.is_empty() && !lines.allowed(at + 1, NAME) {
                for message in &hits {
                    out.push(Violation::new(NAME, path, at + 1, message.clone()));
                }
            }
            seen.extend(hits);
        }
        if end > idx && !lines.allowed(idx + 1, NAME) {
            for message in hits_in(&join_literals(&chain, adjacent, is_rs, rules), is_c) {
                if !seen.contains(&message) {
                    out.push(Violation::new(NAME, path, idx + 1, message));
                }
            }
        }
        idx = end + 1;
    }
}

fn join_literals<'a>(
    text: &'a str,
    adjacent: Option<(&Regex, &[char])>,
    is_rs: bool,
    rules: &CompiledRules,
) -> Cow<'a, str> {
    match adjacent {
        Some((re, _)) => re.replace_all(text, ""),
        None if is_rs => rules.concat.replace_all(text, |c: &regex::Captures| {
            let joined: String = rules
                .literal
                .captures_iter(&c[1])
                .map(|s| s[1].to_owned())
                .collect();
            format!("\"{joined}\"")
        }),
        None => Cow::Borrowed(text),
    }
}

fn hits_in(line: &str, is_c: bool) -> Vec<String> {
    let rules = compiled();
    let mut hits: Vec<String> = Vec::new();
    for (re, why) in &rules.patterns {
        if let Some(m) = re.find(line) {
            hits.push(format!("`{}`: {why}", shown(m.as_str())));
        }
    }
    for cap in rules.contract.captures_iter(line) {
        if !cap[1].eq_ignore_ascii_case("off") {
            hits.push(format!(
                "`{}` lets the compiler fuse multiply-add; only `off` is allowed",
                &cap[0]
            ));
        }
    }
    if !is_c {
        for cap in rules.intel.captures_iter(line) {
            if cap["codes"].split(',').any(intel_code_turns_fma_on) {
                hits.push(format!("`{}`: {FMA}", &cap["flag"]));
            }
        }
    }
    for cap in rules.cpu_flags.iter().flat_map(|re| re.captures_iter(line)) {
        let literal = cap.name("cpu").filter(|_| cap.name("tail").is_none());
        let why = match literal {
            Some(name) => match refused_cpu(name.as_str()) {
                Some(why) => why,
                None => continue,
            },
            None => CPU_COMPUTED,
        };
        hits.push(format!("`{}`: {why}", shown(&cap["flag"])));
    }
    hits
}
