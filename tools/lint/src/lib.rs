//! Repository lints for the pySusie port.
//!
//! Each lint takes a [`Repo`] and returns every [`Violation`] it finds, so a test can build a
//! throwaway tree, run one lint, and assert that it fires or stays silent.

use std::fmt;

pub mod cargo_test_targets;
pub mod derived_from;
pub mod discover;
pub mod fused_math;
pub mod iter_reductions;
pub mod license_notice;
pub mod numeric_flags;
pub mod quiet_flags;
pub mod repo;
pub mod rust_tokens;
pub mod text;
pub mod workflows;
mod yaml_ast;

pub use repo::Repo;

/// One finding: which lint, where, and what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub lint: &'static str,
    pub path: String,
    pub line: usize,
    pub message: String,
}

impl Violation {
    pub fn new(lint: &'static str, path: &str, line: usize, message: impl Into<String>) -> Self {
        Self {
            lint,
            path: path.to_owned(),
            line,
            message: message.into(),
        }
    }
}

/// A source file a lint must check but cannot read, because it is over 2 MiB or not UTF-8. Skipping it
/// silently would let it hold anything.
pub fn unreadable(lint: &'static str, path: &str) -> Violation {
    Violation::new(
        lint,
        path,
        0,
        "cannot be read (over 2 MiB or not UTF-8), so it cannot be checked",
    )
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}: [{}] {}", self.path, self.lint, self.message)
        } else {
            write!(
                f,
                "{}:{}: [{}] {}",
                self.path, self.line, self.lint, self.message
            )
        }
    }
}

pub type LintFn = fn(&Repo) -> Vec<Violation>;

/// Every repository lint, in the order `susie-lint all` runs them.
pub const LINTS: &[(&str, LintFn)] = &[
    (fused_math::NAME, fused_math::check),
    (iter_reductions::NAME, iter_reductions::check),
    (numeric_flags::NAME, numeric_flags::check),
    (quiet_flags::NAME, quiet_flags::check),
    (cargo_test_targets::NAME, cargo_test_targets::check),
    (derived_from::NAME, derived_from::check),
    (license_notice::NAME, license_notice::check),
    (workflows::PINS_NAME, workflows::check_pins),
    (workflows::RUN_NAME, workflows::check_run_interpolation),
    (workflows::PERMS_NAME, workflows::check_permissions),
];
