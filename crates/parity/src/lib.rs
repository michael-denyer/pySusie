//! Golden-case reader, writer and bitwise comparator. The format is `docs/golden-format.md`.
//!
//! ```no_run
//! let golden = parity::load_case("corpus/rss/n3-default".as_ref()).unwrap();
//! let actual = parity::load_case("out/rss/n3-default".as_ref()).unwrap();
//! let report = parity::compare_cases(&golden, &actual, &parity::CompareOptions::default());
//! assert!(report.passed, "{} mismatches", report.mismatches.len());
//! ```

mod codec;
mod compare;
mod kriging;
mod load;
mod node;
mod python_case;
mod sample;
mod verbose;
mod write;

pub use compare::{
    CompareOptions, Detail, Divergence, DroppedMessages, FieldSummary, Mismatch, Report, bisect,
    compare_cases, compare_nodes,
};
pub use kriging::LogLrComparison;
pub use load::{
    DirSource, LeafSource, LoadError, MAX_LEAF_BYTES, MAX_MANIFEST_BYTES, MemorySource, load_case,
    parse_case, read_manifest, unpack_bundle,
};
pub use node::{
    Case, F64Class, List, Message, MessageClass, Node, R_NA_INT, R_NA_REAL, TraceRecord, Value,
    classify, same_f64, ulp_distance,
};
pub use python_case::compare_python_case;
pub use sample::sample_case;
pub use verbose::is_verbose_progress;
pub use write::write_case;
