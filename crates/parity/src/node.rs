use serde::{Deserialize, Serialize};

/// R's `NA_integer_` and the `NA` of a logical vector.
pub const R_NA_INT: i32 = i32::MIN;

/// R's `NA_real_` as R creates it: a signalling NaN whose low word is 1954. Arithmetic quiets it
/// to `0x7ff8_0000_0000_07a2`; both are NA because only the low word decides.
pub const R_NA_REAL: u64 = 0x7ff0_0000_0000_07a2;

const R_NA_LOW_WORD: u32 = 1954;
const EXPONENT_MASK: u64 = 0x7ff0_0000_0000_0000;
const MANTISSA_MASK: u64 = 0x000f_ffff_ffff_ffff;

/// A golden case: one call into susieR on the oracle and everything it returned.
#[derive(Clone, Debug)]
pub struct Case {
    pub case_id: String,
    pub call: String,
    pub seed: Option<i64>,
    pub oracle: serde_json::Value,
    pub inputs: Node,
    pub output: Node,
    pub messages: Vec<Message>,
    pub trace: Vec<TraceRecord>,
}

/// A value with the R attributes it carries (`names` of an atomic vector, `dimnames`, `class`,
/// `row.names`, ...). `dim` is never an attribute here, because each leaf holds its shape.
#[derive(Clone, Debug)]
pub struct Node {
    pub value: Value,
    pub attrs: Option<List>,
}

/// Leaf data is column-major, as R stores it. Logicals use 1, 0 and [`R_NA_INT`].
#[derive(Clone, Debug)]
pub enum Value {
    Null,
    F64 {
        shape: Vec<usize>,
        data: Vec<f64>,
    },
    I32 {
        shape: Vec<usize>,
        data: Vec<i32>,
    },
    Lgl {
        shape: Vec<usize>,
        data: Vec<i32>,
    },
    Str {
        shape: Vec<usize>,
        values: Vec<Option<String>>,
    },
    List(List),
}

/// An R list or data frame. `names`, when present, has one entry per item.
#[derive(Clone, Debug)]
pub struct List {
    pub names: Option<Vec<Option<String>>>,
    pub items: Vec<Node>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub class: MessageClass,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageClass {
    Message,
    Warning,
}

/// Per-effect state after one `single_effect_update()` call. `iter` counts from 1 and `l` is
/// susieR's 1-based effect index.
#[derive(Clone, Debug)]
pub struct TraceRecord {
    pub iter: u32,
    pub l: u32,
    pub fields: Node,
}

/// How the parity check treats an f64: R's NA and every other NaN compare by class, and every
/// other value compares by bit pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum F64Class {
    Na,
    NaN,
    Number,
}

/// Classifies a bit pattern the way R's `R_IsNA` and `ISNAN` do.
pub fn classify(bits: u64) -> F64Class {
    let is_nan = bits & EXPONENT_MASK == EXPONENT_MASK && bits & MANTISSA_MASK != 0;
    if !is_nan {
        F64Class::Number
    } else if bits as u32 == R_NA_LOW_WORD {
        F64Class::Na
    } else {
        F64Class::NaN
    }
}

/// The parity rule for one f64: R's NA matches any NA, any other NaN matches any other NaN, and
/// every other value matches only its own bit pattern.
pub fn same_f64(golden: u64, actual: u64) -> bool {
    let class = classify(golden);
    class == classify(actual) && (class != F64Class::Number || golden == actual)
}

/// Number of representable doubles between two bit patterns, with `-0.0` one step below `+0.0`.
/// Zero exactly when the bit patterns are equal. Meaningful only for [`F64Class::Number`] values.
pub fn ulp_distance(a: u64, b: u64) -> u64 {
    order_key(a).abs_diff(order_key(b))
}

// Maps sign-magnitude bits onto an unsigned order: negatives are inverted, positives get the top bit.
fn order_key(bits: u64) -> u64 {
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

impl Node {
    pub fn new(value: Value) -> Self {
        Node { value, attrs: None }
    }

    /// The item named `name` when this node is a named list.
    pub fn get(&self, name: &str) -> Option<&Node> {
        match &self.value {
            Value::List(list) => list.get(name),
            _ => None,
        }
    }

    /// Follows a `/`-separated path of list names, such as `"sets/cs"`.
    pub fn at(&self, path: &str) -> Option<&Node> {
        path.split('/').try_fold(self, |node, name| node.get(name))
    }

    /// The attribute named `name`, such as `"names"` or `"class"`.
    pub fn attr(&self, name: &str) -> Option<&Node> {
        self.attrs.as_ref()?.get(name)
    }
}

impl List {
    pub fn get(&self, name: &str) -> Option<&Node> {
        let names = self.names.as_ref()?;
        let index = names.iter().position(|n| n.as_deref() == Some(name))?;
        self.items.get(index)
    }

    /// Each name that appears more than once, NA included, in order of its second appearance.
    pub(crate) fn duplicate_names(&self) -> Vec<Option<String>> {
        repeated_names(self.names.as_deref().unwrap_or_default())
    }
}

/// `List::duplicate_names` for any name type. A scan, not a set: attrs lists hold a handful of
/// names, and Kani can check the scan on small names (see the header above `proofs`).
fn repeated_names<T: PartialEq + Clone>(names: &[Option<T>]) -> Vec<Option<T>> {
    let mut repeated = Vec::new();
    for (i, name) in names.iter().enumerate() {
        if names[..i].contains(name) && !repeated.contains(name) {
            repeated.push(name.clone());
        }
    }
    repeated
}

impl Value {
    pub fn kind(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::F64 { .. } => "f64",
            Value::I32 { .. } => "i32",
            Value::Lgl { .. } => "lgl",
            Value::Str { .. } => "str",
            Value::List(_) => "list",
        }
    }

    pub fn shape(&self) -> Option<&[usize]> {
        match self {
            Value::F64 { shape, .. }
            | Value::I32 { shape, .. }
            | Value::Lgl { shape, .. }
            | Value::Str { shape, .. } => Some(shape),
            Value::Null | Value::List(_) => None,
        }
    }
}

// The harnesses in `proofs` call this file's f64 parity rule: `classify` (lines 98-108, with
// `R_NA_REAL` and `R_NA_LOW_WORD` at 8-10), `same_f64` (110-115), and `ulp_distance` with
// `order_key` (117-130); and `repeated_names` (169-179), the body of `List::duplicate_names`
// (163-166). Source read at 2e20a0c4.
//
// Callers: `Comparer::f64s` (compare.rs 410-433) passes every golden and actual f64's bits to
// `same_f64` (line 417), and to `ulp_distance` only when both are `F64Class::Number`, infinities
// included (418-419); `kriging.rs` 68 passes `same_f64` each pair with a non-finite side. Every
// u64 is a bit pattern those callers can pass, so the harnesses take any u64 and assume nothing
// about it. `ulp_distance_counts_adjacent_doubles_as_one` assumes a finite `a` of either sign,
// so `a + 1` is its neighbour one step further from zero; that is the property's premise, not a
// caller constraint.
//
// Integer widths are the production ones: u64 bit patterns and u32 low words. None of these
// functions loops, so every f64 harness has unwind bound 1. No callee is stubbed.
//
// `List::duplicate_names`'s callers are `Comparer::node` (compare.rs 296-313), which reports
// `Detail::DuplicateAttrs` when either side's attrs list repeats a name (301-312), and `resolve`
// (load.rs 366-369), which refuses such a list. It passes its names, as `Option<String>`, to
// `repeated_names`, whose harness takes up to 4 names, each NA or one of two `u8` names: the
// function only compares and clones names, so `u8` stands in for `String`. Kani does not check
// the one-line `duplicate_names`; dropping its NA names fails the cargo test
// `duplicate_attribute_names_fail_even_against_themselves` (tests/detects.rs). R's attrs lists
// hold a handful of names. The function scans
// rather than keeping a set because Kani 0.68 could not check a set: `HashSet::new()` reaches
// std's `CCRandomGenerateBytes` on macOS, which Kani does not support, and a `BTreeSet` on
// `[NA, NA]` or a fixed-key `HashSet` on `["a", NA, "a"]` each ran past 10 minutes. With
// `String` names the scan's harness ran CBMC out of memory, at 23.7 GB, and with names collected
// into a `Vec` of symbolic length CBMC's footprint passed 70 GB, so the harness slices an array.
#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(1)]
    fn classify_matches_r_definitions() {
        assert_eq!(classify(R_NA_REAL), F64Class::Na);
        assert_eq!(classify(0x7ff8_0000_0000_07a2), F64Class::Na);
        let bits: u64 = kani::any();
        let is_nan = f64::from_bits(bits).is_nan();
        match classify(bits) {
            F64Class::Na => {
                assert!(is_nan && bits as u32 == R_NA_LOW_WORD);
                kani::cover!(bits == R_NA_REAL, "R's NA as R creates it");
                kani::cover!(
                    bits == 0x7ff8_0000_0000_07a2,
                    "R's NA quieted by arithmetic"
                );
            }
            F64Class::NaN => {
                assert!(is_nan && bits as u32 != R_NA_LOW_WORD);
                kani::cover!(bits == f64::NAN.to_bits(), "the default quiet NaN");
            }
            F64Class::Number => {
                assert!(!is_nan);
                kani::cover!(
                    bits == f64::INFINITY.to_bits(),
                    "infinity: all-ones exponent, zero mantissa"
                );
                kani::cover!(
                    bits as u32 == R_NA_LOW_WORD,
                    "a number whose low word is NA's 1954"
                );
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(1)]
    fn same_f64_is_an_equivalence_on_classes() {
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        assert!(same_f64(a, a));
        assert_eq!(same_f64(a, b), same_f64(b, a));
        if same_f64(a, b) {
            assert_eq!(classify(a), classify(b));
            kani::cover!(a != b, "two different bit patterns match");
            kani::cover!(
                a == R_NA_REAL && b == 0x7ff8_0000_0000_07a2,
                "R's NA matches its quieted form"
            );
        }
    }

    #[kani::proof]
    #[kani::unwind(1)]
    fn same_f64_compares_numbers_by_bits_and_nan_by_class() {
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        match (classify(a), classify(b)) {
            (F64Class::Number, F64Class::Number) => {
                assert_eq!(same_f64(a, b), a == b);
                kani::cover!(
                    f64::from_bits(a) == f64::from_bits(b) && a != b,
                    "+0.0 against -0.0: equal numbers, different bits"
                );
            }
            (ca, cb) if ca == cb => {
                assert!(same_f64(a, b));
                kani::cover!(a != b, "two different NaNs of one class");
            }
            _ => {
                assert!(!same_f64(a, b));
                kani::cover!(
                    classify(a) == F64Class::Na && classify(b) == F64Class::NaN,
                    "R's NA against another NaN"
                );
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(1)]
    fn ulp_distance_is_zero_exactly_when_bits_match() {
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        assert_eq!(ulp_distance(a, b) == 0, a == b);
        kani::cover!(ulp_distance(a, b) == 0, "equal bits");
        kani::cover!(
            ulp_distance(a, b) == 1 && a >> 63 != b >> 63,
            "+0.0 and -0.0, one step apart across the sign"
        );
    }

    #[kani::proof]
    #[kani::unwind(1)]
    fn ulp_distance_is_symmetric() {
        let a: u64 = kani::any();
        let b: u64 = kani::any();
        assert_eq!(ulp_distance(a, b), ulp_distance(b, a));
        kani::cover!(
            a >> 63 != b >> 63 && ulp_distance(a, b) == 1,
            "+0.0 and -0.0, one step apart across the sign"
        );
        kani::cover!(
            ulp_distance(a, b) == u64::MAX,
            "the widest span, from the largest negative NaN to the largest positive one"
        );
    }

    #[kani::proof]
    #[kani::unwind(1)]
    fn ulp_distance_counts_adjacent_doubles_as_one() {
        let a: u64 = kani::any();
        kani::assume(f64::from_bits(a).is_finite());
        assert_eq!(ulp_distance(a, a + 1), 1);
        kani::cover!(a == 0, "+0.0 to the smallest subnormal");
        kani::cover!(
            a == f64::MAX.to_bits(),
            "the largest finite double to infinity"
        );
        kani::cover!(
            a == (-0.0f64).to_bits(),
            "-0.0 to the negative smallest subnormal"
        );
        kani::cover!(
            a == (-f64::MAX).to_bits(),
            "the most negative finite double to negative infinity"
        );
        kani::cover!(
            a >> 63 == 1 && a & 1 == 1,
            "an odd negative pattern, whose step carries out of the low bit"
        );
    }

    /// A name from its code: NA, or one of two names.
    fn name(code: u8) -> Option<u8> {
        (code != 0).then_some(code)
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn repeated_names_reports_each_repeat_once_at_its_second_appearance() {
        let codes: [u8; 4] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 4);
        kani::assume(codes[0] <= 2 && codes[1] <= 2 && codes[2] <= 2 && codes[3] <= 2);
        let names: [Option<u8>; 4] = codes.map(name);
        let got = repeated_names(&names[..len]);
        // Position i is a second appearance when exactly one earlier name equals its name. The
        // spec's loops have constant bounds so that Kani unrolls them once each.
        let mut expected = [None; 4];
        let mut count = 0;
        for i in 0..4 {
            let mut earlier = 0;
            for j in 0..4 {
                if j < i && codes[j] == codes[i] {
                    earlier += 1;
                }
            }
            if i < len && earlier == 1 {
                expected[count] = name(codes[i]);
                count += 1;
            }
        }
        assert_eq!(got.len(), count);
        for k in 0..4 {
            if k < count {
                assert_eq!(got[k], expected[k]);
            }
        }
        let listed = &codes[..len];
        kani::cover!(*listed == [0, 0], "two NA names, the case ec65f004 fixed");
        kani::cover!(
            *listed == [1, 0, 1, 1],
            "a name's third appearance, not reported again"
        );
        kani::cover!(
            *listed == [1, 2, 2, 1],
            "two repeats, in order of second appearance"
        );
    }
}
