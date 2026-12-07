//! `formal/vectors/cs.json` against the port. `formal/vectors/gen_cs.R` wrote R's credible sets and
//! PIPs on the x86_64 Linux oracle; this replays every case through `post::cs::in_cs_x`,
//! `post::cs::susie_get_cs` and `post::pip::susie_get_pip`. Indices must match exactly, doubles
//! bit for bit, and messages in order with exact text. `formal/vectors/check_cs.py` replays the
//! same file through the Lean models, so the two together tie those proofs to the code.
#![cfg(all(oracle_profile, not(kani)))]

use std::fmt::Debug;
use std::path::Path;

use serde_json::Value;
use susie_core::data::Class;
use susie_core::data::params::NPurity;
use susie_core::post::Messages;
use susie_core::post::cs::{CredibleSets, CsCorr, CsOptions, in_cs_x, susie_get_cs};
use susie_core::post::pip::susie_get_pip;
use susie_core::rmath::mat::Mat;
use susie_core::rmath::profile::Host as P;
use susie_core::rmath::rng::MersenneTwister;

/// `(case, field)` pairs that differ only because R's `cumsum`, `sum` and `prod` run in the
/// oracle's x87 `long double`, which `Host` has only on x86_64 Linux. Elsewhere these fields are checked to
/// differ, so the list cannot go stale. In `coverage-long-double` the x87 running sum reaches 0.95
/// at the fourth term and a binary64 one never does, so the set takes all seven variables; its
/// purity over R's four members is the same in binary64.
const X87_ONLY: &[(&str, &str)] = &[
    ("coverage-long-double", "L1.members"),
    ("coverage-long-double", "sets.cs"),
    ("coverage-long-double", "sets.purity.values"),
    ("coverage-long-double", "sets.coverage"),
    // R's `prod` in `susie_get_pip` and `sum` in `get_purity`'s mean also run in long double.
    ("basic-no-purity", "pip"),
    ("coverage-levels-0.99", "sets.purity.values"),
];

const X87_HOST: bool = cfg!(all(target_arch = "x86_64", target_os = "linux"));

fn f64_of(v: &Value) -> f64 {
    let s = v.as_str().expect("a 16-hex-digit bit pattern");
    f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array of bit patterns")
        .iter()
        .map(f64_of)
        .collect()
}

fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

fn hexes(v: &Value) -> Vec<String> {
    v.as_array()
        .expect("an array of bit patterns")
        .iter()
        .map(|b| b.as_str().expect("a bit pattern").to_owned())
        .collect()
}

fn ints(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("an array of indices")
        .iter()
        .map(|i| i.as_u64().expect("an index") as usize)
        .collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .expect("an array of strings")
        .iter()
        .map(|s| s.as_str().expect("a string").to_owned())
        .collect()
}

/// `f(v)`, or `None` where the JSON holds R's `NULL`.
fn non_null<T>(v: &Value, f: impl FnOnce(&Value) -> T) -> Option<T> {
    (!v.is_null()).then(|| f(v))
}

/// A matrix stored as a list of rows, made column-major.
fn matrix(v: &Value) -> Mat {
    let rows: Vec<Vec<f64>> = v
        .as_array()
        .expect("a list of rows")
        .iter()
        .map(f64s)
        .collect();
    let (n, p) = (rows.len(), rows[0].len());
    let data = (0..p)
        .flat_map(|j| rows.iter().map(move |r| r[j]))
        .collect();
    Mat::from_vec(n, p, data).expect("rows of equal length")
}

/// `L<k>`, susieR's name for the set of effect `k` (1-based). The port keeps the effect index.
fn name(effect: usize) -> String {
    format!("L{}", effect + 1)
}

#[derive(Default)]
struct Tally {
    compared: usize,
    x87_skipped: Vec<String>,
    failures: Vec<String>,
}

impl Tally {
    fn field<T: PartialEq + Debug>(&mut self, case: &str, field: &str, want: T, got: T) {
        let label = format!("{case} {field}");
        if !X87_HOST && X87_ONLY.contains(&(case, field)) {
            if want == got {
                self.failures.push(format!(
                    "{label}: listed in X87_ONLY but agrees on this host; remove it"
                ));
            } else {
                self.x87_skipped.push(label);
            }
            return;
        }
        self.compared += 1;
        if want != got {
            self.failures
                .push(format!("{label}:\n  expected {want:?}\n  actual   {got:?}"));
        }
    }
}

fn check_case(case: &Value, t: &mut Tally) {
    let id = case["id"].as_str().expect("an id");
    let inp = &case["inputs"];
    let alpha = matrix(&inp["alpha"]);
    let v = non_null(&inp["V"], f64s);
    let null_index = match inp["null_index"].as_u64().expect("an integer") {
        0 => None,
        k => Some(k as usize - 1),
    };
    let x = non_null(&inp["X"], matrix);
    let xcorr = non_null(&inp["Xcorr"], matrix);
    let corr = match (&x, &xcorr) {
        (Some(m), None) => Some(CsCorr::X(m.as_ref())),
        (None, Some(m)) => Some(CsCorr::Xcorr(m.as_ref())),
        (None, None) => None,
        (Some(_), Some(_)) => panic!("{id}: X and Xcorr are exclusive"),
    };
    let threshold = |name: &str| non_null(&inp[name], f64_of);
    let coverage = f64_of(&inp["coverage"]);
    let opts = CsOptions {
        coverage,
        min_abs_corr: threshold("min_abs_corr"),
        median_abs_corr: threshold("median_abs_corr"),
        dedup: inp["dedup"].as_bool().expect("a logical"),
        squared: inp["squared"].as_bool().expect("a logical"),
        n_purity: NPurity::from_r_str(inp["n_purity"].as_str().expect("\"auto\"")),
        ..CsOptions::default()
    };

    // in_CS_x on each alpha row.
    let effects = case["effects"].as_array().expect("effects");
    assert_eq!(
        effects.len(),
        alpha.nrow(),
        "{id}: one effect per alpha row"
    );
    for (l, e) in effects.iter().enumerate() {
        let row: Vec<f64> = (0..alpha.ncol())
            .map(|j| alpha.as_ref().get(l, j))
            .collect();
        let got = in_cs_x::<P>(&row, coverage)
            .map(|m| m.iter().map(|&j| j + 1).collect::<Vec<_>>())
            .map_err(|e| e.to_string());
        t.field(
            id,
            &format!("{}.members", name(l)),
            Ok(ints(&e["members"])),
            got,
        );
    }

    // susie_get_cs. With the auto n_purity cap no set here is large enough for purity to sample,
    // so the seed draws nothing.
    let mut msgs = Messages::new();
    let sets = susie_get_cs::<P>(
        alpha.as_ref(),
        v.as_deref(),
        null_index,
        corr,
        &opts,
        &mut MersenneTwister::set_seed(1),
        &mut msgs,
    );
    let want = &case["expected"]["sets"];
    match sets {
        Err(e) => t.field(id, "sets", "a value".to_owned(), format!("error: {e}")),
        Ok(sets) => check_sets(id, want, &sets, t),
    }
    let want_msgs: Vec<(String, String)> = case["expected"]["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|m| {
            let s = |k: &str| m[k].as_str().expect("a string").to_owned();
            (s("class"), s("text"))
        })
        .collect();
    let got_msgs: Vec<(String, String)> = msgs
        .iter()
        .map(|m| {
            let class = match m.class {
                Class::Message => "message",
                Class::Warning => "warning",
            };
            (class.to_owned(), m.text.clone())
        })
        .collect();
    t.field(id, "messages", want_msgs, got_msgs);

    // susie_get_pip(structure(res, class = "susie"), prior_tol = 1e-9). check_cs.py compares only
    // the pip_exact cases, because its Lean model computes in exact rationals; the port must
    // reproduce R's rounding too, so every case's PIP is compared bit for bit.
    let pip = susie_get_pip::<P>(
        alpha.as_ref(),
        v.as_deref(),
        null_index,
        None,
        false,
        f64_of(&inp["pip_prior_tol"]),
        None,
    )
    .unwrap_or_else(|e| panic!("{id}: susie_get_pip failed: {e}"));
    t.field(
        id,
        "pip",
        hexes(&case["expected"]["pip"]),
        pip.into_iter().map(hex).collect(),
    );
}

fn check_sets(id: &str, want: &Value, sets: &CredibleSets, t: &mut Tally) {
    let kept = !sets.sets.is_empty();

    let want_cs = non_null(&want["cs"], |cs| {
        cs.as_array()
            .expect("a list of sets")
            .iter()
            .map(|s| {
                (
                    s["name"].as_str().expect("a name").to_owned(),
                    ints(&s["members"]),
                )
            })
            .collect::<Vec<_>>()
    });
    let got_cs = kept.then(|| {
        sets.sets
            .iter()
            .map(|s| (name(s.effect), s.variables.iter().map(|&j| j + 1).collect()))
            .collect()
    });
    t.field(id, "sets.cs", want_cs, got_cs);
    t.field(
        id,
        "sets.coverage",
        non_null(&want["coverage"], hexes),
        kept.then(|| sets.sets.iter().map(|s| hex(s.coverage)).collect()),
    );
    t.field(
        id,
        "sets.cs_index",
        non_null(&want["cs_index"], ints),
        sets.cs_index()
            .map(|ix| ix.iter().map(|&l| l + 1).collect()),
    );

    // R's purity is a data frame named by row (`L<k>`) and column. The port keeps the triple
    // (min, mean, median) and the `squared` flag that picks R's column names, which its callers
    // render as below.
    let want_purity = &want["purity"];
    let got_purity: Option<Vec<&[f64; 3]>> = sets
        .sets
        .iter()
        .map(|s| s.purity.as_ref())
        .collect::<Option<Vec<_>>>()
        .filter(|_| kept);
    let columns = if sets.squared {
        ["min.sq.corr", "mean.sq.corr", "median.sq.corr"]
    } else {
        ["min.abs.corr", "mean.abs.corr", "median.abs.corr"]
    };
    t.field(
        id,
        "sets.purity.columns",
        non_null(&want_purity["columns"], strs),
        got_purity
            .as_ref()
            .map(|_| columns.iter().map(|c| (*c).to_owned()).collect()),
    );
    t.field(
        id,
        "sets.purity.rows",
        non_null(&want_purity["rows"], strs),
        got_purity
            .as_ref()
            .map(|_| sets.sets.iter().map(|s| name(s.effect)).collect()),
    );
    t.field(
        id,
        "sets.purity.values",
        non_null(want_purity, |purity| {
            purity["values"]
                .as_array()
                .expect("purity rows")
                .iter()
                .map(hexes)
                .collect::<Vec<_>>()
        }),
        got_purity.map(|p| {
            p.iter()
                .map(|tri| tri.iter().map(|&x| hex(x)).collect())
                .collect()
        }),
    );
    t.field(
        id,
        "sets.requested_coverage",
        want["requested_coverage"]
            .as_str()
            .expect("a bit pattern")
            .to_owned(),
        hex(sets.requested_coverage),
    );
}

#[test]
fn cs_vectors_match_r() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../formal/vectors/cs.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let data: Value = serde_json::from_str(&text).expect("cs.json is JSON");
    assert_eq!(data["format"], "susie-formal-cs");
    assert_eq!(data["format_version"], 1);
    // X87_ONLY assumes the vectors come from an x87 long double.
    assert_eq!(data["oracle"]["platform"], "x86_64-pc-linux-gnu");
    let cases = data["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 27);

    let mut t = Tally::default();
    let mut full = 0;
    for case in cases {
        let (failures, skipped) = (t.failures.len(), t.x87_skipped.len());
        check_case(case, &mut t);
        if t.failures.len() == failures && t.x87_skipped.len() == skipped {
            full += 1;
        }
    }
    println!(
        "cs.json: {full}/{} cases compared in full and bit-identical; {} fields compared",
        cases.len(),
        t.compared
    );
    for s in &t.x87_skipped {
        println!("  differs through x87 long double, compared on x86_64 Linux only: {s}");
    }
    assert!(
        t.failures.is_empty(),
        "{} disagreements with R:\n{}",
        t.failures.len(),
        t.failures.join("\n")
    );
}
