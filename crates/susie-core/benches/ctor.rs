//! PR2's perf probe on the Rust side: `individual_data_constructor` under `susie()`'s defaults on
//! unmappable_data (1000 by 5000), read from the `ctor-perf` golden case.
//!
//!   cargo bench -p susie-core --bench ctor [-- <rounds>]
//!
//! Each round runs the constructor once untimed, then once timed, as `oracle/constructors/perf.R`
//! does, and prints `rust_seconds <s>`. The case comes from `$SUSIE_CTOR_CORPUS` or
//! `corpus/constructors` (`oracle/constructors/gen.sh full perf`).

#[cfg(all(oracle_profile, not(kani)))]
fn main() {
    use std::path::PathBuf;
    use std::time::Instant;

    use parity::Value;
    use susie_core::data::{IndividualOptions, Matrix, Vector, individual_data_constructor};
    use susie_core::rmath::profile::Host as P;

    let rounds: usize = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .map_or(1, |a| a.parse().expect("rounds is a count"));
    let base = std::env::var_os("SUSIE_CTOR_CORPUS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/constructors")
        });
    let dir = base.join("ctor-perf/perf-unmappable-default");
    let case = parity::load_case(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let (x, y) = match (
        &case.inputs.get("X").unwrap().value,
        &case.inputs.get("y").unwrap().value,
    ) {
        (Value::F64 { shape, data: x }, Value::F64 { data: y, .. }) => ((shape[0], shape[1], x), y),
        _ => panic!("X and y are doubles"),
    };
    let opts = IndividualOptions::default();
    let build = || {
        let xm = Matrix::new(x.0, x.1, x.2.as_slice(), None).expect("valid X");
        let mut log = Vec::new();
        let out = individual_data_constructor::<P>(xm, Vector::new(y.as_slice()), &opts, &mut log)
            .expect("constructor succeeds");
        std::hint::black_box(out);
    };
    for _ in 0..rounds {
        build();
        let start = Instant::now();
        build();
        println!("rust_seconds {:.4}", start.elapsed().as_secs_f64());
    }
}

#[cfg(not(all(oracle_profile, not(kani))))]
fn main() {
    eprintln!("the ctor bench needs an oracle profile: x86_64 Linux or macOS arm64");
}
