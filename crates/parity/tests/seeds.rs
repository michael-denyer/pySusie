use std::path::PathBuf;

use parity::{CompareOptions, compare_cases, load_case, parse_case, unpack_bundle};

fn seeds() -> Vec<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/load_case");
    let mut seeds: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    seeds.sort();
    seeds
}

// A seed that only reaches an Err never exercises the comparator, so every seed must load.
#[test]
fn every_fuzz_seed_loads_and_matches_itself() {
    let seeds = seeds();
    assert!(seeds.len() >= 2, "seeds: {seeds:?}");
    for seed in seeds {
        let data = std::fs::read(&seed).unwrap();
        let (manifest, source) = unpack_bundle(&data);
        let case =
            parse_case(&manifest, &source).unwrap_or_else(|e| panic!("{}: {e}", seed.display()));
        assert!(compare_cases(&case, &case, &CompareOptions::default()).passed);
    }
}

#[test]
fn the_example_seed_unpacks_to_the_fixture() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(root.join("fuzz/seeds/load_case/example-rss")).unwrap();
    let (manifest, source) = unpack_bundle(&data);
    let from_seed = parse_case(&manifest, &source).unwrap();
    let fixture = load_case(&root.join("../../tests/fixtures/golden/example-rss")).unwrap();
    assert!(compare_cases(&fixture, &from_seed, &CompareOptions::default()).passed);
}

#[test]
fn oracle_metadata_does_not_consume_leaf_chunks() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(root.join("fuzz/seeds/load_case/example-rss")).unwrap();
    let split = data.iter().position(|b| *b == 0).unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&data[..split]).unwrap();
    manifest["oracle"] = serde_json::json!({"file": "000-metadata"});
    let mut modified = serde_json::to_vec(&manifest).unwrap();
    modified.extend_from_slice(&data[split..]);
    let (manifest, source) = unpack_bundle(&modified);
    parse_case(&manifest, &source).unwrap();
    assert!(!source.files.contains_key("000-metadata"));
}

#[test]
fn a_truncated_bundle_unpacks_without_panicking() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(root.join("fuzz/seeds/load_case/example-rss")).unwrap();
    for cut in [0, 1, data.len() / 2, data.len() - 1] {
        let (manifest, source) = unpack_bundle(&data[..cut]);
        let _ = parse_case(&manifest, &source);
    }
}
