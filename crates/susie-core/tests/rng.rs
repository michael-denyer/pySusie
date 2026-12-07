//! `set.seed`, `unif_rand` and `sample.int` without replacement against the oracle, across
//! seeds 1 to 1000, populations from 2 to 2e7 and sample sizes 1, 2, 500 and 4096.

use susie_core::rmath::rng::{MersenneTwister, sample, sample_int};
use susie_test_harness::common::{Case, KernelNode, Report, corpus_cases, fixture_cases};

fn one_based(v: Vec<usize>) -> Vec<i32> {
    v.into_iter().map(|i| i as i32 + 1).collect()
}

#[test]
fn invalid_uniform_index_bounds_do_not_draw() {
    let mut rng = MersenneTwister::set_seed(1);
    let state = rng.state();
    for bound in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(rng.unif_index(bound).is_nan());
    }
    assert_eq!(rng.state(), state);
}

/// R 4.5.2 after `set.seed(1)`, `.Random.seed[2] <- position` and `runif(2)`: the two draws, then
/// the position and words 1, 2 and 624 of `.Random.seed[-1]`. Position 625 tells `MT_genrand`
/// that `sgenrand` never ran, so it seeds with 4357 before regenerating; R keeps any other
/// position past the end until the next draw regenerates the words as they are.
#[test]
fn seed_positions_past_the_end_draw_as_r_does() {
    let regenerated = (
        [0.2655086631421, 0.37212389963679016],
        [2, 1654269195, -1877109783, 1450597184],
    );
    let cases = [
        (0, regenerated),
        (
            1,
            (
                [0.6947287661023438, 0.08007322647608817],
                [3, -169270483, -442010614, -689249108],
            ),
        ),
        (624, regenerated),
        (
            625,
            (
                [0.6675764776300639, 0.36908387253060937],
                [2, 264998155, -278134854, -388710126],
            ),
        ),
        (626, regenerated),
        (700, regenerated),
    ];
    let seeded = MersenneTwister::set_seed(1).state();
    for (position, (draws, after)) in cases {
        let mut state = seeded.clone();
        state[0] = position;
        let mut rng = MersenneTwister::from_state(&state).unwrap();
        // R's FixupSeeds turns position 0 into 624 when the generator is next used.
        if position > 0 {
            assert_eq!(
                rng.state()[0],
                position,
                "position {position} before a draw"
            );
        }
        assert_eq!(
            [rng.unif_rand(), rng.unif_rand()],
            draws,
            "position {position}"
        );
        let s = rng.state();
        assert_eq!([s[0], s[1], s[2], s[624]], after, "position {position}");
    }
}

fn check(cases: &[Case], what: &str) {
    let mut r = Report::default();
    for c in cases {
        let id = c.case_id.as_str();
        if id == "rng-runif" {
            let seeds = c.inputs.req("seeds").i32s();
            let got: Vec<f64> = seeds
                .iter()
                .flat_map(|&s| {
                    let mut rng = MersenneTwister::set_seed(s);
                    (0..10).map(move |_| rng.unif_rand())
                })
                .collect();
            r.f64s(id, "runif", &got, c.output.f64s());
        } else if id == "rng-misc" {
            let o = &c.output;
            let x = c.inputs.req("x").f64s();
            let draw = |seed: i32, n: f64, size: usize| {
                one_based(sample_int(&mut MersenneTwister::set_seed(seed), n, size).unwrap())
            };
            let sx = sample(&mut MersenneTwister::set_seed(5), x, 20).unwrap();
            r.f64s(id, "sample_x", &sx, o.req("sample_x").f64s());
            r.i32s(
                id,
                "fractional",
                &draw(6, 7.9, 3),
                &o.req("fractional").i32s(),
            );
            r.i32s(id, "single", &draw(7, 1.0, 1), &o.req("single").i32s());
            r.i32s(id, "empty", &draw(8, 5.0, 0), &o.req("empty").i32s());
            // Past INT_MAX R returns doubles.
            let beyond: Vec<f64> = sample_int(&mut MersenneTwister::set_seed(9), 3e9, 5)
                .unwrap()
                .into_iter()
                .map(|i| i as f64 + 1.0)
                .collect();
            r.f64s(id, "beyond_int", &beyond, o.req("beyond_int").f64s());
            for (field, n, size) in [
                ("err_larger", 3.0, 5),
                ("err_first", -1.0, 1),
                ("err_zero", 0.0, 1),
            ] {
                let got = sample_int(&mut MersenneTwister::set_seed(1), n, size)
                    .unwrap_err()
                    .to_string();
                let want = o.req(field).strs()[0].clone().unwrap();
                r.strings(id, field, &[got], &[want]);
            }
        } else {
            let n = c.inputs.req("n").f64();
            let size = c.inputs.req("size").i32s()[0] as usize;
            let seeds = c.inputs.req("seeds").i32s();
            let mut draws = Vec::with_capacity(size * seeds.len());
            let mut states = Vec::new();
            for (k, &s) in seeds.iter().enumerate() {
                let mut rng = MersenneTwister::set_seed(s);
                draws.extend(one_based(sample_int(&mut rng, n, size).unwrap()));
                if k < 3 {
                    // .Random.seed[1] encodes the RNG kinds: 10403 is Mersenne-Twister,
                    // Inversion, Rejection.
                    states.push(10403);
                    states.extend(rng.state());
                }
            }
            r.i32s(id, "draws", &draws, &c.output.req("draws").i32s());
            r.i32s(id, "states", &states, &c.output.req("states").i32s());
        }
    }
    r.finish(what);
}

#[test]
fn rng_matches_oracle_fixtures() {
    check(&fixture_cases("rng"), "RNG and sample, committed fixtures");
}

#[test]
#[ignore = "needs corpus/kernels, written by oracle/kernels/gen.sh full"]
fn rng_matches_oracle_corpus() {
    check(&corpus_cases("rng"), "RNG and sample, generated corpus");
}
