use super::summary::{self, SummaryArgs};
use super::*;
use crate::data::Class;
use crate::rmath::profile::Binary64 as Profile;

/// A three-effect fit over six variables: effects 1 and 3 carry credible sets, effect 3 first.
struct Fit {
    alpha: Vec<f64>,
    lbf: Vec<f64>,
    cs: Vec<usize>,
}

fn fit(seed: u64) -> Fit {
    // A small deterministic generator, so the log Bayes factors differ between fits.
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (l, p) = (3, 6);
    let mut lbf = vec![0.0; l * p];
    for v in lbf.iter_mut() {
        *v = 8.0 * next() - 2.0;
    }
    let mut alpha = vec![0.0; l * p];
    for i in 0..l {
        // lint-allow(iter-reductions): the test's own softmax, which only feeds the analysis an input.
        let total: f64 = (0..p).map(|j| lbf[j * l + i].exp()).fold(0.0, |a, b| a + b);
        for j in 0..p {
            alpha[j * l + i] = lbf[j * l + i].exp() / total;
        }
    }
    Fit {
        alpha,
        lbf,
        cs: vec![2, 0],
    }
}

impl Fit {
    fn element<'a>(&'a self, names: Option<&'a [String]>) -> Element<'a> {
        Element::Fit(TraitFit {
            alpha: MatRef::new(3, 6, &self.alpha),
            lbf_variable: MatRef::new(3, 6, &self.lbf),
            alpha_names: names,
            lbf_names: names,
            cs: Some(&self.cs),
        })
    }
}

fn run(
    input: &[(Option<String>, Element<'_>)],
    args: &OutcomeArgs,
) -> (Result<Option<OutcomeConfiguration>, Error>, Messages) {
    let mut msgs = Messages::new();
    let out = susie_post_outcome_configuration::<Profile>(input, args, &mut msgs);
    (out, msgs)
}

fn tuples(out: &OutcomeConfiguration) -> &[SusiexTuple] {
    match &out.tables {
        OutcomeTables::Susiex(t) => t,
        OutcomeTables::Coloc(_) => panic!("not a SuSiEx result"),
    }
}

/// The configuration probabilities of each tuple sum to one, and each marginal is the sum over
/// the configurations where its trait is active.
#[test]
fn outcome_configuration_probabilities_sum_to_one() {
    let fits = [fit(1), fit(2), fit(3)];
    let input: Vec<_> = fits.iter().map(|f| (None, f.element(None))).collect();
    let (out, msgs) = run(&input, &OutcomeArgs::default());
    let out = out.expect("no stop").expect("a result");
    assert!(msgs.is_empty());
    let tuples = tuples(&out);
    // Two sets per trait, crossed, trait 1 fastest.
    assert_eq!(tuples.len(), 8);
    assert_eq!(tuples[0].cs_indices, [2, 2, 2]);
    assert_eq!(tuples[1].cs_indices, [0, 2, 2]);
    assert_eq!(tuples[2].cs_indices, [2, 0, 2]);
    for tup in tuples {
        assert_eq!(tup.config_prob.len(), 8);
        // lint-allow(iter-reductions): a check to 1e-12, not an output.
        let total: f64 = tup.config_prob.iter().fold(0.0, |a, &b| a + b);
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        for t in 0..3 {
            let marginal = (0..8)
                .filter(|&m| config_active(m, t))
                // lint-allow(iter-reductions): a check to 1e-12, not an output.
                .fold(0.0, |a, m| a + tup.config_prob[m]);
            assert!((marginal - tup.marginal_prob[t]).abs() < 1e-12);
            assert_eq!(tup.active[t], tup.marginal_prob[t] >= 0.8);
        }
    }
}

#[test]
fn outcome_by_outcome_pairs_the_sets_of_one_effect() {
    let fits = [fit(1), fit(2)];
    let input: Vec<_> = fits.iter().map(|f| (None, f.element(None))).collect();
    let args = OutcomeArgs {
        by: RArg::string("out"),
        ..OutcomeArgs::default()
    };
    let out = run(&input, &args).0.expect("no stop").expect("a result");
    let indices: Vec<_> = tuples(&out).iter().map(|t| t.cs_indices.clone()).collect();
    assert_eq!(indices, [vec![2, 2], vec![0, 0]]);
}

#[test]
fn outcome_coloc_posteriors_sum_to_one() {
    let fits = [fit(4), fit(5), fit(6)];
    let input: Vec<_> = fits.iter().map(|f| (None, f.element(None))).collect();
    let args = OutcomeArgs {
        method: RArg::string("coloc_pairwise"),
        ..OutcomeArgs::default()
    };
    let out = run(&input, &args).0.expect("no stop").expect("a result");
    let OutcomeTables::Coloc(rows) = &out.tables else {
        panic!("not a coloc result")
    };
    // Three pairs of traits, four pairs of sets each.
    assert_eq!(rows.len(), 12);
    assert_eq!(
        (rows[0].trait1, rows[0].trait2, rows[0].l1, rows[0].l2),
        (0, 1, 2, 2)
    );
    assert_eq!(rows[0].hit1.chars().take(4).collect::<String>(), "snp_");
    for row in rows {
        // lint-allow(iter-reductions): a check to 1e-12, not an output.
        let total: f64 = row.pp.iter().fold(0.0, |a, &b| a + b);
        assert!((total - 1.0).abs() < 1e-12, "{total}");
    }
}

#[test]
fn outcome_skips_traits_without_sets_and_returns_none_below_two() {
    let a = fit(1);
    let empty = Fit {
        cs: Vec::new(),
        ..fit(2)
    };
    let input = [
        (None, a.element(None)),
        (Some("b".into()), empty.element(None)),
    ];
    let (out, msgs) = run(&input, &OutcomeArgs::default());
    assert_eq!(out.expect("no stop"), None);
    assert_eq!(msgs.len(), 2);
    assert_eq!(
        msgs[0].text,
        "Skipping trait view(s) with no credible sets for post-hoc analysis: b"
    );
    assert_eq!(msgs[1].class, Class::Message);
}

#[test]
fn outcome_stops_as_susier_does() {
    let a = fit(1);
    let pair = [(None, a.element(None)), (None, a.element(None))];
    let stops = [
        (
            OutcomeArgs {
                prob_thresh: RArg::Numeric(vec![0.5, 0.6]),
                ..OutcomeArgs::default()
            },
            "`prob_thresh` must be a single numeric in [0, 1].",
        ),
        (
            OutcomeArgs {
                cs_only: RArg::Logical(vec![None]),
                ..OutcomeArgs::default()
            },
            "`cs_only` must be a single logical (TRUE or FALSE).",
        ),
        (
            OutcomeArgs {
                p12: RArg::number(1.0),
                ..OutcomeArgs::default()
            },
            "`p12` must be a single numeric in (0, 1).",
        ),
        (
            OutcomeArgs {
                method: RArg::Character(vec![Some("coloc_pairwise".into()), Some("susiex".into())]),
                ..OutcomeArgs::default()
            },
            "'arg' must be of length 1",
        ),
        (
            OutcomeArgs {
                by: RArg::string("trait"),
                ..OutcomeArgs::default()
            },
            "'arg' should be one of \u{201c}fit\u{201d}, \u{201c}outcome\u{201d}",
        ),
    ];
    for (args, text) in stops {
        assert_eq!(run(&pair, &args).0, Err(stop(text)));
    }
    let not_a_fit = [(None, a.element(None)), (None, Element::NotAFit)];
    assert_eq!(
        run(&not_a_fit, &OutcomeArgs::default()).0,
        Err(stop(
            "Element 2 of `input` is not a SuSiE-class fit (`susie`, `mvsusie`, or `mfsusie`)."
        ))
    );
    let many: Vec<_> = (0..21).map(|_| (None, a.element(None))).collect();
    assert!(matches!(
        run(&many, &OutcomeArgs::default()).0,
        Err(Error::Stop(t)) if t.starts_with("susiex: N = 21 traits exceeds")
    ));
}

/// A fit whose `alpha` and `lbf_variable` carry different column names stops when an analysis
/// first reads the variant names. Only a doctored R object has them; no fit of the port does.
#[test]
fn outcome_stops_on_column_names_that_differ() {
    let f = fit(1);
    let a: Vec<String> = (1..=6).map(|j| format!("rs{j}")).collect();
    let b: Vec<String> = (1..=6).map(|j| format!("x{j}")).collect();
    let mut odd = f.element(Some(&a));
    if let Element::Fit(t) = &mut odd {
        t.lbf_names = Some(&b);
    }
    let pair = [(None, f.element(Some(&a))), (None, odd)];
    assert_eq!(
        run(&pair, &OutcomeArgs::default()).0,
        Err(stop(
            "Trait 'trait_2': column names of `alpha` and `lbf` must match for variant-level \
             post-hoc scoring."
        ))
    );
}

/// susieR fails in `data.frame()` on two traits of one name; the port refuses.
#[test]
fn outcome_refuses_repeated_trait_names() {
    let a = fit(1);
    let pair = [
        (Some("x".into()), a.element(None)),
        (Some("x".into()), a.element(None)),
    ];
    assert!(matches!(
        run(&pair, &OutcomeArgs::default()).0,
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn outcome_logdiff_refuses_a_negative_difference() {
    assert_eq!(coloc::logdiff(1.0, 1.0), Some(f64::NEG_INFINITY));
    assert!(coloc::logdiff(2.0, 1.0).is_some_and(f64::is_finite));
    assert_eq!(coloc::logdiff(1.0, 2.0), None);
}

#[test]
fn outcome_summary_and_print() {
    let fits = [fit(1), fit(2)];
    let names: Vec<String> = (1..=6).map(|j| format!("rs{j}")).collect();
    let input = [
        (Some("tuple".into()), fits[0].element(Some(&names))),
        (Some("trait_tuple".into()), fits[1].element(Some(&names))),
    ];
    let out = run(&input, &OutcomeArgs::default())
        .0
        .expect("no stop")
        .expect("a result");
    let args = SummaryArgs {
        signal_only: RArg::flag(false),
        ..SummaryArgs::default()
    };
    let s = summary::summary(&out, &args).expect("no stop");
    let table = s.susiex_parts().0.expect("a table");
    assert_eq!(table.columns, ["trait_tuple", "trait_tuple.1"]);
    assert_eq!(table.rows.len(), 4);
    let text = s.print(false);
    assert!(text.starts_with("\nSuSiEx: per-trait marginal P(active) per CS tuple\n"));
    assert!(text.contains("  CS tuple  trait_tuple  trait_tuple.1  top pattern  top P\n"));
    assert!(!text.contains('\x1b'));
    assert!(s.print(true).contains("\x1b[36m"));
    let bad = SummaryArgs {
        color: RArg::string("always"),
        ..SummaryArgs::default()
    };
    assert_eq!(
        summary::summary(&out, &bad),
        Err(stop("`color` must be one of TRUE, FALSE, or \"auto\"."))
    );
}

/// susieR returns NaN probabilities for a set's effect whose log Bayes factors hold NaN, and
/// fails in `data.frame()` under coloc (`oracle/probes/outcome-refusals.R`); the port refuses.
#[test]
fn outcome_refuses_a_set_with_nan_log_bayes_factors() {
    let a = fit(1);
    let mut b = fit(2);
    b.lbf[0] = f64::NAN; // effect 1, which carries a set, variable 1
    for method in ["susiex", "coloc_pairwise"] {
        let args = OutcomeArgs {
            method: RArg::string(method),
            ..OutcomeArgs::default()
        };
        let pair = [(None, a.element(None)), (None, b.element(None))];
        assert!(
            matches!(run(&pair, &args).0, Err(Error::Unsupported(_))),
            "{method}"
        );
    }
}

/// An alpha row of NaN and zeros makes R's `if (all(alpha_row == 0))` stop on its NA.
#[test]
fn outcome_refuses_an_alpha_row_of_nan_and_zeros() {
    let a = fit(1);
    let mut b = fit(2);
    for j in 0..6 {
        b.alpha[j * 3] = if j == 2 { f64::NAN } else { 0.0 };
    }
    let pair = [(None, a.element(None)), (None, b.element(None))];
    assert!(matches!(
        run(&pair, &OutcomeArgs::default()).0,
        Err(Error::Unsupported(_))
    ));
    // A NaN beside an entry other than 0 is harmless, as in R.
    let mut c = fit(2);
    c.alpha[3] = f64::NAN;
    let pair = [(None, a.element(None)), (None, c.element(None))];
    assert!(run(&pair, &OutcomeArgs::default()).0.is_ok());
}

/// 3^20 tuples overflow R's vector lengths in `expand.grid()`; the port refuses before it builds
/// any.
#[test]
fn outcome_refuses_more_tuples_than_expand_grid_holds() {
    let f = Fit {
        cs: vec![0, 1, 2],
        ..fit(1)
    };
    let many: Vec<_> = (0..20).map(|_| (None, f.element(None))).collect();
    assert!(matches!(
        run(&many, &OutcomeArgs::default()).0,
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn outcome_print_width_counts_what_the_escape_pattern_leaves() {
    assert_eq!(
        summary::visible_width("\x1b[1m\x1b[32m0.950\x1b[39m\x1b[22m"),
        5
    );
    assert_eq!(summary::visible_width("\x1b[12x"), 5);
}

#[test]
fn unscored_effects_do_not_read_log_bayes_factors() {
    let mut a = fit(1);
    let mut b = fit(2);
    a.lbf.fill(f64::NAN);
    b.alpha.fill(0.0);
    let pair = [(None, a.element(None)), (None, b.element(None))];
    for method in ["susiex", "coloc_pairwise"] {
        let args = OutcomeArgs {
            method: RArg::string(method),
            ..OutcomeArgs::default()
        };
        let out = run(&pair, &args).0.unwrap().unwrap();
        assert!(match out.tables {
            OutcomeTables::Susiex(rows) => rows.is_empty(),
            OutcomeTables::Coloc(rows) => rows.is_empty(),
        });
    }
}

#[test]
fn mismatched_variant_name_counts_are_rejected_before_scoring() {
    let a = fit(1);
    let b = fit(2);
    for count in [5, 7] {
        let names: Vec<_> = (0..count).map(|j| j.to_string()).collect();
        let pair = [(None, a.element(Some(&names))), (None, b.element(None))];
        let error = run(&pair, &OutcomeArgs::default()).0.unwrap_err();
        assert!(error.to_string().contains("one entry per column"));
    }
}
