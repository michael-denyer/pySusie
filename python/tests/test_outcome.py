"""``susie_post_outcome_configuration``, its summary and the getters, against the committed
oracle fixtures and on the package's own fits."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    flipped,
    lands_in,
    make_locus,
    needs_fits,
    needs_linux_fixtures,
    same_bits,
)

import pysusie
import susie_parity as parity
from pysusie import _core

M3 = FIXTURES / "m3"
CASES = sorted(
    f"{slice_}/{path.name}"
    for slice_ in ("outcome", "outcome-coloc", "outcome-summary")
    for path in (M3 / slice_).iterdir()
    if path.is_dir()
)


@needs_linux_fixtures
@needs_fits
@pytest.mark.parametrize("case", CASES)
def test_outcome_fixtures_match_the_oracle(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        report = parity.run_case(M3 / case)
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("outcome/s2-default", "susiex"),
        ("outcome-coloc/c2-default", "coloc_pairwise"),
        ("outcome-summary/sx-default", "summary"),
        ("outcome-summary/cl-color", "summary"),
    ],
)
def test_outcome_fails_on_one_flipped_bit(case, field):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        report = flipped(M3 / case, field)
    assert not report["passed"]
    assert sum(f["mismatches"] for f in report["fields"]) == 1
    assert lands_in(report, f"output/{field}"), report


def _two_traits():
    """Two traits on one design: a shared effect at column 3, and one at 17 in the first."""
    locus = make_locus(5, n=150, p=30)
    rng = np.random.default_rng(11)
    y2 = locus.X[:, 3] * 1.2 + rng.standard_normal(locus.X.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        f1 = pysusie.susie(locus.X, locus.y, L=5, seed=1)
        f2 = pysusie.susie(locus.X, y2, L=5, seed=1)
    return locus, f1, f2


@needs_fits
def test_susiex_probabilities_sum_to_one():
    _, f1, f2 = _two_traits()
    out = pysusie.susie_post_outcome_configuration({"a": f1, "b": f2})
    assert out.method == "susiex"
    assert out.trait_names == ("a", "b")
    assert out.coloc_pairwise is None
    assert list(out.susiex) == [f"config_{k}" for k in range(1, len(out.susiex) + 1)]
    for t in out.susiex.values():
        assert t.configs.shape == (4, 2)
        assert t.config_prob.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(t.marginal_prob, t.configs.T @ t.config_prob, atol=1e-12)
        assert list(t.active) == list(t.marginal_prob >= 0.8)


@needs_fits
def test_coloc_finds_the_shared_effect():
    _, f1, f2 = _two_traits()
    out = pysusie.susie_post_outcome_configuration([f1, f2], method="coloc_pairwise")
    table = out.coloc_pairwise
    assert table.pp.shape == (len(table), 5)
    assert np.allclose(table.pp.sum(axis=1), 1.0, atol=1e-12)
    shared = [i for i in range(len(table)) if table.hit1[i] == table.hit2[i] == "snp_4"]
    assert shared and all(table.pp[i].argmax() == 4 for i in shared)
    summary = out.summary(signal_only=False)
    assert summary.coloc_n_total == len(table)
    text = summary.format(color=False)
    assert text.startswith("\nColoc pairwise: dominant hypothesis per (trait, trait', l1, l2)\n")
    assert "H4 shared" in text and "\x1b" not in text
    assert "\x1b[1m\x1b[32mH4 shared\x1b[39m\x1b[22m" in summary.format(color=True)


@needs_fits
def test_summary_color_follows_the_terminal(monkeypatch):
    _, f1, f2 = _two_traits()
    summary = pysusie.susie_post_outcome_configuration([f1, f2]).summary()
    assert str(summary) == summary.format(color=False)
    assert "\x1b[" not in str(summary)
    forced = pysusie.susie_post_outcome_configuration([f1, f2]).summary(color=True)
    assert "\x1b[" in str(forced)


@needs_fits
def test_outcome_returns_none_below_two_traits():
    _, f1, _ = _two_traits()
    assert pysusie.susie_post_outcome_configuration(f1) is None


@needs_fits
def test_outcome_stops_and_refuses():
    locus, f1, f2 = _two_traits()
    with pytest.raises(ValueError, match="`prob_thresh` must be a single numeric"):
        pysusie.susie_post_outcome_configuration([f1, f2], prob_thresh=[0.5, 0.6])
    with pytest.raises(ValueError, match="'arg' should be one of"):
        pysusie.susie_post_outcome_configuration([f1, f2], method="colc")
    if _core.ARMADILLO_REFUSAL is None:
        mr = pysusie.mr_ash(locus.X, locus.y)
        with pytest.raises(ValueError, match="Element 2 of `input` is not a SuSiE-class fit"):
            pysusie.susie_post_outcome_configuration([f1, mr])
    with pytest.raises(NotImplementedError, match="two traits of one name"):
        pysusie.susie_post_outcome_configuration([f1, f2], outcome_names=["x", "x"])
    with pytest.raises(ValueError, match="`color` must be one of"):
        pysusie.susie_post_outcome_configuration([f1, f2]).summary(color="always")


@needs_fits
def test_getters_agree_with_the_fit():
    locus, f1, _ = _two_traits()
    assert same_bits(pysusie.susie_get_pip(f1), f1.pip)
    sets = pysusie.susie_get_cs(f1, X=locus.X)
    assert [s.tolist() for s in sets.cs] == [s.tolist() for s in f1.sets.cs]
    assert same_bits(sets.purity, f1.sets.purity)
    assert same_bits(pysusie.predict(f1), f1.fitted)
    b = pysusie.coef(f1)
    assert b.shape == (locus.X.shape[1] + 1,)
    assert b[0] == f1.intercept
    assert same_bits(pysusie.predict(f1, type="coef"), b)
    with pytest.raises(ValueError, match="newx"):
        pysusie.predict(f1, locus.X, type="coefficients")
    mean = pysusie.susie_get_posterior_mean(f1)
    sd = pysusie.susie_get_posterior_sd(f1)
    assert mean.shape == sd.shape == (locus.X.shape[1],)
    assert np.all(sd >= 0)
    if _core.ARMADILLO_REFUSAL is None:
        mr = pysusie.mr_ash(locus.X, locus.y)
        assert same_bits(pysusie.coef(mr), mr.coef())


@needs_fits
@pytest.mark.parametrize("signal_only", [False, True])
def test_coloc_partial_nan_subset_matches_r(signal_only):
    from pysusie._outcome import _summary

    rows = [(0, 1, 2, 3, "a", "b", [0.1, np.nan, 0.2, 0.3, 0.4])]
    handle = _core._unpickle_outcome_handle((["one", "two"], 0.8, 0.01, "coloc_pairwise", rows))
    raw = handle.summary(
        {"prob_thresh": 0.8, "ambiguous_lower": 0.5, "signal_only": signal_only, "color": False}
    )
    s = _summary(raw["value"], ["one", "two"])
    table = s.coloc_pairwise.table
    assert s.coloc_n_total == s.coloc_n_kept == 1
    assert s.coloc_pairwise.verdict == (None,)
    assert np.isnan(s.coloc_pairwise.top_pp[0])
    if signal_only:
        assert table.trait1 == table.trait2 == table.hit1 == table.hit2 == (None,)
        assert table.l1.tolist() == table.l2.tolist() == [None]
        assert np.isnan(table.pp).all()
    else:
        assert table.trait1 == ("one",)
        assert table.l1.tolist() == [2]
        np.testing.assert_array_equal(table.pp[0], rows[0][-1])


@needs_fits
def test_outcome_configuration_survives_copy_and_pickle(locus):
    import copy
    import dataclasses
    import pickle

    def copies(value):
        # Protocol 4, unlike 5, rebuilds NumPy arrays as writable.
        return [value, copy.deepcopy(value), pickle.loads(pickle.dumps(value, protocol=4))]

    fit1 = pysusie.susie(locus.X, locus.y, L=3, seed=1)
    fit2 = pysusie.susie(locus.X, locus.y, L=3, seed=2)
    for method in ("susiex", "coloc_pairwise"):
        out = pysusie.susie_post_outcome_configuration({"a": fit1, "b": fit2}, method=method)
        assert out is not None
        expected = out.summary()
        for roundtripped in (
            copy.copy(out),
            copy.deepcopy(out),
            pickle.loads(pickle.dumps(out, protocol=4)),
            pickle.loads(pickle.dumps(out, protocol=5)),
        ):
            full = roundtripped.summary(signal_only=False)
            if method == "susiex":
                mappings = copies(roundtripped.susiex)
                for mapping in mappings:
                    assert list(mapping) == list(roundtripped.susiex)
                    with pytest.raises(TypeError):
                        mapping["config_1"] = mapping["config_1"]
                as_dict = dataclasses.asdict(roundtripped)["susiex"]["config_1"]
                config = roundtripped.susiex["config_1"]
                np.testing.assert_array_equal(as_dict["config_prob"], config.config_prob)
                names = ("configs", "config_prob", "logBF_trait", "marginal_prob", "active")
                arrays = [getattr(m["config_1"], name) for m in mappings for name in names]
                arrays += [a for s in copies(full.susiex) for a in (s.top_prob, *s.probs.values())]
            else:
                tables = copies(roundtripped.coloc_pairwise)
                arrays = [getattr(t, name) for t in tables for name in ("pp", "l1", "l2")]
                arrays += [a for s in copies(full.coloc_pairwise) for a in (s.top_pp, s.table.pp)]
            for array in arrays:
                assert not array.flags.writeable
                with pytest.raises(ValueError):
                    array.flat[0] = 0
            got = roundtripped.summary()
            if roundtripped.susiex:
                summary = full.susiex
                for i, restored in enumerate(roundtripped.susiex.values()):
                    best = restored.config_prob.argmax()
                    assert summary.top_pattern[i] == "".join(map(str, restored.configs[best]))
                    assert summary.top_prob[i] == restored.config_prob[best]
            assert str(got) == str(expected)
            assert got.susiex_n_total == expected.susiex_n_total
            assert got.coloc_n_total == expected.coloc_n_total


@needs_fits
@pytest.mark.parametrize("method", ["susiex", "coloc_pairwise"])
def test_outcome_loads_the_old_raw_state(method):
    import copyreg
    import io
    import pickle

    from pysusie._codec import encode_trait
    from pysusie._outcome import _configuration

    _, fit1, fit2 = _two_traits()
    items = [("a", encode_trait(fit1)), ("b", encode_trait(fit2))]
    raw = _core.outcome_configuration(items, {"method": method})["value"]
    outcome = _configuration(raw)
    legacy = {"_raw": {key: value for key, value in raw.items() if key != "handle"}}

    class LegacyPickler(pickle.Pickler):
        # Writes the configuration with the state of releases that kept no handle.
        def reducer_override(self, obj):
            if obj is outcome:
                return copyreg.__newobj__, (type(outcome),), legacy
            return NotImplemented

    buffer = io.BytesIO()
    LegacyPickler(buffer).dump(outcome)
    restored = pickle.loads(buffer.getvalue())
    assert str(restored.summary(signal_only=False)) == str(outcome.summary(signal_only=False))
    assert "_raw" not in vars(restored)
