"""Posterior samples, credible-set getters, refinement, model_init, susie_auto, and susie_trendfilter."""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import replace

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    assert_same_fit,
    flipped,
    lands_in,
    needs_fits,
    needs_linux_fixtures,
    same_bits,
)

import susie_parity as parity
import susie_rs

# --- posterior samples and the credible-set getters ----------------------------------------------

M3_GETTERS = sorted(path.name for path in (FIXTURES / "m3" / "getters2").iterdir() if path.is_dir())


@needs_fits
@pytest.mark.parametrize("case", M3_GETTERS)
@needs_linux_fixtures
def test_getter_fixtures_match_the_oracle(case):
    try:
        report = parity.run_case(FIXTURES / "m3" / "getters2" / case)
    except parity.NotExposed:
        assert case.startswith("get-cs-"), case  # susie_get_cs() itself is not exposed
        return
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [("samples-blocks", "value"), ("attainable-diffuse", "coverage"), ("extension-susie", "alpha")],
)
@needs_linux_fixtures
def test_getter_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m3" / "getters2" / case, field)
    assert not report["passed"]
    assert lands_in(report, f"output/{field}"), report


@needs_fits
def test_posterior_samples_follow_the_seed(locus):
    fit = susie_rs.susie(locus.X, locus.y, L=5)
    one = susie_rs.susie_get_posterior_samples(fit, 20, seed=3)
    assert one.b.shape == (locus.X.shape[1], 20) and one.gamma.shape == one.b.shape
    assert one.b.flags.f_contiguous and not one.b.flags.writeable
    assert same_bits(one.gamma, (one.b != 0).astype(np.float64))
    again = susie_rs.susie_get_posterior_samples(fit, 20, seed=3)
    assert same_bits(one.b, again.b)
    other = susie_rs.susie_get_posterior_samples(fit, 20, seed=4)
    assert not same_bits(one.b, other.b)
    # The two simulated effects are drawn in nearly every sample.
    assert one.gamma[[3, 17]].mean() > 0.9
    with pytest.raises(ValueError, match="subscript out of bounds"):
        susie_rs.susie_get_posterior_samples(fit, 0, seed=1)
    with pytest.raises(TypeError, match="fit must be a SusieFit"):
        susie_rs.susie_get_posterior_samples(locus.X, 5)


@needs_fits
def test_attainable_sets_and_set_correlations(locus):
    fit = susie_rs.susie(locus.X, locus.y, L=5)
    with pytest.warns(susie_rs.SusieWarning, match="Neither X nor Xcorr was provided"):
        sets = susie_rs.susie_get_cs_attainable(fit)
    assert sets.purity is None and sets.requested_coverage == 0.95
    assert {3, 17} <= {int(i) for v in sets.cs for i in v}
    assert sets.names == tuple(f"L{i + 1}" for i in sets.cs_index.tolist())
    # No effect passes, so susieR returns before susie_get_cs() and its warning.
    assert susie_rs.susie_get_cs_attainable(fit, coverage=0.999999999, ethres=1.0).cs is None

    from_x = susie_rs.get_cs_correlation(fit, X=locus.X)
    assert from_x.shape == (2, 2) and np.allclose(np.diag(from_x), 1.0, atol=1e-12)
    largest = susie_rs.get_cs_correlation(fit, X=locus.X, max=True)
    assert largest == abs(from_x[0, 1])
    from_r = susie_rs.get_cs_correlation(fit, Xcorr=locus.R)
    assert np.allclose(from_r, from_x, atol=1e-12)
    assert susie_rs.get_cs_correlation(susie_rs.susie(locus.X, locus.y, L=1), X=locus.X) is None
    with pytest.raises(ValueError, match="Only one of X or Xcorr should be specified"):
        susie_rs.get_cs_correlation(fit, X=locus.X, Xcorr=locus.R)
    with pytest.raises(ValueError, match="One of X or Xcorr must be specified"):
        susie_rs.get_cs_correlation(fit)


@needs_fits
def test_set_getters_stop_on_x_and_xcorr_before_reading_either(locus):
    # susieR stops on the pair first: in susie_get_cs before its threshold checks, and in
    # get_cs_correlation after its NA for fewer than two sets (oracle/probes/core-stops.R, A1-A8).
    fit = susie_rs.susie(locus.X, locus.y, L=5)
    assert len(fit.sets.cs) >= 2
    with pytest.raises(ValueError, match="^min_abs_corr must be NULL or a single numeric"):
        susie_rs.susie_get_cs(fit, X=locus.X, min_abs_corr=2)
    only_one = "^Only one of X or Xcorr should be specified$"
    for X, Xcorr in [(locus.X, locus.R), ("a", locus.R), (locus.X, "a")]:
        with pytest.raises(ValueError, match=only_one) as e:
            susie_rs.susie_get_cs(fit, X=X, Xcorr=Xcorr, min_abs_corr=2)
        assert e.value.r_stop
        with pytest.raises(ValueError, match=only_one) as e:
            susie_rs.get_cs_correlation(fit, X=X, Xcorr=Xcorr)
        assert e.value.r_stop
    one_set = replace(fit, sets=replace(fit.sets, cs=fit.sets.cs[:1]))
    assert susie_rs.get_cs_correlation(one_set, X="a", Xcorr=locus.R) is None


@needs_fits
def test_cs_extension_corr_extends_and_validates(locus):
    X = locus.X.copy(order="F")
    X[:, 4] = X[:, 3] + 1e-3 * X[:, 5]  # a near copy of the first effect's variable
    plain = susie_rs.susie(X, locus.y, L=5, coverage=0.5)
    extended = susie_rs.susie(X, locus.y, L=5, coverage=0.5, cs_extension_corr=0.99)
    wider = {tuple(v.tolist()) for v in extended.sets.cs}
    assert any({3, 4} <= set(v) for v in wider)
    assert sum(len(v) for v in extended.sets.cs) >= sum(len(v) for v in plain.sets.cs)
    with pytest.raises(ValueError, match="cs_extension_corr must be NULL or a single numeric"):
        susie_rs.susie(X, locus.y, cs_extension_corr=1.5)


# --- refinement, greedy L, model_init, susie_auto and susie_trendfilter -------------------------

M2A = [
    "refine/decoy-s11-sampled",
    "refine/decoy-s14-null-weight",
    "refine/fc-vignette",
    "refine/decoy-s11-track",
    "wrappers/auto-sim01",
    "wrappers/greedy-sim01-step1",
    "wrappers/greedy-zero",
    "wrappers/init-from-fit",
    "wrappers/init-from-fit-smaller-L",
    "wrappers/init-vector-spv-smaller-L",
    "wrappers/init-fractional-L",
    "wrappers/init-coef",
    "wrappers/init-alpha-na",
    "wrappers/init-and-s-init",
    "wrappers/s-init-deprecated",
    "wrappers/coef-value",
    "wrappers/coef-empty",
    "trendfilter/cp-default",
    "trendfilter/cp-order2",
    "trendfilter/cp-zero-purity-sampled",
    "trendfilter/mad-zero",
]


@needs_fits
@pytest.mark.parametrize("case", M2A)
@needs_linux_fixtures
def test_m2a_fixtures_match_the_oracle(case):
    report = parity.run_case(FIXTURES / "m2a" / case)
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("refine/decoy-s11-sampled", "alpha"),
        ("wrappers/auto-sim01", "mu"),
        ("trendfilter/cp-default", "pip"),
    ],
)
@needs_linux_fixtures
def test_m2a_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m2a" / case, field)
    assert not report["passed"]
    assert f"output/{field}" in [f["path"] for f in report["fields"]], report


@needs_fits
def test_refined_null_weight_fit_reports_susier_null_index(locus):
    manifest_dir = FIXTURES / "m2a/refine/decoy-s14-null-weight"
    arguments = parity._arguments(
        json.loads((manifest_dir / "manifest.json").read_text()), manifest_dir
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        fit = susie_rs.susie(**arguments, seed=14)
    # susieR refits each candidate without the null index, so the accepted fit has none.
    assert fit.null_index is None
    assert fit.pip.shape == (fit.alpha.shape[1],)


def test_susie_init_coef_counts_variables_from_zero():
    init = susie_rs.susie_init_coef([1, 4], [0.5, -1.25], 6)
    assert isinstance(init, susie_rs.SusieInit)
    assert init.alpha.shape == (2, 6)
    assert init.alpha[0, 1] == 1.0
    assert init.mu[1, 4] == -1.25
    assert init.mu2[1, 4] == 1.5625
    assert init.alpha.sum() == 2.0
    assert (init.V, init.sigma2, init.pi) == (None, None, None)
    assert not init.alpha.flags.writeable


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [
        ([], [], "Need at least one non-zero effect"),
        ([1, 2], [1.0, 0.0], "Input coef_value must be non-zero for all its elements"),
        ([1, 2], [1.0], "Inputs coef_index and coef_value must of the same length"),
        ([1, 4], [1.0, 2.0], "Input coef_index exceeds the boundary of p"),
        ([-1], [1.0], "coef_index must hold non-negative integers"),
    ],
)
def test_susie_init_coef_stops_where_susier_stops(index, value, message):
    with pytest.raises(ValueError, match=message):
        susie_rs.susie_init_coef(index, value, 4)


def test_model_init_must_be_a_fit_or_an_init(locus):
    for name in ("model_init", "s_init"):
        with pytest.raises(TypeError, match=f"{name} must be a SusieFit"):
            susie_rs.susie(locus.X, locus.y, **{name: {"alpha": 1}})


@pytest.mark.parametrize(
    "name",
    [
        "L",
        "residual_variance",
        "scaled_prior_variance",
        "estimate_residual_variance",
        "estimate_prior_variance",
        "model_init",
    ],
)
def test_susie_auto_refuses_what_it_sets_itself(locus, name):
    with pytest.raises(TypeError, match=f"susie_auto\\(\\) sets {name} itself"):
        susie_rs.susie_auto(locus.X, locus.y, **{name: 1})


def test_wrappers_refuse_unknown_arguments(locus):
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        susie_rs.susie_auto(locus.X, locus.y, bogus=1)
    with pytest.raises(TypeError, match="unexpected keyword argument 'X'"):
        susie_rs.susie_trendfilter(locus.y, X=locus.X)
    with pytest.raises(TypeError, match="susie_trendfilter\\(\\) sets residual_variance itself"):
        susie_rs.susie_trendfilter(locus.y, residual_variance=1.0)
    with pytest.raises(ValueError, match="order must be an integer of at least 0"):
        susie_rs.susie_trendfilter(locus.y, order=0.5)
    with pytest.raises(ValueError, match="L_init must be an integer of at least 1"):
        susie_rs.susie_auto(locus.X, locus.y, L_init=0)
    with pytest.raises(ValueError, match="Input coef_index exceeds the boundary of p"):
        susie_rs.susie_init_coef([0], [1.0], -1)


@needs_fits
def test_wrappers_run_through_fit_loci(locus):
    loci = [{"X": locus.X, "y": locus.y, "coverage": 0.9}, {"X": locus.X, "y": locus.y}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        together = susie_rs.fit_loci(susie_rs.susie_auto, loci, n_threads=2)
        alone = susie_rs.susie_auto(locus.X, locus.y, coverage=0.9)
        trends = susie_rs.fit_loci(susie_rs.susie_trendfilter, [{"y": locus.y, "L": 3}])
    assert together[0].alpha.tobytes() == alone.alpha.tobytes()
    assert together[0].sets.requested_coverage == 0.9
    assert trends[0].alpha.shape == (3, locus.y.shape[0])


# --- edge inputs where susieR completes ----------------------------------------------------------


@needs_fits
def test_trendfilter_model_init_none_skips_the_mad_start():
    # susieR tests `"model_init" %in% names(list(...))`, which an explicit NULL passes.
    y = np.r_[np.zeros(50), np.ones(50)] + 0.1 * np.random.default_rng(2).standard_normal(100)
    plain = susie_rs.susie_trendfilter(y, use_mad=False)
    assert_same_fit(susie_rs.susie_trendfilter(y, model_init=None), plain)
    fit = susie_rs.susie_trendfilter(y, model_init=None, residual_variance=1.0)
    assert np.isfinite(fit.elbo).all()


@needs_fits
def test_posterior_samples_assume_unit_scale_without_scale_factors(locus):
    fit = susie_rs.susie_rss(locus.z, [locus.R], locus.n)
    assert fit.X_column_scale_factors is None
    samples = susie_rs.susie_get_posterior_samples(fit, 5, seed=1)
    assert samples.b.shape == (locus.R.shape[0], 5)


# The getters that leave out an effect whose V is at most the prior tolerance.
_V_GETTERS = {
    "posterior_mean": lambda fit, locus: susie_rs.susie_get_posterior_mean(fit),
    "posterior_sd": lambda fit, locus: susie_rs.susie_get_posterior_sd(fit),
    "pip": lambda fit, locus: susie_rs.susie_get_pip(fit),
    "cs": lambda fit, locus: susie_rs.susie_get_cs(fit, X=locus.X, seed=1),
    "samples": lambda fit, locus: susie_rs.susie_get_posterior_samples(fit, 5, seed=1),
    "attainable": lambda fit, locus: susie_rs.susie_get_cs_attainable(fit),
}


def _bits_of(value):
    """A getter's result as comparable bits, NaN included."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "OUS":
            return value.shape, [str(v) for v in value.ravel()]
        return value.dtype.str, value.shape, np.ascontiguousarray(value).tobytes()
    if dataclasses.is_dataclass(value):
        return tuple(_bits_of(getattr(value, f.name)) for f in dataclasses.fields(value))
    if isinstance(value, (tuple, list)):
        return tuple(_bits_of(v) for v in value)
    return repr(value)


@needs_fits
@pytest.mark.filterwarnings("ignore::susie_rs.SusieWarning")
@pytest.mark.parametrize("getter", list(_V_GETTERS))
@pytest.mark.parametrize("kind", ["None", "logical", "character", "complex"])
def test_a_v_that_is_not_numeric_keeps_every_effect(locus, getter, kind):
    # susieR's getters test is.numeric(fit$V) and keep every effect when it fails. Run through
    # oracle/macos/rref.sh, each of them gives with V NULL, logical, character or complex what it
    # gives with every V 1, and a zero first V changes what each gives.
    fit = susie_rs.susie(locus.X, locus.y, L=5)
    zero_first = np.r_[0.0, np.ones(len(fit.V) - 1)]
    # Read as numbers, each V would leave out the first effect.
    v = {
        "None": None,
        "logical": zero_first > 0,
        "character": zero_first.astype(str),
        "complex": zero_first.astype(complex),
    }[kind]
    get = _V_GETTERS[getter]
    every = get(replace(fit, V=np.ones_like(fit.V)), locus)
    assert _bits_of(get(replace(fit, V=zero_first), locus)) != _bits_of(every)
    assert _bits_of(get(replace(fit, V=v), locus)) == _bits_of(every)


@needs_fits
def test_samples_of_a_fit_without_effects_stop_when_v_is_not_numeric(locus):
    # Without effects susieR's every effect, 1:nrow(alpha), is c(1, 0), and its first draw is
    # out of bounds. A numeric V of length 0 leaves no effect, and every draw is 0.
    fit = susie_rs.susie(locus.X, locus.y, L=5)
    none = replace(fit, alpha=fit.alpha[:0], mu=fit.mu[:0], mu2=fit.mu2[:0])
    with pytest.raises(ValueError, match="subscript out of bounds"):
        susie_rs.susie_get_posterior_samples(replace(none, V=None), 3, seed=1)
    samples = susie_rs.susie_get_posterior_samples(replace(none, V=np.zeros(0)), 3, seed=1)
    assert not samples.b.any()
