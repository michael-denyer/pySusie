"""The fit codec: how a fit crosses the ``_core`` seam."""

from __future__ import annotations

import dataclasses
import tracemalloc

import numpy as np
import pytest
from conftest import needs_armadillo, needs_fits

import pysusie
from pysusie import _codec, _marshal


@pytest.mark.parametrize(("index", "number"), [(None, 0), (0, 1), (11, 12)])
def test_indices_cross_in_r_numbering(index, number):
    assert _codec.to_r(index) == number
    assert _codec.from_r(number) == index
    assert _codec.from_r(float(number)) == index


def test_a_missing_r_number_is_no_index():
    assert _codec.from_r(None) is None


@pytest.fixture(scope="module")
def null_column_fit():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 12))
    y = x @ np.r_[1.5, 0, 0, -1.0, np.zeros(8)] + rng.normal(size=80)
    return pysusie.susie(x, y, L=3, null_weight=0.1)


def test_null_column_fit_getters_preserve_null_index_and_sets(null_column_fit):
    assert null_column_fit.null_index == 12
    pip = pysusie.susie_get_pip(null_column_fit)
    assert pip.shape == (12,)
    np.testing.assert_array_equal(pip, null_column_fit.pip)
    pruned = pysusie.susie_get_pip(null_column_fit, prune_by_cs=True)
    assert pruned.shape == (12,)
    assert null_column_fit.sets.cs_index is not None
    assert not null_column_fit.sets.cs_index.flags.writeable
    assert not null_column_fit.sets.coverage.flags.writeable
    for cs in null_column_fit.sets.cs:
        assert not cs.flags.writeable


@pytest.mark.parametrize(
    "getter",
    [
        pysusie.susie_get_objective,
        pysusie.coef,
        pysusie.susie_get_pip,
        lambda fit: pysusie.predict(fit, type="coef"),
        lambda fit: pysusie.predict(fit, [[0, 1]]),
    ],
)
def test_getters_do_not_copy_unneeded_fitted_values(getter):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(20_000, 2))
    fit = pysusie.susie(x, x[:, 0] + rng.normal(size=len(x)), L=1, seed=43)
    expected = getter(dataclasses.replace(fit, fitted=None))
    tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        actual = getter(fit)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    np.testing.assert_array_equal(actual, expected)
    assert peak - before < fit.fitted.nbytes


def test_a_negative_null_index_is_refused(null_column_fit):
    fit = dataclasses.replace(null_column_fit, null_index=-1)
    with pytest.raises(ValueError, match="must not be negative"):
        pysusie.susie_get_pip(fit)
    with pytest.raises(ValueError, match="must not be negative"):
        pysusie.susie_get_cs_attainable(fit)


def test_x_given_with_xcorr_is_reported_before_a_bad_fit():
    x = np.eye(3)
    with pytest.raises(ValueError, match="Only one of X or Xcorr"):
        pysusie.susie_get_cs(None, X=x, Xcorr=x)


class _Unreadable:
    def __array__(self, dtype=None, copy=None):
        raise RuntimeError("cannot be read")


@pytest.mark.parametrize(
    ("start", "error", "message"),
    [
        ("a", TypeError, "^model_init must be"),
        (pysusie.SusieInit(alpha="a", mu="a", mu2="a"), TypeError, "^model_init.alpha must"),
        (pysusie.SusieInit(alpha=_Unreadable(), mu="a", mu2="a"), RuntimeError, "cannot be read"),
    ],
    ids=["no start", "text", "unreadable"],
)
def test_an_option_susier_matches_first_is_reported_before_a_bad_start(start, error, message):
    x = np.eye(5)
    # susieR runs match.arg() on the option before it reads model_init.
    with pytest.raises(ValueError, match="'arg' should be one of"):
        pysusie.susie(x, x[0], model_init=start, estimate_prior_method="a")
    with pytest.raises(error, match=message):
        pysusie.susie(x, x[0], model_init=start)


@pytest.mark.parametrize(
    "form",
    [
        np.ndarray.tolist,
        np.asfortranarray,
        lambda a: a.astype(">f8"),
        lambda a: np.repeat(a, 2, axis=-1)[..., ::2],
        lambda a: np.ma.array(a, mask=False),
    ],
    ids=["list", "fortran", "big-endian", "strided", "unmasked"],
)
def test_getters_read_the_same_values_from_any_array(null_column_fit, form):
    names = ["alpha", "mu", "mu2", "V", "pip", "lbf", "X_column_scale_factors"]
    fields = {name: form(np.array(getattr(null_column_fit, name))) for name in names}
    sets = null_column_fit.sets
    purity, coverage = form(np.array(sets.purity)), form(np.array(sets.coverage))
    fields["sets"] = dataclasses.replace(sets, purity=purity, coverage=coverage)
    fit = dataclasses.replace(null_column_fit, **fields)
    for getter in (pysusie.coef, pysusie.susie_get_pip, pysusie.susie_get_posterior_sd):
        np.testing.assert_array_equal(getter(fit), getter(null_column_fit))
    got, expected = pysusie.summary(fit), pysusie.summary(null_column_fit)
    np.testing.assert_array_equal(got.vars["variable_prob"], expected.vars["variable_prob"])
    for column in ("cs_log10bf", "cs_avg_r2", "cs_min_r2"):
        np.testing.assert_array_equal(got.cs[column], expected.cs[column])


def test_getters_read_a_masked_value_as_nan(null_column_fit):
    pip = np.array(null_column_fit.pip)
    masked = np.ma.array(pip, mask=np.arange(len(pip)) == 0)
    fit = dataclasses.replace(null_column_fit, pip=masked)
    read = pysusie.summary(fit).vars
    first = read["variable"] == 0
    assert np.isnan(read["variable_prob"][first]).all()
    np.testing.assert_array_equal(np.sort(read["variable_prob"][~first]), np.sort(pip[1:]))


def test_fit_sets_round_trip_through_public_summary_and_pip(null_column_fit):
    summary = pysusie.summary(null_column_fit)
    assert summary.cs is not None
    np.testing.assert_array_equal(summary.cs["cs"], null_column_fit.sets.cs_index)
    assert [v.tolist() for v in summary.cs["variable"]] == [
        cs.tolist() for cs in null_column_fit.sets.cs
    ]


def test_predict_without_new_data_returns_owned_fitted_values(null_column_fit):
    prediction = pysusie.predict(null_column_fit, type="resp")
    np.testing.assert_array_equal(prediction, null_column_fit.fitted)
    assert not prediction.flags.writeable
    assert not np.shares_memory(prediction, null_column_fit.fitted)
    assert pysusie.predict(dataclasses.replace(null_column_fit, fitted=None)) is None


def _hand_built_fit(fitted):
    """A fit made without fitting, as a pickle from another platform arrives."""
    p = 3
    zeros = np.zeros((1, p))
    return pysusie.SusieFit(
        alpha=np.full((1, p), 1 / p),
        mu=zeros,
        mu2=zeros,
        V=np.ones(1),
        KL=np.zeros(1),
        lbf=np.zeros(1),
        lbf_variable=zeros,
        sigma2=1.0,
        pi=np.full(p, 1 / p),
        null_index=None,
        Xr=None,
        XtXr=None,
        converged=True,
        convergence_reason=None,
        elbo=np.zeros(1),
        niter=1,
        X_column_scale_factors=None,
        intercept=0.0,
        fitted=fitted,
        sets=pysusie.CredibleSets(
            None, None, None, None, 0.95, ("min.abs.corr", "mean.abs.corr", "median.abs.corr")
        ),
        pip=np.zeros(p),
        z=None,
        trace=None,
        variable_names=None,
        names={},
    )


def test_predict_without_new_data_returns_fitted_on_every_platform():
    fitted = np.array([0.5, -1.0, 2.0])
    np.testing.assert_array_equal(pysusie.predict(_hand_built_fit(fitted)), fitted)


@pytest.mark.parametrize(
    ("fitted", "expected"),
    [
        (np.arange(6.0)[::2], [0.0, 2.0, 4.0]),
        (np.ma.array([0.5, -1.0, 2.0], mask=[True, False, False]), [np.nan, -1.0, 2.0]),
    ],
)
def test_predict_marshals_noncontiguous_or_masked_fitted_values(fitted, expected):
    np.testing.assert_array_equal(pysusie.predict(_hand_built_fit(fitted)), expected)


def test_posterior_mean_respects_masked_effects():
    fit = _hand_built_fit(None)
    mu = np.ma.array([[1.0, 2.0, 3.0]], mask=[[True, False, False]])
    masked_fit = dataclasses.replace(fit, mu=mu)
    np.testing.assert_array_equal(pysusie.susie_get_posterior_mean(masked_fit), [np.nan, 2 / 3, 1])


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"cs_index": np.array([], dtype=int)}, "cs_index"),
        ({"coverage": np.array([])}, "coverage"),
        ({"coverage": np.ones((1, 1))}, "coverage"),
        ({"purity": np.empty((0, 3))}, "purity"),
        ({"purity": np.empty((1, 2))}, "purity"),
    ],
)
def test_credible_set_shapes_raise_python_errors(overrides, field):
    fit = _hand_built_fit(None)
    sets = dataclasses.replace(
        fit.sets,
        **({"cs": (np.array([0]),), "cs_index": np.array([0]), "coverage": np.ones(1)} | overrides),
    )
    with pytest.raises(ValueError, match=field):
        pysusie.susie_get_pip(dataclasses.replace(fit, sets=sets), prune_by_cs=True)


def test_summary_respects_masked_purity(null_column_fit):
    sets = null_column_fit.sets
    purity = np.ma.array(sets.purity, mask=False)
    purity[:, :2] = np.ma.masked
    fit = dataclasses.replace(null_column_fit, sets=dataclasses.replace(sets, purity=purity))
    summary = pysusie.summary(fit)
    assert np.isnan(summary.cs["cs_min_r2"]).all()
    assert np.isnan(summary.cs["cs_avg_r2"]).all()


def test_summary_accepts_object_arrays_of_credible_set_numbers(null_column_fit):
    sets = null_column_fit.sets
    converted = dataclasses.replace(
        sets, purity=sets.purity.astype(object), coverage=sets.coverage.astype(object)
    )
    actual = pysusie.summary(dataclasses.replace(null_column_fit, sets=converted)).cs
    expected = pysusie.summary(null_column_fit).cs
    np.testing.assert_array_equal(actual["cs_min_r2"], expected["cs_min_r2"])
    np.testing.assert_array_equal(actual["cs_avg_r2"], expected["cs_avg_r2"])


@pytest.mark.parametrize("field", ["cs", "cs_index"])
def test_getters_reject_masked_credible_set_indices(null_column_fit, field):
    fit = null_column_fit
    sets = fit.sets
    masked = (
        tuple(np.ma.array(cs, mask=True) for cs in sets.cs)
        if field == "cs"
        else np.ma.array(sets.cs_index, mask=True)
    )
    sets = dataclasses.replace(sets, **{field: masked})
    with pytest.raises((TypeError, ValueError)):
        pysusie.susie_get_pip(dataclasses.replace(fit, sets=sets), prune_by_cs=True)


def test_only_predict_without_new_data_reads_fitted(null_column_fit):
    odd = dataclasses.replace(null_column_fit, fitted=null_column_fit.fitted.reshape(-1, 1))
    newx = np.zeros((1, null_column_fit.alpha.shape[1]))
    np.testing.assert_array_equal(pysusie.coef(odd), pysusie.coef(null_column_fit))
    np.testing.assert_array_equal(
        pysusie.susie_get_pip(odd), pysusie.susie_get_pip(null_column_fit)
    )
    np.testing.assert_array_equal(
        pysusie.predict(odd, newx), pysusie.predict(null_column_fit, newx)
    )
    with pytest.raises(ValueError, match="fitted must be a 1-D array"):
        pysusie.predict(odd)


def _locus():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 8))
    y = x @ np.r_[1.2, 0, 0, -0.8, np.zeros(4)] + rng.normal(size=120)
    names = [f"v{j}" for j in range(8)]
    r = np.corrcoef(x, rowvar=False)
    z = np.array([np.corrcoef(x[:, j], y)[0, 1] for j in range(8)]) * np.sqrt(120)
    return pysusie.Named(x, colnames=names), y, r, z


_X, _Y, _R, _Z = _locus()
_SEAM_FITS = {
    "plain": lambda: pysusie.susie(_X, _Y, L=3, track_fit=True, null_weight=0.1),
    "slot prior": lambda: pysusie.susie(_X, _Y, L=3, slot_prior=pysusie.slot_prior_poisson(2.0)),
    "SuSiE-inf": lambda: pysusie.susie(_X, _Y, L=3, unmappable_effects="inf"),
    "mixture prior": lambda: pysusie.susie(_X, _Y, L=3, prior_variance_grid=[0.1, 0.5]),
    "R_mismatch": lambda: pysusie.susie_rss(
        _Z, _R, n=120, L=3, R_finite=500, R_mismatch="eb", track_fit=True
    ),
    "two panels": lambda: pysusie.susie_rss(_Z, [_R, 0.5 * _R + 0.5 * np.eye(8)], n=120, L=3),
    "one panel": lambda: pysusie.susie_rss(_Z, [_R], n=120, L=3),
    "SER": lambda: pysusie.susie_ser(_Z, n=120),
}


@needs_fits
@pytest.mark.parametrize(
    "fit",
    [
        *_SEAM_FITS.values(),
        pytest.param(
            lambda: pysusie.susie(_X, _Y, L=3, unmappable_effects="ash"), marks=needs_armadillo
        ),
    ],
    ids=[*_SEAM_FITS, "SuSiE-ash"],
)
@pytest.mark.parametrize("capture", [False, True], ids=["plain", "parity capture"])
def test_a_fit_crosses_the_seam_under_the_field_names_of_susie_fit(monkeypatch, fit, capture):
    fields = {f.name for f in dataclasses.fields(pysusie.SusieFit)}
    decode = _codec.decode_fit
    crossed = []

    def spy(raw):
        crossed.append(set(raw))
        return decode(raw)

    monkeypatch.setattr(_codec, "decode_fit", spy)
    if capture:
        with _marshal._raw():
            fit()
    else:
        fit()
    assert crossed
    for keys in crossed:
        assert keys == fields | ({"r_fields"} if capture else set())
