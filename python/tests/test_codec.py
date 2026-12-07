"""The fit codec: how a fit crosses the ``_core`` seam."""

from __future__ import annotations

import dataclasses
import tracemalloc

import numpy as np
import pytest

import susie_rs
from susie_rs import _codec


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
    return susie_rs.susie(x, y, L=3, null_weight=0.1)


def test_null_column_fit_getters_preserve_null_index_and_sets(null_column_fit):
    assert null_column_fit.null_index == 12
    pip = susie_rs.susie_get_pip(null_column_fit)
    assert pip.shape == (12,)
    np.testing.assert_array_equal(pip, null_column_fit.pip)
    pruned = susie_rs.susie_get_pip(null_column_fit, prune_by_cs=True)
    assert pruned.shape == (12,)
    assert null_column_fit.sets.cs_index is not None
    assert not null_column_fit.sets.cs_index.flags.writeable
    assert not null_column_fit.sets.coverage.flags.writeable
    for cs in null_column_fit.sets.cs:
        assert not cs.flags.writeable


@pytest.mark.parametrize(
    "getter",
    [
        susie_rs.susie_get_objective,
        susie_rs.coef,
        susie_rs.susie_get_pip,
        lambda fit: susie_rs.predict(fit, type="coef"),
        lambda fit: susie_rs.predict(fit, [[0, 1]]),
    ],
)
def test_getters_do_not_copy_unneeded_fitted_values(getter):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(20_000, 2))
    fit = susie_rs.susie(x, x[:, 0] + rng.normal(size=len(x)), L=1, seed=43)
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
        susie_rs.susie_get_pip(fit)
    with pytest.raises(ValueError, match="must not be negative"):
        susie_rs.susie_get_cs_attainable(fit)


def test_fit_sets_round_trip_through_public_summary_and_pip(null_column_fit):
    summary = susie_rs.summary(null_column_fit)
    assert summary.cs is not None
    np.testing.assert_array_equal(summary.cs["cs"], null_column_fit.sets.cs_index)
    assert [v.tolist() for v in summary.cs["variable"]] == [
        cs.tolist() for cs in null_column_fit.sets.cs
    ]


def test_predict_without_new_data_returns_owned_fitted_values(null_column_fit):
    prediction = susie_rs.predict(null_column_fit, type="resp")
    np.testing.assert_array_equal(prediction, null_column_fit.fitted)
    assert not prediction.flags.writeable
    assert not np.shares_memory(prediction, null_column_fit.fitted)
    assert susie_rs.predict(dataclasses.replace(null_column_fit, fitted=None)) is None


def _hand_built_fit(fitted):
    """A fit made without fitting, as a pickle from another platform arrives."""
    p = 3
    zeros = np.zeros((1, p))
    return susie_rs.SusieFit(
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
        sets=susie_rs.CredibleSets(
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
    np.testing.assert_array_equal(susie_rs.predict(_hand_built_fit(fitted)), fitted)


@pytest.mark.parametrize(
    ("fitted", "expected"),
    [
        (np.arange(6.0)[::2], [0.0, 2.0, 4.0]),
        (np.ma.array([0.5, -1.0, 2.0], mask=[True, False, False]), [np.nan, -1.0, 2.0]),
    ],
)
def test_predict_marshals_noncontiguous_or_masked_fitted_values(fitted, expected):
    np.testing.assert_array_equal(susie_rs.predict(_hand_built_fit(fitted)), expected)


def test_posterior_mean_respects_masked_effects():
    fit = _hand_built_fit(None)
    mu = np.ma.array([[1.0, 2.0, 3.0]], mask=[[True, False, False]])
    masked_fit = dataclasses.replace(fit, mu=mu)
    np.testing.assert_array_equal(susie_rs.susie_get_posterior_mean(masked_fit), [np.nan, 2 / 3, 1])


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
        susie_rs.susie_get_pip(dataclasses.replace(fit, sets=sets), prune_by_cs=True)


def test_summary_respects_masked_purity(null_column_fit):
    sets = null_column_fit.sets
    purity = np.ma.array(sets.purity, mask=False)
    purity[:, :2] = np.ma.masked
    fit = dataclasses.replace(null_column_fit, sets=dataclasses.replace(sets, purity=purity))
    summary = susie_rs.summary(fit)
    assert np.isnan(summary.cs["cs_min_r2"]).all()
    assert np.isnan(summary.cs["cs_avg_r2"]).all()


def test_summary_accepts_object_arrays_of_credible_set_numbers(null_column_fit):
    sets = null_column_fit.sets
    converted = dataclasses.replace(
        sets, purity=sets.purity.astype(object), coverage=sets.coverage.astype(object)
    )
    actual = susie_rs.summary(dataclasses.replace(null_column_fit, sets=converted)).cs
    expected = susie_rs.summary(null_column_fit).cs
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
        susie_rs.susie_get_pip(dataclasses.replace(fit, sets=sets), prune_by_cs=True)


def test_only_predict_without_new_data_reads_fitted(null_column_fit):
    odd = dataclasses.replace(null_column_fit, fitted=null_column_fit.fitted.reshape(-1, 1))
    newx = np.zeros((1, null_column_fit.alpha.shape[1]))
    np.testing.assert_array_equal(susie_rs.coef(odd), susie_rs.coef(null_column_fit))
    np.testing.assert_array_equal(
        susie_rs.susie_get_pip(odd), susie_rs.susie_get_pip(null_column_fit)
    )
    np.testing.assert_array_equal(
        susie_rs.predict(odd, newx), susie_rs.predict(null_column_fit, newx)
    )
    with pytest.raises(ValueError, match="fitted must be a 1-D array"):
        susie_rs.predict(odd)
