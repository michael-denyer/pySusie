"""Public input boundaries that also run against the macOS oracle profile."""

from __future__ import annotations

import logging
import pickle
import re
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace

import numpy as np
import pytest
from conftest import assert_same_fit, needs_fits, same_bits

import pysusie as sr
from pysusie import _core, _fit


@needs_fits
@pytest.mark.parametrize(
    ("fit", "options"),
    [
        (sr.susie_rss, {"control": sr.susie_rss_control(check_input=True)}),
        (sr.susie_rss_lambda, {"lambda_": 0.1}),
    ],
)
def test_rss_can_check_variant_order_without_changing_positional_fits(fit, options):
    names = ["rs1", "rs2", "rs3"]
    R = sr.Named(np.eye(3), rownames=names, colnames=names)
    z = sr.Named([8, 0, 0], names=["rs2", "rs1", "rs3"])
    positional = fit(z, R, n=500, L=1, seed=1, **options)
    assert positional.pip[0] > 0.99
    with pytest.raises(ValueError, match="variant order.*rs2.*rs1"):
        fit(z, R, n=500, L=1, check_variant_order=True, **options)

    aligned = sr.Named([0, 8, 0], names=names)
    checked = fit(aligned, R, n=500, L=1, seed=1, check_variant_order=True, **options)
    assert checked.pip[1] > 0.99
    assert_same_fit(checked, fit(aligned, R, n=500, L=1, seed=1, **options))


@needs_fits
def test_variant_order_checks_each_reference_panel_and_both_ld_axes():
    names = ["a", "b", "c"]
    z = sr.Named([4, 2, 1], names=names)
    R = sr.Named(np.eye(3), rownames=names, colnames=names)
    X = sr.Named(np.arange(12).reshape(4, 3), colnames=names)
    swapped = ["b", "a", "c"]
    with pytest.raises(ValueError, match="R rows"):
        sr.susie_rss(z, sr.LD(replace(R, rownames=swapped)), n=100, check_variant_order=True)
    with pytest.raises(ValueError, match=r"R\[1\] columns"):
        sr.susie_rss(z, [R, replace(R, colnames=swapped)], n=100, check_variant_order=True)
    with pytest.raises(ValueError, match=r"X\[1\] columns"):
        sr.susie_rss(z, X=[X, replace(X, colnames=swapped)], n=100, check_variant_order=True)


@needs_fits
@pytest.mark.parametrize(("index", "first"), [(["c", None, "a"], 0), (["a", None, "c"], 1)])
def test_variant_order_checks_partial_dataframe_row_labels(index, first):
    names = ["a", "b", "c"]
    z = sr.Named([4, 2, 1], names=names)

    class Frame:
        columns = names

        def __init__(self, rows):
            self.index = rows

        def to_numpy(self):
            return np.eye(3)

    args = {"n": 100, "L": 1, "seed": 3}
    expected = sr.susie_rss(z, Frame(range(3)), check_variant_order=True, **args)
    for panel in (Frame(index), sr.LD(Frame(index))):
        assert_same_fit(expected, sr.susie_rss(z, panel, **args))
        with pytest.raises(ValueError, match=rf"index {first} .*R rows"):
            sr.susie_rss(z, panel, check_variant_order=True, **args)
        with pytest.raises(ValueError, match=rf"index {first} .*R\[0\] rows"):
            sr.susie_rss(z, [panel], check_variant_order=True, **args)


@needs_fits
@pytest.mark.parametrize(
    ("columns", "first"), [(["b", "a"], 0), (["a", "b"], 2), (["a", "b", "c", "d"], 3)]
)
def test_variant_order_reports_first_mismatch_for_unequal_lengths(columns, first):
    z = sr.Named([4, 2, 1], names=["a", "b", "c"])
    R = sr.Named(np.eye(len(columns)), colnames=columns)
    with pytest.raises(ValueError, match=rf"index {first} .*R columns"):
        sr.susie_rss(z, R, n=100, check_variant_order=True)


@needs_fits
def test_variant_order_checks_standard_errors_unless_shared_across_variants():
    names = ["a", "b", "c"]
    R = sr.Named(np.eye(3), colnames=names)
    bhat = sr.Named([0.4, 0.2, 0.1], names=names)
    shat = sr.Named([0.1, 0.1, 0.1], names=["a", "c", "b"])
    args = {"bhat": bhat, "R": R, "n": 100, "L": 1, "seed": 3, "check_variant_order": True}
    with pytest.raises(ValueError, match="shat"):
        sr.susie_rss(shat=shat, **args)
    assert_same_fit(
        sr.susie_rss(shat=0.1, **args),
        sr.susie_rss(shat=replace(shat, names=names), **args),
    )


@needs_fits
def test_variant_order_needs_unambiguous_labels():
    R = sr.Named(np.eye(2), colnames=["a", "b"])
    for names in (None, ["a", "a"], ["a", ""], ["a"]):
        with pytest.raises(ValueError, match="unique.*z"):
            sr.susie_rss(sr.Named([4, 2], names=names), R, n=100, check_variant_order=True)
    with pytest.raises(ValueError, match="R columns"):
        sr.susie_rss(sr.Named([4, 2], names=["a", "b"]), np.eye(2), n=100, check_variant_order=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.bool_])
def test_dense_masks_preserve_missing_values_and_unmasked_buffers(dtype):
    values = np.array([1, 0, 1], dtype=dtype)
    unmasked = np.ma.array(values, mask=False)
    assert np.shares_memory(_fit._real("x", unmasked), values)
    masked = np.ma.array(values, mask=[True, False, False])
    converted = _fit._real("x", masked)
    assert np.isnan(converted[0])
    assert np.array_equal(converted[1:], values[1:])
    assert not np.shares_memory(converted, values)
    assert values[0] == 1


@needs_fits
@pytest.mark.parametrize("dtype", [np.float64, np.int64])
@pytest.mark.parametrize("named", [False, True])
def test_masked_z_scores_match_missing_values_in_serial_and_batch_fits(dtype, named):
    z = np.ma.array([12, 3, 1], dtype=dtype, mask=[True, False, False])
    missing = z.astype(float).filled(np.nan)
    names = ["a", "b", "c"]
    wrap = (lambda values: sr.Named(values, names=names)) if named else (lambda values: values)
    options = {"R": np.eye(3), "n": 100, "L": 1, "seed": 3}
    expected = sr.susie_rss(wrap(missing), **options)
    actual = sr.susie_rss(wrap(z), **options)
    (batched,) = sr.fit_loci(sr.susie_rss, [dict(z=wrap(z), **options)], n_threads=1)
    assert_same_fit(actual, expected)
    assert_same_fit(batched, expected)
    assert actual.variable_names == expected.variable_names
    assert actual.pip[1] > 0.9


@needs_fits
def test_masked_response_obeys_na_rm():
    x = np.random.default_rng(3).normal(size=(12, 3))
    y = np.ma.array(x[:, 0] + np.arange(12) % 3, mask=np.arange(12) == 0)
    with pytest.raises(ValueError, match="Input y must not contain missing values"):
        sr.susie(x, y, L=1, seed=3)
    assert_same_fit(
        sr.susie(x, y, L=1, seed=3, na_rm=True),
        sr.susie(x, y.filled(np.nan), L=1, seed=3, na_rm=True),
    )


@needs_fits
def test_masked_design_matrix_is_rejected_as_missing_data():
    x = np.ma.array(np.arange(24).reshape(8, 3), mask=np.eye(8, 3, dtype=bool))
    with pytest.raises(ValueError, match="X contains NA values"):
        sr.susie(x, np.arange(8), L=1, seed=3)


@needs_fits
def test_masked_xty_column_keeps_missing_values_during_vector_conversion():
    x = np.random.default_rng(3).normal(size=(12, 3))
    y = x[:, 0] + np.arange(12) % 3
    xty = np.ma.array((x.T @ y).reshape(-1, 1), mask=[[True], [False], [False]])
    options = {"XtX": x.T @ x, "yty": y @ y, "n": 12, "L": 1, "seed": 3}
    with pytest.warns(sr.SusieWarning, match="NA values in Xty are replaced with 0"):
        actual = sr.susie_ss(Xty=xty, **options)
    with pytest.warns(sr.SusieWarning, match="NA values in Xty are replaced with 0"):
        expected = sr.susie_ss(Xty=xty.filled(np.nan), **options)
    assert_same_fit(actual, expected)


@needs_fits
def test_masked_ld_panel_keeps_missing_values():
    r = np.ma.array(np.eye(3), mask=np.eye(3, dtype=bool))
    options = {"z": [4, 2, 0.5], "n": 100, "L": 1, "seed": 3}
    assert_same_fit(
        sr.susie_rss(R=[r], **options),
        sr.susie_rss(R=[r.filled(np.nan)], **options),
    )


@needs_fits
def test_one_panel_posterior_samples_assume_unit_scale(caplog):
    fit = sr.susie_rss([4, 2, 0.5], [np.eye(3)], n=100, L=1, seed=3)
    assert fit.X_column_scale_factors is None
    with caplog.at_level(logging.INFO, logger="pysusie"):
        samples = sr.susie_get_posterior_samples(fit, 2, seed=3)
    assert "X_column_scale_factors is missing; assuming 1." in caplog.text
    explicit = sr.susie_get_posterior_samples(
        replace(fit, X_column_scale_factors=np.ones(3)), 2, seed=3
    )
    assert same_bits(samples.b, explicit.b)
    assert same_bits(samples.gamma, explicit.gamma)
    # set.seed(3) on each platform's pinned R oracle.
    draws = (
        [0.4315248979990887, 0.3724855266357401]
        if sys.platform == "darwin"
        else [0.431524895994022, 0.3724855247826419]
    )
    assert same_bits(samples.b, np.array([draws, [0, 0], [0, 0]]))
    assert np.array_equal(samples.gamma, [[1, 1], [0, 0], [0, 0]])
    assert samples.b.flags.f_contiguous and not samples.b.flags.writeable


@needs_fits
@pytest.mark.parametrize(
    ("newx", "mac_oracle", "linux_oracle"),
    [
        ([1, 2, 3], [0.34726110887598477], [0.3472611070809149]),
        (
            [2],
            [0.6870306357229082, 0.0034975803274276862, 0.00016547379140196574],
            [0.687030631990112, 0.003497580392020836, 0.00016547379589200008],
        ),
    ],
)
def test_predict_vector_follows_r_matrix_multiplication(newx, mac_oracle, linux_oracle):
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    actual = sr.predict(fit, newx)
    assert same_bits(actual, sr.predict(fit, np.array(newx).reshape(1, -1)))
    # Pinned R predict.susie, including its length-one outer product.
    oracle = mac_oracle if sys.platform == "darwin" else linux_oracle
    assert same_bits(actual, np.array(oracle))


@needs_fits
@pytest.mark.parametrize("p", [1, 3])
@pytest.mark.parametrize("newx", [[], [1, 2]])
def test_predict_nonconformable_vector_and_coefficients_errors(p, newx):
    fit = sr.susie_rss([4, 2, 0.5][:p], np.eye(p), n=100, L=1, seed=3)
    with pytest.raises(ValueError, match="non-conformable arguments") as mismatch:
        sr.predict(fit, newx)
    assert mismatch.value.r_stop
    with pytest.raises(ValueError, match="Do not supply newx when predicting coefficients"):
        sr.predict(fit, newx, type="coef")


def test_predict_checks_the_fit_before_its_opening():
    # R dispatches predict on the fit's class before predict.susie matches type.
    for fit, newx, kind in [({}, None, "bogus"), ({}, np.eye(2), "coefficients"), (None, None, 1)]:
        with pytest.raises(TypeError, match="^fit must be a SusieFit"):
            sr.predict(fit, newx, type=kind)


@needs_fits
def test_predict_runs_its_opening_before_it_reads_the_fit():
    # predict.susie matches type and stops on newx before it reads any field of the fit
    # (oracle/probes/core-stops.R, B18).
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    with pytest.raises(ValueError, match="^'arg' should be one of") as e:
        sr.predict(replace(fit, intercept="x"), type="bogus")
    assert e.value.r_stop
    with pytest.raises(ValueError, match="^Do not supply newx when predicting coefficients$"):
        sr.predict(replace(fit, alpha=None), np.eye(3), type="coefficients")


@needs_fits
def test_predict_runs_its_opening_before_it_reads_newx():
    # predict.susie stops in match.arg(type), then on a newx given with type = "coefficients",
    # before it reads newx (oracle/probes/core-stops.R, B12 and B17).
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    with pytest.raises(
        ValueError, match="^'arg' should be one of “response”, “coefficients”$"
    ) as e:
        sr.predict(fit, newx="a", type="bogus")
    assert e.value.r_stop
    with pytest.raises(ValueError, match="^Do not supply newx when predicting coefficients$") as e:
        sr.predict(fit, newx="a", type="coefficients")
    assert e.value.r_stop


def _mr_ash_fit(beta: list[float], intercept: float) -> sr.MrAshFit:
    """A fit that holds what predict reads: its coefficients and intercept."""
    p = len(beta)
    data = sr.MrAshData(
        X=np.zeros((1, p)),
        y=np.zeros(1),
        Z=None,
        ZtZiZX=np.zeros(p),
        ZtZiZy=0.0,
        w=np.ones(p),
        sa2=np.ones(1),
        scaled_center=None,
        scaled_scale=None,
    )
    return sr.MrAshFit(
        beta=np.array(beta),
        sigma2=1.0,
        pi=np.ones(1),
        iter=1,
        varobj=np.zeros(1),
        intercept=intercept,
        data=data,
        update_order=np.zeros(1, dtype=int),
    )


@needs_fits
@pytest.mark.parametrize("kind", ["susie", "mr.ash"])
def test_predict_matches_type_as_match_arg_does(kind):
    # match.arg(NULL) is the first choice, "response", and a type that is not character stops
    # (oracle/probes/core-stops.R, B1, B3, B11 and B13).
    if kind == "susie":
        fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    else:
        fit = _mr_ash_fit([1.0, 2.0, 0.5], 0.25)
    newx = np.array([[1.0, 2.0, 3.0]])
    assert same_bits(sr.predict(fit, newx, type=None), sr.predict(fit, newx))
    assert sr.predict(fit, type=None) is None
    with pytest.raises(ValueError, match="^'arg' must be NULL or a character vector$") as e:
        sr.predict(fit, type=1)
    assert e.value.r_stop
    # The default vector matches as NULL does, and character(0) has the wrong length
    # (B10 and B20).
    assert sr.predict(fit, type=["response", "coefficients"]) is None
    with pytest.raises(ValueError, match="^'arg' must be of length 1$"):
        sr.predict(fit, type=np.array([], dtype=str))


@needs_fits
def test_predict_empty_matrix_keeps_r_matrix_behavior():
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    assert sr.predict(fit, np.empty((1, 0))).size == 0


@needs_fits
def test_predict_masked_vector_preserves_missing_values():
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    x = np.ma.array([1, 2, 3], mask=[True, False, False])
    expected = sr.predict(fit, x.astype(float).filled(np.nan).reshape(1, -1))
    assert same_bits(sr.predict(fit, x), expected)
    assert same_bits(sr.predict(fit, sr.Named(x, names=["a", "b", "c"])), expected)
    assert np.isnan(expected[0])


# susieR's stop for a value that is not one double, for each option it tests with is.numeric()
# (oracle/probes/results/logical-options.txt). susie_auto's own init_tol and tol reach the tol
# check of its first and its last fit.
_NOT_NUMERIC = {
    "prior_tol": "prior_tol must be a numeric scalar.",
    "tol": "tol must be a non-negative numeric scalar.",
    "cs_extension_corr": "cs_extension_corr must be NULL or a single numeric value in [0, 1].",
    "L_greedy": "L_greedy must be NULL or a positive integer.",
    "greedy_lbf_cutoff": "greedy_lbf_cutoff must be a numeric scalar.",
    "residual_variance_upperbound": "residual_variance_upperbound must be a numeric scalar.",
    "init_tol": "tol must be a non-negative numeric scalar.",
    "scaled_prior_variance": "Scaled prior variance should be positive number.",
}
_FITS = [
    sr.susie,
    sr.susie_ss,
    sr.susie_rss,
    sr.susie_rss_lambda,
    sr.susie_auto,
    sr.susie_trendfilter,
]
_LOGICALS = [
    True,
    False,
    np.bool_(True),
    np.bool_(False),
    np.array(True),
    np.array(False),
    np.array([True, False]),
    [True, False],
]
# The scalar options also refuse a string and a vector of another length, and those R cannot
# leave NULL refuse None.
_NOT_SCALARS = ["0.5", [0.5, 0.5], np.array([0.5, 0.5])]
_NOT_NULLABLE = ("prior_tol", "greedy_lbf_cutoff", "residual_variance_upperbound")


def _takes(entry, name):
    if name == "init_tol":
        return entry is sr.susie_auto
    if name == "scaled_prior_variance":
        return entry not in (sr.susie_rss_lambda, sr.susie_auto)
    return not (entry is sr.susie_rss_lambda and name == "residual_variance_upperbound")


def _not_doubles(entry, name):
    if name == "scaled_prior_variance":
        # susie_rss with one matrix and n stops on "0.5" earlier, in arithmetic (a departure).
        strings = [] if entry is sr.susie_rss else ["0.5"]
        return [*_LOGICALS, *strings, None]
    return [*_LOGICALS, *_NOT_SCALARS, *([None] if name in _NOT_NULLABLE else [])]


@needs_fits
@pytest.mark.parametrize(
    ("entry", "name", "value"),
    [
        (entry, name, value)
        for entry in _FITS
        for name in _NOT_NUMERIC
        if _takes(entry, name)
        for value in _not_doubles(entry, name)
    ],
)
def test_value_that_is_not_a_double_stops_as_susier_does(entry, name, value):
    x = np.random.default_rng(3).normal(size=(12, 3))
    y = x[:, 0] + np.arange(12) % 3
    data = {
        sr.susie: {"X": x, "y": y},
        sr.susie_ss: {"XtX": x.T @ x, "Xty": x.T @ y, "yty": y @ y, "n": 12},
        sr.susie_rss: {"z": [4, 2, 0.5], "R": np.eye(3), "n": 100},
        sr.susie_rss_lambda: {"z": [4, 2, 0.5], "R": np.eye(3), "n": 100, "lambda_": 0.1},
        sr.susie_auto: {"X": x, "y": y},
        sr.susie_trendfilter: {"y": y},
    }[entry]
    options = {**data, name: value, "seed": 3}
    with pytest.raises(ValueError, match=re.escape(_NOT_NUMERIC[name])) as error:
        entry(**options)
    assert error.value.r_stop
    if entry is not sr.susie_rss_lambda:
        with pytest.raises(ValueError, match=re.escape(_NOT_NUMERIC[name])):
            sr.fit_loci(entry, [options], n_threads=1)


@needs_fits
@pytest.mark.parametrize("R", [np.eye(3), [np.eye(3)], [np.eye(3), np.eye(3)]])
def test_logical_upperbound_stops_on_every_summary_path(R):
    with pytest.raises(ValueError, match=re.escape(_NOT_NUMERIC["residual_variance_upperbound"])):
        sr.susie_rss([4, 2, 0.5], R, n=100, residual_variance_upperbound=True)


@needs_fits
@pytest.mark.parametrize("name", ["alpha0", "beta0"])
@pytest.mark.parametrize(
    ("value", "pasted"),
    [
        (True, "TRUE"),
        ("0.5", "0.5"),
        ([0.5, 0.5], "0.50.5"),
        (np.array([True, False]), "TRUEFALSE"),
    ],
)
def test_nig_prior_that_is_not_a_double_stops_with_what_r_pastes(name, value, pasted):
    x = np.random.default_rng(3).normal(size=(12, 3))
    y = x[:, 0] + np.arange(12) % 3
    default = format(1 / np.sqrt(12), ".15g")
    shown = {"alpha0": default, "beta0": default, name: pasted}
    message = (
        'estimate_residual_method = "NIG" requires alpha0 > 0 and beta0 > 0 (proper '
        f"Inverse-Gamma prior). Got alpha0 = {shown['alpha0']}, beta0 = {shown['beta0']}. "
        "The default is alpha0 = beta0 = 1/sqrt(n)."
    )
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        sr.susie(x, y, L=2, estimate_residual_method="NIG", **{name: value})
    assert error.value.r_stop


@needs_fits
@pytest.mark.parametrize("value", [True, "0.5", [0.5, 0.5], None, np.array([True, False])])
def test_n_purity_that_is_not_a_number_stops_where_purity_is_computed(value):
    # The second column nearly repeats the first, so a credible set holds both and get_purity()
    # resolves n_purity, as in oracle/probes/logical-options.R.
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 10))
    x[:, 1] = x[:, 0] + 1e-3 * rng.normal(size=50)
    y = x[:, 0] + rng.normal(size=50)
    assert any(len(s) > 1 for s in sr.susie(x, y, L=2).sets.cs)
    with pytest.raises(ValueError, match='n_purity must be "auto" or a number') as error:
        sr.susie(x, y, L=2, n_purity=value)
    assert error.value.r_stop


@needs_fits
def test_susie_auto_tolerance_none_is_susies_default():
    x = np.random.default_rng(3).normal(size=(12, 3))
    y = x[:, 0] + np.arange(12) % 3
    assert_same_fit(
        sr.susie_auto(x, y, init_tol=None, tol=None, seed=3),
        sr.susie_auto(x, y, init_tol=1e-4, tol=1e-4, seed=3),
    )


@needs_fits
def test_length_one_logical_array_cannot_enable_greedy_fitting():
    with pytest.raises(ValueError, match="L_greedy must be NULL or a positive integer") as error:
        sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L_greedy=np.array([True]))
    assert error.value.r_stop


@needs_fits
def test_logical_greedy_step_preserves_prior_validation_order():
    with (
        warnings.catch_warnings(record=True) as emitted,
        pytest.raises(ValueError, match="prior_tol must be non-negative") as error,
    ):
        sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L_greedy=True, prior_tol=-1)
    assert error.value.r_stop
    assert not emitted


@needs_fits
def test_ld_concurrent_first_readers_share_one_decomposition(monkeypatch):
    ld = sr.LD(np.eye(400, order="F"))
    start = threading.Barrier(4)
    entered = threading.Event()
    release = threading.Event()
    native = _core.eigen_symmetric
    calls = []

    def decompose(matrix):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return native(matrix)

    def read(_):
        start.wait(timeout=5)
        return ld.eigen

    monkeypatch.setattr(_core, "eigen_symmetric", decompose)
    with ThreadPoolExecutor(4) as pool:
        results = [pool.submit(read, index) for index in range(4)]
        try:
            assert entered.wait(5)
        finally:
            release.set()
        eigens = [result.result(timeout=5) for result in results]
    assert calls == [1]
    assert all(eigen is eigens[0] for eigen in eigens)
    assert ld.computed
    assert np.array_equal(eigens[0].values, np.ones(400))


@needs_fits
def test_ld_failed_initialization_can_be_retried(monkeypatch):
    ld = sr.LD(np.eye(3))
    native = _core.eigen_symmetric
    calls = []

    def decompose(matrix):
        calls.append(1)
        if len(calls) == 1:
            return {"status": "stop", "error": "decomposition failed"}
        return native(matrix)

    monkeypatch.setattr(_core, "eigen_symmetric", decompose)
    with pytest.raises(ValueError, match="decomposition failed"):
        _ = ld.eigen
    assert not ld.computed
    eigen = ld.eigen
    assert ld.eigen is eigen and calls == [1, 1]


@needs_fits
def test_independent_ld_matrices_can_decompose_concurrently(monkeypatch):
    native = _core.eigen_symmetric
    together = threading.Barrier(2)

    def decompose(matrix):
        together.wait(timeout=5)
        return native(matrix)

    monkeypatch.setattr(_core, "eigen_symmetric", decompose)
    matrices = [sr.LD(np.eye(3)), sr.LD(np.eye(4))]
    with ThreadPoolExecutor(2) as pool:
        eigens = list(pool.map(lambda ld: ld.eigen, matrices))
    assert [len(eigen.values) for eigen in eigens] == [3, 4]


@needs_fits
@pytest.mark.parametrize("state", ["uncomputed", "computed", "supplied"])
@pytest.mark.parametrize("copy", [deepcopy, lambda value: pickle.loads(pickle.dumps(value))])
def test_ld_copies_preserve_cached_state_and_allow_initialization(state, copy):
    # A supplied decomposition that eye(3) would not give, so a copy that recomputed it fails.
    supplied = sr.Eigen(np.full(3, 2.0), np.eye(3)) if state == "supplied" else None
    source = sr.LD(np.eye(3), eigen=supplied)
    if state == "computed":
        _ = source.eigen
    copied = copy(source)
    assert copied.computed == source.computed
    assert same_bits(copied.R, source.R)
    assert same_bits(copied.eigen.values, source.eigen.values)
    assert same_bits(copied.eigen.vectors, source.eigen.vectors)
    assert copied.eigen is copied.eigen


@needs_fits
def test_ld_loads_the_state_of_a_pickle_without_a_lock():
    restored = sr.LD.__new__(sr.LD)
    restored.__setstate__({"_matrix": (np.eye(3), None, None), "_supplied": False, "_eigen": None})
    assert not restored.computed
    assert np.array_equal(restored.eigen.values, np.ones(3))


class _Panel(sr.LD):
    __slots__ = ("sample_size",)


class _NamedPanel(_Panel):
    __slots__ = ("__label", "unset")

    def label(self):
        return self.__label


@pytest.mark.parametrize("clone", [copy, deepcopy, lambda panel: pickle.loads(pickle.dumps(panel))])
def test_ld_subclass_preserves_slots_and_gets_a_fresh_lock(clone):
    source = _NamedPanel(np.eye(2))
    source.sample_size = 42
    source._NamedPanel__label = "cohort"
    source.description = "reference panel"
    result = clone(source)
    assert result.sample_size == 42
    assert result.label() == "cohort"
    assert result.description == source.description
    assert not hasattr(result, "unset")
    assert result._eigen_lock is not source._eigen_lock


def test_ld_loads_a_subclass_pickle_written_before_locking(monkeypatch):
    panel = _Panel(np.eye(2))
    panel.sample_size = 42
    # Earlier LD used Python's default reducer and stored no lock.
    with monkeypatch.context() as patch:
        patch.delattr(sr.LD, "__getstate__")
        del panel._eigen_lock
        old_pickle = pickle.dumps(panel)
    restored = pickle.loads(old_pickle)
    assert restored.sample_size == 42
    assert np.array_equal(restored.R, np.eye(2))
    assert restored._eigen_lock.acquire(blocking=False)
    restored._eigen_lock.release()


@pytest.mark.parametrize("hidden", [-1, 0, 1])
def test_masked_warm_start_obeys_r_validation_order(hidden):
    index = np.ma.array([hidden], mask=[True])
    for values, expected in [
        ([1.0], "missing value where TRUE/FALSE needed"),
        ([0.0], "must be non-zero"),
        ([1.0, 2.0], "same length"),
    ]:
        with pytest.raises(ValueError, match=expected) as error:
            sr.susie_init_coef(index, values, 3)
        assert error.value.r_stop


@needs_fits
def test_model_init_rejects_a_masked_mu():
    mu = np.ma.array([[1.0, 2.0]], mask=[[True, False]])
    start = sr.SusieInit(alpha=np.array([[0.5, 0.5]]), mu=mu, mu2=np.ones((1, 2)))
    with pytest.raises(ValueError, match=r"model_init\$mu contains NA/Inf values"):
        sr.susie_rss([4.0, 2.0], np.eye(2), n=100, L=1, model_init=start, seed=3)


@needs_fits
def test_nan_objective_tolerance_needs_two_iterations():
    fit = sr.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    assert len(fit.elbo) >= 2
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed") as error:
        sr.susie_get_objective(fit, warning_tol=np.nan)
    assert error.value.r_stop
    assert (
        sr.susie_get_objective(replace(fit, elbo=fit.elbo[:1]), warning_tol=np.nan) == fit.elbo[0]
    )


@needs_fits
def test_supplied_eigen_uses_numeric_aligned_arrays():
    z = np.array([1.0, 2.0, 3.0])
    expected = sr.estimate_s_rss(z, sr.LD(np.eye(3)), n=10)
    unaligned = np.ones(3)
    unaligned.setflags(align=False)
    vectors = np.eye(3)
    vectors.setflags(align=False)
    for values in ([1, 1, 1], np.ones(3, dtype=np.float32), unaligned):
        ld = sr.LD(np.eye(3), eigen=sr.Eigen(values, vectors))
        assert ld.eigen.values.dtype == np.float64 and ld.eigen.values.flags.aligned
        assert ld.eigen.vectors.flags.aligned
        assert sr.estimate_s_rss(z, ld, n=10) == expected


@needs_fits
def test_core_getters_name_an_unaligned_vector(locus):
    def unaligned(values):
        view = np.frombuffer(bytearray(values.nbytes + 1), np.float64, values.size, offset=1)
        view[...] = values
        assert not view.flags.aligned
        return view

    fit = sr.susie(locus.X, locus.y, seed=1)
    with pytest.raises(ValueError, match="^elbo is not aligned"):
        _core.objective(unaligned(fit.elbo), True, 1e-6)
    unaligned_fit = replace(fit, fitted=unaligned(fit.fitted))
    np.testing.assert_array_equal(sr.predict(unaligned_fit), fit.fitted)


@needs_fits
def test_getters_handle_empty_scale_and_check_effect_shapes(locus):
    fit = sr.susie(locus.X, locus.y, L=2, seed=3)
    empty = replace(fit, X_column_scale_factors=np.empty(0), V=np.ones(2))
    assert sr.susie_get_posterior_mean(empty).size == sr.susie_get_posterior_sd(empty).size == 0
    np.testing.assert_array_equal(sr.coef(empty), [fit.intercept])
    for getter, field in [
        (sr.susie_get_posterior_mean, "mu"),
        (sr.susie_get_posterior_sd, "mu2"),
        (sr.susie_get_lfsr, "alpha"),
    ]:
        with pytest.raises(ValueError, match="alpha, mu and mu2 must have the same shape"):
            getter(replace(fit, **{field: np.zeros((1, 1))}))
    with pytest.raises(ValueError, match="slot_weights must have one entry per row"):
        sr.susie_get_pip(replace(fit, slot_weights=np.empty(0)))


@needs_fits
def test_getters_stop_on_a_v_entry_past_alphas_rows(locus):
    # susieR 2.0.0's which(V > prior_tol) ranges over V, so a V longer than alpha names a row past
    # its last and each getter stops at that subscript. A zero there is never read.
    fit = sr.susie(locus.X, locus.y, L=1, seed=3)
    longer = replace(fit, V=np.ones(2))
    with pytest.raises(ValueError, match="^subscript out of bounds$"):
        sr.susie_get_pip(longer)
    for getter in (sr.susie_get_posterior_mean, sr.susie_get_posterior_sd):
        with pytest.raises(ValueError, match="'colSums': subscript out of bounds$"):
            getter(longer)
    with pytest.raises(ValueError, match="^subscript out of bounds$"):
        sr.susie_get_posterior_samples(longer, 1, seed=1)
    padded = replace(fit, V=np.append(fit.V, 0.0))
    np.testing.assert_array_equal(sr.susie_get_pip(padded), sr.susie_get_pip(fit))


@needs_fits
def test_empty_credible_sets_and_out_of_range_null_column(locus):
    fit = sr.susie(locus.X, locus.y, L=1, seed=3)
    outside = replace(fit, V=np.zeros(1), null_index=fit.alpha.shape[1])
    np.testing.assert_array_equal(sr.susie_get_pip(outside), np.zeros(locus.X.shape[1]))
    a = np.empty((1, 0))
    empty = replace(outside, alpha=a, mu=a, mu2=a, V=np.ones(1))
    assert sr.susie_get_cs(empty, Xcorr=np.empty((0, 0))).cs is None
    assert sr.susie_get_pip(replace(empty, V=np.zeros(1))).size == 0


@needs_fits
@pytest.mark.parametrize("length", [2, 4, 6])
def test_getters_recycle_the_shorter_operand(length):
    fit = sr.susie_rss([4.0, 2.0, 0.5], np.eye(3), n=100, L=1, seed=3)
    fit = replace(fit, X_column_scale_factors=np.ones(1), V=np.ones(1), intercept=0.0)
    scale = np.arange(1, length + 1, dtype=float)
    scaled = replace(fit, X_column_scale_factors=scale)
    for getter in (sr.susie_get_posterior_mean, sr.susie_get_posterior_sd, sr.coef):
        start = int(getter is sr.coef)
        numerator = getter(fit)[start:]
        size = max(numerator.size, length)
        expected = np.resize(numerator, size) / np.resize(scale, size)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = getter(scaled)
        np.testing.assert_array_equal(result[start:], expected)
        if start:
            assert result[0] == fit.intercept
        assert [str(w.message) for w in caught] == (
            ["longer object length is not a multiple of shorter object length"]
            if size % min(numerator.size, length)
            else []
        )


def test_init_coef_reads_matrix_inputs_in_r_order():
    indices = np.array([[0, 1], [2, 3]])
    values = np.array([[3, 6], [2, 1]])
    init = sr.susie_init_coef(indices, values, 4.9)
    assert init.mu.shape == (4, 4)
    np.testing.assert_array_equal(init.mu[np.arange(4), [0, 2, 1, 3]], [3, 2, 6, 1])


@pytest.mark.parametrize(
    ("indices", "values", "p", "error", "coercion_warning"),
    [
        ([], [], np.inf, "Need at least one non-zero effect", False),
        ([0], [0.0], np.inf, "coef_value must be non-zero", False),
        ([0], [1.0, 2.0], np.nan, "same length", False),
        ([0], [1.0], np.nan, "missing value where TRUE/FALSE needed", False),
        ([0], [1.0], -np.inf, "exceeds the boundary of p", False),
        ([0], [1.0], np.inf, "invalid 'ncol' value", True),
        ([0], [1.0], 2**31, "invalid 'ncol' value", True),
    ],
)
def test_init_coef_checks_coefficients_before_matrix_dimensions(
    indices, values, p, error, coercion_warning
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=error) as stopped:
            sr.susie_init_coef(indices, values, p)
    assert stopped.value.r_stop
    assert [str(w.message) for w in caught] == (
        ["NAs introduced by coercion to integer range"] if coercion_warning else []
    )


def test_nonfinite_wrapper_counts_raise_value_error(locus):
    with pytest.raises(ValueError, match="L_init must be an integer"):
        sr.susie_auto(locus.X, locus.y, L_init=np.inf)


@needs_fits
def test_rss_lambda_preserves_named_scalar_z():
    options = {"R": np.eye(1), "n": 10, "lambda_": 0.1, "seed": 3}
    fit = sr.susie_rss_lambda(sr.Named(np.array(2.5), names=["v"]), **options)
    assert fit.variable_names == ("v",)
    assert_same_fit(fit, sr.susie_rss_lambda(sr.Named([2.5], names=["v"]), **options))


def test_masked_update_order_preserves_missing_columns():
    from pysusie._mrash import _update_order

    order = np.ma.array([1, 2], mask=[True, False])
    np.testing.assert_array_equal(_update_order(order), [np.nan, 3.0])


@needs_fits
def test_old_fit_and_computed_ld_pickles_resolve_types(locus, monkeypatch):
    fit = sr.susie(locus.X, locus.y, L=3)
    assert fit.sets is not None
    panel = sr.LD(locus.R)
    eigen = panel.eigen
    with monkeypatch.context() as old:
        for cls in (sr.SusieFit, sr.CredibleSets, sr.LD, sr.Eigen):
            old.setattr(cls, "__module__", "pysusie._fit")
        saved_fit, saved_panel = pickle.dumps(fit), pickle.dumps(panel)
    loaded_fit, loaded_panel = pickle.loads(saved_fit), pickle.loads(saved_panel)
    assert type(loaded_fit.sets) is sr.CredibleSets
    np.testing.assert_array_equal(loaded_fit.alpha, fit.alpha)
    assert loaded_panel.computed
    np.testing.assert_array_equal(loaded_panel.eigen.values, eigen.values)


@needs_fits
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_masked_fit_fields_ignore_hidden_storage(dtype):
    fit = sr.susie_rss([4.0, 2.0, 0.5], np.eye(3), n=100, L=1, seed=3)
    expected_pip = sr.susie_get_pip(replace(fit, V=[np.nan]))
    expected_coef = sr.coef(replace(fit, X_column_scale_factors=[np.nan, 1, 1]))
    for hidden in (0, 1, 2):
        masked = np.ma.array([hidden], dtype=dtype, mask=True)
        np.testing.assert_array_equal(sr.susie_get_pip(replace(fit, V=masked)), expected_pip)
        scale = np.ma.array([hidden, 5, 1, 5, 1], dtype=dtype, mask=[1, 0, 0, 0, 0])[::2]
        np.testing.assert_array_equal(
            sr.coef(replace(fit, X_column_scale_factors=scale)), expected_coef
        )


@pytest.mark.parametrize(
    ("fit", "options"),
    [
        (sr.susie_rss, {"R_mismatch": "eb"}),
        (sr.susie_rss_lambda, {"lambda_": 0.1}),
    ],
)
@needs_fits
def test_ld_order_checks_and_maf_do_not_warm_cache(fit, options):
    ids = ["a", "b", "c", "d"]
    ld = sr.LD(sr.Named(np.eye(4), rownames=ids, colnames=ids))
    z = sr.Named([2, 1, -0.5, 3], names=ids)
    args = dict(n=100, L=1, seed=1, init_only=True, check_variant_order=True, **options)
    with pytest.raises(ValueError, match="Different variant order at index 0"):
        fit(replace(z, names=ids[::-1]), ld, **args)
    assert not ld.computed
    fit(z, ld, maf=[0.1, 0.2, 0.3, 0.4], maf_thresh=0.15, **args)
    assert not ld.computed
    fit(z, ld, **args)
    assert ld.computed
