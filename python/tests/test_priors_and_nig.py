"""NIG residual variance method, fixed mixture priors, and slot priors."""

from __future__ import annotations

import logging
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    flipped,
    lands_in,
    needs_fits,
    needs_linux_fixtures,
    same_bits,
)

import susie_parity as parity
import susie_rs
from susie_rs import SusieWarning

# --- the NIG residual method ---------------------------------------------------------------------

M3_NIG = sorted(path.name for path in (FIXTURES / "m3" / "nig").iterdir() if path.is_dir())


@needs_fits
@pytest.mark.parametrize("case", M3_NIG)
@needs_linux_fixtures
def test_nig_fixtures_match_the_oracle(case):
    report = parity.run_case(FIXTURES / "m3" / "nig" / case)
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [("small-l1", "rv"), ("ss-sim-n345", "yy_residual"), ("sim-n100-refine", "alpha")],
)
@needs_linux_fixtures
def test_nig_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m3" / "nig" / case, field)
    assert not report["passed"]
    assert f"output/{field}" in [f["path"] for f in report["fields"]]


@needs_fits
def test_nig_fit_reports_the_residual_variance_of_each_effect(locus):
    plain = susie_rs.susie(locus.X, locus.y, L=3)
    assert plain.rv is None and plain.yy_residual is None
    fit = susie_rs.susie(locus.X, locus.y, L=3, estimate_residual_method="NIG")
    assert fit.rv.shape == (3,) and (fit.rv > 0).all()
    assert fit.yy_residual is None
    assert fit.convergence_reason is not None  # L > 1 converges on the PIPs
    one = susie_rs.susie(locus.X, locus.y, L=1, estimate_residual_method="NIG")
    assert one.convergence_reason is None and one.rv.shape == (1,)
    rss = susie_rs.susie_rss(locus.z, locus.R, locus.n, L=2, estimate_residual_method="NIG")
    assert rss.rv.shape == (2,) and rss.yy_residual > 0


@needs_fits
def test_nig_stops_where_susier_stops(locus):
    with pytest.raises(ValueError, match="requires alpha0 > 0 and beta0 > 0"):
        susie_rs.susie(locus.X, locus.y, estimate_residual_method="NIG", alpha0=0.0)
    with pytest.raises(ValueError, match="requires a valid sample size"):
        susie_rs.susie_rss(locus.z, locus.R, None, estimate_residual_method="NIG")
    with pytest.raises(ValueError, match='supports estimate_residual_method = "MLE" only'):
        susie_rs.susie_rss_lambda(
            locus.z, locus.R, locus.n, lambda_=0.1, estimate_residual_method="NIG"
        )


class _Unreadable:
    def tolist(self):
        raise RuntimeError("cannot be read")


@needs_fits
def test_susie_rss_lambda_tests_mle_as_r_identical_does(locus):
    # susieR tests identical(estimate_residual_method, "MLE"), which holds for c("MLE") and
    # not for matrix("MLE") (oracle/probes/core-stops.R, C13 and C17).
    fit = susie_rs.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_=0.1)
    for method in (np.array(["MLE"]), np.array("MLE"), ["MLE"]):
        other = susie_rs.susie_rss_lambda(
            locus.z, locus.R, locus.n, lambda_=0.1, estimate_residual_method=method
        )
        assert same_bits(other.pip, fit.pip)
    for method in (np.array([["MLE"]]), _Unreadable()):
        with pytest.raises(ValueError, match='supports estimate_residual_method = "MLE" only'):
            susie_rs.susie_rss_lambda(
                locus.z, locus.R, locus.n, lambda_=0.1, estimate_residual_method=method
            )


# --- the fixed mixture prior ---------------------------------------------------------------------

M3_MIXTURE = sorted(path.name for path in (FIXTURES / "m3" / "mixture").iterdir() if path.is_dir())


@needs_fits
@pytest.mark.parametrize("case", M3_MIXTURE)
@needs_linux_fixtures
def test_mixture_fixtures_match_the_oracle(case):
    try:
        report = parity.run_case(FIXTURES / "m3" / "mixture" / case)
    except parity.NotExposed:
        assert case.startswith("sim-init-only"), case  # init_only is not exposed
        return
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("sim-weights", "lbf_grid"),
        ("rss-sim", "mu"),
        ("lambda-sim", "V"),
        ("zscore-matrix-y-sim", "z"),
    ],
)
@needs_linux_fixtures
def test_mixture_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m3" / "mixture" / case, field)
    assert not report["passed"]
    assert lands_in(report, f"output/{field}"), report


@needs_fits
def test_mixture_fit_reports_its_grid_of_log_bayes_factors(locus):
    plain = susie_rs.susie(locus.X, locus.y, L=3)
    assert plain.lbf_grid is None
    grid = np.var(locus.y, ddof=1) * np.array([0.01, 0.05, 0.2])
    fit = susie_rs.susie(locus.X, locus.y, L=3, prior_variance_grid=grid)
    p = locus.X.shape[1]
    assert len(fit.lbf_grid) == 3 and all(g.shape == (p, 3) for g in fit.lbf_grid)
    assert not fit.lbf_grid[0].flags.writeable
    np.testing.assert_allclose(fit.V, np.full(3, grid.mean()), rtol=1e-15)
    weights = [0.5, 0.3, 0.2]
    weighted = susie_rs.susie(
        locus.X, locus.y, L=3, prior_variance_grid=grid, mixture_weights=weights
    )
    np.testing.assert_allclose(weighted.V, np.full(3, grid @ weights), rtol=1e-15)
    assert not np.array_equal(weighted.alpha, fit.alpha)
    # The locus's R and z are not the sufficient statistics of one data set, so susie_ss keeps
    # its residual variance fixed.
    for function, data, scale, extra in (
        (
            susie_rs.susie_ss,
            (locus.R, locus.z, 100.0, locus.n),
            [0.1, 1.0],
            {"estimate_residual_variance": False},
        ),
        (susie_rs.susie_rss, (locus.z, locus.R, locus.n), [0.01, 0.2], {}),
        (susie_rs.susie_rss_lambda, (locus.z, locus.R, locus.n), [1.0, 50.0], {"lambda_": 0.1}),
    ):
        other = function(*data, L=2, prior_variance_grid=scale, **extra)
        assert len(other.lbf_grid) == 2 and other.lbf_grid[0].shape == (p, 2)
        np.testing.assert_allclose(other.V, np.full(2, np.mean(scale)), rtol=1e-15)


@needs_fits
def test_mixture_overrides_the_prior_method_as_susier_does(locus):
    grid = [0.05, 0.5]
    fit = susie_rs.susie(locus.X, locus.y, L=2, prior_variance_grid=grid)
    for options in (
        {"estimate_prior_method": "EM"},
        {"estimate_prior_method": "not a method"},
        {"estimate_prior_variance": False},
        {"scaled_prior_variance": 0.9},
    ):
        other = susie_rs.susie(locus.X, locus.y, L=2, prior_variance_grid=grid, **options)
        assert np.array_equal(other.alpha, fit.alpha), options
    # Without a grid the weights are not read, and the method is.
    plain = susie_rs.susie(locus.X, locus.y, L=2)
    ignored = susie_rs.susie(locus.X, locus.y, L=2, mixture_weights=[2.0, -1.0])
    assert np.array_equal(ignored.alpha, plain.alpha) and ignored.lbf_grid is None
    with pytest.raises(ValueError, match="'arg' should be one of"):
        susie_rs.susie(locus.X, locus.y, L=2, estimate_prior_method="not a method")


@needs_fits
@pytest.mark.parametrize(
    ("grid", "weights", "condition"),
    [
        ([0.1, 0.2], [1.0], r"length\(mixture_weights\) == K"),
        ([0.0, 0.2], None, r"all\(prior_variance_grid > 0\)"),
        ([0.1, float("nan")], None, r"all\(prior_variance_grid > 0\)"),
        ([0.1, 0.2], [-0.5, 1.5], r"all\(mixture_weights >= 0\)"),
        ([0.1, 0.2], [0.5, 0.4], r"abs\(sum\(mixture_weights\) - 1\) < 1e-08"),
        ([], None, r"abs\(sum\(mixture_weights\) - 1\) < 1e-08"),
    ],
)
def test_mixture_stops_where_susier_stops(locus, grid, weights, condition):
    with pytest.raises(ValueError, match=condition + " is not TRUE") as raised:
        susie_rs.susie(locus.X, locus.y, prior_variance_grid=grid, mixture_weights=weights)
    assert raised.value.r_stop


@needs_fits
def test_z_scores_of_a_matrix_y_are_a_matrix(locus):
    vector = susie_rs.susie(locus.X, locus.y, L=2, compute_univariate_zscore=True)
    column = susie_rs.susie(locus.X, locus.y.reshape(-1, 1), L=2, compute_univariate_zscore=True)
    p = locus.X.shape[1]
    assert vector.z.shape == (p,) and column.z.shape == (p, 1)
    assert np.array_equal(column.z[:, 0], vector.z)


# --- slot priors ----------------------------------------------------------------------------------

M3_SLOT = sorted(
    f"{slice_}/{path.name}"
    for slice_ in ("slot", "slot-sumstats")
    for path in (FIXTURES / "m3" / slice_).iterdir()
    if path.is_dir()
)


@needs_fits
@pytest.mark.parametrize("case", M3_SLOT)
@needs_linux_fixtures
def test_slot_fixtures_match_the_oracle(case):
    try:
        report = parity.run_case(FIXTURES / "m3" / case)
    except parity.NotExposed:
        # init_only, and coef, predict, the PIP and the posterior mean and sd, are not exposed.
        not_exposed = ("sim-init-only", "get-coef", "get-predict", "get-pip", "get-posterior")
        assert case.removeprefix("slot/").startswith(not_exposed), case
        return
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("slot/sim-bb", "slot_weights"),
        ("slot/sim-po-batch-nu", "a_g"),
        ("slot-sumstats/rss-sim-po", "C_hat"),
        ("slot-sumstats/lambda-sim", "c_hat"),
        ("slot-sumstats/ss-sim", "elbo"),
    ],
)
@needs_linux_fixtures
def test_slot_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m3" / case, field)
    assert not report["passed"]
    assert lands_in(report, f"output/{field}"), report


def test_slot_prior_objects_hold_susier_defaults():
    bb = susie_rs.slot_prior_betabinom()
    assert (bb.family, bb.a_beta, bb.b_beta, bb.ab_was_default) == ("betabinom", 1.0, 2.0, True)
    assert (bb.update_schedule, bb.c_hat_init, bb.skip_threshold_multiplier) == (
        "sequential",
        None,
        0.0,
    )
    # One shape given is not the default, which a fit reports with a hint.
    one = susie_rs.slot_prior_betabinom(b_beta=6)
    assert (one.a_beta, one.b_beta, one.ab_was_default) == (1.0, 6.0, False)
    po = susie_rs.slot_prior_poisson(3, update_schedule="b")
    assert (po.family, po.C, po.nu, po.nu_was_default) == ("poisson", 3.0, 8.0, True)
    assert po.update_schedule == "batch"
    assert susie_rs.slot_prior_poisson(3, update_schedule=None).update_schedule == "sequential"
    given = susie_rs.slot_prior_poisson(
        np.float64(0.5), nu=8, c_hat_init=np.array([0.2, 0.8]), skip_threshold_multiplier=0.25
    )
    assert (given.nu, given.nu_was_default) == (8.0, False)
    assert (given.c_hat_init, given.skip_threshold_multiplier) == ((0.2, 0.8), 0.25)
    with pytest.raises(AttributeError):
        given.C = 1.0


def test_slot_prior_numeric_matrices_are_checked_by_element_count():
    one_element = np.array([[2.0]])
    beta = susie_rs.slot_prior_betabinom(a_beta=one_element, b_beta=[[3]])
    assert (beta.a_beta, beta.b_beta) == (2.0, 3.0)
    poisson = susie_rs.slot_prior_poisson(one_element, nu=[[3]])
    assert (poisson.C, poisson.nu) == (2.0, 3.0)

    with pytest.raises(ValueError, match=r"length\(a_beta\) == 1 is not TRUE"):
        susie_rs.slot_prior_betabinom(np.zeros((1, 2)))
    with pytest.raises(ValueError, match=r"is.numeric\(C\) is not TRUE"):
        susie_rs.slot_prior_poisson(one_element.astype(object))
    with pytest.raises(ValueError, match="nu > 0 is not TRUE"):
        susie_rs.slot_prior_poisson(1, nu=np.ma.array(one_element, mask=True))
    with pytest.raises(ValueError, match="a_beta > 0 is not TRUE"):
        susie_rs.slot_prior_betabinom(0, b_beta=[[1], [2, 3]])


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: susie_rs.slot_prior_betabinom(a_beta=0), "a_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(a_beta=float("nan")), "a_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(a_beta=-1, b_beta=-1), "a_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(b_beta=0), "b_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(a_beta="1"), r"is.numeric\(a_beta\) is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(a_beta=True), r"is.numeric\(a_beta\) is not TRUE"),
        (
            lambda: susie_rs.slot_prior_betabinom(a_beta=[1, 2]),
            r"length\(a_beta\) == 1 is not TRUE",
        ),
        (lambda: susie_rs.slot_prior_poisson(0), "C > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson("2"), r"is.numeric\(C\) is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson(None), r"is.numeric\(C\) is not TRUE"),
        # R checks each argument in full before the next.
        (lambda: susie_rs.slot_prior_betabinom(0, "x"), r"a_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_betabinom(0, c_hat_init="x"), r"a_beta > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson(0, nu=[1, 2]), r"C > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson([1, 2]), r"length\(C\) == 1 is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson(2, nu=0), "nu > 0 is not TRUE"),
        (lambda: susie_rs.slot_prior_poisson(2, nu=[1, 2]), r"length\(nu\) == 1 is not TRUE"),
        (
            lambda: susie_rs.slot_prior_poisson(2, update_schedule="bogus"),
            "'arg' should be one of",
        ),
        # R matches the schedule before it checks C.
        (
            lambda: susie_rs.slot_prior_poisson(0, update_schedule="bogus"),
            "'arg' should be one of",
        ),
        # R never reads c_hat_init or skip_threshold_multiplier before its last check.
        (lambda: susie_rs.slot_prior_betabinom(1, -1, c_hat_init="x"), "b_beta > 0 is not TRUE"),
        (
            lambda: susie_rs.slot_prior_betabinom(1, -1, skip_threshold_multiplier="x"),
            "b_beta > 0 is not TRUE",
        ),
        (lambda: susie_rs.slot_prior_poisson(2, nu=-1, c_hat_init="x"), "nu > 0 is not TRUE"),
        (
            lambda: susie_rs.slot_prior_poisson(2, nu=-1, skip_threshold_multiplier="x"),
            "nu > 0 is not TRUE",
        ),
    ],
)
def test_slot_prior_constructors_stop_where_susier_stops(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_slot_prior_constructors_store_what_only_the_fit_reads():
    # susieR's constructors store c_hat_init and skip_threshold_multiplier without reading them.
    bb = susie_rs.slot_prior_betabinom(c_hat_init="xy", skip_threshold_multiplier="0.5")
    assert (bb.c_hat_init, bb.skip_threshold_multiplier) == (("xy",), "0.5")
    po = susie_rs.slot_prior_poisson(2, c_hat_init=["x", "y"], skip_threshold_multiplier=None)
    assert (po.c_hat_init, po.skip_threshold_multiplier) == (("x", "y"), None)
    numbers = susie_rs.slot_prior_betabinom(
        c_hat_init=[True, 0], skip_threshold_multiplier=np.float32(0.25)
    )
    assert (numbers.c_hat_init, numbers.skip_threshold_multiplier) == ((1.0, 0.0), 0.25)
    # So are values that are no R vector of numbers, logicals or strings, a ragged list among them.
    odd = susie_rs.slot_prior_betabinom(c_hat_init=[{"a": 1}], skip_threshold_multiplier=1j)
    assert (odd.c_hat_init, odd.skip_threshold_multiplier) == (({"a": 1},), 1j)
    assert susie_rs.slot_prior_poisson(2, c_hat_init=[[1], [2, 3]]).c_hat_init == ([1], [2, 3])
    # R has no Fraction or Decimal, so each is kept as the double float() gives.
    exact = susie_rs.slot_prior_betabinom(
        c_hat_init=[Fraction(1, 3), None], skip_threshold_multiplier=Decimal("0.1")
    )
    assert (exact.c_hat_init, exact.skip_threshold_multiplier) == ((1 / 3, None), 0.1)


def _slot_fit(locus, L, prior):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        return susie_rs.susie(locus.X, locus.y, L=L, slot_prior=prior)


# susieR reads c_hat_init only when its length is L, and its `skip_threshold_multiplier > 0`
# compares a string with "0" as a string, so each of these fits as the plain prior does.
@needs_fits
@pytest.mark.parametrize(
    ("make", "plain", "L"),
    [
        (lambda: susie_rs.slot_prior_betabinom(c_hat_init="x"), susie_rs.slot_prior_betabinom, 2),
        (lambda: susie_rs.slot_prior_betabinom(c_hat_init="xy"), susie_rs.slot_prior_betabinom, 2),
        (
            lambda: susie_rs.slot_prior_poisson(2, c_hat_init=["x", "y"]),
            lambda: susie_rs.slot_prior_poisson(2),
            3,
        ),
        (
            lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier="0"),
            susie_rs.slot_prior_betabinom,
            3,
        ),
        (
            lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier="-1"),
            susie_rs.slot_prior_betabinom,
            3,
        ),
        (
            lambda: susie_rs.slot_prior_poisson(2, skip_threshold_multiplier=""),
            lambda: susie_rs.slot_prior_poisson(2),
            3,
        ),
        (
            lambda: susie_rs.slot_prior_betabinom(c_hat_init=[1j, 0.5j]),
            susie_rs.slot_prior_betabinom,
            3,
        ),
        (
            lambda: susie_rs.slot_prior_poisson(2, c_hat_init=[{"a": 1}]),
            lambda: susie_rs.slot_prior_poisson(2),
            3,
        ),
        (
            lambda: susie_rs.slot_prior_betabinom(c_hat_init=[[0.5], [0.5, 0.5]]),
            susie_rs.slot_prior_betabinom,
            3,
        ),
    ],
)
def test_slot_prior_arguments_susier_passes_over_leave_the_fit_alone(locus, make, plain, L):
    fit, expected = _slot_fit(locus, L, make()), _slot_fit(locus, L, plain())
    for field in ("alpha", "pip", "slot_weights", "elbo"):
        assert same_bits(getattr(fit, field), getattr(expected, field)), field


# Where susieR's fit fails on the value by accident, the fit refuses it.
@needs_fits
@pytest.mark.parametrize(
    ("make", "L", "named"),
    [
        (lambda: susie_rs.slot_prior_betabinom(c_hat_init=["x", "y"]), 2, "c_hat_init"),
        (lambda: susie_rs.slot_prior_poisson(2, c_hat_init=["0.5"] * 3), 3, "c_hat_init"),
        (lambda: susie_rs.slot_prior_betabinom(c_hat_init=[1j, 0.5j]), 2, "c_hat_init"),
        (lambda: susie_rs.slot_prior_poisson(2, c_hat_init=[[0.5], [0.5, 0.5]]), 2, "c_hat_init"),
        (lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier="0.5"), 3, "skip"),
        (lambda: susie_rs.slot_prior_poisson(2, skip_threshold_multiplier="x"), 3, "skip"),
        (lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier=None), 3, "skip"),
        (lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier=[0.5, 0.5]), 3, "skip"),
        # susieR's collation puts "@" before "0" and fits, which the port does not follow.
        (lambda: susie_rs.slot_prior_betabinom(skip_threshold_multiplier="@"), 3, "skip"),
    ],
)
def test_slot_prior_arguments_susier_fails_on_are_refused(locus, make, L, named):
    with pytest.raises(NotImplementedError, match=named):
        _slot_fit(locus, L, make())


@needs_fits
def test_slot_prior_fit_reads_fractions_and_decimals_as_doubles(locus):
    exact = susie_rs.slot_prior_betabinom(
        c_hat_init=[Fraction(1, 2)] * 3, skip_threshold_multiplier=Decimal("0.5")
    )
    floats = susie_rs.slot_prior_betabinom(c_hat_init=[0.5] * 3, skip_threshold_multiplier=0.5)
    fit, expected = _slot_fit(locus, 3, exact), _slot_fit(locus, 3, floats)
    for field in ("alpha", "pip", "slot_weights", "elbo"):
        assert same_bits(getattr(fit, field), getattr(expected, field)), field


@needs_fits
def test_slot_prior_fit_reports_its_slot_weights(locus):
    plain = susie_rs.susie(locus.X, locus.y, L=4)
    assert plain.slot_weights is None and plain.c_hat is None and plain.C_hat is None
    assert (plain.a_beta, plain.b_beta, plain.a_g, plain.b_g) == (None, None, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        fit = susie_rs.susie(locus.X, locus.y, L=4, slot_prior=susie_rs.slot_prior_betabinom())
        assert fit.slot_weights.shape == (4,) and fit.c_hat is fit.slot_weights
        assert not fit.slot_weights.flags.writeable
        assert ((fit.slot_weights > 0) & (fit.slot_weights < 1)).all()
        assert fit.C_hat == pytest.approx(fit.slot_weights.sum(), rel=1e-12)
        assert (fit.a_beta, fit.b_beta, fit.a_g, fit.b_g) == (1.0, 2.0, None, None)
        assert not np.array_equal(fit.pip, plain.pip)
        poisson = susie_rs.slot_prior_poisson(3)
        # The locus's R and z are not the sufficient statistics of one data set, so susie_ss
        # keeps its residual variance fixed.
        for function, data, extra in (
            (susie_rs.susie, (locus.X, locus.y), {}),
            (
                susie_rs.susie_ss,
                (locus.R, locus.z, 100.0, locus.n),
                {"estimate_residual_variance": False},
            ),
            (susie_rs.susie_rss, (locus.z, locus.R, locus.n), {}),
            (susie_rs.susie_rss_lambda, (locus.z, locus.R, locus.n), {"lambda_": 0.1}),
        ):
            other = function(*data, L=3, slot_prior=poisson, **extra)
            assert other.slot_weights.shape == (3,), function.__name__
            assert (other.a_beta, other.b_beta) == (None, None)
            assert other.b_g == 8 / 3 + 1
            assert other.a_g == pytest.approx(8 + other.C_hat, rel=1e-12)


@needs_fits
def test_slot_prior_logs_its_default_and_forces_pip_convergence(locus, caplog):
    with caplog.at_level(logging.INFO, logger="susie_rs"), warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        susie_rs.susie(locus.X, locus.y, L=4, slot_prior=susie_rs.slot_prior_betabinom())
        default = "using default Beta(a=1, b=2), roughly expecting ~1 of 4 slots to be active"
        assert default in caplog.text
        assert "Switching to PIP-based convergence: slot activity model" in caplog.text
        caplog.clear()
        given = susie_rs.slot_prior_betabinom(1, 1)
        susie_rs.susie(locus.X, locus.y, L=4, slot_prior=given, convergence_method="pip")
        assert "slot" not in caplog.text
        caplog.clear()
        susie_rs.susie(locus.X, locus.y, L=4, slot_prior=susie_rs.slot_prior_poisson(2.675))
        assert "With C = 2.675 this implies sd(mu) = 0.95" in caplog.text
        assert "ranges roughly from 0.8 to 4.6 around the prior mean" in caplog.text


def test_slot_prior_must_come_from_a_constructor(locus):
    for bad in ({}, "betabinom", 1.0):
        with pytest.raises(ValueError, match="slot_prior must be created by") as raised:
            susie_rs.susie(locus.X, locus.y, slot_prior=bad)
        assert f"Got class: {type(bad).__name__}" in str(raised.value)


@needs_fits
def test_slot_prior_start_of_another_length_is_not_read(locus):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        plain = susie_rs.susie(locus.X, locus.y, L=4, slot_prior=susie_rs.slot_prior_betabinom())
        # Out of range, but of a length the fit does not read, as in susieR.
        other = susie_rs.slot_prior_betabinom(1, 2, c_hat_init=[2.0, -1.0])
        fit = susie_rs.susie(locus.X, locus.y, L=4, slot_prior=other)
    assert np.array_equal(fit.alpha, plain.alpha)
    assert np.array_equal(fit.slot_weights, plain.slot_weights)
