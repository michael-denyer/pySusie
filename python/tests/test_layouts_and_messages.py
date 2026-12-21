"""Array layouts, dtypes, warnings/messages, R error propagation, and platform/panic boundaries."""

from __future__ import annotations

import logging
import re
import threading
import warnings

import numpy as np
import pytest
from conftest import (
    assert_same_fit,
    needs_fits,
    needs_parity_harness,
)

import pysusie
from pysusie import SusieWarning, _core, _fit

# --- layouts and dtypes -------------------------------------------------------------------------


@needs_fits
def test_x_layouts_and_dtypes_give_the_same_bits(locus):
    base = pysusie.susie(locus.X, locus.y, seed=1)
    assert _fit.last_handled() == {"X": "borrowed"}

    c_ordered = np.ascontiguousarray(locus.X)
    assert_same_fit(base, pysusie.susie(c_ordered, locus.y, seed=1))
    assert _fit.last_handled() == {"X": "copied"}

    wide = np.zeros((locus.X.shape[0], 2 * locus.X.shape[1]), order="F")
    wide[:, ::2] = locus.X
    strided = wide[:, ::2]
    assert not strided.flags.f_contiguous and not strided.flags.c_contiguous
    assert_same_fit(base, pysusie.susie(strided, locus.y, seed=1))
    assert _fit.last_handled() == {"X": "copied"}

    read_only = locus.X.copy(order="F")
    read_only.flags.writeable = False
    assert_same_fit(base, pysusie.susie(read_only, locus.y, seed=1))
    assert _fit.last_handled() == {"X": "borrowed"}

    column_y = locus.y.reshape(-1, 1)
    assert_same_fit(base, pysusie.susie(locus.X, column_y, seed=1))
    negative_stride_y = locus.y[::-1].copy()[::-1]
    assert negative_stride_y.strides[0] < 0
    assert_same_fit(base, pysusie.susie(locus.X, negative_stride_y, seed=1))
    assert_same_fit(base, pysusie.susie(locus.X, locus.y.tolist(), seed=1))


@needs_fits
def test_float32_and_integer_x_are_widened_exactly(locus):
    x32 = locus.X.astype(np.float32)
    widened = pysusie.susie(x32.astype(np.float64, order="F"), locus.y, seed=1)
    assert_same_fit(widened, pysusie.susie(x32, locus.y, seed=1))
    assert _fit.last_handled() == {"X": "copied"}

    counts = np.random.default_rng(3).integers(0, 3, size=locus.X.shape)
    as_double = pysusie.susie(counts.astype(np.float64, order="F"), locus.y, seed=1)
    assert_same_fit(as_double, pysusie.susie(counts, locus.y, seed=1))
    assert_same_fit(as_double, pysusie.susie(counts.astype(">f8"), locus.y, seed=1))


@needs_fits
def test_misaligned_arrays_are_copied(locus):
    n, p = locus.X.shape
    buffer = bytearray(n * p * 8 + 1)
    misaligned = np.frombuffer(buffer, dtype=np.float64, count=n * p, offset=1)
    misaligned = misaligned.reshape((n, p), order="F")
    misaligned[...] = locus.X
    assert not misaligned.flags.aligned
    assert_same_fit(
        pysusie.susie(locus.X, locus.y, seed=1), pysusie.susie(misaligned, locus.y, seed=1)
    )


@needs_fits
def test_c_ordered_symmetric_r_is_read_without_a_copy(locus):
    """A row-major symmetric matrix is its own column-major transpose."""
    base = pysusie.susie_rss(locus.z, locus.R, locus.n, seed=1)
    assert _fit.last_handled() == {"R": "borrowed"}

    c_ordered = np.ascontiguousarray(locus.R)
    assert c_ordered.flags.c_contiguous and not c_ordered.flags.f_contiguous
    assert_same_fit(base, pysusie.susie_rss(locus.z, c_ordered, locus.n, seed=1))
    assert _fit.last_handled() == {"R": "transposed"}

    as_float32 = locus.R.astype(np.float32)
    widened = np.asfortranarray(as_float32.astype(np.float64))
    assert_same_fit(
        pysusie.susie_rss(locus.z, widened, locus.n, seed=1),
        pysusie.susie_rss(locus.z, as_float32, locus.n, seed=1),
    )
    assert _fit.last_handled() == {"R": "copied"}


@needs_fits
def test_c_ordered_asymmetric_matrix_is_copied_not_transposed(locus):
    """A matrix that differs from its transpose keeps its own orientation, and its warning."""
    asymmetric = locus.R.copy(order="F")
    asymmetric[2, 5] = np.nextafter(asymmetric[2, 5], 1.0)
    runs = []
    for layout in (np.asfortranarray, np.ascontiguousarray):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = pysusie.susie_rss(locus.z, layout(asymmetric), locus.n, seed=1)
        runs.append((fit, [str(w.message) for w in caught], _fit.last_handled()))
    (f_fit, f_warnings, f_handled), (c_fit, c_warnings, c_handled) = runs
    assert f_handled == {"R": "borrowed"} and c_handled == {"R": "copied"}
    assert_same_fit(f_fit, c_fit)
    assert f_warnings == c_warnings


@needs_fits
def test_xtx_layouts_give_the_same_bits(locus):
    xc = locus.X - locus.X.mean(axis=0)
    xtx = np.asfortranarray(xc.T @ xc)
    xtx = np.asfortranarray((xtx + xtx.T) / 2)
    yc = locus.y - locus.y.mean()
    xty, yty = xc.T @ yc, float(yc @ yc)
    base = pysusie.susie_ss(xtx, xty, yty, locus.n, seed=1)
    assert _fit.last_handled() == {"XtX": "borrowed"}
    assert base.XtXr is not None and base.Xr is None and base.fitted is None
    assert_same_fit(base, pysusie.susie_ss(np.ascontiguousarray(xtx), xty, yty, locus.n, seed=1))
    assert _fit.last_handled() == {"XtX": "transposed"}
    assert_same_fit(base, pysusie.susie_ss(xtx, xty.reshape(-1, 1), yty, locus.n, seed=1))


@needs_fits
@pytest.mark.parametrize("order", ["F", "C"])
def test_read_only_memory_mapped_r_is_borrowed(locus, tmp_path, order):
    base = pysusie.susie_rss(locus.z, locus.R, locus.n, seed=1)
    path = tmp_path / "R.npy"
    np.save(path, np.asarray(locus.R, order=order))
    mapped = np.load(path, mmap_mode="r")
    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
    assert_same_fit(base, pysusie.susie_rss(locus.z, mapped, locus.n, seed=1))
    assert _fit.last_handled() == {"R": "borrowed" if order == "F" else "transposed"}


def test_long_double_is_refused():
    if np.dtype(np.longdouble).itemsize == 8:
        pytest.skip("long double is float64 on this platform")
    with pytest.raises(TypeError, match="X must hold real numbers"):
        pysusie.susie(np.zeros((4, 3), dtype=np.longdouble), np.zeros(4))


@needs_fits
@pytest.mark.parametrize(
    "X",
    [np.zeros((4, 3), dtype=complex), np.array([["a", "b"]] * 4), np.zeros(4)],
    ids=["complex", "strings", "vector"],
)
def test_x_that_is_not_a_double_matrix_stops_as_susier_does(X):
    with pytest.raises(ValueError, match="Input X must be a double-precision matrix") as error:
        pysusie.susie(X, np.zeros(4))
    assert error.value.r_stop


def test_wrong_dimensions_are_refused():
    with pytest.raises(ValueError, match="z must be a 1-D array"):
        pysusie.susie_rss(np.zeros((2, 2)), np.eye(2))


# --- messages -----------------------------------------------------------------------------------


@needs_fits
def test_warnings_are_susie_warnings_with_susier_text(locus):
    with pytest.warns(SusieWarning) as caught:
        fit = pysusie.susie(locus.X, locus.y, max_iter=2, seed=1)
    assert not fit.converged
    assert [str(w.message) for w in caught] == [
        "WARNING: IBSS algorithm did not converge in 2 iterations!\n",
        "IBSS algorithm did not converge in 2 iterations!",
    ]
    assert caught[0].filename == __file__


@needs_fits
def test_hints_go_to_the_logger_and_never_raise(locus, caplog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level(logging.INFO, logger="pysusie"):
            pysusie.susie_rss(locus.z, locus.R, seed=1)
    hints = [r.getMessage() for r in caplog.records if r.name == "pysusie"]
    assert len(hints) == 2 and all(h.startswith("HINT: ") for h in hints)
    assert hints[0].startswith("HINT: Setting max_iter = 50 for the SuSiE RSS model")


@needs_fits
def test_a_warning_can_be_made_an_error(locus):
    with warnings.catch_warnings():
        warnings.simplefilter("error", SusieWarning)
        with pytest.raises(SusieWarning, match="did not converge"):
            pysusie.susie(locus.X, locus.y, max_iter=2, seed=1)


# --- errors -------------------------------------------------------------------------------------


@needs_fits
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"scaled_prior_variance": -1}, "Scaled prior variance should be positive number."),
        ({"tol": -1}, "tol must be a non-negative numeric scalar."),
        ({"residual_variance_upperbound": 0}, "residual_variance_upperbound must be positive."),
        ({"estimate_prior_method": "bogus"}, "'arg' should be one of “optim”, “EM”, “simple”"),
        ({"estimate_residual_method": "x"}, "'arg' should be one of “MoM”, “MLE”, “NIG”"),
        ({"convergence_method": "x"}, "'arg' should be one of “elbo”, “pip”"),
        ({"L": -1}, "invalid 'times' argument"),
    ],
)
def test_r_errors_are_value_errors_with_susier_text(locus, options, message):
    with pytest.raises(ValueError) as raised:
        pysusie.susie(locus.X, locus.y, seed=1, **options)
    assert str(raised.value) == message


@needs_fits
@pytest.mark.filterwarnings("ignore::pysusie.SusieWarning")
def test_match_arg_runs_in_r_order(locus):
    with pytest.raises(ValueError, match="“MoM”"):
        pysusie.susie(
            locus.X, locus.y, estimate_prior_method="bogus", estimate_residual_method="bogus"
        )
    assert pysusie.susie(locus.X, locus.y, estimate_prior_method="E", seed=1).niter > 0


@needs_fits
def test_rss_errors_come_after_their_hints(locus, caplog):
    bhat = locus.z.copy()
    bhat[0] = np.nan
    with (
        caplog.at_level(logging.INFO, logger="pysusie"),
        pytest.raises(ValueError, match="bhat, shat cannot have missing values."),
    ):
        pysusie.susie_rss(bhat=bhat, shat=np.ones_like(bhat), R=locus.R, n=locus.n)
    assert any("Setting max_iter = 50" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match="Please provide either R or X, but not both."):
        pysusie.susie_rss(locus.z, locus.R, locus.n, X=locus.X)


def test_argument_types_are_checked_before_the_fit(locus):
    with pytest.raises(TypeError, match="standardize must be True or False"):
        pysusie.susie(locus.X, locus.y, standardize="yes")
    with pytest.raises(TypeError, match="check_null_threshold must be a number, not None"):
        pysusie.susie(locus.X, locus.y, check_null_threshold=None)
    with pytest.raises(TypeError, match="^na_rm must be True or False, not None$"):
        pysusie.susie(locus.X, locus.y, na_rm=None)
    with pytest.raises(TypeError, match="control must come from susie_rss_control"):
        pysusie.susie_rss(locus.z, locus.R, control={"r_tol": 1.0})
    with pytest.raises(TypeError, match="seed must be an integer or None"):
        pysusie.susie(locus.X, locus.y, seed=1.5)
    with pytest.raises(ValueError, match="seed must fit in a 32-bit integer"):
        pysusie.susie(locus.X, locus.y, seed=2**31)
    for bad in (0, -2):
        with pytest.raises(ValueError, match="n_threads must be a positive integer"):
            pysusie.susie(locus.X, locus.y, n_threads=bad)
    with pytest.raises(TypeError, match="n_threads must be a positive integer"):
        pysusie.susie(locus.X, locus.y, n_threads=2.0)


LATER = [
    (
        pysusie.susie_ss,
        {"unmappable_effects": "inf", "estimate_residual_method": "NIG"},
        "NIG",
    ),
    (
        pysusie.susie_rss,
        {"unmappable_effects": "inf", "estimate_residual_method": "NIG"},
        "NIG",
    ),
    (pysusie.susie, {"estimate_residual_method": "NIG", "null_weight": 0.1}, "null_weight"),
    (pysusie.susie_trendfilter, {"estimate_residual_method": "NIG"}, "susie_trendfilter"),
    (
        pysusie.susie,
        {"prior_variance_grid": [0.1, 0.2], "estimate_residual_method": "NIG"},
        "prior_variance_grid with estimate_residual_method",
    ),
    (pysusie.susie, {"prior_variance_grid": [0.1, 0.2], "null_weight": 0.1}, "no variance"),
    (pysusie.susie_ss, {"prior_variance_grid": [0.1, 0.2], "null_weight": 0.1}, "no variance"),
    (pysusie.susie_rss, {"prior_variance_grid": [0.1, 0.2], "null_weight": 0.1}, "no variance"),
    (
        pysusie.susie_rss_lambda,
        {"lambda_": 0.1, "prior_variance_grid": [1.0, 10.0], "null_weight": 0.1},
        "no variance",
    ),
    (pysusie.susie_trendfilter, {"prior_variance_grid": [0.1, 1.0]}, "no variance"),
    (pysusie.susie, {"prior_variance_grid": [1.0, float("inf")]}, "not finite"),
    (
        pysusie.susie,
        {"prior_variance_grid": [1.0, float("inf")], "unmappable_effects": "inf"},
        "not finite",
    ),
    (
        pysusie.susie,
        {"L": 2, "slot_prior": pysusie.slot_prior_betabinom(c_hat_init=[2.0, -1.0])},
        "c_hat_init",
    ),
    (
        pysusie.susie,
        {"L": 2, "slot_prior": pysusie.slot_prior_betabinom(c_hat_init=[0.5, float("nan")])},
        "c_hat_init",
    ),
    (
        pysusie.susie_rss,
        {"slot_prior": pysusie.slot_prior_poisson(2, skip_threshold_multiplier=float("nan"))},
        "skip_threshold_multiplier",
    ),
    (
        pysusie.susie_ss,
        {"slot_prior": pysusie.slot_prior_betabinom(a_beta=float("inf"))},
        "not finite",
    ),
    (
        pysusie.susie,
        {"slot_prior": pysusie.slot_prior_betabinom(b_beta=float("inf"))},
        "a_beta or b_beta that is not finite",
    ),
    (
        pysusie.susie,
        {"slot_prior": pysusie.slot_prior_poisson(2, nu=float("inf"))},
        "nu that is not finite",
    ),
    (pysusie.susie_trendfilter, {"unmappable_effects": "ash"}, "susie_trendfilter"),
    (pysusie.susie, {"null_weight": 0.1, "unmappable_effects": "ash"}, "no variance"),
]


@pytest.mark.parametrize(
    ("function", "options", "named"), LATER, ids=[f"{f.__name__}-{n}" for f, _, n in LATER]
)
def test_options_that_land_later_raise_not_implemented(locus, function, options, named):
    data = {
        pysusie.susie: (locus.X, locus.y),
        pysusie.susie_ss: (locus.R, locus.z, 100.0, locus.n),
        pysusie.susie_rss: (locus.z, locus.R, locus.n),
        pysusie.susie_rss_lambda: (locus.z, locus.R, locus.n),
        pysusie.susie_trendfilter: (locus.y,),
    }[function]
    if _core.ARMADILLO_REFUSAL and options.get("unmappable_effects") == "ash":
        named = re.escape(_core.ARMADILLO_REFUSAL)
    with pytest.raises(NotImplementedError, match=named):
        function(*data, **options)


@pytest.mark.skipif(_core.TIER_A_PLATFORM, reason="this platform has fits")
def test_other_platforms_raise_not_implemented(locus):
    with pytest.raises(NotImplementedError, match="x86_64 Linux"):
        pysusie.susie(locus.X, locus.y)


@needs_parity_harness
def test_a_panic_becomes_an_error_and_never_reaches_python():
    outcome = _core._panic_probe()
    assert outcome["status"] == "panic" and outcome["error"] == "probe panic"
    with pytest.raises(pysusie.SusieInternalError, match="probe panic") as raised:
        _fit._finish(outcome)
    assert isinstance(raised.value, RuntimeError)
    # The probe ran under a budget of 2. This thread is back to what a fresh thread sees.
    fresh = []
    thread = threading.Thread(target=lambda: fresh.append(_core._max_threads()))
    thread.start()
    thread.join()
    assert _core._max_threads() == fresh[0]
    assert _core._max_threads(fresh[0] + 3) == fresh[0] + 3
