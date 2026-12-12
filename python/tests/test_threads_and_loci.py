"""Thread budgets, GIL detachment, and parallel fit_loci orchestration."""

from __future__ import annotations

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from conftest import (
    assert_same_fit,
    make_locus,
    needs_fits,
    needs_parity_harness,
)

import pysusie
from pysusie import SusieWarning, _core

# --- threads and loci ---------------------------------------------------------------------------


@needs_fits
def test_fit_errors_leave_a_process_pool_usable():
    z, R = [4.0, 0.1], np.eye(2)
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        with pytest.raises(ValueError, match="n must be greater than 1") as stop:
            pool.submit(pysusie.susie_rss, z, R, n=1).result()
        assert stop.value.r_stop is True
        with pytest.raises(ValueError, match="L must be at least 1") as invalid:
            pool.submit(pysusie.susie_rss, z, R, n=100, L=0).result()
        assert invalid.value.r_stop is False
        fit = pool.submit(pysusie.susie_rss, z, R, n=100, L=1, seed=1).result()
    assert_same_fit(fit, pysusie.susie_rss(z, R, n=100, L=1, seed=1))


@needs_parity_harness
def test_thread_budget_is_per_call():
    assert _core._max_threads(3) == 3
    assert _core._max_threads(1) == 1
    assert _core._max_threads() >= 1


@needs_fits
def test_thread_count_does_not_change_a_fit():
    big = make_locus(5, n=400, p=1200)
    one = pysusie.susie_rss(big.z, big.R, big.n, n_threads=1, seed=1)
    for n_threads in (2, 4, 16):
        assert_same_fit(one, pysusie.susie_rss(big.z, big.R, big.n, n_threads=n_threads, seed=1))
    assert_same_fit(
        pysusie.susie(big.X, big.y, n_threads=1, seed=1),
        pysusie.susie(big.X, big.y, n_threads=4, seed=1),
    )


@needs_fits
def test_fits_release_the_interpreter_lock():
    big = make_locus(6, n=300, p=1500)
    ticks = 0
    done = threading.Event()

    def tick():
        nonlocal ticks
        while not done.wait(0.001):
            ticks += 1

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        pysusie.susie_rss(big.z, big.R, big.n, seed=1)
    finally:
        done.set()
        ticker.join()
    assert ticks >= 3


@needs_fits
def test_fit_loci_matches_serial_fits_and_keeps_their_order():
    loci = [make_locus(seed, p=30 + 5 * seed) for seed in range(1, 6)]
    arguments = [{"z": one.z, "R": one.R, "n": one.n, "seed": 1} for one in loci]
    serial = [pysusie.susie_rss(**a) for a in arguments]
    for n_threads in (1, 4, 16):
        batch = pysusie.fit_loci(pysusie.susie_rss, arguments, n_threads=n_threads)
        assert len(batch) == len(serial)
        for one, other in zip(serial, batch, strict=True):
            assert_same_fit(one, other)
    individual = [{"X": one.X, "y": one.y, "seed": 1} for one in loci]
    for one, other in zip(
        [pysusie.susie(**a) for a in individual],
        pysusie.fit_loci(pysusie.susie, individual, n_threads=3),
        strict=True,
    ):
        assert_same_fit(one, other)
    assert pysusie.fit_loci(pysusie.susie, []) == []


@needs_fits
def test_fit_loci_takes_every_argument_of_susie_ss(locus):
    X = locus.X - locus.X.mean(axis=0)
    y = locus.y - locus.y.mean()
    arguments = {"XtX": X.T @ X, "Xty": X.T @ y, "yty": float(y @ y), "n": locus.n, "r_tol": 1e-8}
    (batched,) = pysusie.fit_loci(pysusie.susie_ss, [arguments], n_threads=1)
    assert_same_fit(batched, pysusie.susie_ss(**arguments))


@needs_fits
def test_fit_loci_preserves_the_public_api_during_array_conversion():
    arguments = {"z": [4.0, 2.0], "R": np.eye(2), "n": 100, "L": 1, "seed": 3}
    expected = pysusie.susie_rss(**arguments)

    class Reference:
        def __array__(self, dtype=None, copy=None):
            inner = pysusie.susie_rss(**arguments)
            assert isinstance(inner, pysusie.SusieFit)
            array = np.asarray(arguments["R"], dtype=dtype)
            return array.copy() if copy else array

    (actual,) = pysusie.fit_loci(pysusie.susie_rss, [{**arguments, "R": Reference()}], n_threads=1)
    assert_same_fit(expected, actual)


@needs_fits
def test_fit_loci_reports_messages_and_errors_in_locus_order(locus):
    good = {"X": locus.X, "y": locus.y, "seed": 1}
    slow = {**good, "max_iter": 2}
    bad = {**good, "tol": -1}
    with (
        pytest.warns(SusieWarning) as caught,
        pytest.raises(ValueError, match="tol must be a non-negative numeric scalar."),
    ):
        pysusie.fit_loci(pysusie.susie, [good, slow, bad, slow], n_threads=2)
    assert len(caught) == 2


def test_fit_loci_checks_its_arguments(locus):
    with pytest.raises(
        TypeError,
        match=(
            "fit must be susie, susie_ss, susie_rss, susie_rss_lambda, "
            "susie_ser, susie_auto or susie_trendfilter"
        ),
    ):
        pysusie.fit_loci(print, [{}])
    with pytest.raises(TypeError, match="n_threads is set for all loci together"):
        pysusie.fit_loci(pysusie.susie, [{"X": locus.X, "y": locus.y, "n_threads": 2}])
    with pytest.raises(TypeError, match="unexpected keyword argument 'Ll'"):
        pysusie.fit_loci(pysusie.susie, [{"X": locus.X, "y": locus.y, "Ll": 3}])
    fits = pysusie.fit_loci(
        pysusie.susie_rss_lambda,
        [{"z": locus.z, "R": locus.R, "n": locus.n, "lambda_": 0.1}],
        n_threads=1,
    )
    assert len(fits) == 1
    assert np.isfinite(fits[0].pip).all()


def test_fit_loci_shares_one_budget(monkeypatch, locus):
    shares = []

    def fake(x, y, y_is_column, options, control):
        shares.append(control[1])
        return {"status": "unsupported", "error": "stop here", "messages": []}

    monkeypatch.setattr(_core, "susie", fake)
    for budget, loci, share in ((8, 2, 4), (8, 3, 2), (4, 16, 1), (1, 5, 1)):
        shares.clear()
        with pytest.raises(NotImplementedError):
            pysusie.fit_loci(pysusie.susie, [{"X": locus.X, "y": locus.y}] * loci, n_threads=budget)
        assert shares == [share] * loci
