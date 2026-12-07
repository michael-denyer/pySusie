"""``mr_ash``, ``mr_ash_rss`` and their helpers against the committed oracle fixtures."""

from __future__ import annotations

import threading
import time
import warnings

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    flipped,
    make_locus,
    needs_armadillo,
    needs_fits,
    needs_linux_fixtures,
    needs_parity_harness,
    same_bits,
)

import susie_parity as parity
import susie_rs
from susie_rs import _core

M3 = FIXTURES / "m3"
CASES = sorted(
    f"{slice_}/{path.name}"
    for slice_ in ("mrash", "mrash-rss", "mrash-kernels")
    for path in (M3 / slice_).iterdir()
    if path.is_dir()
)


@needs_fits
@pytest.mark.parametrize("case", CASES)
@needs_linux_fixtures
def test_mrash_fixtures_match_the_oracle(case):
    """Every case at tier A, except the compiled kernels, which only the Rust lane calls."""
    if case.startswith("mrash-kernels/") and not case.startswith("mrash-kernels/order-"):
        with pytest.raises(parity.NotExposed, match="compiled code"):
            parity.run_case(M3 / case)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", susie_rs.SusieWarning)
        try:
            report = parity.run_case(M3 / case)
        except parity.NotExposed as error:
            if str(error).endswith("needs the fixture-only Armadillo stream controls"):
                pytest.skip(str(error))
            raise
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("mrash/default", "beta"),
        ("mrash/default", "varobj"),
        pytest.param("mrash/random", "pi", marks=needs_parity_harness),
        ("mrash/posterior", "phi"),
        ("mrash/predict", "value"),
        ("mrash-rss/default", "mu1"),
        ("mrash-rss/standardize", "w1"),
    ],
)
@needs_linux_fixtures
def test_mrash_fails_on_one_flipped_bit(case, field):
    report = flipped(M3 / case, field)
    assert not report["passed"]
    assert sum(f["mismatches"] for f in report["fields"]) == 1
    # predict() returns a bare vector, whose path is the output itself.
    path = "output" if field == "value" else f"output/{field}"
    assert [f["path"] for f in report["fields"]] == [path], report


def _xy():
    locus = make_locus(3, n=80, p=20)
    return locus.X, locus.y


@needs_fits
@needs_armadillo
@needs_parity_harness
def test_the_random_order_continues_one_stream_per_process():
    """As in R, each random-order fit takes the next permutations of one generator."""
    X, y = _xy()
    _core._arma_reset()
    first = susie_rs.mr_ash(X, y, update_order="random", max_iter=5, verbose=False)
    second = susie_rs.mr_ash(X, y, update_order="random", max_iter=5, verbose=False)
    _core._arma_reset()
    again = susie_rs.mr_ash(X, y, update_order="random", max_iter=5, verbose=False)
    assert same_bits(first.update_order, again.update_order)
    assert same_bits(first.beta, again.beta)
    assert not same_bits(first.update_order, second.update_order)
    p = X.shape[1]
    for sweep in first.update_order.reshape(-1, p):
        assert sorted(sweep.tolist()) == list(range(p))


@needs_parity_harness
def test_the_generator_lock_is_held_and_awaited_without_the_gil():
    """Other Python threads run while one call draws and another waits for the generator.

    The holder draws 2,000,000 values, about 0.1 s on an M-series Mac. The waiter calls
    ``_arma_reset`` 20 ms into that, while the holder still has the lock, and the ticker counts
    while the reset waits. A holder that kept the GIL returns before the reset is called, and a
    reset that waited with the GIL lets the ticker count nothing. The first two assertions check
    that the reset met the holder's lock, so a run that missed the contention cannot pass.
    """
    ticks = 0
    stop = threading.Event()
    holding = threading.Event()
    seen = {}

    def ticker():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    def holder():
        holding.set()
        _core._arma_random_order(2_000_000, 1)
        seen["holder returned"] = time.perf_counter()

    def waiter():
        holding.wait()
        time.sleep(0.02)
        before = ticks
        seen["reset called"] = time.perf_counter()
        _core._arma_reset()
        seen["reset took"] = time.perf_counter() - seen["reset called"]
        seen["ticks in reset"] = ticks - before

    ticking = threading.Thread(target=ticker)
    calls = [threading.Thread(target=f) for f in (holder, waiter)]
    ticking.start()
    try:
        for thread in calls:
            thread.start()
        for thread in calls:
            thread.join()
    finally:
        stop.set()
        ticking.join()
    assert seen["reset called"] < seen["holder returned"], seen
    assert seen["reset took"] > 0.02, seen
    assert seen["ticks in reset"] >= 5, seen


@needs_parity_harness
def test_a_random_order_longer_than_usize_counts_is_refused_before_a_draw():
    _core._arma_reset()
    with pytest.raises(ValueError, match=r"^p \* numiter is too large$"):
        _core._arma_random_order(2**32, 2**32)
    after_refusal = _core._arma_random_order(3, 1)
    _core._arma_reset()
    np.testing.assert_array_equal(after_refusal, _core._arma_random_order(3, 1))


@needs_fits
@needs_armadillo
def test_mr_ash_takes_columns_from_zero_and_holds_the_order_it_used():
    X, y = _xy()
    p = X.shape[1]
    fit = susie_rs.mr_ash(X, y, update_order=np.arange(p)[::-1], max_iter=3, verbose=False)
    assert fit.update_order.tolist() == list(range(p))[::-1] * 3
    default = susie_rs.mr_ash(X, y, max_iter=3, verbose=False)
    assert default.update_order.tolist() == list(range(p)) * 3
    assert default.coef()[0] == default.intercept
    assert same_bits(default.coef()[1:], default.beta)


@needs_fits
@needs_armadillo
def test_mr_ash_prints_susier_s_line_when_verbose(capsys):
    X, y = _xy()
    fit = susie_rs.mr_ash(X, y)
    line = capsys.readouterr().out.strip()
    assert line.startswith(f"Mr.ASH terminated at iteration {fit.iter}: max|beta|=")
    assert line.endswith(f"pi0={fit.pi[0]:.4f}")


@needs_fits
@needs_armadillo
def test_predict_follows_susier():
    X, y = _xy()
    fit = susie_rs.mr_ash(X, y, verbose=False)
    assert fit.predict() is None
    assert same_bits(fit.predict(type="coef"), fit.coef())
    one_row = fit.predict(X[2])
    assert same_bits(one_row, fit.predict(X[2:3]))
    with pytest.raises(ValueError, match="Do not supply newx"):
        fit.predict(X, type="coefficients")
    with pytest.raises(ValueError, match="'arg' should be one of"):
        fit.predict(X, type="link")
    post = susie_rs.get_full_posterior(fit)
    assert post.phi.shape == (X.shape[1], fit.pi.size)


@needs_fits
@needs_armadillo
def test_predict_vector_follows_r_matrix_multiplication():
    X, y = _xy()
    fit = susie_rs.mr_ash(X, y, verbose=False)
    # R's 2 %*% beta is the outer product: one prediction per variable, each exact.
    assert same_bits(susie_rs.predict(fit, [2]), fit.intercept + 2 * fit.beta)
    # [] is the regression case: as a 1 by 0 matrix it was conformable and returned nothing.
    for newx in ([], [1, 2]):
        with pytest.raises(ValueError, match="non-conformable arguments"):
            susie_rs.predict(fit, newx)


@needs_fits
@needs_armadillo
def test_mr_ash_stops_with_susier_s_messages():
    X, y = _xy()
    for kwargs, text in [
        ({"sa2": [0.0, -1.0]}, "all the mixture component variances must be non-negative."),
        ({"sa2": [0.1, 1.0]}, "the first mixture component variance sa2[1] must be 0."),
        ({"Z": np.ones((80, 1))}, "covariates are not currently fully implemented"),
        ({"method_q": "q"}, "'arg' should be one of"),
        ({"max_iter": 2.5}, "Expected single integer value"),
    ]:
        with pytest.raises(ValueError) as error:
            susie_rs.mr_ash(X, y, verbose=False, **kwargs)
        assert text in str(error.value)
        assert error.value.r_stop


@needs_fits
@needs_armadillo
def test_mr_ash_refuses_what_susier_fails_on():
    """oracle/probes/mrash-refusals.R records what susieR does with each of these."""
    X, y = _xy()
    for kwargs in [
        {"update_order": "cyclic"},
        {"update_order": [0, 1, 99]},
        {"max_iter": 0},
        {"pi": [0.5, 0.5]},
        {"sigma2": 0.0},
    ]:
        with pytest.raises(NotImplementedError):
            susie_rs.mr_ash(X, y, verbose=False, **kwargs)
    with pytest.raises(NotImplementedError):
        susie_rs.mr_ash(X, np.zeros_like(y), verbose=False)
    with pytest.raises(TypeError, match="convtol and epstol"):
        susie_rs.mr_ash(X, y, tol={"conv": 1e-3}, verbose=False)
    with pytest.raises(NotImplementedError):
        susie_rs.path_order(np.zeros((5, 3)))


@needs_fits
@needs_armadillo
def test_mr_ash_rss_leaves_w0_alone_and_refuses_a_thread_dependent_elbo():
    locus = make_locus(4, n=150, p=20)
    bhat = locus.z / np.sqrt(locus.n)
    shat = np.full(20, 1 / np.sqrt(locus.n))
    k = 12
    s0 = (2 ** (np.arange(k) / k) - 1) ** 2
    w0 = np.full(k, 1 / k)
    kept = w0.copy()
    fit = susie_rs.mr_ash_rss(bhat, shat, locus.R, 1.0, locus.n, s0, w0, max_iter=50)
    assert same_bits(w0, kept)
    assert same_bits(fit.beta, fit.mu1) and fit.sigma2 == fit.sigma2_e
    assert fit.w1.shape == (20, k)
    with pytest.raises(ValueError, match="Expected single integer value"):
        susie_rs.mr_ash_rss(bhat, shat, locus.R, 1.0, 150.5, s0, w0)
    big = (2 ** (np.arange(320) / 320) - 1) ** 2
    with pytest.raises(NotImplementedError, match="OpenMP thread count"):
        susie_rs.mr_ash_rss(bhat, shat, locus.R, 1.0, locus.n, big, np.full(320, 1 / 320))
    quiet = susie_rs.mr_ash_rss(
        bhat,
        shat,
        locus.R,
        1.0,
        locus.n,
        big,
        np.full(320, 1 / 320),
        compute_ELBO=False,
        max_iter=5,
    )
    assert quiet.ELBO == 0.0


@needs_fits
def test_the_orderings_count_from_zero():
    X, y = _xy()
    order = susie_rs.univar_order(X, y)
    assert sorted(order.tolist()) == list(range(X.shape[1]))
    assert susie_rs.absolute_order([0.5, np.nan, -2.0, 2.0]).tolist() == [2, 3, 0, 1]
    path = np.zeros((4, 3))
    path[2, 0] = 1.0
    path[[1, 2], 2] = 1.0
    assert susie_rs.path_order(path).tolist() == [1, 0, 2]
