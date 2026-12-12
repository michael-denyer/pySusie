"""Property-based fuzzing of the Python/PyO3 FFI boundary.

Exercises memory layouts (C-order, F-order, non-contiguous strided, negative-stride, read-only),
sparse CSC/CSR inputs, degenerate values (NaN, Inf, subnormals, huge magnitudes), and mismatched
dimensions to ensure the extension never panics (`SusieInternalError`) or mutates caller arrays
and produces bit-identical fits across equivalent memory layouts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pytest
from conftest import assert_same_fit, needs_fits
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import pysusie
from pysusie import SusieInternalError, SusieWarning

FUZZ_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)

_FINITE_FLOATS = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
_EDGE_FLOATS = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from([0.0, -0.0, 1e-308, -1e-308, 1e150, -1e150, np.nan, np.inf, -np.inf]),
)


@dataclass
class _SimpleSparse:
    format: str
    shape: tuple[int, int]
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray


def _to_csc(x: np.ndarray) -> _SimpleSparse:
    n, p = x.shape
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for j in range(p):
        for i in range(n):
            v = float(x[i, j])
            if v != 0.0:
                indices.append(i)
                data.append(v)
        indptr.append(len(indices))
    return _SimpleSparse(
        format="csc",
        shape=(n, p),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int32),
        data=np.asarray(data, dtype=np.float64),
    )


def _to_csr(x: np.ndarray) -> _SimpleSparse:
    n, p = x.shape
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for i in range(n):
        for j in range(p):
            v = float(x[i, j])
            if v != 0.0:
                indices.append(j)
                data.append(v)
        indptr.append(len(indices))
    return _SimpleSparse(
        format="csr",
        shape=(n, p),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int32),
        data=np.asarray(data, dtype=np.float64),
    )


@st.composite
def _dense_problem(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, int]:
    n = draw(st.integers(min_value=4, max_value=14))
    p = draw(st.integers(min_value=2, max_value=8))
    x_vals = draw(st.lists(_FINITE_FLOATS, min_size=n * p, max_size=n * p))
    y_vals = draw(st.lists(_FINITE_FLOATS, min_size=n, max_size=n))
    L = draw(st.integers(min_value=1, max_value=min(4, p)))
    X = np.asarray(x_vals, dtype=np.float64).reshape((n, p))
    y = np.asarray(y_vals, dtype=np.float64)
    return X, y, L


@needs_fits
@FUZZ_SETTINGS
@given(_dense_problem())
def test_susie_layout_and_readonly_invariance(problem: tuple[np.ndarray, np.ndarray, int]) -> None:
    X, y, L = problem
    x_f = np.asfortranarray(X)
    x_c = np.ascontiguousarray(X)
    # Non-contiguous positive stride view
    padded = np.zeros((X.shape[0] * 2, X.shape[1] * 2), dtype=np.float64)
    padded[::2, ::2] = X
    x_strided = padded[::2, ::2]
    # Reverse the copy so the values match X while both strides stay negative.
    x_rev = X[::-1, ::-1].copy()[::-1, ::-1]
    assert all(stride < 0 for stride in x_rev.strides)
    # Read-only copy to guarantee caller buffers are never mutated
    x_ro = x_f.copy(order="F")
    y_ro = y.copy()
    x_ro.flags.writeable = False
    y_ro.flags.writeable = False
    x_bytes = x_ro.tobytes()
    y_bytes = y_ro.tobytes()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        try:
            ref = pysusie.susie(x_f, y, L=L, max_iter=5, seed=1)
        except (ValueError, TypeError, NotImplementedError):
            return

        for variant in (x_c, x_strided, x_rev, x_ro):
            got = pysusie.susie(variant, y_ro, L=L, max_iter=5, seed=1)
            assert_same_fit(ref, got)

        csc_fit = pysusie.susie(_to_csc(X), y_ro, L=L, max_iter=5, seed=1)
        csr_fit = pysusie.susie(_to_csr(X), y_ro, L=L, max_iter=5, seed=1)
        assert_same_fit(csc_fit, csr_fit)

    assert x_ro.tobytes() == x_bytes
    assert y_ro.tobytes() == y_bytes


@needs_fits
@FUZZ_SETTINGS
@given(
    n=st.integers(min_value=0, max_value=8),
    p=st.integers(min_value=0, max_value=6),
    data=st.data(),
)
def test_susie_adversarial_values_never_panic(n: int, p: int, data: st.DataObject) -> None:
    x_vals = data.draw(st.lists(_EDGE_FLOATS, min_size=n * p, max_size=n * p))
    y_len = data.draw(st.integers(min_value=0, max_value=8))
    y_vals = data.draw(st.lists(_EDGE_FLOATS, min_size=y_len, max_size=y_len))
    L = data.draw(st.integers(min_value=-2, max_value=5))
    X = np.asarray(x_vals, dtype=np.float64).reshape((n, p))
    y = np.asarray(y_vals, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        try:
            fit = pysusie.susie(X, y, L=L, max_iter=3, seed=1)
        except SusieInternalError:
            pytest.fail("Rust panic crossed the PyO3 boundary")
        except (ValueError, TypeError, NotImplementedError):
            return

    assert fit.pip.shape == (p,)
    finite_pip = fit.pip[np.isfinite(fit.pip)]
    assert np.all((finite_pip >= -1e-12) & (finite_pip <= 1.0 + 1e-12))


@needs_fits
@FUZZ_SETTINGS
@given(
    p=st.integers(min_value=0, max_value=6),
    data=st.data(),
)
def test_susie_rss_adversarial_inputs_never_panic(p: int, data: st.DataObject) -> None:
    z_vals = data.draw(st.lists(_EDGE_FLOATS, min_size=p, max_size=p))
    r_vals = data.draw(st.lists(_EDGE_FLOATS, min_size=p * p, max_size=p * p))
    n = data.draw(st.one_of(st.none(), st.integers(min_value=-5, max_value=100)))
    z = np.asarray(z_vals, dtype=np.float64)
    R = np.asarray(r_vals, dtype=np.float64).reshape((p, p))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SusieWarning)
        try:
            fit = pysusie.susie_rss(z=z, R=R, n=n, L=2, max_iter=3, seed=1)
        except SusieInternalError:
            pytest.fail("Rust panic crossed the PyO3 boundary")
        except (ValueError, TypeError, NotImplementedError):
            return

    assert fit.pip.shape == (p,)


@needs_fits
@FUZZ_SETTINGS
@given(
    shape=st.one_of(
        st.just(()),
        st.tuples(st.integers(0, 5)),
        st.tuples(st.integers(0, 4), st.integers(0, 4), st.integers(1, 3)),
    ),
)
def test_wrong_rank_arrays_refused_cleanly(shape: tuple[int, ...]) -> None:
    X = np.zeros(shape, dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        pysusie.susie(X, y, L=1, max_iter=2)
    with pytest.raises((ValueError, TypeError)):
        pysusie.univariate_regression(X, y)
