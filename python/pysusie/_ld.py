"""Shared LD eigendecomposition cache (:class:`LD`) and RSS diagnostics: ``estimate_s_rss`` and
``kriging_rss``."""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import MemberDescriptorType
from typing import Any

import numpy as np

from . import _core
from ._marshal import _diagnostic, _error, _matrix, _seed, _vector
from ._types import Eigen, Kriging


def _partial_row_names(R: Any) -> list[str] | None:
    """Keep mixed DataFrame labels for order checks only. Numeric indices are unnamed."""
    if isinstance(R, LD):
        return R._partial_rows
    if not callable(getattr(R, "to_numpy", None)):
        return None
    index = getattr(R, "index", None)
    if index is None or not any(isinstance(label, str) for label in index):
        return None
    return [label if isinstance(label, str) else "" for label in index]


class LD:
    """An LD matrix that computes its eigendecomposition once, on first use.

    susieR keeps a decomposition as ``attr(R, "eigen")`` so that ``estimate_s_rss``,
    ``kriging_rss`` and ``susie_rss`` with ``R_mismatch`` decompose ``R`` once between them.
    Pass one ``LD`` to those functions, and to :func:`susie_rss_lambda`, for the same effect.
    Reusing the decomposition gives the same bits as computing it again.

    A float64 or float32 array is kept and not copied, so do not change it after making the
    ``LD``: the stored decomposition would no longer belong to it.

    Args:
        R: A p by p symmetric matrix; only its lower triangle is decomposed, as in R.
        eigen: A decomposition computed elsewhere, as susieR takes one a caller attached.
            ``estimate_s_rss``, ``kriging_rss`` and ``susie_rss`` with ``R_mismatch`` use it as
            it is, so a decomposition that is not R's ``eigen()`` of this matrix changes their
            results. ``susie_rss_lambda`` always decomposes ``R`` itself, as susieR does.

    Raises:
        ValueError: ``eigen`` does not hold p values and a p by p matrix of vectors.
    """

    _partial_rows: list[str] | None = None  # Also covers pickles written before order checks.

    def __init__(self, R: Any, eigen: Eigen | None = None) -> None:
        self._matrix = _matrix("R", R)
        if self._matrix[1] is None:
            self._partial_rows = _partial_row_names(R)
        self._supplied = eigen is not None
        if eigen is not None:
            p = self._matrix[0].shape[0]
            shapes = (np.shape(eigen.values), np.shape(eigen.vectors))
            if self._matrix[0].shape != (p, p) or shapes != ((p,), (p, p)):
                raise ValueError(
                    "eigen must hold p values and a p by p matrix of vectors for a p by p R"
                )
            eigen = Eigen(
                _vector("eigen values", eigen.values)[0], _matrix("eigen vectors", eigen.vectors)[0]
            )
        self._eigen = eigen
        self._eigen_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        attrs = self.__dict__.copy()
        del attrs["_eigen_lock"]
        # Slot descriptors carry their actual (possibly mangled) names on Python 3.10 too.
        slots = {
            name: getattr(self, name)
            for cls in type(self).__mro__
            for name, descriptor in vars(cls).items()
            if isinstance(descriptor, MemberDescriptorType) and hasattr(self, name)
        }
        return (attrs, slots) if slots else attrs

    def __setstate__(
        self, state: dict[str, Any] | tuple[dict[str, Any] | None, dict[str, Any]]
    ) -> None:
        attrs, slots = state if isinstance(state, tuple) else (state, {})
        self.__dict__.update(attrs or {})
        for name, value in slots.items():
            setattr(self, name, value)
        self._eigen_lock = threading.Lock()

    @property
    def R(self) -> np.ndarray:
        """The matrix."""
        return self._matrix[0]

    @property
    def computed(self) -> bool:
        """Whether the decomposition exists yet."""
        return self._eigen is not None

    @property
    def eigen(self) -> Eigen:
        """The decomposition, computed on first access."""
        if self._eigen is None:
            with self._eigen_lock:
                if self._eigen is None:
                    array = self._matrix[0]
                    if array.dtype != np.float64 or not array.flags.f_contiguous:
                        array = np.asfortranarray(array, dtype=np.float64)
                    outcome = _core.eigen_symmetric((array, None, None, None))
                    if outcome["status"] != "ok":
                        raise _error(outcome)
                    self._eigen = Eigen(outcome["values"], outcome["vectors"])
        return self._eigen


def _ld(
    R: Any,
    *,
    decompose: bool,
    supplied: bool = True,
    read: Callable[[str, Any], Any] | None = None,
) -> tuple[Any, Any]:
    """``R`` as the core takes it, and the decomposition of an ``LD`` when the call reads one.

    With ``decompose``, the call reads a decomposition, and an ``LD`` computes its own now, which
    is where the functions that need one share it. Without it nothing is passed. ``supplied``
    is False for a function that never reads a decomposition the caller attached. ``read``
    converts an ``R`` that is not an ``LD``, ``_matrix`` by default.
    """
    if not isinstance(R, LD):
        return (None if R is None else (read or _matrix)("R", R)), None
    if not decompose or (R._supplied and not supplied):
        return R._matrix, None
    try:
        eigen = R.eigen
    except ValueError:
        # R cannot be decomposed. The core checks its inputs in susieR's order and reports it.
        return R._matrix, None
    return R._matrix, (eigen.values, (eigen.vectors, None, None, None))


def _sample_size(n: Any) -> float | None:
    return None if n is None else float(n)


def estimate_s_rss(
    z: Any, R: Any, n: float | None = None, r_tol: float = 1e-8, method: str = "null-mle"
) -> float:
    """Estimate how inconsistent z-scores are with an LD matrix, as susieR's ``estimate_s_rss``.

    A larger value means a stronger inconsistency. ``"null-mle"`` is the maximum-likelihood
    ``s`` under ``z ~ N(0, (1 - s) R + s I)``, ``"null-partialmle"`` the mean squared projection
    of ``z`` on the null space of ``R``, which may exceed 1, and ``"null-pseudomle"`` the
    maximum of the pseudolikelihood.

    Args:
        z: p z-scores. A missing value is read as 0.
        R: A p by p correlation matrix, or an :class:`LD`.
        n: The sample size, used to adjust the z-scores. Optional, and recommended.
        r_tol: Eigenvalues below this are taken as 0.
        method: The estimator.

    Raises:
        ValueError: susieR would stop, with susieR's message.
    """
    matrix, eigen = _ld(R, decompose=True)
    outcome = _core.estimate_s_rss(
        _vector("z", z), matrix, eigen, _sample_size(n), float(r_tol), str(method)
    )
    return _diagnostic(outcome)["value"]


def kriging_rss(
    z: Any,
    R: Any,
    n: float | None = None,
    r_tol: float = 1e-8,
    s: float | None = None,
    *,
    seed: int | None = None,
) -> Kriging:
    """Compare each z-score with its distribution given the others, as susieR's ``kriging_rss``.

    A variable whose sign-flipped z-score is far more likely than the observed one may have
    its alleles swapped between the summary statistics and the LD reference;
    :attr:`Kriging.outliers` lists them by susieR's rule.

    ``logLR`` depends on mixture weights that susieR fits with mixsqp on a truncated SVD, which
    irlba starts from random numbers, so susieR's own values move with the seed. This function
    draws that start as susieR does: with the same ``seed``, every column, ``logLR`` included,
    matches susieR with mixsqp 0.3-54 and irlba 2.3.7 bit for bit.

    Args:
        z: p z-scores. A missing value is read as 0.
        R: A p by p correlation matrix, or an :class:`LD`.
        n: The sample size, used to adjust the z-scores. Optional, and recommended.
        r_tol: Eigenvalues below this are taken as 0.
        s: The result of :func:`estimate_s_rss`. None estimates it by ``"null-mle"``.
        seed: R's ``set.seed()`` value, which sets the random start of mixsqp's truncated SVD.
            None draws a seed from the operating system.

    Raises:
        ValueError: susieR would stop, with susieR's message.
        NotImplementedError: irlba takes a branch the port does not cover. Each needs a NaN or
            Inf in mixsqp's likelihood matrix, or a random start vector with a norm below 3e-13.
    """
    r_seed = _seed(seed)
    matrix, eigen = _ld(R, decompose=True)
    vector = _vector("z", z)
    outcome = _diagnostic(
        _core.kriging_rss(
            vector,
            matrix,
            eigen,
            _sample_size(n),
            float(r_tol),
            None if s is None else float(s),
            r_seed,
        )
    )
    table = outcome["conditional_dist"]
    names = outcome["names"]
    return Kriging(
        z=table["z"],
        condmean=table["condmean"],
        condvar=table["condvar"],
        z_std_diff=table["z_std_diff"],
        logLR=table["logLR"],
        names=None if names is None else tuple(names),
    )
