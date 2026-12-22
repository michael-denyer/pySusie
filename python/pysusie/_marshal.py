"""Canonical boundary marshalling between Python/NumPy/pandas objects and ``pysusie._core``.

Nothing here computes: arrays are borrowed in place when already Fortran-ordered float64, or
copied once otherwise.
"""

from __future__ import annotations

import secrets
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from ._types import Named, RssControl, SlotPrior, SusieFit, SusieInternalError
from ._warnings import emit

if TYPE_CHECKING:
    from ._core import Control, Outcome

_O = TypeVar("_O", bound="Outcome")

# Type alias for the 4-tuple every dense matrix crosses _core as:
# (array_or_non_numeric_descriptor, rownames, colnames, storage).
MatPayload = tuple[Any, list[str] | None, list[str] | None, str]

# The options whose names susieR leaves out of everything it returns, by
# the names lines of oracle/probes/results/numeric-arguments.txt. It keeps them on null_weight,
# scaled_prior_variance, prior_variance and coverage, and the probe tried no other option.
_NAMES_DROPPED = frozenset(
    {
        "n",
        "residual_variance",
        "residual_variance_upperbound",
        "residual_variance_lowerbound",
        "R_finite",
        "prior_tol",
        "tol",
        "greedy_lbf_cutoff",
        "min_abs_corr",
        "median_abs_corr",
        "n_purity",
        "cs_extension_corr",
        "mixture_reference_p",
        "qc_eigen_tol_rel",
        "qc_eigen_tol_abs",
        "artifact_threshold",
        "sensitivity_threshold",
        "r_tol",
        "maf",
        "prior_variance_grid",
        "mixture_weights",
    }
)

_local = threading.local()
_raw_sink: ContextVar[tuple[dict[str, Any], bool] | None] = ContextVar(
    "pysusie_raw_sink", default=None
)


@contextmanager
def _raw(*, trace: bool = True) -> Generator[dict[str, Any], None, None]:
    """Ask the fits in this context for what R holds and a ``SusieFit`` does not.

    The dictionary receives ``ser_trace``, the state after every single-effect update
    (empty when ``trace=False``),
    ``seed_after``, the generator's state after the fit, ``r_fields``, the names and kinds of
    R's object in R's order, and for a fit to a list of panels ``single_panel_fits``, the
    ``r_fields`` of each panel's fit. ``susie_parity`` compares them with the oracle.
    """
    sink: dict[str, Any] = {}
    token = _raw_sink.set((sink, trace))
    try:
        yield sink
    finally:
        _raw_sink.reset(token)


def last_handled() -> dict[str, str]:
    """How this thread's last fit read each matrix: ``borrowed``, ``transposed`` or ``copied``."""
    return dict(getattr(_local, "handled", {}))


def _real(name: str, values: Any, *, masked_fill: float = np.nan) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "fiub" or array.dtype.itemsize > 8:
        raise TypeError(f"{name} must hold real numbers of at most 64 bits, got {array.dtype}")
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        array = array.astype(np.float64)
        array[np.ma.getmaskarray(values)] = masked_fill
    return array


def _masked_f64(values: Any) -> np.ndarray:
    """Convert visible entries to float64 and represent masked entries as NaN."""
    array = np.asarray(values)
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        if array.dtype.kind not in "fiub":
            array = array.astype(object)
        array = np.where(np.ma.getmaskarray(values), np.nan, array)
    return np.asarray(array, dtype=np.float64)


def _frozen(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _labels(index: Any) -> tuple[str, ...] | None:
    """The labels of a pandas index when every one is a string, as R names are."""
    if index is None:
        return None
    labels = tuple(index)
    return labels if labels and all(isinstance(label, str) for label in labels) else None


def _unwrap(value: Any) -> tuple[Any, Any, Any, Any]:
    """Split an argument into its values, vector names, row names and column names."""
    if isinstance(value, Named):
        return value.values, value.names, value.rownames, value.colnames
    to_numpy = getattr(value, "to_numpy", None)
    if callable(to_numpy) and hasattr(value, "index"):
        rows = _labels(value.index)
        return to_numpy(), rows, rows, _labels(getattr(value, "columns", None))
    return value, None, None, None


def _names(names: Any) -> list[str] | None:
    return None if names is None else [str(name) for name in names]


def _aligned(array: np.ndarray) -> np.ndarray:
    # A misaligned buffer cannot be borrowed as doubles, so it is copied.
    return array if array.flags.aligned else np.require(array, requirements=["ALIGNED"])


def _storage(values: Any) -> str:
    """The storage mode R would give an array: ``is.numeric()`` holds for integer and double."""
    kind = np.asarray(values).dtype.kind
    return {"b": "logical", "i": "integer", "u": "integer", "f": "double"}.get(kind, "other")


def _non_numeric(
    nrow: int = 0,
    ncol: int = 0,
    symmetric: bool = True,
    rows: list[str] | None = None,
    cols: list[str] | None = None,
    storage: str = "other",
) -> MatPayload:
    """Metadata descriptor for a non-numeric (or non-2-D) matrix: no dummy NumPy buffer."""
    return (nrow, ncol, symmetric), rows, cols, storage


def _matrix(
    name: str,
    value: Any,
    *,
    policy: str = "strict",
    masked_fill: float = np.nan,
) -> MatPayload:
    """A matrix argument as the core takes it, under one explicit non-numeric policy:

    - ``"strict"``: reject sparse, non-real, or non-2-D values immediately.
    - ``"typed"``: ``X`` of ``susie`` / ``XtX`` of ``susie_ss`` (non-2-D or non-numeric values
      cross as an empty non-numeric descriptor so ``susie-core`` stops where susieR does).
    - ``"panel"``: ``X`` or panel lists of ``susie_rss`` (like ``"typed"``, plus sparse panels
      cross as non-numeric).
    - ``"computed"``: ``R`` / ``X`` where susieR computes before checking storage (sparse and
      non-2-D raise ``NotImplementedError``; string matrices carry shape and symmetry only).
    """
    from ._sparse import is_sparse

    values, _, rows, cols = _unwrap(value)
    if is_sparse(values):
        if policy == "panel":
            return _non_numeric()
        raise NotImplementedError(
            f"a sparse {name} is not supported here; only susie() and susie_auto() take a sparse "
            f"X. Pass {name}.toarray()"
        )
    storage = _storage(values)
    if policy in ("typed", "panel"):
        if np.ndim(values) != 2:
            return _non_numeric()
        if storage not in ("double", "integer"):
            return _non_numeric(storage=storage)
    elif policy == "computed":
        if np.ndim(values) != 2:
            raise NotImplementedError(
                f"an {name} that is not 2-D (susieR fails on it by accident) is not supported"
            )
        if storage == "other":
            array = np.asarray(values)
            nrow, ncol = array.shape
            sym = nrow != ncol or nrow <= 1 or bool(np.array_equal(array, array.T))
            return _non_numeric(nrow, ncol, sym, _names(rows), _names(cols), "other")
    # The storage of the values as given: a masked logical matrix is still logical to R.
    array = _real(name, values, masked_fill=masked_fill)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got {array.ndim} dimension(s)")
    if array.dtype not in (np.float64, np.float32) or not array.dtype.isnative:
        array = array.astype(np.float64, order="F")
    return _aligned(array), _names(rows), _names(cols), storage


class _SusieValueError(ValueError):
    """ValueError carrying whether the message came from an R ``stop()``."""

    r_stop: bool

    # Pickle reconstructs exceptions from .args (just the text) before restoring r_stop.
    def __init__(self, text: str, *, r_stop: bool = False) -> None:
        super().__init__(text)
        self.r_stop = r_stop


def _r_stop(text: str) -> ValueError:
    """susieR's stop with ``text``, raised before the core runs."""
    return _SusieValueError(text, r_stop=True)


def _one_correlation(X: Any, Xcorr: Any) -> tuple[str, MatPayload] | None:
    """The ``X`` or ``Xcorr`` of a credible-set getter, converted and named for the core.

    susieR stops on a call that gives both before it reads either, so the stop comes before
    any conversion.
    """
    if X is not None and Xcorr is not None:
        raise _r_stop("Only one of X or Xcorr should be specified")
    if X is not None:
        return "X", _matrix("X", X)
    if Xcorr is not None:
        return "Xcorr", _matrix("Xcorr", Xcorr)
    return None


def _newx(newx: Any) -> tuple[MatPayload, bool]:
    """``newx`` of ``predict`` as the core takes it, and whether it was a vector.

    R multiplies a vector as one row, so a 1-D ``newx`` becomes a one-row matrix.
    """
    values = _unwrap(newx)[0]
    is_vector = np.ndim(values) == 1
    return _matrix("newx", _real("newx", values).reshape(1, -1) if is_vector else newx), is_vector


def _x(value: Any, *, policy: str = "typed") -> tuple[str, tuple[Any, ...]]:
    """``X`` of ``susie`` and ``susie_auto``: explicitly tagged dense or sparse payload."""
    from ._sparse import is_sparse, sparse_arg

    values, _, rows, cols = _unwrap(value)
    if is_sparse(values):
        return "sparse", sparse_arg("X", values, _names(rows), _names(cols))
    return "dense", _matrix("X", value, policy=policy)


def _outcome(name: str, value: Any) -> tuple[Any, bool]:
    """A response as R sees it: a 1-D vector or a 2-D matrix."""
    is_matrix = np.ndim(_unwrap(value)[0]) == 2
    return (_matrix(name, value) if is_matrix else _vector(name, value)), is_matrix


def _vector(name: str, value: Any) -> tuple[np.ndarray, list[str] | None]:
    """A vector argument as the core takes it: contiguous float64."""
    values, names, _, _ = _unwrap(value)
    array = _real(name, values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got {array.ndim} dimension(s)")
    return _aligned(np.ascontiguousarray(array, dtype=np.float64)), _names(names)


def _optional_vector(name: str, value: Any) -> tuple[np.ndarray, list[str] | None] | None:
    return None if value is None else _vector(name, value)


def _summary_stat(name: str, value: Any) -> tuple[tuple[np.ndarray, Any], str] | None:
    """``z``, ``bhat`` or ``shat`` as the core takes it, with the storage mode R would give it.
    Strings are NaN to the core, which stops on them where susieR does."""
    if value is None:
        return None
    values, names, _, _ = _unwrap(value)
    storage = _storage(values)
    # R reads one value as a vector of one.
    values = np.atleast_1d(values)
    if storage == "other":
        values = np.full(np.shape(values), np.nan)
    return _vector(name, Named(values, names=names)), storage


def _doubles(name: str, value: Any) -> list[float]:
    """A 1-D vector argument as a list of doubles."""
    array = np.atleast_1d(_real(name, value))
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got {array.ndim} dimensions")
    return array.astype(np.float64).tolist()


def _optional_doubles(name: str, value: Any) -> list[float] | None:
    return None if value is None else _doubles(name, value)


def _flat(name: str, value: Any) -> np.ndarray:
    """A scalar or numbers of any shape as contiguous doubles in row order."""
    return _aligned(np.atleast_1d(np.asarray(_real(name, value), dtype=np.float64)).ravel())


def _floats(name: str, value: Any) -> list[float] | None:
    """A scalar or a sequence of numbers as a list of doubles."""
    return None if value is None else _flat(name, value).tolist()


def _bare(name: str, value: Any) -> Any:
    """The values of a ``Named`` or pandas argument, without the names R's checks ignore.

    Raises:
        NotImplementedError: ``value`` has names that susieR may carry into the fit.
    """
    if isinstance(value, (str, SlotPrior)):
        return value
    values, *labels = _unwrap(value)
    if name not in _NAMES_DROPPED and any(label is not None for label in labels):
        raise NotImplementedError(
            f"a named {name} is not supported: susieR may carry its names into the fit"
        )
    return values


def _count(value: Any) -> Any:
    """``n`` as R would hold it: an integer stays an integer, and the core reads anything else,
    a logical included."""
    value = _bare("n", value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    return value


def _seed(seed: Any) -> int:
    if seed is None:
        return secrets.randbits(31)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}")
    if not -(2**31) < seed < 2**31:
        raise ValueError("seed must fit in a 32-bit integer, as R's set.seed() requires")
    return int(seed)


def _threads(n_threads: Any) -> int | None:
    if n_threads is None:
        return None
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)):
        raise TypeError(f"n_threads must be a positive integer or None, got {n_threads!r}")
    if n_threads < 1:
        raise ValueError(f"n_threads must be a positive integer or None, got {n_threads!r}")
    return int(n_threads)


def _whole(name: str, value: Any, least: int) -> int:
    """An integer argument, which R also accepts as a whole double."""
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}") from None
    if isinstance(value, (bool, np.bool_)) or value != integer or integer < least:
        raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
    return integer


def _control(seed: Any, n_threads: Any) -> Control:
    capture = _raw_sink.get()
    return _seed(seed), _threads(n_threads), None if capture is None else capture[1]


def _control_options(control: RssControl) -> dict[str, Any]:
    """The control dictionary the core reads, under R's names."""
    return {name: _bare(name, value) for name, value in vars(control).items()}


def _fit_of(fit: Any) -> SusieFit:
    if not isinstance(fit, SusieFit):
        raise TypeError(f"fit must be a SusieFit, got {type(fit).__qualname__}")
    return fit


def _error(outcome: Outcome) -> Exception:
    status, text = outcome["status"], outcome["error"]
    if status == "unsupported":
        return NotImplementedError(text)
    if status == "panic":
        return SusieInternalError(text)
    # True for an R stop(); False for input the port refuses where R would not stop there.
    return _SusieValueError(text, r_stop=status == "stop")


def _diagnostic(outcome: _O, *, stacklevel: int = 3) -> _O:
    """Emit a diagnostic's messages, then return its outcome or raise its error."""
    emit(outcome["messages"], stacklevel=stacklevel)
    if outcome["status"] != "ok":
        raise _error(outcome)
    return outcome
