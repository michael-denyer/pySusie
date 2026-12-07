"""Sparse ``X`` for ``susie``, read without importing SciPy.

A sparse matrix is any object with ``indptr``, ``indices``, ``data`` and ``shape``: SciPy's
``csc_matrix``, ``csc_array``, ``csr_matrix`` and ``csr_array``, or an object of your own. Its
``format`` attribute says whether ``indptr`` points to columns (``"csc"``, the default when
there is no ``format``) or to rows (``"csr"``). The core reads a CSC matrix whose values are
float64 and whose indices are int32 in place, and copies anything else once. The other SciPy
formats are refused with a pointer to ``tocsc()``: the triplet form (``coo``) raises
``NotImplementedError``, as susieR fails on it by accident (a ``dgTMatrix``), and ``bsr``,
``dia``, ``dok`` and ``lil``, which have no counterpart in R's Matrix package, raise
``TypeError``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._marshal import _real

_SPARSE_FORMATS = ("csc", "csr")
_OTHER_FORMATS = ("coo", "bsr", "dia", "dok", "lil")


def is_sparse(values: Any) -> bool:
    """Whether ``values`` is a sparse matrix, by its attributes."""
    if all(hasattr(values, a) for a in ("indptr", "indices", "data", "shape")):
        return True
    return getattr(values, "format", None) in _OTHER_FORMATS and hasattr(values, "tocsc")


def sparse_arg(
    name: str, values: Any, rows: list[str] | None, cols: list[str] | None
) -> tuple[Any, ...]:
    """``(format, nrow, ncol, indptr, indices, data, row names, column names)`` for the core."""
    fmt = getattr(values, "format", "csc")
    if fmt == "coo":
        raise NotImplementedError(
            f"{name} is a sparse matrix in the triplet ('coo') form, on which susieR fails by "
            f"accident (a dgTMatrix). Convert it with {name}.tocsc()"
        )
    if fmt not in _SPARSE_FORMATS:
        raise TypeError(
            f"{name} is a sparse matrix in {fmt!r} format; susie takes CSC or CSR. "
            f"Convert it with {name}.tocsc()"
        )
    shape = tuple(int(d) for d in values.shape)
    if len(shape) != 2:
        raise ValueError(f"{name} must be 2-D, got shape {shape}")
    data = _real(name, values.data)
    # Logical values read as 1 and 0, as an lgCMatrix does in R's products and sums.
    data = np.require(data, dtype=np.float64, requirements="AC")
    for label in ("indices", "indptr"):
        if np.ma.is_masked(getattr(values, label)):
            raise ValueError(f"{name}.{label} contains a missing index")
    indices = np.asarray(values.indices)
    indptr = np.asarray(values.indptr)
    for label, a in (("indices", indices), ("indptr", indptr)):
        if a.dtype.kind not in "iu":
            raise TypeError(f"{name}.{label} must hold integers, got {a.dtype}")
    if indices.size and (indices.min() < 0 or indices.max() > np.iinfo(np.int32).max):
        raise ValueError(f"{name}.indices holds an index outside 0 to 2^31 - 1")
    # A misaligned array is copied here, as the core reads every element in place.
    indices = np.require(indices, dtype=np.int32, requirements="AC")
    if indptr.size and (indptr.min() < 0 or indptr.max() > np.iinfo(np.int64).max):
        raise ValueError(f"{name}.indptr holds a pointer outside 0 to 2^63 - 1")
    indptr = np.require(indptr, dtype=np.int64, requirements="AC")
    return (fmt, shape[0], shape[1], indptr, indices, data, rows, cols)
