"""The parity harness's half of PR9g: the oracle's sparse helpers through the package.

A case passes a sparse ``X`` as the slots of its compressed sparse column form, which the
oracle's ``sparse_x()`` turns into the R class ``X_class`` names. Here the slots become the
object a Python user would pass, without SciPy: a ``dgCMatrix`` is a CSC matrix, a
``dgRMatrix`` the same matrix as CSR, and an ``lgCMatrix`` a CSC matrix of booleans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from susie_rs._fit import susie, susie_auto
from susie_rs._types import Named, SusieFit

# The arguments of the oracle's sparse_x().
SLOTS = ("X_i", "X_p", "X_x", "X_dim", "X_class", "X_rownames", "X_colnames")
# The gate's kernels, which only the Rust lane calls.
KERNELS = ("sparse_kernels_case",)


@dataclass
class DuckSparse:
    """The attributes the package reads of a SciPy sparse matrix."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    shape: tuple[int, int]
    format: str


def _csr(nrow: int, ncol: int, p: np.ndarray, i: np.ndarray, x: np.ndarray) -> DuckSparse:
    """The CSR form of a CSC matrix: rows in order, each row's columns increasing."""
    cols = np.repeat(np.arange(ncol), np.diff(p))
    order = np.lexsort((cols, i))
    indptr = np.zeros(nrow + 1, dtype=np.int64)
    np.add.at(indptr, i + 1, 1)
    return DuckSparse(
        np.cumsum(indptr), cols[order].astype(np.int32), x[order], (nrow, ncol), "csr"
    )


def sparse_x(arguments: dict[str, Any]) -> Any:
    """Takes the slots out of ``arguments`` and returns the matrix they describe."""
    i = np.asarray(arguments.pop("X_i"), dtype=np.int32).ravel()
    p = np.asarray(arguments.pop("X_p"), dtype=np.int64).ravel()
    x = np.asarray(arguments.pop("X_x"), dtype=np.float64).ravel()
    nrow, ncol = (int(d) for d in np.asarray(arguments.pop("X_dim")).ravel())
    cls = arguments.pop("X_class", "dgCMatrix")
    rows, cols = arguments.pop("X_rownames", None), arguments.pop("X_colnames", None)
    if cls == "dgCMatrix":
        matrix: Any = DuckSparse(p, i, x, (nrow, ncol), "csc")
    elif cls == "dgRMatrix":
        matrix = _csr(nrow, ncol, p, i, x)
    elif cls == "lgCMatrix":
        matrix = DuckSparse(p, i, x != 0, (nrow, ncol), "csc")
    else:
        raise ValueError(f"no Python form for an X of class {cls}")
    if rows is None and cols is None:
        return matrix
    return Named(matrix, rownames=rows, colnames=cols)


def susie_sparse_case(**arguments: Any) -> SusieFit:
    return susie(sparse_x(arguments), **arguments)


def susie_auto_sparse_case(**arguments: Any) -> SusieFit:
    return susie_auto(sparse_x(arguments), **arguments)


ENTRIES = {
    "susie_sparse_case": susie_sparse_case,
    "susie_auto_sparse_case": susie_auto_sparse_case,
}
