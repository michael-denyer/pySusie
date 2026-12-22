"""How a fit crosses the ``_core`` seam in each direction, and R's 1-based index numbering.

``crates/susie-py/src/output.rs`` emits a fit as a dictionary of the ``SusieFit`` fields under
their names, with read-only NumPy arrays, 0-based indices, constructed ``CredibleSets`` objects,
and the ``R_mismatch`` fields and diagnostics in R's order. :func:`decode_fit` reads it.

The ``encode_`` functions build the dictionaries ``crates/susie-py/src/fit_io.rs`` reads. They
turn every array into one the core borrows, whatever a hand-built fit holds in its place. Numbers,
names and indices cross as the caller gave them, and the core checks those.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ._marshal import (
    MatPayload,
    _aligned,
    _fit_of,
    _flat,
    _masked_f64,
    _matrix,
    _storage,
    _unwrap,
    _vector,
)
from ._types import CredibleSets, SusieFit

if TYPE_CHECKING:
    from ._core import FitFields, SerModelFields, SetsFields, StartFields, TraitFields

# What a fit's ``R_finite_diagnostics["ser_model"]`` holds that a warm start reads.
_SER_MODEL_KEYS = frozenset(
    {
        "alpha",
        "mu",
        "mu2",
        "lbf",
        "lbf_variable",
        "V",
        "KL",
        "sigma2",
        "pi",
        "names",
        "null_index",
        "null_index_is_integer",
        "z",
        "sets",
        "variable_names",
    }
)


def to_r(index: int | None) -> int:
    """A 0-based index as R's 1-based number, with None as R's 0 for no index.

    Raises:
        ValueError: ``index`` is negative, which R's numbering would read as no index.
    """
    if index is None:
        return 0
    if index < 0:
        raise ValueError(f"an index must not be negative, got {index}")
    return index + 1


def to_r_order(columns: np.ndarray) -> list[float]:
    """0-based column indices as R's 1-based float vector (for ``mr_ash`` ``update_order``)."""
    return (columns.astype(np.float64) + 1.0).tolist()


def from_r(number: float | None) -> int | None:
    """R's 1-based number as a 0-based index, with R's 0 or NA (None) as None."""
    return None if number is None or number == 0 else int(number) - 1


def decode_fit(raw: Mapping[str, Any]) -> SusieFit:
    """The ``SusieFit`` of the dictionary ``crates/susie-py/src/output.rs`` returns for a fit.

    The dictionary holds every field of ``SusieFit`` under its name, the single-panel fits as
    dictionaries of their own, and for a parity capture ``r_fields``, which :func:`r_layout`
    reads.
    """
    fields = {name: value for name, value in raw.items() if name != "r_fields"}
    single = fields["single_panel_fits"]
    if single is not None:
        fields["single_panel_fits"] = tuple(None if f is None else decode_fit(f) for f in single)
    return SusieFit(**fields)


def r_layout(raw: Mapping[str, Any]) -> dict[str, Any]:
    """What R's object holds about a fit's layout that a ``SusieFit`` does not."""
    return {
        "r_fields": [tuple(field) for field in raw["r_fields"]],
    }


def _doubles(values: Any) -> np.ndarray | None:
    """Values of any shape as contiguous doubles in row order, with NaN for a masked one."""
    return None if values is None else _aligned(_masked_f64(values).ravel())


def _columns(values: Any) -> np.ndarray:
    """The values of a matrix, or of a vector, as contiguous doubles in column order, with NaN
    for a masked one."""
    return _aligned(_masked_f64(values).ravel(order="F"))


def _sets(sets: CredibleSets | None) -> SetsFields | None:
    if sets is None:
        return None
    # Without cs the core reads neither coverage nor purity, so a bad one is not converted.
    return {
        "purity_columns": sets.purity_columns,
        "requested_coverage": sets.requested_coverage,
        "cs": sets.cs,
        "cs_index": sets.cs_index,
        "coverage": None
        if sets.cs is None or sets.coverage is None
        else _vector("coverage", _masked_f64(sets.coverage))[0],
        "purity": None
        if sets.cs is None or sets.purity is None
        else _matrix("purity", _masked_f64(sets.purity)),
    }


def encode_fit(fit: Any, *, fitted: bool = False) -> FitFields:
    """The fields of a fit that the getters read.

    Args:
        fit: The fit.
        fitted: Whether to include the fitted values, which only ``predict`` without ``newx``
            reads.

    Raises:
        TypeError: ``fit`` is not a ``SusieFit``, or a field does not hold real numbers.
        ValueError: A field has the wrong number of dimensions.
    """
    fit = _fit_of(fit)
    return {
        "intercept": fit.intercept,
        "alpha": _matrix("alpha", fit.alpha),
        "mu": _matrix("mu", fit.mu),
        "mu2": _matrix("mu2", fit.mu2),
        # R's getters skip a V that is.numeric() rejects.
        "V": _doubles(fit.V) if _storage(fit.V) in ("integer", "double") else None,
        "null_index": fit.null_index,
        "X_column_scale_factors": _doubles(fit.X_column_scale_factors),
        "fitted": _vector("fitted", fit.fitted)[0] if fitted and fit.fitted is not None else None,
        "slot_weights": _doubles(fit.slot_weights),
        "theta": _doubles(fit.theta),
        "sets": _sets(fit.sets),
        "pip": _doubles(fit.pip),
        "lbf": _doubles(fit.lbf),
    }


def _labelled(name: str, values: Any, labels: Any) -> MatPayload | None:
    """A matrix whose column names are ``labels``, or its own without them."""
    if values is None:
        return None
    array, rows, columns, storage = _matrix(name, values)
    return (array, rows, columns, storage) if labels is None else (array, None, labels, storage)


def encode_trait(fit: Any) -> TraitFields | None:
    """The fields of one element of ``susie_post_outcome_configuration``'s input that the
    analysis reads, or None for an element that is not a fit, where susieR stops."""
    if not isinstance(fit, SusieFit):
        return None
    return {
        "alpha": _labelled("alpha", fit.alpha, fit.variable_names),
        "lbf_variable": _labelled("lbf_variable", fit.lbf_variable, fit.variable_names),
        "cs_index": None if fit.sets is None else fit.sets.cs_index,
    }


def _given(name: str, value: Any) -> tuple[np.ndarray, str] | None:
    """A start's ``V`` or ``sigma2`` with the storage mode R would give it. Values that are not
    numbers are NaN to the core, which stops on their storage mode where susieR does."""
    if value is None:
        return None
    values = _unwrap(value)[0]
    storage = _storage(values)
    if storage == "other":
        values = np.full(np.shape(np.atleast_1d(values)), np.nan)
    return _flat(name, values), storage


def _ser_model(model: Any) -> SerModelFields:
    if (
        not isinstance(model, Mapping)
        or not model.keys() >= _SER_MODEL_KEYS
        or not isinstance(model["sets"], (CredibleSets, type(None)))
        or not isinstance(model["names"], Mapping)
    ):
        raise TypeError(
            "R_finite_diagnostics['ser_model'] must be the ser_model of a fit pysusie returned"
        )
    return {
        "null_index": model["null_index"],
        "null_index_is_integer": model["null_index_is_integer"],
        "variable_names": model["variable_names"],
        "alpha": _columns(model["alpha"]),
        "mu": _columns(model["mu"]),
        "mu2": _columns(model["mu2"]),
        "lbf": model["lbf"],
        "lbf_variable": _columns(model["lbf_variable"]),
        "V": model["V"],
        "KL": model["KL"],
        "sigma2": model["sigma2"],
        "pi": (_columns(model["pi"]), model["names"].get("pi")),
        "z": (_columns(model["z"]), model["names"].get("z")),
        "sets": _sets(model["sets"]),
    }


def _start(name: str, init: Any) -> StartFields:
    alpha, mu, mu2 = (getattr(init, field, None) for field in ("alpha", "mu", "mu2"))
    if alpha is None or mu is None or mu2 is None:
        raise TypeError(
            f"{name} must be a SusieFit, a SusieInit or the result of susie_init_coef(), "
            f"got {type(init).__qualname__}"
        )
    pi = getattr(init, "pi", None)
    diagnostics = getattr(init, "R_finite_diagnostics", None)
    if not isinstance(diagnostics, Mapping):
        diagnostics = {}
    ser_model = diagnostics.get("ser_model")
    return {
        "V": _given(f"{name}.V", getattr(init, "V", None)),
        "sigma2": _given(f"{name}.sigma2", getattr(init, "sigma2", None)),
        "pi": None if pi is None else _flat(f"{name}.pi", pi),
        "ser_model": None if ser_model is None else _ser_model(ser_model),
        "R_mismatch_init": diagnostics.get("R_mismatch_init"),
        "alpha": _matrix(f"{name}.alpha", alpha),
        "mu": _matrix(f"{name}.mu", mu),
        "mu2": _matrix(f"{name}.mu2", mu2),
    }


def encode_start(name: str, init: Any) -> StartFields | Exception | None:
    """The fields of ``model_init`` or ``s_init`` that a fit reads.

    susieR stops on some options before it reads the start, and the core reads the options in
    that order. An error in ``init`` is therefore returned, and the core raises it when it
    reaches ``name``.
    """
    if init is None:
        return None
    try:
        return _start(name, init)
    except Exception as error:  # noqa: BLE001 - whatever it is, it waits its turn
        return error
