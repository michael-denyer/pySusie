"""Outbound fit decoding and R 1-based index conversion helpers.

``crates/susie-py/src/output.rs`` emits a fit as a dictionary of the ``SusieFit`` fields under
their names, with read-only NumPy arrays, 0-based indices, constructed ``CredibleSets`` objects,
and the ``R_mismatch`` fields and diagnostics in R's order. ``crates/susie-py/src/fit_io.rs``
extracts ``SusieFit``, ``SusieInit``, ``CredibleSets``, ``SerModel``, and ``SlotPrior``
attributes directly over PyO3.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._types import SusieFit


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
