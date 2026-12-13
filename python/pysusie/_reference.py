"""RSS matrix and panel conversion, variant alignment and lazy LD cache selection."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Literal

import numpy as np

from ._ld import LD, _correlation
from ._marshal import MatPayload, _matrix


@dataclass(frozen=True)
class _Panel:
    matrix: MatPayload
    partial_rows: list[str] | None = None
    ld: LD | None = None


_Reference = _Panel | list[_Panel] | None


def _panel_list(value: Any) -> bool:
    """Distinguish panel lists from a single matrix written as nested rows."""
    if not isinstance(value, (list, tuple)):
        return False
    try:
        return not value or any(np.ndim(v) != 1 for v in value)
    except ValueError:  # a ragged row
        return True


def read_reference(kind: Literal["R", "X"], value: Any, *, lambda_fit: bool = False) -> _Reference:
    if value is None:
        return None
    multiple = _panel_list(value)
    if multiple and lambda_fit:
        # The lambda constructor stops on a list without inspecting its elements.
        return []
    policy = "panel" if multiple or (kind == "X" and not lambda_fit) else "computed"

    def read(item: Any) -> _Panel:
        if isinstance(item, LD) and (kind == "R" or multiple):
            return _Panel(item._matrix, item._partial_rows, item)
        if kind == "R":
            return _Panel(*_correlation(item, policy))
        return _Panel(_matrix("X", item, policy=policy))

    return [read(item) for item in value] if multiple else read(value)


def core_inputs(
    r: _Reference, x: _Reference, *, decompose: bool, lambda_fit: bool = False
) -> dict[str, Any]:
    """Resolve an LD only after validation. Lambda ignores caller-supplied decompositions."""
    eigen = None
    if decompose and isinstance(r, _Panel) and r.ld is not None:
        eigen = r.ld._decomposition(supplied=not lambda_fit)
    data: dict[str, Any] = {"R_eigen": eigen}
    for kind, ref in (("R", r), ("X", x)):
        data[kind] = ref.matrix if isinstance(ref, _Panel) else None
        if lambda_fit:
            data[kind + "_list"] = isinstance(ref, list)
        else:
            data[kind + "_list"] = (
                [panel.matrix for panel in ref] if isinstance(ref, list) else None
            )
    return data


def check_order(
    name: str,
    vector: tuple[np.ndarray, list[str] | None],
    r: _Reference,
    x: _Reference,
    *,
    shat: tuple[np.ndarray, list[str] | None] | None = None,
) -> None:
    """Compare the labels already read for the core. Never reorder the caller's data."""
    values, names = vector
    if (
        names is None
        or len(names) != len(values)
        or len(set(names)) != len(names)
        or any(not n.strip() for n in names)
    ):
        raise ValueError(f"Checking variant order requires a unique nonempty name for each {name}")

    def compare(label: str, other: list[str] | None) -> None:
        if other is None:
            raise ValueError(f"Checking variant order requires {len(names)} names for {label}")
        for i, (expected, actual) in enumerate(zip_longest(names, other)):
            if expected != actual:
                raise ValueError(
                    f"Different variant order at index {i} ({name} {expected!r}, {label} {actual!r})"
                )

    if shat is not None and len(shat[0]) != 1:
        compare("shat", shat[1])
    for kind, ref in (("R", r), ("X", x)):
        if ref is None:
            continue
        for i, panel in enumerate(ref if isinstance(ref, list) else [ref]):
            label = f"{kind}[{i}]" if isinstance(ref, list) else kind
            _, rows, columns, _ = panel.matrix
            compare(f"{label} columns", columns)
            if kind == "R":
                if rows is None:
                    rows = panel.partial_rows
                if rows is not None:
                    compare(f"{label} rows", rows)
