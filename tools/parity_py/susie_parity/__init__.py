"""Run golden cases through the installed package and compare them with the oracle bit for bit.

python -m susie_parity --corpus corpus/rss-datasets --report rss-datasets.json
"""

from __future__ import annotations

from .fit import _KIND_NODES, FitLayoutError, _fit_node, _plain_node
from .golden import (
    NotExposed,
    Transform,
    _arguments,
    _error_node,
    _slot_prior_node,
    _Writer,
)
from .runner import _ENTRIES, _R_ONLY_CALLS, _describe, _handled, main, run_case, run_slice

__all__ = [
    "_ENTRIES",
    "_KIND_NODES",
    "_R_ONLY_CALLS",
    "FitLayoutError",
    "NotExposed",
    "Transform",
    "_Writer",
    "_arguments",
    "_describe",
    "_error_node",
    "_fit_node",
    "_handled",
    "_plain_node",
    "_slot_prior_node",
    "main",
    "run_case",
    "run_slice",
]
