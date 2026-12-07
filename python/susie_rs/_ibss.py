"""Public entry points for SuSiE's block ascent and IBSS fitting phases."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np

from . import _core
from ._marshal import _diagnostic, _r_stop, _vector, _whole
from ._types import SusieFit
from ._warnings import emit, logger


def _objective_at_end(model: SusieFit | Mapping[str, Any]) -> float:
    if isinstance(model, SusieFit):
        history = model.elbo
    elif isinstance(model, Mapping):
        history = model.get("elbo")
    else:
        raise TypeError("model must be a SusieFit or a mapping with an elbo field")
    values, _ = _vector("elbo", [] if history is None else history)
    result = _diagnostic(_core.objective(values, True, 1e-6))["value"]
    if len(result) != 1:
        raise _r_stop("argument is of length zero")
    return float(result[0])


def block_coordinate_ascent(
    model: SusieFit | Mapping[str, Any],
    data: Any,
    step_fn: Callable[[Any, Any, int], Mapping[str, Any]],
    max_iter: int = 100,
    tol: float = 1e-3,
    verbose: bool = False,
) -> SusieFit | dict[str, Any]:
    """Run a user-supplied block update until the ELBO stabilizes or the step signals completion.

    The callback receives a model snapshot, the current data, and a one-based iteration number.
    It returns a mapping with ``model`` and optionally ``data``, ``converged``, and ``log_msg``.
    A step that lowers the objective is rejected, including changes made in place to its snapshot.
    """
    max_iter = _whole("max_iter", max_iter, 0)
    tol = float(tol)
    previous = _objective_at_end(model)
    converged = False
    for iteration in range(1, max_iter + 1):
        result = step_fn(deepcopy(model), data, iteration)
        if not isinstance(result, Mapping) or "model" not in result:
            raise TypeError("step_fn must return a mapping containing model")
        candidate = result["model"]
        current = _objective_at_end(candidate)
        change, relative = _core._block_ascent_change(previous, current)
        if math.isnan(change):
            raise _r_stop("missing value where TRUE/FALSE needed")
        if change < 0.0:
            if verbose:
                logger.info(
                    "Block ascent iter %d: update did not improve ELBO (change=%.4g); "
                    "rejecting update and stopping.",
                    iteration,
                    change,
                )
            converged = True
            break
        if verbose:
            message = f"Block ascent iter {iteration}: ELBO={current:.4f}, change={change:.4g}"
            if result.get("log_msg") is not None:
                message += f", {result['log_msg']}"
            logger.info(message)
        model = candidate
        if result.get("data") is not None:
            data = result["data"]
        done = result.get("converged")
        if isinstance(done, (bool, np.bool_)) and done:
            converged = True
            break
        if math.isnan(relative) or math.isnan(tol):
            raise _r_stop("missing value where TRUE/FALSE needed")
        if relative < tol:
            converged = True
            break
        previous = current

    if not converged:
        emit(
            [
                (
                    "message",
                    f"WARNING: Block coordinate ascent did not converge in {max_iter} iterations\n",
                )
            ]
        )
    if isinstance(model, SusieFit):
        return replace(model, converged=converged)
    return {**model, "converged": converged}
