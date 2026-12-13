"""Public entry points for SuSiE's block ascent and IBSS fitting phases."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import _core
from ._core import IbssModel, SerStatistics
from ._marshal import _control, _diagnostic, _r_stop, _vector, _whole
from ._types import SusieFit
from ._warnings import emit, logger


@dataclass(frozen=True)
class PreparedData:
    """Owned, validated model data returned by ``init_only=True``."""

    _handle: _core.PreparedHandle

    @property
    def kind(self) -> str:
        return self._handle.kind


@dataclass(frozen=True)
class SusieParams:
    """Validated parameters paired with the data returned by a SuSiE constructor."""

    _handle: _core.PreparedHandle

    @property
    def L(self) -> float:
        return self._handle.L


@dataclass(frozen=True)
class PreparedSusie:
    """The data and parameters a fit constructor prepares before running IBSS."""

    data: PreparedData
    params: SusieParams


@dataclass(frozen=True)
class PriorHookResult:
    """Prior variance and working model returned by a prior hook."""

    V: float
    model: IbssModel


PriorHook = Callable[
    [PreparedData, SusieParams, IbssModel, SerStatistics, int, float],
    PriorHookResult | None,
]


@dataclass(frozen=True)
class PriorHooks:
    """Optional callbacks before likelihood and after posterior moments and KL."""

    pre: PriorHook | None = None
    post: PriorHook | None = None


def _prepared(handle: _core.PreparedHandle) -> PreparedSusie:
    return PreparedSusie(PreparedData(handle), SusieParams(handle))


def _prepared_handle(data: PreparedData, params: SusieParams) -> _core.PreparedHandle:
    if not isinstance(data, PreparedData) or not isinstance(params, SusieParams):
        raise TypeError("data and params must come from a SuSiE constructor with init_only=True")
    if data._handle is not params._handle:
        raise ValueError("data and params must come from the same SuSiE constructor")
    return data._handle


def ibss_initialize(
    data: PreparedData,
    params: SusieParams,
    *,
    seed: int | None = None,
    n_threads: int | None = None,
) -> IbssModel:
    """Initialize the IBSS working model without running an iteration."""
    handle = _prepared_handle(data, params)
    return _diagnostic(_core.ibss_initialize(handle, _control(seed, n_threads)))["model"]


def get_objective(data: PreparedData, params: SusieParams, model: IbssModel) -> float:
    """Evaluate the objective of a working model without updating it."""
    handle = _prepared_handle(data, params)
    return _diagnostic(_core.get_objective(handle, model))["objective"]


def ibss_finalize(
    data: PreparedData,
    params: SusieParams,
    model: IbssModel,
    elbo: Any = None,
    iter: int | None = None,
    tracking: Mapping[str, Any] | None = None,
    *,
    seed: int | None = None,
    n_threads: int | None = None,
) -> SusieFit:
    """Convert the working model to a fit without a sweep or a variance update.

    As in susieR, ``elbo`` is accepted for the call signature and is unused. The initialized
    model has no objective history. Set ``iter`` only when a caller supplies the iteration count.
    With ``track_fit=True``, ``tracking`` can be an earlier Python trace to which the final
    snapshot is appended.
    """
    from ._fit import _finish

    handle = _prepared_handle(data, params)
    if tracking is not None and not isinstance(tracking, Mapping):
        raise TypeError("tracking must be a track mapping")
    niter = None if iter is None else _whole("iter", iter, 0)
    if niter is not None and niter > np.iinfo(np.int32).max:
        raise ValueError("iter must fit in a signed 32-bit integer")
    fit = _finish(_core.ibss_finalize(handle, model, niter or 0, _control(seed, n_threads)))
    trace = fit.trace
    if trace is not None:
        if tracking is not None and "meta" in tracking:
            previous_meta = tracking["meta"]
            if not isinstance(previous_meta, Mapping) or any(
                previous_meta.get(k) != trace["meta"].get(k)
                for k in ("L", "p", "null_index", "variable_names")
            ):
                raise ValueError("tracking has incompatible dimensions or null index")
        for section in ("alpha", "effect", "iteration"):
            columns = trace[section]
            if niter is None:
                columns["iteration"] = [None] * len(columns["iteration"])
            if tracking is not None:
                previous = tracking.get(section, {})
                if not isinstance(previous, Mapping) or (
                    previous and previous.keys() != columns.keys()
                ):
                    raise ValueError(f"tracking has incompatible {section} columns")
                for column, values in previous.items():
                    columns[column] = [*values, *columns[column]]
        trace["meta"]["niter"] = niter
    return replace(fit, niter=niter, elbo=None, trace=trace)


def susie_workhorse(
    data: PreparedData,
    params: SusieParams,
    *,
    hooks: PriorHooks | None = None,
    seed: int | None = None,
    n_threads: int | None = None,
) -> SusieFit:
    """Fit already validated data and parameters with optional scalar-prior callbacks.

    Each callback receives ``(data, params, model, ser_stats, l, V_init)`` with a zero-based
    effect index. Return ``PriorHookResult`` to replace the variance or working model, or return
    ``None`` to delegate to the built-in update. Fixed mixture priors bypass these callbacks.
    """
    from ._fit import _finish

    handle = _prepared_handle(data, params)
    control = _control(seed, n_threads)
    if hooks is None:
        return _finish(_core.susie_workhorse(handle, control))
    if not isinstance(hooks, PriorHooks):
        raise TypeError("hooks must be a PriorHooks object")
    return _finish(
        _core.susie_workhorse(
            handle,
            control,
            _bind_hook(data, params, hooks.pre),
            _bind_hook(data, params, hooks.post),
        )
    )


def _bind_hook(data: PreparedData, params: SusieParams, hook: PriorHook | None) -> Callable | None:
    if hook is None:
        return None
    if not callable(hook):
        raise TypeError("a prior hook must be callable")

    def run(
        model: IbssModel, stats: SerStatistics, l: int, V_init: float
    ) -> tuple[float, IbssModel] | None:
        result = hook(data, params, model, stats, l, V_init)
        if result is None:
            return None
        if not isinstance(result, PriorHookResult):
            raise TypeError("a prior hook must return PriorHookResult or None")
        return result.V, result.model

    return run


def pre_loglik_prior_hook(
    data: PreparedData,
    params: SusieParams,
    model: IbssModel,
    ser_stats: SerStatistics,
    l: int,
    V_init: float,
) -> PriorHookResult:
    """Run the built-in prior update before evaluating the single-effect likelihood."""
    return _prior_hook(data, params, model, ser_stats, l, V_init, post=False)


def post_loglik_prior_hook(
    data: PreparedData,
    params: SusieParams,
    model: IbssModel,
    ser_stats: SerStatistics,
    l: int,
    V_init: float,
) -> PriorHookResult:
    """Run the built-in prior update after computing posterior moments and KL."""
    return _prior_hook(data, params, model, ser_stats, l, V_init, post=True)


def _prior_hook(
    data: PreparedData,
    params: SusieParams,
    model: IbssModel,
    ser_stats: SerStatistics,
    l: int,
    V_init: float,
    *,
    post: bool,
) -> PriorHookResult:
    handle = _prepared_handle(data, params)
    result = _diagnostic(
        _core._prior_hook(handle, model, ser_stats, _whole("l", l, 0), V_init, post)
    )
    return PriorHookResult(result["variance"], model)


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
