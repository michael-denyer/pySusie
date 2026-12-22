"""Slot activity priors: ``slot_prior_betabinom`` and ``slot_prior_poisson``."""

from __future__ import annotations

import numbers
from decimal import Decimal
from typing import Any

import numpy as np

from . import _core
from ._marshal import _error, _floats
from ._types import SlotPrior


def _stored(name: str, value: Any) -> tuple[Any, ...] | None:
    """A vector argument R's constructor stores without reading it, for the core to read in the
    fit: numbers and logicals as doubles, as ``_floats`` gives them, a number R has no type for,
    such as a Fraction or a Decimal, as the double ``float()`` gives, else the Python values."""
    if value is None:
        return None
    try:
        kind = np.asarray(value).dtype.kind
    except ValueError:  # A ragged list, such as [[1], [2, 3]], which R holds as a list.
        kind = "O"
    if kind in "fiub":
        floats = _floats(name, value)
        assert floats is not None
        return tuple(floats)
    return tuple(
        float(v)
        if isinstance(v, Decimal)
        or (isinstance(v, numbers.Real) and not isinstance(v, (bool, int, float)))
        else v
        for v in np.asarray(value, dtype=object).ravel().tolist()
    )


def _stored_scalar(name: str, value: Any) -> Any:
    """A scalar argument R's constructor stores without reading it, as ``_stored`` keeps it,
    with a single value taken out of its tuple."""
    values = _stored(name, value)
    return values[0] if values is not None and len(values) == 1 else values


def _build_slot_prior(
    spec: dict[str, Any], c_hat_init: Any, skip_threshold_multiplier: Any
) -> SlotPrior:
    """Validate raw constructor arguments in one FFI call, then normalize the stored fields."""
    outcome = _core.slot_prior(spec)
    if outcome["status"] != "ok":
        raise _error(outcome)
    resolved: dict[str, Any] = {
        name: value
        for name, value in outcome.items()
        if name not in ("status", "error", "messages")
    }
    return SlotPrior(
        family=spec["family"],
        c_hat_init=_stored("c_hat_init", c_hat_init),
        skip_threshold_multiplier=_stored_scalar(
            "skip_threshold_multiplier", skip_threshold_multiplier
        ),
        **resolved,
    )


def slot_prior_betabinom(
    a_beta: Any = None,
    b_beta: Any = None,
    c_hat_init: Any = None,
    skip_threshold_multiplier: Any = 0.0,
) -> SlotPrior:
    """A Beta-Binomial prior on the number of active effects: susieR's ``slot_prior_betabinom``.

    Each effect is active with a probability that has a Beta(``a_beta``, ``b_beta``) prior,
    integrated out. A fit with this prior gives each effect a slot weight, its posterior
    probability of being active, which scales that effect in the fitted values, the PIPs and
    the coefficients.

    Args:
        a_beta: First shape, 1 when None.
        b_beta: Second shape, 2 when None. The default expects a third of the effects to be
            active. ``a_beta=1, b_beta=1`` is the uniform prior.
        c_hat_init: Slot weights to start from, one per effect. A fit reads them only when
            their number equals its number of effects.
        skip_threshold_multiplier: A slot whose weight falls below this fraction of the weight
            of a slot without signal is not updated. 0 skips none.

    Returns:
        The prior, for the ``slot_prior`` argument of a fit.

    Raises:
        ValueError: susieR would stop, with susieR's message: a shape that is not one positive
            number.
    """
    return _build_slot_prior(
        {
            "family": "betabinom",
            "a_beta": a_beta,
            "b_beta": b_beta,
            "c_hat_init": None,
            "skip_threshold_multiplier": 0.0,
        },
        c_hat_init,
        skip_threshold_multiplier,
    )


def slot_prior_poisson(
    C: Any,
    nu: Any = None,
    update_schedule: str = "sequential",
    c_hat_init: Any = None,
    skip_threshold_multiplier: Any = 0.0,
) -> SlotPrior:
    """A Gamma-Poisson prior on the number of active effects: susieR's ``slot_prior_poisson``.

    Args:
        C: Expected number of active effects, positive.
        nu: Overdispersion, 8 when None. Larger values hold the number closer to ``C``.
        update_schedule: ``"sequential"`` updates the Gamma posterior after every effect,
            ``"batch"`` once per iteration. A unique prefix is accepted, as in R.
        c_hat_init: Slot weights to start from, one per effect. A fit reads them only when
            their number equals its number of effects.
        skip_threshold_multiplier: A slot whose weight falls below this fraction of the weight
            of a slot without signal is not updated. 0 skips none.

    Returns:
        The prior, for the ``slot_prior`` argument of a fit.

    Raises:
        ValueError: susieR would stop, with susieR's message: a schedule it does not know, or
            a ``C`` or ``nu`` that is not one positive number.
    """
    return _build_slot_prior(
        {
            "family": "poisson",
            "update_schedule": "sequential" if update_schedule is None else update_schedule,
            "C": C,
            "nu": nu,
            "c_hat_init": None,
            "skip_threshold_multiplier": 0.0,
        },
        c_hat_init,
        skip_threshold_multiplier,
    )
