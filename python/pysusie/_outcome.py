"""``susie_post_outcome_configuration``: SuSiEx configuration probabilities and pairwise coloc
posteriors over the credible sets of several fits, with susieR's summary and print."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NoReturn

import numpy as np

from . import _core
from ._codec import encode_trait
from ._marshal import _diagnostic, _frozen
from ._types import SusieFit

# The coloc hypotheses, as the summary's verdict names them.
COLOC_LABELS = ("H0 no signal", "H1 trait1-only", "H2 trait2-only", "H3 distinct", "H4 shared")


class _ReadOnlyDict(dict):
    """A dict whose mutating methods raise ``TypeError``, as a frozen dataclass refuses
    assignment; ``dict.__setitem__`` still writes, as ``object.__setattr__`` does there. Unlike
    ``MappingProxyType`` it copies, pickles, and goes through ``dataclasses.asdict``."""

    def _refuse(self, *args: object, **kwargs: object) -> NoReturn:
        raise TypeError(f"'{type(self).__name__}' object is read-only")

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self) -> tuple[type, tuple[dict]]:
        # The default reduction of a dict subclass restores the items through __setitem__.
        return type(self), (dict(self),)


def _read_only_arrays(self: Any, state: dict[str, Any]) -> None:
    """Restore a copied or unpickled table with read-only arrays, as it was built."""

    def frozen(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return _frozen(value)
        if type(value) is dict:
            return {key: frozen(item) for key, item in value.items()}
        return value

    self.__dict__.update({name: frozen(value) for name, value in state.items()})


@dataclass(frozen=True)
class SusiexConfiguration:
    """One tuple of credible sets, one set from each trait, and its SuSiEx probabilities.

    Attributes:
        cs_indices: Each trait's effect, from 0.
        cs_labels: susieR's label of each set: ``L1`` for the first effect.
        logBF_trait: The log Bayes factor of the configuration where only that trait is active.
        configs: The 2^N by N table of configurations, 1 where a trait is active, trait 1
            fastest, as R's ``expand.grid`` orders it.
        config_prob: The probability of each configuration.
        marginal_prob: The probability that each trait is active.
        active: ``marginal_prob >= prob_thresh``.
    """

    cs_indices: tuple[int, ...]
    cs_labels: tuple[str, ...]
    logBF_trait: np.ndarray
    configs: np.ndarray
    config_prob: np.ndarray
    marginal_prob: np.ndarray
    active: np.ndarray

    __setstate__ = _read_only_arrays


@dataclass(frozen=True)
class ColocTable:
    """The pairwise coloc table, one row per pair of credible sets of a pair of traits.

    Attributes:
        trait1: The first trait's name.
        trait2: The second trait's name.
        l1: The first set's effect, from 0.
        l2: The second set's effect, from 0.
        hit1: The variant of the largest log Bayes factor in the first set's effect: its name,
            or ``snp_<j>`` from 1 when neither fit names its variables.
        hit2: The same for the second set.
        pp: The n by 5 posteriors ``PP.H0`` to ``PP.H4``.
    """

    trait1: tuple[str | None, ...]
    trait2: tuple[str | None, ...]
    l1: np.ndarray
    l2: np.ndarray
    hit1: tuple[str | None, ...]
    hit2: tuple[str | None, ...]
    pp: np.ndarray

    __setstate__ = _read_only_arrays

    def __len__(self) -> int:
        return len(self.trait1)


@dataclass(frozen=True, eq=False)
class OutcomeConfiguration:
    """The result of :func:`susie_post_outcome_configuration`.

    Attributes:
        method: ``"susiex"`` or ``"coloc_pairwise"``.
        trait_names: The traits, in the order of the input.
        prob_thresh: The threshold of the SuSiEx ``active`` flags.
        single_effect_lfsr_cutoff: The cutoff the call was given, which susie fits do not read.
        susiex: For ``"susiex"``, the tuples by susieR's names ``config_1``, ``config_2``, ...;
            otherwise None.
        coloc_pairwise: For ``"coloc_pairwise"``, the table; otherwise None.
    """

    method: str
    trait_names: tuple[str, ...]
    prob_thresh: float
    single_effect_lfsr_cutoff: float
    susiex: Mapping[str, SusiexConfiguration] | None
    coloc_pairwise: ColocTable | None
    # Opaque Rust handle over OutcomeConfiguration, avoiding dict re-serialization on summary().
    _handle: _core.OutcomeHandle = field(repr=False)

    def __getstate__(self) -> dict[str, Any]:
        # The handle owns the numerical state. NumPy deep copies and older pickle
        # protocols can otherwise restore the public views as writable arrays.
        return {"_handle": self._handle}

    def __setstate__(self, state: dict[str, Any]) -> None:
        handle = state.get("_handle")
        if handle is None:
            handle = _legacy_outcome_handle(state["_raw"])
        self.__dict__.update(vars(_configuration(handle.configuration())))

    def summary(
        self,
        prob_thresh: float = 0.8,
        ambiguous_lower: float = 0.5,
        signal_only: bool = True,
        color: bool | str = "auto",
    ) -> OutcomeSummary:
        """susieR's ``summary()``: one row per tuple or pair, with the most probable outcome.

        ``prob_thresh`` is the summary's own and does not read the one the analysis ran with.
        ``signal_only`` drops the tuples where no trait reaches ``prob_thresh`` and the coloc
        rows where H0 dominates. ``color`` is True, False or ``"auto"``, which colours the print
        when standard output is a terminal whose ``TERM`` is not ``dumb`` and ``NO_COLOR``
        is unset.

        Raises:
            ValueError: susieR would stop, with susieR's message.
        """
        args = {
            "prob_thresh": prob_thresh,
            "ambiguous_lower": ambiguous_lower,
            "signal_only": signal_only,
            "color": color,
        }
        outcome = _diagnostic(self._handle.summary(args), stacklevel=3)
        return _summary(outcome["value"], self.trait_names)


@dataclass(frozen=True)
class SusiexSummaryTable:
    """The summary's SuSiEx table.

    Attributes:
        tuple: ``(1,2)``: each trait's effect, from 1, as susieR prints it.
        probs: Each trait's marginal probability, by column name: the trait's name, with
            ``trait_`` before ``tuple``, ``top_pattern`` or ``top_prob``, made unique.
        top_pattern: The most probable configuration, one digit per trait, trait 1 first.
        top_prob: Its probability.
    """

    tuple: tuple[str, ...]
    probs: Mapping[str, np.ndarray]
    top_pattern: tuple[str, ...]
    top_prob: np.ndarray

    __setstate__ = _read_only_arrays


@dataclass(frozen=True)
class ColocSummaryTable:
    """The summary's coloc table: the analysis's rows with their verdict.

    With ``signal_only=True``, a partially missing posterior gives a missing row. Its
    names and effect indices are None and its posterior probabilities are missing.

    Attributes:
        table: The rows kept.
        verdict: The dominant hypothesis of each row, as :data:`COLOC_LABELS` names it, or None
            where R's ``max.col`` returns NA.
        top_pp: Its posterior.
    """

    table: ColocTable
    verdict: tuple[str | None, ...]
    top_pp: np.ndarray

    __setstate__ = _read_only_arrays


@dataclass(frozen=True, eq=False)
class OutcomeSummary:
    """susieR's ``summary.susie_post_outcome_configuration``. ``str()`` is what its print
    writes, in colour when ``color`` asks for it.

    Attributes:
        susiex: The SuSiEx table, or None when nothing is left to show.
        susiex_n_total: The tuples before ``signal_only``.
        susiex_n_kept: The tuples after it.
        coloc_pairwise: The coloc table, or None when nothing is left to show.
        coloc_n_total: The rows before ``signal_only``.
        coloc_n_kept: The rows after it.
        prob_thresh: The summary's threshold.
        ambiguous_lower: The lower edge of the band printed in yellow.
        signal_only: Whether the tables keep only signals.
        color: True, False or ``"auto"``.
    """

    susiex: SusiexSummaryTable | None
    susiex_n_total: int
    susiex_n_kept: int
    coloc_pairwise: ColocSummaryTable | None
    coloc_n_total: int
    coloc_n_kept: int
    prob_thresh: float
    ambiguous_lower: float
    signal_only: bool
    color: bool | str
    _text: str
    _text_color: str

    def format(self, color: bool | None = None) -> str:
        """The text susieR's print writes. ``color=None`` follows the summary's ``color``."""
        if color is None:
            color = self.color if isinstance(self.color, bool) else _terminal_has_color()
        return self._text_color if color else self._text

    def __str__(self) -> str:
        return self.format()


def _terminal_has_color() -> bool:
    """Whether standard output takes colour: a terminal whose ``TERM`` is not ``dumb``, with
    ``NO_COLOR`` unset. R asks crayon's ``has_color()``, which reads more of the environment."""
    out = sys.stdout
    if out is None or "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return False
    isatty = getattr(out, "isatty", None)
    return bool(isatty and isatty())


def _coloc_table(raw: Mapping[str, Any], trait_names: Sequence[str]) -> ColocTable:
    def effects(values: list[int | None]) -> np.ndarray:
        return _frozen(np.asarray(values, dtype=object if None in values else np.int64))

    return ColocTable(
        trait1=tuple(None if k is None else trait_names[int(k)] for k in raw["trait1"]),
        trait2=tuple(None if k is None else trait_names[int(k)] for k in raw["trait2"]),
        l1=effects(raw["l1"]),
        l2=effects(raw["l2"]),
        hit1=tuple(raw["hit1"]),
        hit2=tuple(raw["hit2"]),
        pp=_frozen(np.asarray(raw["pp"], dtype=np.float64)),
    )


def _summary(raw: Mapping[str, Any], trait_names: Sequence[str]) -> OutcomeSummary:
    susiex = None
    if raw["susiex"] is not None:
        t = raw["susiex"]
        susiex = SusiexSummaryTable(
            tuple=tuple(t["tuple"]),
            probs={
                name: _frozen(np.asarray(p, dtype=np.float64))
                for name, p in zip(t["columns"], t["probs"], strict=True)
            },
            top_pattern=tuple(t["top_pattern"]),
            top_prob=_frozen(np.asarray(t["top_prob"], dtype=np.float64)),
        )
    coloc = None
    if raw["coloc_pairwise"] is not None:
        c = raw["coloc_pairwise"]
        coloc = ColocSummaryTable(
            table=_coloc_table(c, trait_names),
            verdict=tuple(None if v is None else COLOC_LABELS[v] for v in c["verdict"]),
            top_pp=_frozen(np.asarray(c["top_pp"], dtype=np.float64)),
        )
    return OutcomeSummary(
        susiex=susiex,
        susiex_n_total=raw["susiex_n_total"],
        susiex_n_kept=raw["susiex_n_kept"],
        coloc_pairwise=coloc,
        coloc_n_total=raw["coloc_n_total"],
        coloc_n_kept=raw["coloc_n_kept"],
        prob_thresh=raw["prob_thresh"],
        ambiguous_lower=raw["ambiguous_lower"],
        signal_only=raw["signal_only"],
        color=raw["color"],
        _text=raw["text"],
        _text_color=raw["text_color"],
    )


def _legacy_outcome_handle(raw: Mapping[str, Any]) -> _core.OutcomeHandle:
    """Convert the tables kept by older OutcomeConfiguration pickles once at load time."""
    if "susiex" in raw:
        payload = [
            (
                t["cs_indices"],
                t["logBF_trait"].tolist(),
                t["config_prob"].tolist(),
                t["marginal_prob"].tolist(),
                t["active"],
            )
            for t in raw["susiex"]
        ]
    else:
        c = raw["coloc_pairwise"]
        payload = list(
            zip(
                c["trait1"],
                c["trait2"],
                c["l1"],
                c["l2"],
                c["hit1"],
                c["hit2"],
                c["pp"].tolist(),
                strict=True,
            )
        )
    return _core._unpickle_outcome_handle(
        (
            raw["trait_names"],
            raw["prob_thresh"],
            raw["single_effect_lfsr_cutoff"],
            raw["method"],
            payload,
        )
    )


def _configuration(raw: Mapping[str, Any]) -> OutcomeConfiguration:
    names = tuple(raw["trait_names"])
    susiex = coloc = None
    if "susiex" in raw:
        n = len(names)
        configs = np.empty((1 << n, n), dtype=np.int32, order="F")
        masks = np.arange(len(configs), dtype=np.int64)
        for trait in range(n):
            configs[:, trait] = (masks >> trait) & 1
        configs.flags.writeable = False
        susiex = {
            f"config_{k}": SusiexConfiguration(
                cs_indices=tuple(t["cs_indices"]),
                cs_labels=tuple(f"L{effect + 1}" for effect in t["cs_indices"]),
                logBF_trait=_frozen(t["logBF_trait"]),
                configs=configs,
                config_prob=_frozen(t["config_prob"]),
                marginal_prob=_frozen(t["marginal_prob"]),
                active=_frozen(np.asarray(t["active"], dtype=bool)),
            )
            for k, t in enumerate(raw["susiex"], start=1)
        }
    else:
        coloc = _coloc_table(raw["coloc_pairwise"], names)
    return OutcomeConfiguration(
        method=raw["method"],
        trait_names=names,
        prob_thresh=raw["prob_thresh"],
        single_effect_lfsr_cutoff=raw["single_effect_lfsr_cutoff"],
        susiex=None if susiex is None else _ReadOnlyDict(susiex),
        coloc_pairwise=coloc,
        _handle=raw["handle"],
    )


def susie_post_outcome_configuration(
    input: SusieFit | Sequence[Any] | Mapping[str, Any],
    by: str | Sequence[str] = "fit",
    outcome_names: Sequence[str] | None = None,
    method: str | Sequence[str] = "susiex",
    prob_thresh: float = 0.8,
    single_effect_lfsr_cutoff: float = 0.05,
    cs_only: bool = True,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 5e-6,
) -> OutcomeConfiguration | None:
    """Configuration probabilities across the credible sets of several fits, as susieR's
    ``susie_post_outcome_configuration``.

    ``method="susiex"`` takes every tuple of credible sets, one from each trait, and gives the
    probability of each of the 2^N patterns of which traits are active (SuSiEx). Each pattern's
    log Bayes factor sums, over the variants every active trait has, the active traits' log
    Bayes factors in their sets' effects. ``method="coloc_pairwise"`` gives coloc's H0 to H4
    posteriors for every pair of sets of every pair of traits, with per-variant priors ``p1``,
    ``p2`` and ``p12``. Variants are aligned by name when the fits name them.

    Args:
        input: A fit, a list of fits, or a mapping from trait name to fit. An unnamed trait is
            ``trait_<k>``.
        by: ``"fit"`` or ``"outcome"``, matched as R's ``match.arg`` matches it. On susie fits
            ``"outcome"`` pairs the sets of the same effect instead of crossing them.
        outcome_names: The traits' names, one per fit.
        method: ``"susiex"`` or ``"coloc_pairwise"``, matched as ``by`` is.
        prob_thresh: The marginal probability at which a SuSiEx trait counts as active.
        single_effect_lfsr_cutoff: Read by multi-output fits only; checked and otherwise unused.
        cs_only: Whether to skip traits without credible sets, with susieR's warning.
        p1: coloc's prior that a variant is causal for trait 1 alone.
        p2: The same for trait 2.
        p12: coloc's prior that a variant is causal for both.

    Returns:
        None, after susieR's message, when fewer than two traits remain; otherwise the result.

    Raises:
        ValueError: susieR would stop, with susieR's message. An element that is not a
            :class:`SusieFit`, such as an ``mr_ash`` fit, is one.
        NotImplementedError: Under ``"susiex"`` two traits share a name, where susieR stops
            inside ``data.frame()``. A credible set's log Bayes factors hold NaN or an infinity,
            or its ``alpha`` row holds NaN and nothing but 0, where susieR returns NaN
            probabilities or stops by accident. ``"susiex"`` would cross 2^31 or more tuples of
            sets. coloc's H3 term would be the log of a negative number, where susieR returns NaN
            posteriors for that pair.
    """
    if isinstance(input, Mapping):
        items = [(str(name), fit) for name, fit in input.items()]
    elif isinstance(input, Sequence) and not isinstance(input, str):
        items = [(None, fit) for fit in input]
    else:
        items = [(None, input)]
    args = {
        "by": by,
        "outcome_names": outcome_names,
        "method": method,
        "prob_thresh": prob_thresh,
        "single_effect_lfsr_cutoff": single_effect_lfsr_cutoff,
        "cs_only": cs_only,
        "p1": p1,
        "p2": p2,
        "p12": p12,
    }
    outcome = _diagnostic(
        _core.outcome_configuration([(name, encode_trait(fit)) for name, fit in items], args),
        stacklevel=3,
    )
    value = outcome["value"]
    return None if value is None else _configuration(value)
