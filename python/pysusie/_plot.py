"""Python plotting equivalents of susieR's PIP, iteration, and changepoint helpers."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from collections.abc import Mapping
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._getters import predict, susie_get_cs
from ._types import SusieFit

if TYPE_CHECKING:
    from matplotlib.axes import Axes


_LegendLoc = Literal[
    "lower right",
    "lower center",
    "lower left",
    "center left",
    "upper left",
    "upper center",
    "upper right",
    "center right",
    "center",
]

_LEGEND_LOCATIONS: dict[str, _LegendLoc] = {
    "bottomright": "lower right",
    "bottom": "lower center",
    "bottomleft": "lower left",
    "left": "center left",
    "topleft": "upper left",
    "top": "upper center",
    "topright": "upper right",
    "right": "center right",
    "center": "center",
}


def _require_plot_python() -> None:
    if sys.version_info < (3, 11):
        raise ImportError("Plotting requires Python 3.11 or newer and the 'plot' extra.")


def _new_figure(**kwargs):
    try:
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise ImportError(
            "Plotting requires the 'plot' extra. Append '[plot]' to the pySusie wheel path "
            "when installing."
        ) from error
    return Figure(**kwargs)


def _indices(pos: Any, length: int) -> np.ndarray:
    if pos is None:
        return np.arange(length, dtype=np.intp)
    result = np.asarray(pos)
    if (
        result.ndim != 1
        or (result.size and result.dtype.kind not in "iu")
        or np.any((result < 0) | (result >= length))
    ):
        raise ValueError("Provided position is outside the range of variables")
    return result.astype(np.intp, copy=False)


def _plot_values(model: Any, y: str) -> tuple[np.ndarray, str]:
    if isinstance(model, SusieFit):
        if y in ("z", "z_original"):
            if model.z is None:
                raise ValueError(
                    "z-scores are not available from SuSiE fit; please set "
                    "compute_univariate_zscore = TRUE in susie() call"
                )
            values = model.z
        elif y in ("PIP", "log10PIP"):
            values = model.pip
            if values is None and model.alpha.shape[0] == 1:
                values = model.alpha[0]
        else:
            raise ValueError("Need to specify z_original, z, PIP or log10PIP for SuSiE fits")
    else:
        values = model
    values = np.asarray(values, dtype=np.float64).ravel(order="F")
    if y == "z":
        tails = np.fromiter((math.erfc(abs(v) / math.sqrt(2.0)) for v in values), dtype=np.float64)
        with np.errstate(divide="ignore"):
            return -np.log10(tails), "-log10(p)"
    if y == "log10PIP":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(values), "log10(PIP)"
    return values, "z score" if y == "z_original" else y


def _positions(model: Any, pos: Any, size: int) -> tuple[np.ndarray, np.ndarray, Any]:
    if not isinstance(pos, Mapping):
        return np.arange(size), _indices(pos, size), None
    if "start" not in pos or "end" not in pos or not {"positions", "attr"} & pos.keys():
        raise ValueError("pos requires start, end, and either attr or positions")
    start, end = pos["start"], pos["end"]
    if start >= end:
        raise ValueError("Position start should be smaller than end")
    coordinates = pos.get("positions")
    if coordinates is None and "attr" in pos:
        coordinates = getattr(model, pos["attr"], None)
        if coordinates is None:
            raise ValueError(f"Cannot find attribute {pos['attr']} in input model object")
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.shape != (size,) or not np.isfinite(coordinates).all():
        raise ValueError("genomic positions must provide one finite coordinate per variable")
    selected = np.flatnonzero((coordinates >= start) & (coordinates <= end))
    return coordinates, selected, (start, end)


def _draw_credible_sets(ax: Axes, fit: SusieFit, coords, selected, values, max_cs, add_bar):
    sets = fit.sets
    if sets is None or sets.cs is None:
        return []
    handles = []
    for i in reversed(range(len(sets.cs))):
        members = sets.cs[i]
        purity = None if sets.purity is None else sets.purity[i, 0]
        keep_for_purity = max_cs < 1 and purity is not None and purity >= max_cs
        if not keep_for_purity and len(members) >= max_cs:
            continue
        local = np.intersect1d(selected, members)
        if local.size == 0:
            continue
        x, y = coords[local], values[local]
        if add_bar:
            ax.vlines(x, 0, y, color="0.6")
        effect = i if sets.cs_index is None else sets.cs_index[i]
        label = f"L{effect + 1}: C={local.size}"
        if local.size > 1 and purity is not None:
            label += f"/R={purity:.4f}".rstrip("0").rstrip(".")
        handles.append(ax.scatter(x, y, label=label, zorder=3))
    return handles[::-1]


def susie_plot(
    model: Any,
    y: str,
    add_bar: bool = False,
    pos: Any = None,
    b: Any = None,
    max_cs: float = 400,
    add_legend: bool | str | None = None,
    *,
    ax: Axes | None = None,
    xlab: str = "variable",
    ylab: str | None = None,
    **scatter_options: Any,
) -> Axes:
    """Plot PIPs, log PIPs, or z-scores with credible sets and optional true effects.

    Pass zero-based variable indices in ``pos``, or a mapping with ``start``, ``end``, and
    ``positions`` (genomic coordinates) or ``attr`` (the name of a fit attribute holding them).
    Additional keyword arguments go to the main Matplotlib scatter plot.
    """
    _require_plot_python()
    values, default_label = _plot_values(model, y)
    coords, selected, limits = _positions(model, pos, values.size)
    truth = None if b is None else np.asarray(b)
    if truth is not None and truth.shape != values.shape:
        raise ValueError("b must provide one value per variable")
    target_ax = _new_figure().subplots() if ax is None else ax
    scatter_options.setdefault("color", "0.25")
    target_ax.scatter(coords[selected], values[selected], **scatter_options)
    target_ax.set(xlabel=xlab, ylabel=default_label if ylab is None else ylab)
    if limits is not None:
        target_ax.set_xlim(*limits)
    if isinstance(model, SusieFit):
        handles = _draw_credible_sets(target_ax, model, coords, selected, values, max_cs, add_bar)
        if handles and add_legend:
            loc: _LegendLoc = (
                _LEGEND_LOCATIONS.get(add_legend, "upper right")
                if isinstance(add_legend, str)
                else "upper right"
            )
            target_ax.legend(handles=handles, loc=loc)
    if truth is not None:
        marked = selected[truth[selected] != 0]
        target_ax.scatter(coords[marked], values[marked], color="red", zorder=4)
    return target_ax


def _snapshots(model: SusieFit | Mapping[str, Any]):
    if isinstance(model, SusieFit) and model.trace is None:
        alpha = model.alpha
        if model.null_index is not None:
            alpha = np.delete(alpha, model.null_index, axis=1)
        return [(model.niter, alpha)], alpha.shape, False
    track = model.trace if isinstance(model, SusieFit) else model
    assert track is not None
    try:
        counts = np.asarray(track["iteration"]["iteration"], dtype=object)
        meta, table = track["meta"], track["alpha"]
        shape = (int(meta["L"]), int(meta["p"]))
        null = meta.get("null_index", model.null_index if isinstance(model, SusieFit) else None)
        step = np.asarray(table["iteration"], dtype=object)
        effect, variable, values = (np.asarray(table[k]) for k in ("effect", "variable", "alpha"))
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError("model must be a susie fit or a valid track mapping") from error
    if null is not None and (
        isinstance(null, bool)
        or not isinstance(null, (int, np.integer))
        or not 0 <= null <= shape[1]
    ):
        raise ValueError("the fit track has an invalid null index")
    width = shape[1] + int(null is not None)
    if (
        counts.ndim != 1
        or not counts.size
        or step.ndim != 1
        or any(n < 0 for n in shape)
        or any(a.ndim != 1 or a.shape != step.shape for a in (effect, variable, values))
        or (step.size and any(a.dtype.kind not in "iu" for a in (effect, variable)))
        or any(v is not None and not isinstance(v, (int, np.integer)) for v in chain(counts, step))
        or np.any((effect < 0) | (effect >= shape[0]))
        or np.any((variable < 0) | (variable >= width))
    ):
        raise ValueError("the fit track has invalid iteration data")
    if null is not None:
        keep = variable != null
        step, effect, variable, values = (a[keep] for a in (step, effect, variable, values))
        variable = variable - (variable > null)
    iterations = sorted({value for value in counts if value is not None})
    if None in counts:
        iterations.append(None)

    def frames():
        for iteration in iterations:
            alpha = np.zeros(shape)
            keep = step == iteration
            alpha[effect[keep].astype(np.intp), variable[keep].astype(np.intp)] = values[keep]
            yield iteration, alpha

    return frames(), shape, True


def susie_plot_iteration(
    model: SusieFit | Mapping[str, Any],
    L: int | None = None,
    file_prefix: str | os.PathLike[str] | None = None,
    pos: Any = None,
) -> tuple[Path, ...]:
    """Save posterior inclusion probabilities by iteration to PDF and, for a trace, GIF."""
    _require_plot_python()
    figure = _new_figure(figsize=(8, 3))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    frames, (effects, variables), tracked = _snapshots(model)
    selected = _indices(pos, variables)
    if L is not None and (isinstance(L, bool) or int(L) != L or L < 0):
        raise ValueError("L must be a nonnegative integer")
    k = effects if L is None else min(int(L), effects)
    prefix = (
        Path(tempfile.mkdtemp(prefix="susie-plot-")) / "susie_plot"
        if file_prefix is None
        else Path(file_prefix)
    )
    pdf_path, gif_path = (Path(f"{prefix}{suffix}") for suffix in (".pdf", ".gif"))
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    images = []
    with tempfile.TemporaryDirectory(dir=prefix.parent) as temp:
        staged_pdf, staged_gif = Path(temp) / "plot.pdf", Path(temp) / "plot.gif"
        with PdfPages(staged_pdf) as pdf:
            for iteration, alpha in frames:
                ax.clear()
                base = np.zeros(selected.size)
                for row in alpha[:k, selected]:
                    ax.bar(selected, row, bottom=base)
                    base += row
                title = "Iteration" if iteration is None else f"Iteration {iteration}"
                ax.set(title=title, xlabel="variable", ylabel="alpha")
                pdf.savefig(figure)
                if tracked:
                    canvas.draw()
                    images.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("P"))
        if images:
            durations = [300] * len(images)
            durations[0] = durations[-1] = 3000
            images[0].save(
                staged_gif, save_all=True, append_images=images[1:], duration=durations, loop=0
            )
            staged_gif.replace(gif_path)
        staged_pdf.replace(pdf_path)
    return (pdf_path, gif_path) if tracked else (pdf_path,)


def susie_plot_changepoint(
    s: SusieFit,
    y: Any,
    line_col: str = "blue",
    line_size: float = 1.5,
    cs_col: str = "red",
    *,
    ax: Axes | None = None,
) -> Axes:
    """Overlay observations, trend-filtered fitted values and credible-set intervals."""
    _require_plot_python()
    observed = np.asarray(y, dtype=np.float64)
    fitted = predict(s)
    if fitted is None or observed.ndim != 1 or fitted.shape != observed.shape:
        raise ValueError("the observations and fitted values must have the same vector shape")
    target_ax = _new_figure().subplots() if ax is None else ax
    coords = np.arange(observed.size)
    target_ax.scatter(coords, observed, color="0.25")
    target_ax.plot(coords, fitted, color=line_col, linewidth=line_size)
    for members in susie_get_cs(s).cs or ():
        target_ax.axvspan(members.min() - 0.5, members.max() + 0.5, color=cs_col, alpha=0.5)
    target_ax.set(xlabel="position", ylabel="y")
    return target_ax
