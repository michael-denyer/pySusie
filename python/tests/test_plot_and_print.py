"""Behavior of susieR's plotting and fit-summary printing entry points."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest
from conftest import needs_fits

import pysusie as sr

needs_plot = pytest.mark.skipif(sys.version_info < (3, 11), reason="plotting requires Python 3.11")


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="checks the Python 3.10 plotting error")
@pytest.mark.parametrize(
    ("plot", "args"),
    [
        (sr.susie_plot, ([0.1, 0.9], "PIP")),
        (sr.susie_plot_iteration, ({},)),
        (sr.susie_plot_changepoint, (None, [])),
    ],
)
def test_plotting_requires_a_python_version_supported_by_pillow(plot, args):
    with pytest.raises(ImportError, match=r"Plotting requires Python 3\.11 or newer"):
        plot(*args)


@needs_plot
@pytest.mark.parametrize(
    ("kind", "values", "expected", "ylabel"),
    [
        ("PIP", [0.9, 0.01, 0.5], [0.5, 0.9], "PIP"),
        ("log10PIP", [1.0, 0.01, 0.1], [-1.0, 0.0], "log10(PIP)"),
        ("z_original", [0.0, 0.01, -2.0], [-2.0, 0.0], "z score"),
        ("z", [0.0, 0.01, -2.0], [1.3419860844769556, 0.0], "-log10(p)"),
    ],
)
def test_vector_plot_uses_the_selected_variables_and_transform(kind, values, expected, ylabel):
    ax = sr.susie_plot(values, kind, pos=[2, 0])
    np.testing.assert_allclose(ax.collections[0].get_offsets(), np.column_stack(([2, 0], expected)))
    assert ax.get_ylabel() == ylabel
    with pytest.raises(ValueError, match="outside the range"):
        sr.susie_plot(values, kind, pos=[3])


@needs_plot
def test_genomic_positions_and_true_effects_stay_aligned():
    ax = sr.susie_plot(
        [0.2, 0.8, 0.1, 0.95],
        "PIP",
        pos={"positions": [100, 101, 103, 104], "start": 101, "end": 104},
        b=[1, 0, 0, 1],
    )
    assert ax.get_xlim() == (101, 104)
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[104, 0.95]])
    with pytest.raises(ValueError, match="Position start"):
        sr.susie_plot([0.2], "PIP", pos={"positions": [100], "start": 100, "end": 90})


@needs_fits
@needs_plot
def test_plot_for_a_fit_with_credible_sets_and_legend(locus):
    fit = sr.susie(locus.X, locus.y, L=2, compute_univariate_zscore=True)
    ax = sr.susie_plot(fit, "z_original")
    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], np.ravel(fit.z))
    ax = sr.susie_plot(fit, "PIP", add_bar=True, add_legend="topleft")
    if fit.sets.cs:
        assert {label.get_text().split(":")[0] for label in ax.get_legend().get_texts()} == set(
            fit.sets.names
        )
    without_scores = sr.susie(locus.X, locus.y, L=1)
    with pytest.raises(ValueError, match="compute_univariate_zscore"):
        sr.susie_plot(without_scores, "z")


@needs_fits
@needs_plot
def test_iteration_plot_writes_final_pdf_and_tracked_animation(locus, tmp_path):
    from PIL import Image

    plain = sr.susie(locus.X, locus.y, L=2)
    (pdf,) = sr.susie_plot_iteration(plain, file_prefix=tmp_path / "plain", pos=[0, 1])
    assert pdf.read_bytes().startswith(b"%PDF-")
    traced = sr.susie(locus.X, locus.y, L=2, track_fit=True)
    pdf, gif = sr.susie_plot_iteration(traced.trace, 1, tmp_path / "tracked fit")
    assert pdf.read_bytes().startswith(b"%PDF-")
    with Image.open(gif) as image:
        assert image.format == "GIF"
        assert image.n_frames == len(traced.trace["iteration"]["iteration"])


@needs_fits
@needs_plot
def test_iteration_plot_accepts_an_empty_alpha_trace_with_missing_iteration(locus, tmp_path):
    from PIL import Image

    prepared = sr.susie(locus.X, locus.y, L=2, init_only=True, track_fit=True)
    model = sr.ibss_initialize(prepared.data, prepared.params)
    finished = sr.ibss_finalize(prepared.data, prepared.params, model)
    assert finished.trace["alpha"]["alpha"] == []
    assert finished.trace["iteration"]["iteration"] == [None]
    pdf, gif = sr.susie_plot_iteration(finished, file_prefix=tmp_path / "initial")
    assert pdf.read_bytes().startswith(b"%PDF-")
    with Image.open(gif) as image:
        assert image.n_frames == 1


@needs_fits
@needs_plot
def test_changepoint_plot_uses_the_fit_and_credible_set_spans():
    data = np.repeat([0.0, 4.0, -2.0], 24)
    y = data + np.random.default_rng(17).normal(0, 0.2, data.size)
    fit = sr.susie_trendfilter(y, L=4)
    ax = sr.susie_plot_changepoint(fit, y)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), sr.predict(fit))
    sets = sr.susie_get_cs(fit).cs
    assert sets and len(ax.patches) == len(sets)
    for patch, members in zip(ax.patches, sets, strict=True):
        assert patch.get_x() == members.min() - 0.5
        assert patch.get_x() + patch.get_width() == members.max() + 0.5


def test_print_summary_displays_only_assigned_variables_and_the_set_tables():
    summary = sr.SusieSummary(
        vars={
            "variable": np.array([0, 1]),
            "variable_prob": np.array([0.9, 0.01]),
            "cs": np.array([2, -1]),
        },
        cs={
            "cs": np.array([2]),
            "cs_log10bf": np.array([2.5]),
            "cs_avg_r2": np.array([1.0]),
            "cs_min_r2": np.array([1.0]),
            "variable": (np.array([0]),),
        },
    )
    stream = io.StringIO()
    sr.print_summary_susie(summary, file=stream)
    before, after = stream.getvalue().split("Credible sets summary:")
    assert "Variables in credible sets:" in before
    assert before.strip().splitlines()[-1].split() == ["1", "0.9", "3"]
    assert after.strip().splitlines()[-1].split() == ["3", "2.5", "1", "1", "1"]

    summary.vars["cs"][:] = -1
    stream = io.StringIO()
    sr.print_summary_susie(sr.SusieSummary(summary.vars, None), file=stream)
    assert "<0 rows>" in stream.getvalue()
    assert stream.getvalue().endswith("NULL\n")
