"""On macOS arm64 the oracle has no stable reference for susieR's Armadillo code, so ``mr_ash``,
``mr_ash_rss`` and SuSiE-ash raise ``NotImplementedError`` before they read any input."""

from __future__ import annotations

import platform

import pytest
from conftest import make_locus

import susie_rs
from susie_rs import _core

MACOS_ARM64 = (platform.system(), platform.machine()) == ("Darwin", "arm64")
needs_macos_arm64 = pytest.mark.skipif(not MACOS_ARM64, reason="the macOS arm64 refusal")

# Not arrays at all: a refusal that read its inputs would fail on them with a TypeError.
NOT_AN_ARRAY = object()


def test_only_macos_arm64_refuses_the_armadillo_code():
    if MACOS_ARM64:
        assert "macOS arm64" in _core.ARMADILLO_REFUSAL
    else:
        assert _core.ARMADILLO_REFUSAL is None


@needs_macos_arm64
def test_mr_ash_and_mr_ash_rss_refuse_before_reading_input():
    with pytest.raises(NotImplementedError, match="Apple clang") as refused:
        susie_rs.mr_ash(NOT_AN_ARRAY, NOT_AN_ARRAY)
    assert str(refused.value) == _core.ARMADILLO_REFUSAL
    with pytest.raises(NotImplementedError, match="Apple clang"):
        susie_rs.mr_ash_rss(
            NOT_AN_ARRAY, NOT_AN_ARRAY, NOT_AN_ARRAY, 1.0, 100.0, NOT_AN_ARRAY, NOT_AN_ARRAY
        )


FITS = {
    "susie": lambda u: susie_rs.susie(NOT_AN_ARRAY, NOT_AN_ARRAY, unmappable_effects=u),
    "susie_ss": lambda u: susie_rs.susie_ss(
        NOT_AN_ARRAY, NOT_AN_ARRAY, 1.0, 10, unmappable_effects=u
    ),
    "susie_rss": lambda u: susie_rs.susie_rss(
        z=NOT_AN_ARRAY, R=NOT_AN_ARRAY, n=10, unmappable_effects=u
    ),
}


@needs_macos_arm64
@pytest.mark.parametrize("unmappable", ["ash", "ash_filter_archived"])
@pytest.mark.parametrize("fit", sorted(FITS))
def test_susie_ash_refuses_before_reading_input(fit, unmappable):
    with pytest.raises(NotImplementedError, match="Apple clang"):
        FITS[fit](unmappable)


@needs_macos_arm64
def test_susie_without_ash_still_fits_on_macos_arm64():
    locus = make_locus(3)
    fit = susie_rs.susie(locus.X, locus.y, L=3)
    assert fit.alpha.shape == (3, locus.X.shape[1])
