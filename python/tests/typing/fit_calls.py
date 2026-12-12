"""Type-check calls through the public package without running the fits."""

from typing import Any

import numpy as np
from typing_extensions import assert_type

import pysusie as sr


def fit_results(X: Any, y: Any, z: Any, R: Any, prepare: bool) -> None:
    fit = sr.susie_rss(z, R, n=500, L=1)
    assert_type(fit, sr.SusieFit)
    fit.pip.round(3)
    if fit.sets is not None:
        print(fit.sets.cs)
    assert_type(sr.susie_rss(z, R, init_only=True, check_variant_order=True), sr.PreparedSusie)
    assert_type(sr.susie_rss(z, R, init_only=prepare), sr.SusieFit | sr.PreparedSusie)
    assert_type(sr.susie_rss(z, [R, R], n=500, R_finite=[400, 250]), sr.SusieFit)
    assert_type(sr.susie_rss(z, [R, R], n=500, R_finite=np.array([400, 250])), sr.SusieFit)

    assert_type(sr.susie(X, y), sr.SusieFit)
    assert_type(sr.susie(X, y, init_only=True), sr.PreparedSusie)
    assert_type(sr.susie_ss(R, z, 1.0, 500, init_only=False), sr.SusieFit)
    assert_type(sr.susie_ss(R, z, 1.0, 500, init_only=True), sr.PreparedSusie)
    assert_type(sr.susie_rss_lambda(z, R, lambda_=0.1), sr.SusieFit)
    assert_type(sr.susie_rss_lambda(z, R, lambda_=0.1, init_only=True), sr.PreparedSusie)
    assert_type(sr.susie_trendfilter(y, order=1), sr.SusieFit)
    assert_type(sr.susie_trendfilter(y, order=1, init_only=True), sr.PreparedSusie)
    assert_type(sr.susie_auto(X, y), sr.SusieFit)
    assert_type(sr.susie_ser(z=z), sr.SusieFit)
    assert_type(sr.fit_loci(sr.susie_rss, [{"z": z, "R": R}]), list[sr.SusieFit])
