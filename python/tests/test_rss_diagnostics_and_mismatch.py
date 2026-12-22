"""LD caching, estimate_s_rss, kriging_rss, susie_rss_lambda, and R_finite/R_mismatch diagnostics."""

from __future__ import annotations

import dataclasses
import json
import math
import warnings

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    REPO,
    assert_same_fit,
    flipped,
    lands_in,
    needs_fits,
    needs_linux_fixtures,
    same_bits,
)

import pysusie
import susie_parity as parity
from pysusie import _core

# --- susie_rss_lambda, the RSS diagnostics and the reference-mismatch options -------------------

# The golden slices, one per case file oracle/cases/m2b/<slice>.json. m2b/mixsqp and
# m2b/mixsqp-svd hold mixsqp's internals, which only the Rust tests read.
M2B_SLICES = [FIXTURES / "m2b" / p.stem for p in sorted((REPO / "oracle/cases/m2b").glob("*.json"))]
assert M2B_SLICES, "no case files under oracle/cases/m2b"


@needs_fits
@pytest.mark.parametrize("slice_dir", M2B_SLICES, ids=lambda p: p.name)
@needs_linux_fixtures
def test_m2b_fixtures_match_the_oracle(slice_dir):
    summary = parity.run_slice(slice_dir)
    assert not summary["failed"] and not summary["refused"] and not summary["not_exposed"], summary
    assert summary["matched"] == summary["cases"]


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("eigen-gate/wilkinson-p21", "vectors"),
        ("rss-lambda/rd-estimate-resid", "alpha"),
        ("diagnostics/s-rd-mle", "value"),
        ("diagnostics/k-fr", "condmean"),
        ("mismatch/lm-eb", "alpha"),
    ],
)
@needs_linux_fixtures
def test_m2b_a_flipped_bit_fails(case, field):
    report = flipped(FIXTURES / "m2b" / case, field)
    assert not report["passed"]
    path = "output" if field == "value" else f"output/{field}"
    assert path in [f["path"] for f in report["fields"]]


@needs_fits
def test_ld_decomposes_once_and_shares_the_bits(locus, monkeypatch):
    calls = []
    decompose = _core.eigen_symmetric
    monkeypatch.setattr(_core, "eigen_symmetric", lambda r: calls.append(1) or decompose(r))
    ld = pysusie.LD(locus.R)
    assert not ld.computed
    assert pysusie.estimate_s_rss(locus.z, ld, locus.n) == pysusie.estimate_s_rss(
        locus.z, locus.R, locus.n
    )
    assert ld.computed and calls == [1]
    shared = pysusie.kriging_rss(locus.z, ld, locus.n, seed=1)
    alone = pysusie.kriging_rss(locus.z, locus.R, locus.n, seed=1)
    for column in ("z", "condmean", "condvar", "z_std_diff", "logLR"):
        assert same_bits(getattr(shared, column), getattr(alone, column)), column
    assert_same_fit(
        pysusie.susie_rss_lambda(locus.z, ld, locus.n, lambda_=0.1),
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_=0.1),
    )
    assert_same_fit(
        pysusie.susie_rss(locus.z, ld, locus.n, R_mismatch="eb"),
        pysusie.susie_rss(locus.z, locus.R, locus.n, R_mismatch="eb"),
    )
    assert_same_fit(
        pysusie.susie_rss(locus.z, ld, locus.n), pysusie.susie_rss(locus.z, locus.R, locus.n)
    )
    assert calls == [1]
    values, vectors = ld.eigen.values, ld.eigen.vectors
    assert np.all(np.diff(values) <= 0)
    assert np.allclose((vectors * values) @ vectors.T, locus.R, atol=1e-12)


@needs_fits
def test_kriging_flags_a_flipped_allele():
    """The allele-flip region of rss_mismatch_cases, and the same region with clean z-scores."""

    def outliers(case):
        case_dir = FIXTURES / "m2b/diagnostics" / case
        manifest = json.loads((case_dir / "manifest.json").read_text())
        arguments = parity._arguments(manifest, case_dir)
        return pysusie.kriging_rss(**arguments, seed=manifest["seed"]).outliers.tolist()

    assert outliers("k-mm-allele-flip") == [109]
    assert outliers("k-mm-allele-clean") == []


@needs_fits
def test_kriging_loglr_follows_the_seed(locus):
    """``seed=k`` is ``set.seed(k)``, and only ``logLR`` reads the random stream."""
    first, again, other, unseeded = (
        pysusie.kriging_rss(locus.z, locus.R, locus.n, seed=seed) for seed in (1, 1, 2, None)
    )
    for column in ("z", "condmean", "condvar", "z_std_diff"):
        for table in (again, other, unseeded):
            assert same_bits(getattr(first, column), getattr(table, column)), column
    assert same_bits(first.logLR, again.logLR)
    assert not same_bits(first.logLR, other.logLR)


@needs_fits
def test_diagnostics_refuse_sizes_that_do_not_agree(locus):
    # oracle/m2b/review_probe.R prints susieR's messages for these inputs.
    for call in (pysusie.estimate_s_rss, pysusie.kriging_rss):
        with pytest.raises(ValueError, match="non-conformable arguments"):
            call(locus.z[:3], locus.R, locus.n)
    with pytest.raises(ValueError, match="non-conformable arguments"):
        pysusie.kriging_rss(locus.z[:3], locus.R, locus.n, s=0.1)
    small = pysusie.LD(locus.R[:5, :5]).eigen
    with pytest.raises(ValueError, match="eigen must hold p values"):
        pysusie.LD(locus.R, eigen=small)


@needs_fits
@pytest.mark.parametrize(
    ("n", "message"), [(1, "n must be greater than 1"), (10, "The method is not implemented")]
)
def test_estimate_s_checks_sample_size_before_method(n, message):
    with (
        pytest.warns(pysusie.SusieWarning, match="not positive semidefinite"),
        pytest.raises(ValueError, match=message),
    ):
        pysusie.estimate_s_rss([1.0, 2.0], [[1.0, 2.0], [2.0, 1.0]], n, method="bogus")


@needs_fits
def test_kriging_stops_on_an_infinite_standardized_difference():
    # oracle/m2b/review_probe.R prints susieR's messages for these inputs.
    for s in (None, 0.1):
        with pytest.raises(ValueError, match="'from' must be a finite number"):
            pysusie.kriging_rss(np.array([1e200, 0.0, 0.0]), np.eye(3, order="F"), s=s)


@needs_fits
def test_susie_rss_lambda_ignores_a_supplied_decomposition(locus):
    values, vectors = np.linalg.eigh(locus.R)
    other = pysusie.LD(locus.R, eigen=pysusie.Eigen(values, np.asfortranarray(vectors)))
    assert_same_fit(
        pysusie.susie_rss_lambda(locus.z, other, locus.n, lambda_=0.1),
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_=0.1),
    )


@needs_fits
def test_an_ld_that_cannot_be_decomposed_reports_susier_error(locus):
    bad = locus.R.copy(order="F")
    bad[2, 1] = bad[1, 2] = np.nan
    with pytest.raises(ValueError) as from_ld:
        pysusie.susie_rss_lambda(locus.z, pysusie.LD(bad), locus.n, lambda_=0.1)
    with pytest.raises(ValueError) as from_array:
        pysusie.susie_rss_lambda(locus.z, bad, locus.n, lambda_=0.1)
    assert str(from_ld.value) == str(from_array.value)


@needs_fits
def test_susie_rss_lambda_needs_lambda(locus):
    with pytest.raises(ValueError, match="lambda"):
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n)
    # susieR stops on the missing lambda before it reads any other argument
    # (oracle/probes/core-stops.R, C1, C2, C14 and C15).
    for args in (
        {"convergence_method": "bogus"},
        {"z_method": "bogus"},
        {"estimate_prior_method": "bogus"},
        {"prior_variance": "a"},
        {"prior_weights": "a"},
        {"model_init": "a"},
        {"slot_prior": "x"},
        {"init_only": True},
        {"R": "a"},
    ):
        args = {"z": locus.z, "R": locus.R, "n": locus.n, **args}
        with pytest.raises(ValueError, match=r"^susie_rss_lambda\(\) requires lambda\.$") as e:
            pysusie.susie_rss_lambda(**args)
        assert e.value.r_stop
    with pytest.raises(TypeError, match='lambda_ must be a number or "estimate"'):
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_="guess")
    fit = pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_="estimate")
    assert fit.converged


@needs_fits
@pytest.mark.parametrize("value", ["abc", None])
def test_susie_rss_lambda_prior_variance_that_is_not_numeric_stops_as_susier_does(locus, value):
    # The constructor passes prior_variance on as scaled_prior_variance, and susieR's
    # is.numeric() check of that stops (oracle/probes/results/numeric-arguments.txt).
    with pytest.raises(ValueError, match=r"^Scaled prior variance should be positive number\.$"):
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, lambda_=0.1, prior_variance=value)


@needs_fits
def test_mismatch_fit_reports_its_diagnostics(locus):
    plain = pysusie.susie_rss(locus.z, locus.R, locus.n)
    assert plain.mismatch is None and plain.R_finite_diagnostics is None
    fit = pysusie.susie_rss(locus.z, locus.R, locus.n, R_finite=500, R_mismatch="eb")
    assert fit.mismatch is not None and fit.R_finite_diagnostics is not None


# --- what susie_rss combines with R_finite and R_mismatch ---------------------------------------

M3_MISMATCH2 = sorted(
    f"{slice_}/{path.name}"
    for slice_ in (
        "mismatch2",
        "mismatch2-cycle",
        "mismatch2-track",
        "mismatch2-track-options",
        "mismatch2-nig",
        "mismatch2-refine",
        "mismatch2-warm",
    )
    for path in (FIXTURES / "m3" / slice_).iterdir()
    if path.is_dir()
)


@needs_fits
@pytest.mark.parametrize("case", M3_MISMATCH2)
@needs_linux_fixtures
def test_mismatch2_fixtures_match_the_oracle(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        report = parity.run_case(FIXTURES / "m3" / case)
    assert report["passed"], report


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("mismatch2/lm-refp-1e-6", "lambda_bias"),
        ("mismatch2-cycle/sf-cycle-eb-mix-l2-resid", "sigma2"),
        ("mismatch2-track/lm-track-eb-mix", "trace"),
        ("mismatch2-track/lm-track-finite", "R_finite_diagnostics"),
        ("mismatch2-nig/lm-nig-eb", "rv"),
        ("mismatch2-refine/decoy-refine-eb", "alpha"),
        ("mismatch2-warm/lm-init-eb-from-eb", "R_finite_diagnostics"),
    ],
)
@needs_linux_fixtures
def test_mismatch2_a_flipped_bit_fails(case, field):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        report = flipped(FIXTURES / "m3" / case, field)
    assert not report["passed"]
    assert lands_in(report, f"output/{field}"), report


@needs_fits
def test_track_fit_with_r_mismatch_returns_the_trace_tables(locus):
    fit = pysusie.susie_rss(
        locus.z, locus.R, locus.n, R_finite=500, R_mismatch="eb_mix", track_fit=True, L=3
    )
    rows = fit.R_finite_diagnostics["R_mismatch_trace"]
    assert [row["sweep"] for row in rows] == list(range(1, len(rows) + 1))
    assert [row["phase"] for row in rows] == ["init_ser"] + ["sweep"] * fit.niter
    assert fit.mismatch["R_mismatch_trace"] == rows
    sweeps = fit.trace["diagnosis"]["iteration"]
    assert sweeps["iteration"] == list(range(1, fit.niter + 1))
    assert sweeps["lambda_bias"] == [row["lambda_bias"] for row in rows[1:]]
    assert all(-1.0 <= c <= 1.0 for c in sweeps["cor_r2_s"])
    last = fit.trace["diagnosis"]["final"]
    assert last["lambda_bias"] == fit.mismatch["lambda_bias"] == rows[-1]["lambda_bias"]
    assert last["R_reliability_flag"] == fit.R_finite_diagnostics["R_reliability_flag"]
    # Each snapshot holds the lambda_bias the sweep after it starts from: the one-effect
    # start's, scaled by its coherence, and then each sweep's.
    snapshots = fit.trace["iteration"]["lambda_bias"]
    assert snapshots[0] == fit.R_finite_diagnostics["R_mismatch_init"]["lambda_bias"]
    assert snapshots[1:] == [row["lambda_bias"] for row in rows[1:]]
    sensitivity = fit.trace["cs_sensitivity"]
    assert sensitivity["cs"] == list(fit.sets.names)
    assert sensitivity["effect"] == fit.sets.cs_index.tolist()
    assert sensitivity["cs_size"] == [len(members) for members in fit.sets.cs]


@needs_fits
def test_track_fit_with_r_finite_alone_has_a_diagnosis_without_sweeps(locus):
    fit = pysusie.susie_rss(locus.z, locus.R, locus.n, R_finite=500, track_fit=True, L=3)
    diagnosis = fit.trace["diagnosis"]
    assert diagnosis["iteration"] is None
    assert np.isnan(diagnosis["final"]["lambda_bias"])
    assert diagnosis["final"]["artifact_flag"] is None
    assert diagnosis["final"]["B"] == 500.0
    assert np.isnan(fit.trace["iteration"]["lambda_bias"]).all()
    assert fit.trace["cs_sensitivity"]["cs"] == list(fit.sets.names)
    plain = pysusie.susie_rss(locus.z, locus.R, locus.n, track_fit=True, L=3)
    assert plain.trace["diagnosis"] is None and plain.trace["cs_sensitivity"] is None


@needs_fits
def test_model_init_carries_the_one_effect_diagnostics_of_its_fit(locus):
    options = {"R_finite": 500, "R_mismatch": "eb", "L": 3}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        first = pysusie.susie_rss(locus.z, locus.R, locus.n, max_iter=1, **options)
    carried = pysusie.susie_rss(locus.z, locus.R, locus.n, model_init=first, **options)
    before, after = first.R_finite_diagnostics, carried.R_finite_diagnostics
    assert after["R_mismatch_init"] == before["R_mismatch_init"]
    for field in ("alpha", "mu", "mu2", "lbf_variable", "pip", "z"):
        assert same_bits(after["ser_model"][field], before["ser_model"][field])
    assert after["ser_model"]["sets"].names == before["ser_model"]["sets"].names
    # A start that carries no diagnostics leaves the fit without them, as in susieR.
    bare = pysusie.SusieInit(alpha=first.alpha, mu=first.mu, mu2=first.mu2)
    alone = pysusie.susie_rss(locus.z, locus.R, locus.n, model_init=bare, **options)
    assert "ser_model" not in alone.R_finite_diagnostics
    assert "R_mismatch_init" not in alone.R_finite_diagnostics
    assert_same_fit(alone, pysusie.susie_rss(locus.z, locus.R, locus.n, model_init=bare, **options))


@needs_fits
def test_model_init_rejects_a_ser_model_no_fit_made(locus):
    first = pysusie.susie_rss(locus.z, locus.R, locus.n, L=3)
    start = pysusie.SusieInit(
        alpha=first.alpha, mu=first.mu, mu2=first.mu2, R_finite_diagnostics={"ser_model": {}}
    )
    with pytest.raises(TypeError, match="must be the ser_model of a fit"):
        pysusie.susie_rss(
            locus.z, locus.R, locus.n, L=3, R_finite=500, R_mismatch="eb", model_init=start
        )


@needs_fits
@pytest.mark.parametrize(
    "options",
    [
        {"R_finite": 500, "refine": True},
        {"R_mismatch": "eb", "refine": True},
        {"R_finite": 500, "R_mismatch": "eb_mix", "L_greedy": 1},
        {"R_finite": False, "refine": True, "L_greedy": 2},
        {"R_mismatch": "eb_mix", "control": pysusie.susie_rss_control(mixture_reference_p=1e-6)},
        {"R_finite": 500, "estimate_residual_method": "NIG"},
        {"R_mismatch": "eb", "estimate_residual_method": "NIG"},
    ],
)
def test_susie_rss_runs_what_it_used_to_refuse(locus, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pysusie.SusieWarning)
        fit = pysusie.susie_rss(locus.z, locus.R, locus.n, L=3, **options)
    assert np.isfinite(fit.pip).all()
    assert (fit.R_finite_diagnostics is None) == (options.get("R_finite") is False)
    assert (fit.rv is not None) == ("estimate_residual_method" in options)


def _null_weight_mismatch_fit(R, z):
    names = [f"v{j}" for j in range(1, len(z) + 1)]
    return names, pysusie.susie_rss(
        pysusie.Named(z, names=names),
        pysusie.Named(R, rownames=names, colnames=names),
        n=1000,
        null_weight=0.1,
        R_mismatch="eb",
    )


@needs_fits
def test_mismatch_ser_model_keeps_the_null_column_as_susier_does():
    # make_R_mismatch_ser_model's list has no null_weight, so assign_names keeps the padded
    # column and its empty name, where the fit itself names it "null".
    p = 5
    R = np.asfortranarray(0.3 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p))))
    names, fit = _null_weight_mismatch_fit(R, np.array([4.0, 0.5, -1.0, 0.2, 2.5]))
    ser = fit.R_finite_diagnostics["ser_model"]
    assert ser["variable_names"] == (*names, "")
    assert same_bits(ser["pip"], ser["alpha"][0])
    assert fit.variable_names == (*names, "null")


@needs_fits
def test_a_carried_model_reads_a_masked_value_as_nan():
    z = np.array([4.0, 0.5, -1.0, 0.2, 2.5])
    options = {"n": 1000, "R_mismatch": "eb", "L": 1}
    first = pysusie.susie_rss(z, np.eye(5), **options)
    ser = first.R_finite_diagnostics["ser_model"]
    masked = np.ma.array(ser["alpha"], mask=np.arange(5) == 1)
    start = dataclasses.replace(first, R_finite_diagnostics={"ser_model": {**ser, "alpha": masked}})
    carried = pysusie.susie_rss(z, np.eye(5), model_init=start, **options)
    alpha = carried.R_finite_diagnostics["ser_model"]["alpha"]
    assert np.isnan(alpha).tolist() == [[False, True, False, False, False]]


@needs_fits
def test_mismatch_counts_low_eigenvalues_beside_a_null_column():
    # A zero residual skips the projection, and R still reports length(low).
    R = np.eye(4)
    R[0, 1] = R[1, 0] = 1.0
    _, fit = _null_weight_mismatch_fit(np.asfortranarray(R), np.zeros(4))
    diagnostics = fit.R_finite_diagnostics
    assert diagnostics["low_eigen_count"] == 1
    assert diagnostics["low_eigen_fraction"] == 0.25


@needs_fits
@pytest.mark.parametrize("check_z", [False, True])
def test_a_nan_r_tol_stops_only_under_check_r(locus, check_z):
    options = {"lambda_": 0.1, "check_z": check_z, "r_tol": math.nan}
    fit = pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, check_R=False, **options)
    assert np.isfinite(fit.pip).all()
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        pysusie.susie_rss_lambda(locus.z, locus.R, locus.n, check_R=True, **options)
