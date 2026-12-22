"""Synthetic tables exercise the ordinary runner without depending on oracle fit fixtures."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
from conftest import (
    FIXTURES,
    flipped,
    lands_in,
    needs_fits,
    needs_linux_fixtures,
    needs_parity_harness,
    same_bits,
)

import pysusie
import susie_parity as parity
from pysusie import _codec, _core, _fit, slot_prior_betabinom, slot_prior_poisson
from susie_parity import runner as _parity_runner


@pytest.fixture
def kriging_case(tmp_path, monkeypatch):
    def make(golden, actual):
        case_dir = tmp_path / "kriging"
        case_dir.mkdir()
        z = np.zeros(np.size(golden))
        writer = parity._Writer(case_dir)
        manifest = {
            "format": "susie-golden",
            "format_version": 1,
            "case_id": "kriging",
            "call": "kriging_conditional_dist(z, R)",
            "seed": None,
            "oracle": {},
            "inputs": writer.list({}),
            "output": writer.list({"z": writer.f64(z), "logLR": writer.f64(golden)}),
            "messages": [],
            "trace": [],
        }
        (case_dir / "manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setitem(
            _parity_runner._HANDLERS,
            "kriging_conditional_dist",
            lambda ctx: (
                ctx.writer.list({"z": ctx.writer.f64(z), "logLR": ctx.writer.f64(actual)}),
                [],
            ),
        )
        return case_dir

    return make


def test_loglr_is_compared_bit_for_bit(kriging_case):
    """The ordinary runner, not only the flip-bit control, fails a one-ulp `logLR` difference."""
    report = parity.run_case(kriging_case([1.0], [np.nextafter(1.0, 2.0)]))
    assert not report["passed"], report
    assert report["fields"] == [{"path": "output/logLR", "mismatches": 1, "max_ulp": 1}]


def test_loglr_flip_bit_control_fails(kriging_case):
    case_dir = kriging_case([1.0], [1.0])
    assert parity.run_case(case_dir)["passed"]
    report = parity.run_case(case_dir, flip_bit="logLR")
    assert not report["passed"], report
    assert report["fields"] == [{"path": "output/logLR", "mismatches": 1, "max_ulp": 1}]


@pytest.mark.parametrize("flip", [None, "logLR"])
def test_missing_registered_handler_fails_parity(kriging_case, monkeypatch, flip):
    case = kriging_case([1.0], [1.0])
    monkeypatch.delitem(_parity_runner._HANDLERS, "kriging_conditional_dist")
    report = parity.run_case(case, flip_bit=flip)
    assert not report["passed"]
    assert report["refused"] == "missing Python parity handler for kriging_conditional_dist"
    assert parity.main(["--corpus", str(case.parent)]) == 1


def test_a_refused_argument_fails_its_case_and_not_the_whole_slice(kriging_case, monkeypatch):
    case = kriging_case([1.0], [1.0])

    def refuse(ctx):
        raise TypeError("susie_auto() sets estimate_prior_variance itself")

    monkeypatch.setitem(_parity_runner._HANDLERS, "kriging_conditional_dist", refuse)
    report = parity.run_case(case)
    assert not report["passed"]
    assert report["refused"] == "susie_auto() sets estimate_prior_variance itself"
    assert parity.main(["--corpus", str(case.parent)]) == 1


def test_no_r_only_call_hides_a_parity_handler():
    # run_case checks _NOT_EXPOSED first, so a listed call that gains a handler would be skipped.
    assert [name for name in parity._R_ONLY_CALLS if parity._handled(name)] == []
    assert [name for name in _parity_runner._NOT_EXPOSED if parity._handled(name)] == []


@needs_parity_harness
def test_the_writer_encodes_every_kind_the_core_lays_out():
    # A kind the core lays out, in r_fields or inside R_finite_diagnostics, that the writer has
    # no encoder for would fail only on a case that has it; this fails on any platform.
    assert set(parity._KIND_NODES) == set(_core.r_kinds())


def test_the_writer_records_the_slot_prior_fields_as_r_stores_them(tmp_path):
    # susieR's constructors keep c_hat_init and skip_threshold_multiplier as given, so a string
    # stays a string and NULL stays NULL.
    w = parity._Writer(tmp_path)

    def fields(prior):
        node = parity._slot_prior_node(w, prior)
        return dict(zip(node["names"], node["items"], strict=True))

    given = fields(slot_prior_betabinom(c_hat_init="x", skip_threshold_multiplier="0.5"))
    assert given["c_hat_init"] == {"kind": "str", "shape": [1], "values": ["x"]}
    assert given["skip_threshold_multiplier"] == {"kind": "str", "shape": [1], "values": ["0.5"]}
    given = fields(slot_prior_poisson(2, c_hat_init=[0.5, 0.25], skip_threshold_multiplier=None))
    assert given["skip_threshold_multiplier"] == {"kind": "null"}
    assert (given["c_hat_init"]["kind"], given["c_hat_init"]["shape"]) == ("f64", [2])
    values = np.fromfile(tmp_path / given["c_hat_init"]["file"], dtype=np.float64)
    assert values.tolist() == [0.5, 0.25]


# --- the parity runner --------------------------------------------------------------------------


FIXTURE_SLICES = sorted(
    path for kind in ("ibss", "sumstats") for path in (FIXTURES / kind).iterdir() if path.is_dir()
)


@needs_fits
@pytest.mark.parametrize("slice_dir", FIXTURE_SLICES, ids=lambda p: f"{p.parent.name}/{p.name}")
@needs_linux_fixtures
def test_parity_matches_every_committed_fit_fixture(slice_dir):
    """Named inputs, `track_fit`, `maf`, traced fits, messages and R errors, all at tier A."""
    summary = parity.run_slice(slice_dir)
    assert not summary["failed"] and not summary["refused"], summary
    assert summary["matched"] + len(summary["not_exposed"]) == summary["cases"]
    assert summary["matched"] > 0


@needs_fits
@pytest.mark.parametrize(
    ("case", "field"),
    [
        ("ibss/ind-priors/sim01-optim", "alpha"),
        ("sumstats/sumstats-fit/rss-z-n", "XtXr"),
        ("sumstats/sumstats-lowrank/x30-n", "mu"),
    ],
)
@needs_linux_fixtures
def test_parity_fails_on_one_flipped_bit(case, field):
    report = flipped(FIXTURES / case, field)
    assert not report["passed"]
    assert [f["path"] for f in report["fields"]] == [f"output/{field}"]
    assert report["fields"][0]["mismatches"] == 1


@needs_fits
def test_a_field_the_fit_lacks_fails_its_case_and_the_run_goes_on(tmp_path, monkeypatch):
    for case in ("sim01-em", "sim01-none"):
        shutil.copytree(FIXTURES / "ibss" / "ind-priors" / case, tmp_path / case)
    decode = _codec.decode_fit
    monkeypatch.setattr(_codec, "decode_fit", lambda raw: replace(decode(raw), elbo=None))
    summary = parity.run_slice(tmp_path)
    assert summary["matched"] == 0
    assert [line.split(": ", 1) for line in summary["failed"]] == [
        [
            case,
            "writer: R's object holds elbo: the core lays out a field the decoded fit does not hold",
        ]
        for case in ("sim01-em", "sim01-none")
    ]


@needs_fits
def test_the_writer_refuses_a_layout_it_cannot_write(tmp_path):
    fit = pysusie.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3)
    twice = {"r_fields": [("pip", "named"), ("pip", "named")]}
    with pytest.raises(parity.FitLayoutError, match="^the core lays out pip twice$"):
        parity._fit_node(parity._Writer(tmp_path), fit, twice)
    unknown = {"r_fields": [("pip", "bogus")]}
    with pytest.raises(parity.FitLayoutError, match="^the core lays out pip as bogus, which"):
        parity._fit_node(parity._Writer(tmp_path), fit, unknown)
    non_null = {"r_fields": [("pip", "null")]}
    with pytest.raises(
        parity.FitLayoutError, match="^R's object holds NULL for pip, but the decoded fit holds"
    ):
        parity._fit_node(parity._Writer(tmp_path), fit, non_null)


@needs_fits
def test_susie_ser_parity_roundtrip_and_flip_bit(tmp_path, locus):
    p = locus.z.size
    names = [f"v{j}" for j in range(p)]
    case_dir = tmp_path / "ser-named"
    case_dir.mkdir()
    w = parity._Writer(case_dir)
    with _fit._raw() as raw:
        fit = pysusie.susie_ser(
            z=pysusie.Named(locus.z, names=names), n=locus.n, null_weight=0.1, coverage=None
        )
    inputs = w.list(
        {
            "z": w.named_vector(locus.z, names),
            "n": w.i32(locus.n),
            "null_weight": w.f64(0.1),
            "coverage": w.null(),
        }
    )
    output = parity._fit_node(w, fit, raw)
    # Golden leaves use a non-`actual-` prefix so parity_compare reads them from case_dir.
    for path in list(case_dir.glob("actual-*")):
        path.rename(case_dir / path.name.replace("actual-", "v", 1))
    manifest_text = json.dumps(
        {
            "format": "susie-golden",
            "format_version": 1,
            "case_id": "ser-named",
            "call": "susie_ser(z = z, n = n, null_weight = 0.1, coverage = NULL)",
            "seed": 1,
            "oracle": {},
            "inputs": inputs,
            "output": output,
            "messages": [],
            "trace": [],
        }
    ).replace('"actual-', '"v')
    (case_dir / "manifest.json").write_text(manifest_text)
    report = parity.run_case(case_dir)
    assert report["passed"], report
    bad = parity.run_case(case_dir, flip_bit="alpha")
    assert not bad["passed"]
    assert lands_in(bad, "output/alpha"), bad

    # Empty-argument error case (susie_ser()) also roundtrips cleanly through parity.
    empty_dir = tmp_path / "ser-empty"
    empty_dir.mkdir()
    ew = parity._Writer(empty_dir)
    (empty_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "susie-golden",
                "format_version": 1,
                "case_id": "ser-empty",
                "call": "susie_ser()",
                "seed": 1,
                "oracle": {},
                "inputs": ew.list({}),
                "output": parity._error_node(ew, "Please provide either z or (bhat, shat)."),
                "messages": [],
                "trace": [],
            }
        )
    )
    empty_report = parity.run_case(empty_dir)
    assert empty_report["passed"], empty_report


@needs_fits
def test_the_writer_names_the_single_panel_fit_it_cannot_write(tmp_path, locus):
    panels = [locus.R, 0.5 * locus.R + 0.5 * np.eye(locus.R.shape[0])]
    with _fit._raw() as raw:
        fit = pysusie.susie_rss(locus.z, panels, n=locus.n, L=5)
    w = parity._Writer(tmp_path)
    parity._fit_node(w, fit, raw)
    first, _ = raw["single_panel_fits"]
    twice = {**raw, "single_panel_fits": [first, {"r_fields": [("pip", "named")] * 2}]}
    with pytest.raises(
        parity.FitLayoutError, match=r"^single_panel_fits\[\[2\]\]: the core lays out pip twice$"
    ):
        parity._fit_node(w, fit, twice)
    for layouts, laid_out in ([first], 1), (None, 0):
        short = {**raw, "single_panel_fits": layouts}
        with pytest.raises(
            parity.FitLayoutError,
            match=f"^the fit holds 2 single-panel fits, and the core lays out {laid_out}$",
        ):
            parity._fit_node(w, fit, short)


@needs_fits
def test_the_comparison_reports_a_field_of_the_wrong_kind(monkeypatch):
    case = FIXTURES / "ibss" / "ind-priors" / "sim01-optim"
    plain = parity.run_case(case)
    layout = _codec.r_layout

    def niter_as_double(raw):
        out = layout(raw)
        out["r_fields"] = [(n, "double" if n == "niter" else k) for n, k in out["r_fields"]]
        return out

    monkeypatch.setattr(_codec, "r_layout", niter_as_double)
    flipped = parity.run_case(case)
    assert "output/niter" not in [f["path"] for f in plain.get("fields", [])]
    assert "output/niter" in [f["path"] for f in flipped["fields"]]


def test_parity_lists_what_the_package_does_not_expose():
    case = FIXTURES / "constructors/ctor-individual/ind-tall-hint"
    with pytest.raises(parity.NotExposed, match="init_only"):
        parity.run_case(case)
    summary = parity.run_slice(case.parent)
    assert summary["matched"] == 0 and not summary["failed"]
    assert len(summary["not_exposed"]) == summary["cases"]


def test_same_bits_helper_tells_signed_zeros_apart():
    assert not same_bits(np.array([0.0]), np.array([-0.0]))


def test_parity_passes_a_case_control_as_a_list(monkeypatch, tmp_path):
    # The corpus calls susie_rss() with control = list(...), which susieR checks after its
    # match.arg() calls, so the driver must not run susie_rss_control()'s checks first.
    from susie_parity import golden as _parity_golden

    monkeypatch.setattr(
        _parity_golden, "_argument", lambda name, node, case_dir, transform: {"r_tol": True}
    )
    manifest = {"inputs": {"names": ["control"], "items": [None]}, "call": "susie_rss()"}
    control = parity._arguments(manifest, tmp_path)["control"]
    assert isinstance(control, pysusie.RssControl)
    assert control.r_tol is True
    # oracle/probes/results/numeric-arguments.txt: the match.arg() stop comes first.
    with pytest.raises(ValueError, match="'arg' should be one of") as error:
        pysusie.susie_rss(
            np.ones(3), np.eye(3), n=50, estimate_residual_method="bogus", control=control
        )
    assert error.value.r_stop


@needs_fits
def test_raw_metadata_without_update_trace():
    with _fit._raw() as full:
        with _fit._raw(trace=False) as metadata:
            a = pysusie.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3, track_fit=True)
        b = pysusie.susie_rss([4, 2, 0.5], np.eye(3), n=100, L=1, seed=3, track_fit=True)
    assert full["ser_trace"] and not metadata["ser_trace"]
    assert full["r_fields"] == metadata["r_fields"]
    np.testing.assert_array_equal(full["seed_after"], metadata["seed_after"])
    assert a.trace is not None and b.trace is not None
    np.testing.assert_array_equal(a.alpha, b.alpha)


@needs_fits
def test_indexed_slice_rejects_loss_and_stale_reports(tmp_path):
    directory = tmp_path / "seed-test"
    report = tmp_path / "result.json"
    names = ["s-error-n-1", "s-rd-eigen-attr-is-used"]
    for name in names:
        shutil.copytree(FIXTURES / "m2b/diagnostics" / name, directory / name)
    index = directory / "cases.json"
    index.write_text(json.dumps({"cases": [{"id": name} for name in names]}))
    args = ["--corpus", str(directory), "--report", str(report)]
    with pytest.raises(ValueError, match="expected 3"):
        parity.main([*args, "--expected-count", "3"])
    with pytest.raises(ValueError, match="unexpected cases"):
        index.write_text(json.dumps({"cases": [{"id": names[0]}]}))
        parity.main(args)
    index.write_text(json.dumps({"cases": [{"id": names[0]}] * 2}))
    with pytest.raises(ValueError, match="duplicate"):
        parity.main(args)
    index.write_text(json.dumps({"cases": [{"id": name} for name in names]}))
    assert parity.main(args) == 0
    [summary] = json.loads(report.read_text())["slices"]
    assert summary["matched_stops"] == summary["matched_values"] == 1
    manifest = directory / names[1] / "manifest.json"
    manifest.unlink()
    with pytest.raises(ValueError, match="missing cases"):
        parity.main(args)
    assert not report.exists()
    manifest.write_text(json.dumps({"case_id": "wrong"}))
    with pytest.raises(ValueError, match="manifest case_id"):
        parity.main(args)
    report.write_text("old")
    manifest.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        parity.main(args)
    assert not report.exists()


def test_frozen_slice_checks_lock_inventory(tmp_path):
    locks = tmp_path / "corpus-lock"
    locks.mkdir()
    directory = tmp_path / "corpus" / "test"
    (directory / "kept").mkdir(parents=True)
    (directory / "kept/manifest.json").write_text(json.dumps({"case_id": "kept"}))
    (locks / "test.lock").write_text(
        "hash  test/kept/manifest.json\nhash  test/lost/manifest.json\n"
    )
    with pytest.raises(ValueError, match="missing cases.*lost"):
        parity.run_slice(directory)


@pytest.mark.parametrize(("stored", "niter"), [(-(2**31), None), (0, 0), (4, 4)])
def test_a_golden_fit_reads_an_na_iteration_count_as_none(tmp_path, stored, niter):
    """Read R's NA count of a golden fit as None, and write it back as NA from susie_get_niter.

    No case of the corpus holds one: it comes from ibss_finalize without iter.
    """
    from susie_parity import getters as _parity_getters
    from susie_parity import golden as _parity_golden

    w = parity._Writer(tmp_path)
    fit_node = w.list(
        {"alpha": w.f64(np.full((1, 2), 0.5)), "niter": w.i32(stored)},
        {"class": w.strs(["susie"])},
    )
    assert _parity_golden.fit_of(fit_node, tmp_path).niter == niter
    manifest = {"inputs": w.list({"res": fit_node}), "seed": 1}
    out = _parity_getters.getter_output_node(w, "susie_get_niter", manifest, tmp_path, {})
    assert np.fromfile(tmp_path / out["file"], dtype=np.int32).tolist() == [stored]
