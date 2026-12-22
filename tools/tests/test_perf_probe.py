"""Run a real performance wrapper with controlled producer output."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PROBE = Path(__file__).resolve().parents[2] / "oracle/m3/perf-slot.sh"


class PerfProbeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        docker = self.root / "docker"
        docker.write_text(
            """#!/bin/sh
case "$*" in
  */lanes-py/venv/bin/python*)
    printf 'python_seconds %s\npython_peak_kb %s\npython_niter %s\npython_elbo %s\n' \
      "$PROBE_PYTHON_SECONDS" "$PROBE_PYTHON_PEAK" "$PROBE_NITER" "$PROBE_PYTHON_ELBO" ;;
  */lanes-py/perf/slot) : ;;
  *)
    printf 'oracle_seconds 1\noracle_peak_kb 100\noracle_niter %s\noracle_elbo %s\n' \
      "$PROBE_NITER" "$PROBE_ORACLE_ELBO" ;;
esac
"""
        )
        docker.chmod(0o755)

    def probe(
        self,
        *,
        niter="2",
        oracle_elbo="-25",
        python_elbo="-25",
        python_seconds="1",
        python_peak="100",
        rounds="1",
    ):
        report = Path(tempfile.mkdtemp(dir=self.root))
        result = subprocess.run(
            ["bash", str(PROBE), str(report), rounds],
            env={
                **os.environ,
                "PATH": str(self.root) + os.pathsep + os.environ["PATH"],
                "PROBE_NITER": niter,
                "PROBE_ORACLE_ELBO": oracle_elbo,
                "PROBE_PYTHON_ELBO": python_elbo,
                "PROBE_PYTHON_SECONDS": python_seconds,
                "PROBE_PYTHON_PEAK": python_peak,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        return result, report / "perf-slot.json"

    def test_equivalent_numbers_write_valid_json(self):
        result, report = self.probe(oracle_elbo="-2.5e+1")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(report.read_text())
        self.assertEqual(data["niter"], 2)
        self.assertEqual(data["final_objective"], -25)
        self.assertEqual(data["result"], "pass")

    def test_malformed_or_nonfinite_objectives_fail(self):
        for oracle, python in ((".", "..."), ("1.2.3", "1.2.4"), ("1e999", "1e999"), ("", "")):
            with self.subTest(oracle=oracle, python=python):
                result, report = self.probe(oracle_elbo=oracle, python_elbo=python)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(report.exists())

    def test_iteration_counts_must_be_nonnegative_json_integers(self):
        for bad in ("2.0", "02", "2e0", "-1"):
            with self.subTest(niter=bad):
                result, report = self.probe(niter=bad)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(report.exists())

    def test_a_round_without_a_time_or_a_peak_fails(self):
        for field in ("python_seconds", "python_peak"):
            for bad in ("", "NA", "1.2.3"):
                with self.subTest(field=field, value=bad):
                    result, report = self.probe(**{field: bad})
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(report.exists())

    def test_the_number_of_rounds_must_be_positive(self):
        for bad in ("0", "00", "-1", "two"):
            with self.subTest(rounds=bad):
                result, report = self.probe(rounds=bad)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertFalse(report.exists())
