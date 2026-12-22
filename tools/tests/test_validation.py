"""Portable regressions for the validation scripts (no oracle or installed wheel needed)."""

from __future__ import annotations

import json
import os
import pty
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class WheelContentsTests(unittest.TestCase):
    def test_fit_options_stub_is_required(self):
        checks = runpy.run_path(str(ROOT / "tools/wheel/check_artifacts.py"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pysusie_v2-1-cp310-abi3-manylinux_2_28_x86_64.whl"
            with zipfile.ZipFile(path, "w") as wheel:
                for name in checks["LICENSE_FILES"]:
                    wheel.writestr(f"pysusie.dist-info/licenses/{name}", "")
                for name in ("py.typed", "_core.pyi", "_core.abi3.so"):
                    wheel.writestr("pysusie/" + name, "")
            _, problems = checks["check_wheel"](path)
            self.assertEqual(problems, [f"{path.name}: no pysusie/_fit_options.pyi"])
            with zipfile.ZipFile(path, "a") as wheel:
                wheel.writestr("pysusie/_fit_options.pyi", "")
            self.assertEqual(checks["check_wheel"](path)[1], [])


class MacControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (
            "oracle/macos/lanes.sh",
            "oracle/lib/slices.sh",
            "oracle/m2b/control.py",
            "tools/require-tests.py",
        ):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        # The build toolchain is unrelated to the control step. Keep the real lane and producer,
        # replacing only its compiler setup and the numerical evaluator for portable CI coverage.
        (self.root / "oracle/macos/build-env.sh").write_text("")
        package = self.root / "tools/parity_py/susie_parity"
        package.mkdir(parents=True)
        shutil.copy2(ROOT / "tools/parity_py/susie_parity/inventory.py", package)
        (package / "__init__.py").write_text(
            "import json\n"
            "class NotExposed(Exception): pass\n"
            "def run_case(case_dir, flip_bit):\n"
            "    case = json.loads((case_dir / 'manifest.json').read_text())\n"
            "    if 'refused' in case: return {'passed': False, 'refused': case['refused']}\n"
            "    return {'passed': case.get('unexpected', False),\n"
            "            'fields': [{'path': 'output/' + flip_bit}]}\n"
        )
        self.venv = self.root / "venv"
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin/python").symlink_to(sys.executable)
        self.env = {**os.environ, "PYTHONPATH": str(package.parent)}
        self.corpus = self.root / "corpus"
        self.report = self.root / "report"
        self.add_case("fit", "caught")

    def declare(self, slice_name):
        """Add an m1 slice to the scratch layout that the lane reads its slice list from."""
        cases = self.root / "oracle/cases" / slice_name
        if cases.is_dir():
            return
        cases.mkdir(parents=True)
        with (self.root / "oracle/corpus.lock").open("a") as lock:
            lock.write(f"slice {slice_name} cases 1 files 1 sha256 0\n")

    def undeclare(self, slice_name):
        shutil.rmtree(self.root / "oracle/cases" / slice_name)
        lock = self.root / "oracle/corpus.lock"
        lines = lock.read_text().splitlines(keepends=True)
        lock.write_text("".join(line for line in lines if line.split()[1] != slice_name))

    def add_case(self, slice_name, case_name, output=None, **extra):
        self.declare(slice_name)
        case = self.corpus / slice_name / case_name
        case.mkdir(parents=True)
        (case / "manifest.json").write_text(
            json.dumps(
                {"case_id": case_name, "output": output or {"kind": "f64", "shape": [1]}, **extra}
            )
        )
        return case

    def lane(self, step="control"):
        return subprocess.run(
            [
                "bash",
                str(self.root / "oracle/macos/lanes.sh"),
                str(self.corpus),
                str(self.venv),
                str(self.report),
                step,
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_a_missing_handler_fails_control_even_when_another_slice_catches_a_flip(self):
        reason = "missing Python parity handler for susie_trendfilter"
        self.add_case("trendfilter", "case", refused=reason)
        result = self.lane()
        self.assertNotEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.report / "control.json").read_text())
        self.assertIn("case: " + reason, report["slices"][1]["bad"])

    def test_macos_corpus_test_filter_matching_nothing_fails(self):
        cargo = self.venv / "bin/cargo"
        cargo.write_text(
            "#!/bin/sh\necho 'test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured;'\n"
        )
        cargo.chmod(0o755)
        self.env["PATH"] = str(cargo.parent) + os.pathsep + self.env["PATH"]
        result = self.lane("rust-m2b")
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "expected 1 passing tests, observed 0", (self.report / "rust-m2b.log").read_text()
        )

    def test_rust_m1_runs_every_target_when_the_first_fails(self):
        cargo = self.venv / "bin/cargo"
        cargo.write_text(
            "#!/bin/sh\n"
            'echo "cargo $*"\n'
            'case "$*" in *"--test ibss "*) exit 101 ;; esac\n'
            "echo 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;'\n"
        )
        cargo.chmod(0o755)
        self.env["PATH"] = str(cargo.parent) + os.pathsep + self.env["PATH"]
        result = self.lane("rust-m1")
        self.assertNotEqual(result.returncode, 0, result.stderr)
        log = (self.report / "rust-m1.log").read_text()
        for target in ("ibss", "sumstats", "univariate"):
            self.assertIn(f"--test {target} ", log)

    def test_crash_after_success_cannot_reuse_report(self):
        first = self.lane()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(
            json.loads((self.report / "control.json").read_text())["slices"][0]["caught"], 1
        )
        bad = self.add_case("broken", "manifest")
        (bad / "manifest.json").write_text("")
        second = self.lane()
        self.assertIn("JSONDecodeError", (self.report / "control.log").read_text())
        self.assertNotEqual(second.returncode, 0, second.stderr)
        self.assertFalse((self.report / "control.json").exists())

    def test_intentional_skips_with_a_caught_case_pass(self):
        self.add_case("skipped", "error", {"kind": "error"})
        result = self.lane()
        self.assertEqual(result.returncode, 0, result.stderr)
        slices = json.loads((self.report / "control.json").read_text())["slices"]
        self.assertEqual([s["caught"] for s in slices], [1, 0])

    def test_startup_failure_after_success_cannot_reuse_report(self):
        first = self.lane()
        self.assertEqual(first.returncode, 0, first.stderr)
        (self.root / "tools/parity_py/susie_parity/__init__.py").write_text(
            "raise RuntimeError('cannot import')\n"
        )
        second = self.lane()
        self.assertIn("cannot import", (self.report / "control.log").read_text())
        self.assertNotEqual(second.returncode, 0, second.stderr)
        self.assertFalse((self.report / "control.json").exists())

    def test_python_import_failure_clears_stale_verdict(self):
        self.report.mkdir()
        report = self.report / "python.json"
        report.write_text("previous")
        (self.root / "tools/parity_py/susie_parity/__init__.py").write_text(
            "raise RuntimeError('cannot import')"
        )
        self.assertNotEqual(self.lane("python").returncode, 0)
        self.assertFalse(report.exists())

    def test_control_checks_declared_cases_and_missing_slices(self):
        directory = self.corpus / "fit"
        (directory / "cases.json").write_text(
            json.dumps({"cases": [{"id": "caught"}, {"id": "lost"}]})
        )
        self.assertNotEqual(self.lane().returncode, 0)
        self.assertIn("missing cases", (self.report / "control.log").read_text())
        self.add_case("fit", "lost")
        self.assertEqual(self.lane().returncode, 0)
        self.declare("lost")
        self.assertNotEqual(self.lane().returncode, 0)
        self.assertFalse((self.report / "control.json").exists())

    def test_failed_producers_cannot_publish_partial_inputs(self):
        self.report.mkdir()
        for step, script in (("vignette", "run.sh"), ("layouts", "rref.sh"), ("loci", "rref.sh")):
            producer = self.root / "oracle/macos" / script
            producer.write_text("#!/bin/sh\necho partial >&2\nexit 9\n")
            producer.chmod(0o755)
            output = self.report / ("vignette-rss.json" if step == "vignette" else f"{step}.json")
            output.write_text("stale")
            self.assertNotEqual(self.lane(step).returncode, 0)
            self.assertEqual((self.report / f"{step}.log").read_text().strip(), "partial")
            self.assertFalse(output.exists())
            self.assertFalse((self.report / "sim5000-ready").exists())

    def test_only_skipped_cases_fail(self):
        shutil.rmtree(self.corpus / "fit")
        self.undeclare("fit")
        self.add_case("skipped", "error", {"kind": "error"})
        result = self.lane()
        self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_uncaught_bit_fails_even_with_a_caught_case(self):
        self.add_case("fit", "uncaught", unexpected=True)
        result = self.lane()
        self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_a_slice_without_cases_fails_even_when_empty_slices_are_allowed(self):
        self.report.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                str(self.root / "oracle/m2b/control.py"),
                "--allow-empty-slices",
                str(self.corpus),
                str(self.report / "allowed.json"),
                "fit",
                "missing",
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_default_control_requires_a_caught_case_per_slice(self):
        self.add_case("skipped", "error", {"kind": "error"})
        self.report.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                str(self.root / "oracle/m2b/control.py"),
                str(self.corpus),
                str(self.report / "strict.json"),
                "fit",
                "skipped",
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_control_flips_summary_vars_field(self):
        summary_output = {
            "kind": "list",
            "names": ["vars", "cs"],
            "items": [
                {
                    "kind": "list",
                    "names": ["variable", "variable_prob", "cs"],
                    "items": [
                        {"kind": "i32", "shape": [2]},
                        {"kind": "f64", "shape": [2]},
                        {"kind": "i32", "shape": [2]},
                    ],
                },
                {"kind": "null"},
            ],
        }
        self.add_case("getters", "n3-summary", output=summary_output)
        result = self.lane()
        self.assertEqual(result.returncode, 0, result.stderr)
        by_slice = {
            s["slice"]: s for s in json.loads((self.report / "control.json").read_text())["slices"]
        }
        self.assertEqual(by_slice["getters"]["caught"], 1)

    def test_rust_kernels_and_post_enforce_expected_counts(self):
        cargo = self.venv / "bin/cargo"
        cargo.write_text(
            "#!/bin/sh\n"
            'echo "cargo $*"\n'
            'case "$*" in\n'
            '  *"--test post "*) echo "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured;" ;;\n'
            '  *) echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;" ;;\n'
            "esac\n"
        )
        cargo.chmod(0o755)
        self.env["PATH"] = str(cargo.parent) + os.pathsep + self.env["PATH"]
        kernels = self.lane("rust-kernels")
        self.assertEqual(kernels.returncode, 0, kernels.stderr)
        log = (self.report / "rust-kernels.log").read_text()
        for target in ("blas", "brent", "dnorm", "reduce", "rng"):
            self.assertIn(f"--test {target} ", log)
        post = self.lane("rust-post")
        self.assertEqual(post.returncode, 0, post.stderr)
        self.assertIn("--test post ", (self.report / "rust-post.log").read_text())


class SliceListTests(unittest.TestCase):
    """oracle/lib/slices.sh against a scratch layout, lock and lane file."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        script = self.root / "oracle/lib/slices.sh"
        script.parent.mkdir(parents=True)
        shutil.copy2(ROOT / "oracle/lib/slices.sh", script)
        self.lock = self.root / "oracle/corpus.lock"
        self.lock.write_text("")
        (self.root / "oracle/corpus-lanes.txt").write_text(
            "# comment\nfits m1 pick ind-*,ss-*\nrest m3 drop *-gaps\ngaps m3 pick *-gaps\n"
        )
        for group, name in (
            ("m1", "ind-a"),
            ("m1", "ss-b"),
            ("m1", "ctor"),
            ("m3", "nig"),
            ("m3", "ash"),
            ("m3", "inf-gaps"),
        ):
            self.add_slice(group, name)

    def add_slice(self, group, name, *, lock=True, files=True):
        if files:
            if group == "m1":
                (self.root / "oracle/cases" / name).mkdir(parents=True)
            else:
                path = self.root / "oracle/cases" / group / f"{name}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
        if lock:
            with self.lock.open("a") as out:
                out.write(f"slice {name} cases 1 files 1 sha256 0\n")

    def run_slices(self, *args):
        return subprocess.run(
            ["bash", "-c", '. "$0"; "$@"', str(self.root / "oracle/lib/slices.sh"), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_slices(self, args, expected):
        result = self.run_slices(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), expected)

    def assert_fails(self, args, message):
        result = self.run_slices(*args)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)

    def test_a_consistent_layout_gives_each_group_and_lane_its_slices(self):
        self.assert_slices(["group_slices", "m1"], ["ctor", "ind-a", "ss-b"])
        self.assert_slices(["group_slices", "m3", "drop", "*-gaps nig"], ["ash"])
        self.assert_slices(["lane_slices", "fits"], ["ind-a", "ss-b"])
        self.assert_slices(["lane_slices", "rest"], ["ash", "nig"])
        self.assert_slices(["lane_slices", "gaps"], ["inf-gaps"])
        self.assert_slices(["all_slices"], ["ctor", "ind-a", "ss-b", "ash", "inf-gaps", "nig"])

    def test_a_lock_line_without_case_files_fails_every_reader(self):
        self.add_slice("m3", "lost", files=False)
        message = "slice lost has a line in"
        for args in (["group_slices", "m1"], ["lane_slices", "rest"], ["all_slices"]):
            self.assert_fails(args, message)

    def test_case_files_without_a_lock_line_fail_every_reader(self):
        self.add_slice("m1", "new", lock=False)
        message = "slice new has case files but no line in"
        for args in (["group_slices", "m3"], ["lane_slices", "fits"], ["all_slices"]):
            self.assert_fails(args, message)

    def test_a_slice_in_two_groups_fails_every_reader(self):
        self.add_slice("m3", "ctor", lock=False)
        message = "slice ctor has case files in two groups"
        for args in (["group_slices", "m3"], ["lane_slices", "fits"], ["all_slices"]):
            self.assert_fails(args, message)

    def test_an_empty_lock_fails(self):
        self.lock.write_text("")
        self.assert_fails(["all_slices"], "names no slice")

    def test_stale_and_overbroad_filters_fail(self):
        self.assert_fails(["group_slices", "m1", "pick", "ind-* gone"], "no slice matches gone")
        self.assert_fails(["group_slices", "m1", "drop", "*"], "no slice is left after drop")
        self.assert_fails(["group_slices", "m2a"], "no m2a slices under")
        self.assert_fails(["group_slices", "m4"], "unknown slice group m4")
        self.assert_fails(["lane_slices", "nosuch"], "needs exactly one line for lane nosuch")


class CheckLinksTests(unittest.TestCase):
    def run_check(
        self,
        libs_out: str,
        nm_out: str,
        *,
        as_wheel: bool = False,
        otool_header: str = "/tmp/_core.abi3.so:",
    ):
        import zipfile

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        otool_out = f"{otool_header}\n{libs_out}" if libs_out else otool_header
        for tool, body in (
            ("ldd", libs_out),
            ("otool", otool_out),
            ("nm", nm_out),
        ):
            p = bin_dir / tool
            p.write_text(f"#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\n")
            p.chmod(0o755)
        if as_wheel:
            target = root / "pysusie_v2-0.1.0-cp310-abi3-manylinux_2_28_x86_64.whl"
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr("pysusie/_core.abi3.so", b"stub")
        else:
            target = root / "_core.abi3.so"
            target.write_bytes(b"stub")
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
        return subprocess.run(
            ["bash", str(ROOT / "tools/wheel/check-links.sh"), str(target)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_clean_extension_and_wheel_pass(self):
        libs = "\t/usr/lib/libSystem.B.dylib\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6"
        nm = "U malloc\nU free"
        for as_wheel in (False, True):
            with self.subTest(as_wheel=as_wheel):
                res = self.run_check(libs, nm, as_wheel=as_wheel)
                self.assertEqual(res.returncode, 0, res.stderr)

    def test_darwin_otool_header_path_does_not_false_positive(self):
        libs = "\t/usr/lib/libSystem.B.dylib"
        nm = "U malloc"
        res = self.run_check(
            libs,
            nm,
            otool_header="/tmp/lapack-blas-gfortran/_core.abi3.so:",
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

    def test_forbidden_symbols_and_libraries_fail(self):
        cases = [
            ("gfortran symbol", "\tlibc.so.6", "U _gfortran_transfer_character"),
            ("xerbla symbol", "\tlibc.so.6", "U xerbla_"),
            ("libgfortran dep", "\tlibgfortran.so.5 => /usr/lib/libgfortran.so.5", "U malloc"),
            ("lapack dep", "\tliblapack.so.3 => /usr/lib/liblapack.so.3", "U malloc"),
            ("blas dep", "\tlibblas.so.3 => /usr/lib/libblas.so.3", "U malloc"),
        ]
        for label, libs, nm in cases:
            with self.subTest(label=label):
                res = self.run_check(libs, nm)
                self.assertNotEqual(res.returncode, 0, res.stdout)
                self.assertNotIn("empty ldd/otool or nm output", res.stderr)


class RustTestCountTests(unittest.TestCase):
    def run_counted(self, output, status=0, expected=1):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/require-tests.py"),
                str(expected),
                sys.executable,
                "-c",
                "import sys; print(sys.argv[1]); sys.exit(int(sys.argv[2]))",
                output,
                str(status),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_exact_count_passes_and_streams_output(self):
        output = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out;"
        result = self.run_counted(output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(output, result.stdout)

    def test_empty_renamed_or_overbroad_selection_fails(self):
        for output in (
            "no tests ran",
            "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out;",
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out;",
            "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 3 filtered out;",
        ):
            with self.subTest(output=output):
                result = self.run_counted(output)
                self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_command_failure_is_not_masked_by_successful_test_output(self):
        output = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out;"
        result = self.run_counted(output, status=1)
        self.assertNotEqual(result.returncode, 0, result.stderr)


class RunKaniTests(unittest.TestCase):
    COVERED = " ** 2 of 2 cover properties satisfied\n"

    def run_kani(self, covers, pins="demo m::a 2 9", harnesses=(), ran="m::a", found="m::a"):
        """Run run-kani.sh on package `demo`, whose harnesses all verify.

        Args:
            covers: What `cargo kani` prints about the covers of the first harness it runs.
            pins: The text of kani-expected.txt, or None for no such file.
            harnesses: The harness paths to name to the script.
            ran: The harnesses that `cargo kani` runs, separated by spaces.
            found: The harnesses that `cargo kani list` finds, or None if the package does not
                compile. The first is in the library, the second in a binary, and others check contracts.
        """
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        cargo = root / "bin/cargo"
        cargo.parent.mkdir()
        cargo.write_text(
            '#!/bin/sh\n[ "$1" = kani ] || exit 0\necho "cargo got: $*"\n'
            '[ "$2" = list ] || exec cat "$KANI_LOG"\n'
            'cp found.json kani-list.json || { echo "error[E0425]"; exit 1; }\n'
        )
        cargo.chmod(0o755)
        crate = root / "crates/demo"
        crate.mkdir(parents=True)
        if found is not None:
            names = found.split()
            (crate / "found.json").write_text(
                json.dumps(
                    {
                        "standard-harnesses": {
                            "crates/demo/src/lib.rs": names[:1],
                            "crates/demo/src/bin/other.rs": names[1:2],
                        },
                        "contract-harnesses": {"crates/demo/src/lib.rs": names[2:]},
                    }
                )
            )
        blocks = [
            f"Checking harness {name}...\n{covers if at == 0 else ''}VERIFICATION:- SUCCESSFUL\n"
            "Verification Time: 8.2s\n\n"
            for at, name in enumerate(ran.split())
        ]
        (root / "kani.log").write_text(
            f"{''.join(blocks)}Complete - {len(blocks)} successfully verified harnesses, "
            f"0 failures, {len(blocks)} total.\n"
        )
        if pins is not None:
            (root / "kani-expected.txt").write_text(pins + "\n")
        env = dict(
            os.environ,
            PATH=f"{cargo.parent}{os.pathsep}{os.environ['PATH']}",
            REPO_ROOT=str(root),
            KANI_LOG=str(root / "kani.log"),
            KANI_EXPECTED=str(root / "kani-expected.txt"),
        )
        result = subprocess.run(
            ["bash", str(ROOT / "tools/lint/scripts/run-kani.sh"), "demo", *harnesses],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertFalse((crate / "kani-list.json").exists(), "the script left Kani's list behind")
        return result

    def test_every_cover_satisfied_passes(self):
        result = self.run_kani(self.COVERED)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cargo got: kani --package demo\n", result.stdout)

    def test_an_unsatisfied_cover_fails_a_verified_harness(self):
        for line in (
            " ** 1 of 2 cover properties satisfied",
            " ** 1 of 2 cover properties satisfied (1 unreachable)",
        ):
            with self.subTest(line=line):
                result = self.run_kani(line + "\n")
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn(line.strip(), result.stderr)

    def test_a_cover_count_other_than_the_pin_fails(self):
        for covers in (" ** 1 of 1 cover properties satisfied\n", ""):
            with self.subTest(covers=covers):
                result = self.run_kani(covers)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("< demo m::a 2\n", result.stderr)

    def test_missing_or_malformed_pins_fail_even_with_no_covers(self):
        for pins in (None, "demo", "demo m::a", "demo m::a zero 9", "demo m::a 0 9\ndemo m::a 0 9"):
            with self.subTest(pins=pins):
                result = self.run_kani("", pins=pins)
                self.assertNotEqual(result.returncode, 0, result.stderr)

    def test_a_harness_without_covers_does_not_take_those_of_the_one_before(self):
        result = self.run_kani(self.COVERED, pins="demo m::a 2 9\ndemo m::b 0 9", ran="m::a m::b")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_harness_without_a_pin_fails_and_prints_the_line_to_add(self):
        result = self.run_kani(self.COVERED, pins="other m::a 2 9")
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("demo m::a 2 9\n", result.stdout)

    def test_a_pinned_harness_that_did_not_run_fails(self):
        pins = "demo m::a 2 9\ndemo m::b 0 1"
        for harnesses in ((), ("m::a", "m::b")):
            with self.subTest(harnesses=harnesses):
                result = self.run_kani(
                    self.COVERED, pins=pins, harnesses=harnesses, found="m::a m::b"
                )
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("< demo m::b 0\n", result.stderr)

    def test_with_names_the_pins_must_match_the_harnesses_kani_finds_before_any_runs(self):
        for pins, found, difference in (
            ("demo m::a 2 9", "m::a m::b", "> m::b\n"),
            ("demo m::a 2 9\ndemo m::b 0 1", "m::a m::b m::c", "> m::c\n"),
            ("demo m::a 2 9\nother m::b 0 1", "m::a m::b", "> m::b\n"),
            ("demo m::a 2 9\ndemo m::b 0 1", "m::a", "< m::b\n"),
            ("demo m::a 2 9\ndemo m::a 2 9", "m::a", "< m::a\n"),
            ("demo m::a 2 9", "", "< m::a\n"),
        ):
            with self.subTest(pins=pins, found=found):
                result = self.run_kani(self.COVERED, pins=pins, harnesses=["m::a"], found=found)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn(difference, result.stderr)
                self.assertNotIn("Checking harness", result.stdout)

    def test_a_crate_that_does_not_compile_for_the_list_fails_and_shows_why(self):
        result = self.run_kani(self.COVERED, harnesses=["m::a"], found=None)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertIn("error[E0425]", result.stdout)
        self.assertNotIn("Checking harness", result.stdout)

    def test_only_the_named_harnesses_run_and_need_their_pins(self):
        pins = "demo m::a 2 9\ndemo m::a2 0 1\ndemo m::b 0 1"
        result = self.run_kani(self.COVERED, pins=pins, harnesses=["m::a"], found="m::a m::a2 m::b")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cargo got: kani --package demo --exact --harness=m::a\n", result.stdout)

    def test_a_cover_message_that_quotes_the_summary_is_not_a_summary(self):
        quoted = '\t - Description: "1 of 9 cover properties satisfied"\n'
        result = self.run_kani(quoted + self.COVERED)
        self.assertEqual(result.returncode, 0, result.stderr)


class MacRrefTests(unittest.TestCase):
    # Stands in for R. It writes the colour count that crayon 1.5.3's num_ansi_colors() takes from
    # the environment: R_CLI_NUM_COLORS first, then NO_COLOR, then whether stdout is a terminal.
    # So it shows the environment rref.sh gives R, not what crayon makes of it. A corpus written
    # from a terminal shows that.
    R = (
        "#!/bin/sh\n"
        '[ "$3" = -e ] && exit 0\n'
        'if [ -n "${R_CLI_NUM_COLORS:-}" ]; then n=$R_CLI_NUM_COLORS\n'
        'elif [ -n "${NO_COLOR+set}" ]; then n=1\n'
        "elif [ -t 1 ]; then n=256\n"
        "else n=1\n"
        "fi\n"
        'echo "$n" > "$4"\n'
    )

    def rref(self, shasum=None, **env):
        """Start the stub R through rref.sh with stdout on a terminal.

        Args:
            shasum: Text of a stub shasum to put first on PATH, or None for the real one.
            **env: Variables added to the caller's environment.

        Returns:
            rref.sh's result and R's output path.
        """
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        r = root / "R/bin/exec/R"
        r.parent.mkdir(parents=True)
        r.write_text(self.R)
        r.chmod(0o755)
        (root / "R/lib").mkdir()
        (root / "R/lib/libRblas.0.dylib").write_bytes(b"reference BLAS")
        caller = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "R_CLI_NUM_COLORS")}
        caller.update(
            SUSIE_MACOS_R_HOME=str(root / "R"),
            SUSIE_MACOS_RBLAS_DIR=str(root / "blas"),
            SUSIE_MACOS_RLIB=str(root / "rlib"),
            **env,
        )
        if shasum is not None:
            stub = root / "bin/shasum"
            stub.parent.mkdir()
            stub.write_text(shasum)
            stub.chmod(0o755)
            caller["PATH"] = f"{stub.parent}{os.pathsep}{caller['PATH']}"
        primary, terminal = pty.openpty()
        self.addCleanup(os.close, primary)
        self.addCleanup(os.close, terminal)
        result = subprocess.run(
            ["bash", str(ROOT / "oracle/macos/rref.sh"), "-f", str(root / "colours")],
            stdout=terminal,
            stderr=subprocess.PIPE,
            text=True,
            env=caller,
            check=False,
        )
        return result, root / "colours"

    def colours(self, **env):
        """Return the colour count the stub R sees when rref.sh starts it from a terminal."""
        result, out = self.rref(**env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return out.read_text().strip()

    def test_a_shasum_that_fails_stops_rref_before_r(self):
        # Two empty hashes compare equal, so a missing shasum must not pass the BLAS comparison.
        # pipefail catches the third stub and only the empty-hash check catches the second.
        stubs = {
            "missing": "#!/bin/sh\necho 'shasum: not installed' >&2\nexit 127\n",
            "silent": "#!/bin/sh\nexit 0\n",
            "failing with output": '#!/bin/sh\necho "0123abcd  $3"\nexit 1\n',
        }
        for name, stub in stubs.items():
            with self.subTest(shasum=name):
                result, out = self.rref(shasum=stub)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cannot hash", result.stderr)
                self.assertFalse(out.exists())

    def test_r_started_from_a_colour_terminal_gets_no_colour(self):
        self.assertEqual(self.colours(), "1")

    def test_a_colour_count_in_the_callers_environment_does_not_reach_r(self):
        self.assertEqual(self.colours(R_CLI_NUM_COLORS="256"), "1")


MAC_R = Path("/Library/Frameworks/R.framework/Resources/bin/exec/R")


@unittest.skipUnless(MAC_R.exists(), "needs CRAN's R framework, which the macOS oracle runs")
class MacFreshRTests(unittest.TestCase):
    def test_a_fresh_r_loads_the_reference_blas_copy(self):
        # Real R through rref.sh, then a child started as oracle/R/mrash.R starts one for a case
        # that needs a fresh Armadillo stream. The child must load the same copy as its parent.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        script = root / "child.R"
        script.write_text(
            f'source("{ROOT / "oracle/R/mrash.R"}")\n'
            f'out <- "{root / "blas"}"\n'
            "run_fresh_r(\"writeLines(extSoftVersion()[['BLAS']], commandArgs(TRUE)[1])\", out)\n"
            "cat(readLines(out))\n"
        )
        caller = {k: v for k, v in os.environ.items() if k != "SUSIE_RSCRIPT"}
        caller.update(
            SUSIE_MACOS_RBLAS_DIR=str(root / "rblas"), SUSIE_MACOS_RLIB=str(root / "rlib")
        )
        result = subprocess.run(
            ["bash", str(ROOT / "oracle/macos/rref.sh"), "-f", str(script)],
            capture_output=True,
            text=True,
            env=caller,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            os.path.realpath(result.stdout.strip()), os.path.realpath(root / "rblas/libRblas.dylib")
        )


if __name__ == "__main__":
    unittest.main()
