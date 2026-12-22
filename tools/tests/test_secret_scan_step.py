"""The "Scan new commits" step of gitleaks.yml, run on scratch repositories.

gitleaks 8.30.1 reads only what `git log` shows it, and can report no leaks and exit 0 when that
`git log` fails. The gitleaks here saves what `git log` shows it and always exits 0, so a test fails
unless the step itself covers the gap.
"""

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github/workflows/gitleaks.yml").read_text()
STEP = textwrap.dedent(WORKFLOW.partition("- name: Scan new commits")[2].partition("run: |\n")[2])
GIT = shutil.which("git")

GITLEAKS = """\
#!/bin/bash
for arg in "$@"; do
  case $arg in --log-opts=*) opts=${arg#--log-opts=} ;; esac
done
git -C "${!#}" log -p -U0 $opts > "$SHOWN"
exit 0
"""
# A git whose `log`, or only its `log --name-status`, prints LOG_STDERR and exits with LOG_STATUS.
FAKE_GIT = """\
#!/bin/bash
case " $* " in
  *" log "*"$LOG_MATCH"*)
    printf '%s\\n' "$LOG_STDERR" >&2
    [ "$LOG_STATUS" = 0 ] || exit "$LOG_STATUS"
    ;;
esac
exec "$REAL_GIT" "$@"
"""
LINES = "line\n" * 20


def active_commands(log):
    """Returns the names of the workflow commands that the Actions runner would act on."""
    found, token = [], None
    for line in re.split(r"\r\n|\r|\n", log):
        match = re.match(r"\s*::([^\s:]+).*?::(.*)", line) or re.search(r"##\[([^\s\]]+)(.*)", line)
        if not match:
            continue
        name, data = match.groups()
        if token:
            token = None if name == token else token
        elif name == "stop-commands":
            token = data
        else:
            found.append(name)
    return found


class SecretScanStepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.repo = self.dir / "repo"
        self.bin = self.dir / "bin"
        self.repo.mkdir()
        self.bin.mkdir()
        self.env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.dir),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        self.install("gitleaks", GITLEAKS)
        self.git("init", "--initial-branch=main")
        self.base = self.commit("a.txt", "first\n")

    def install(self, name, text):
        path = self.bin / name
        path.write_text(text)
        path.chmod(0o755)

    def git(self, *args):
        done = subprocess.run(
            [GIT, *args], cwd=self.repo, env=self.env, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit(self, name, text):
        (self.repo / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def scan(self, base=None, log_stderr=None, log_status=0, log_match=""):
        """Runs the step as GitHub does; returns its exit code, its log and what gitleaks saw."""
        shown = self.dir / "shown"
        env = {
            **self.env,
            "BASE_SHA": self.base if base is None else base,
            "POLICY_REF": self.base,
            "RUNNER_TEMP": str(self.dir),
            "SHOWN": str(shown),
        }
        if log_stderr is not None:
            self.install("git", FAKE_GIT)
            env |= {
                "REAL_GIT": GIT,
                "LOG_STDERR": log_stderr,
                "LOG_STATUS": str(log_status),
                "LOG_MATCH": log_match,
            }
        script = self.dir / "step.sh"
        script.write_text(STEP)
        done = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
            check=False,
            cwd=self.repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return done.returncode, done.stdout, shown.read_text() if shown.exists() else None

    def assert_refused(self, result, message):
        code, log, shown = result
        self.assertNotEqual(code, 0, log)
        self.assertIsNone(shown, "gitleaks ran")
        self.assertIn(f"::error::{message}", log)
        self.assertEqual(active_commands(log), ["error"])

    def test_only_commits_after_the_base_are_shown(self):
        self.commit("b.txt", "second\n")
        code, log, shown = self.scan()
        self.assertEqual(code, 0, log)
        self.assertIn("+second", shown)
        self.assertNotIn("+first", shown)
        self.assertEqual(active_commands(log), [])

    def test_the_full_history_is_shown_without_a_known_base(self):
        self.commit("b.txt", "second\n")
        code, log, shown = self.scan(base="0" * 40)
        self.assertEqual(code, 0, log)
        self.assertIn("+first", shown)
        self.assertIn("+second", shown)

    def test_a_file_that_holds_a_nul_byte_is_shown(self):
        self.commit("data.bin", "\0\nhidden\n")
        code, log, shown = self.scan()
        self.assertEqual(code, 0, log)
        self.assertIn("+hidden", shown)

    def test_a_failing_git_log_fails_the_step(self):
        self.assert_refused(self.scan(log_stderr="fatal: broken", log_status=128), "git log")

    def test_an_unknown_git_message_fails_the_step(self):
        self.assert_refused(self.scan(log_stderr="warning: something new"), "git log")

    def test_a_git_message_that_gitleaks_tolerates_passes(self):
        warning = "::add-mask::x inexact rename detection was skipped due to too many files."
        code, log, shown = self.scan(log_stderr=warning)
        self.assertEqual(code, 0, log)
        self.assertIsNotNone(shown)
        self.assertIn(warning, log)
        self.assertEqual(active_commands(log), [])

    def test_failing_to_list_the_file_names_fails_the_step(self):
        result = self.scan(log_stderr="fatal: broken", log_status=128, log_match="--name-status")
        self.assert_refused(result, "git log")

    def test_a_name_that_ends_in_a_backslash_fails_the_step(self):
        added = self.commit("##[warning]\\", LINES)
        with self.subTest("added"):
            self.assert_refused(self.scan(), "gitleaks cannot scan")
        edited = self.commit("##[warning]\\", LINES + "more\n")
        with self.subTest("edited"):
            self.assert_refused(self.scan(base=added), "gitleaks cannot scan")
        self.git("mv", "##[warning]\\", "plain.txt")
        renamed = self.commit("plain.txt", LINES + "more\nstill more\n")
        with self.subTest("renamed to an ordinary name"):
            self.assert_refused(self.scan(base=edited), "gitleaks cannot scan")
        self.git("mv", "plain.txt", "again\\")
        self.git("commit", "-m", "rename")
        with self.subTest("renamed from an ordinary name"):
            self.assert_refused(self.scan(base=renamed), "gitleaks cannot scan")

    def test_deleting_a_name_that_ends_in_a_backslash_passes(self):
        base = self.commit("old\\", LINES)
        self.git("rm", "old\\")
        self.git("commit", "-m", "delete")
        code, log, _ = self.scan(base=base)
        self.assertEqual(code, 0, log)

    def test_a_backslash_inside_a_name_passes(self):
        self.commit('mid\\dle "\\\n.txt', LINES)
        code, log, _ = self.scan()
        self.assertEqual(code, 0, log)


if __name__ == "__main__":
    unittest.main()
