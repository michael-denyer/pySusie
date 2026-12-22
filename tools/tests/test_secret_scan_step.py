"""The "Scan new commits" step of gitleaks.yml, run on scratch repositories.

gitleaks 8.30.1 reads only what `git log` shows it, and can report no leaks and exit 0 when that
`git log` fails. The gitleaks here saves what `git log` shows it and exits with GITLEAKS_STATUS, so a
test fails unless the step itself covers the gap.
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
exit "$GITLEAKS_STATUS"
"""
# A git whose `log` with the option LOG_OPTION prints LOG_STDERR and exits with LOG_STATUS.
FAKE_GIT = """\
#!/bin/bash
case " $* " in
  *" log"*" $LOG_OPTION "*)
    printf '%s' "$LOG_STDERR" >&2
    [ "$LOG_STATUS" = 0 ] || exit "$LOG_STATUS"
    ;;
esac
exec "$TEST_GIT" "$@"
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

    def scan(self, base=None, gitleaks_status=0, log_option=None, log_stderr="", log_status=0):
        """Runs the step as GitHub does; returns its exit code, its log and what gitleaks saw."""
        shown = self.dir / "shown"
        env = {
            **self.env,
            "BASE_SHA": self.base if base is None else base,
            "POLICY_REF": self.base,
            "RUNNER_TEMP": str(self.dir),
            "SHOWN": str(shown),
            "GITLEAKS_STATUS": str(gitleaks_status),
        }
        if log_option:
            self.install("git", FAKE_GIT)
            env |= {
                "TEST_GIT": GIT,
                "LOG_OPTION": log_option,
                "LOG_STDERR": log_stderr,
                "LOG_STATUS": str(log_status),
            }
        script = self.dir / "step.sh"
        script.write_text(STEP)
        done = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
            check=False,
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        # The runner reads stderr on its own, so it could act on a command there.
        self.assertEqual(done.stderr, "")
        return done.returncode, done.stdout, shown.read_text() if shown.exists() else None

    def assert_shown(self, result, *lines):
        code, log, shown = result
        self.assertEqual(code, 0, log)
        for line in lines:
            self.assertIn(f"\n+{line}\n", shown)
        self.assertEqual(active_commands(log), [])

    def assert_refused(self, result, message):
        code, log, _ = result
        self.assertNotEqual(code, 0, log)
        self.assertIn(f"\n::error::{message}", log)
        self.assertEqual(active_commands(log), ["error"])

    def test_only_commits_after_the_base_are_shown(self):
        self.commit("b.txt", "second\n")
        result = self.scan()
        self.assert_shown(result, "second")
        self.assertNotIn("+first", result[2])

    def test_every_branch_is_shown_without_a_known_base(self):
        self.git("checkout", "-b", "other")
        self.commit("b.txt", "second\n")
        self.git("checkout", "main")
        self.assert_shown(self.scan(base="0" * 40), "first", "second")

    def test_a_change_made_while_merging_is_shown(self):
        self.git("checkout", "-b", "side")
        self.commit("b.txt", "second\n")
        self.git("checkout", "main")
        self.commit("c.txt", "third\n")
        self.git("merge", "--no-commit", "--no-ff", "side")
        self.commit("d.txt", "in the merge\n")
        self.assert_shown(self.scan(), "in the merge")

    def test_a_file_that_holds_a_nul_byte_is_shown(self):
        self.commit("data.bin", "\0\nhidden\n")
        self.assert_shown(self.scan(), "hidden")

    def test_a_renamed_file_is_shown(self):
        base = self.commit("image.svg", LINES + "hidden\n")
        self.git("mv", "image.svg", "config.env")
        self.git("commit", "-m", "rename")
        self.assert_shown(self.scan(base=base), "hidden")

    def test_a_leak_fails_the_step(self):
        code, log, _ = self.scan(gitleaks_status=1)
        self.assertEqual(code, 1, log)

    def test_a_failing_git_log_fails_the_step(self):
        self.assert_refused(self.scan(log_option="-p", log_status=128), "git log failed")

    def test_a_message_from_git_log_fails_the_step(self):
        result = self.scan(log_option="-p", log_stderr="::add-mask::something new\n")
        self.assertIn("::add-mask::something new", result[1])
        self.assert_refused(result, "git log failed")

    def test_failing_to_list_the_file_names_fails_the_step(self):
        result = self.scan(log_option="--name-only", log_status=128)
        self.assert_refused(result, "git log could not list")

    def test_a_name_that_ends_in_a_backslash_fails_the_step(self):
        added = self.commit("##[warning]\\", LINES)
        with self.subTest("added"):
            self.assert_refused(self.scan(), "gitleaks cannot scan")
        self.commit("##[warning]\\", LINES + "more\n")
        with self.subTest("edited"):
            self.assert_refused(self.scan(base=added), "gitleaks cannot scan")

    def test_removing_a_name_that_ends_in_a_backslash_passes(self):
        base = self.commit("old\\", LINES + "hidden\n")
        self.git("mv", "old\\", "new.txt")
        self.git("commit", "-m", "rename")
        self.assert_shown(self.scan(base=base), "hidden")

    def test_a_backslash_inside_a_name_passes(self):
        self.commit('mid\\dle "\\\n.txt', "hidden\n")
        self.assert_shown(self.scan(), "hidden")


if __name__ == "__main__":
    unittest.main()
