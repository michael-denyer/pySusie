"""Run a Rust test command and require an explicit number of passing, non-ignored tests.

    python3 tools/require-tests.py <expected-count> <command> [arg ...]

Cargo exits successfully when a test filter selects nothing. Corpus lanes must fail that case,
including when their selected test has been renamed or removed. Output is streamed unchanged.
"""

from __future__ import annotations

import re
import subprocess
import sys

RESULT = re.compile(r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored; 0 measured;")


def main(expected: int, command: list[str]) -> int:
    if expected < 1:
        raise ValueError("expected test count must be positive")
    passed = 0
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            match = RESULT.match(line)
            if match:
                passed += int(match[1])
        status = process.wait()
    if status != 0 or passed != expected:
        print(
            f"FAIL: expected {expected} passing tests, observed {passed}; command exit {status}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2:]))
