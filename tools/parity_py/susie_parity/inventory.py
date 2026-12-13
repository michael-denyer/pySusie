"""Planned cases and completed reports shared by comparison and bit-flip lanes."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path


def _planned(directory: Path) -> tuple[str, list[str] | None]:
    index = directory / "cases.json"
    if index.exists() or directory.name.startswith("seed-"):
        cases = json.loads(index.read_text())["cases"]
        return "cases.json", [item["id"] for item in cases]

    # Native generators leave locks beside corpus/. Container runs use the committed
    # inventory. Compare IDs only, since the two platforms have different byte hashes.
    locks = directory.parent.parent / "corpus-lock"
    if not locks.is_dir():
        locks = Path(__file__).resolve().parents[3] / "oracle/corpus-lock"
    if directory.parent.name == "corpus" and locks.is_dir():
        lock = locks / f"{directory.name}.lock"
        paths = (line.split(maxsplit=1)[1] for line in lock.read_text().splitlines())
        return "lock", [
            Path(path).parent.name
            for path in paths
            if path.startswith(directory.name + "/") and path.endswith("/manifest.json")
        ]
    # An archived fixture may have a seed prefix absent from the original case ID.
    return "unchecked", None


def checked_cases(directory: Path, expected_count: int | None = None) -> tuple[str, list[Path]]:
    source, planned = _planned(directory)
    cases = sorted(path.parent for path in directory.glob("*/manifest.json"))
    if expected_count is not None and (planned is None or len(planned) != expected_count):
        raise ValueError(f"{directory}: expected {expected_count} declared cases")
    if planned is not None:
        wanted = set(planned)
        found = {case.name for case in cases}
        if len(wanted) != len(planned):
            raise ValueError(f"{directory}: duplicate case IDs in {source}")
        if wanted != found:
            raise ValueError(
                f"{directory}: missing cases {sorted(wanted - found)}, "
                f"unexpected cases {sorted(found - wanted)}"
            )
        for case in cases:
            case_id = json.loads((case / "manifest.json").read_text())["case_id"]
            if case_id != case.name:
                raise ValueError(f"{case}: manifest case_id is {case_id!r}")
    if not cases:
        raise FileNotFoundError(f"{directory} holds no cases")
    return source, cases


def publish(path: Path, report: dict) -> None:
    """Publish only a complete JSON file, including when comparisons failed."""
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(path)
