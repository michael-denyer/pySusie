"""Validate and compare the numeric results printed by the performance probes."""

import json
import math
import sys

FIELDS = {
    "elbo": ("niter", "elbo"),
    "panels": ("niter", "elbo", "omega"),
    "objective": ("niter", "objective"),
    "samples": ("nonzero", "largest"),
    "outcome": ("rows", "h4"),
}
COUNT_FIELDS = {"niter", "nonzero", "rows"}


def number(field: str, token: str) -> int | float:
    """Read a JSON integer count or a finite double that can go into the JSON report."""
    value = json.loads(token)
    if field in COUNT_FIELDS:
        if type(value) is int and value >= 0:
            return value
        raise ValueError("expected a nonnegative integer")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def measurements(fields: tuple[str, ...], producer: str, output: str) -> dict[str, int | float]:
    keys = {f"{producer}_{field}": field for field in fields}
    values: dict[str, int | float] = {}
    for line in output.splitlines():
        parts = line.split()
        if not parts or parts[0] not in keys:
            continue
        key = parts[0]
        field = keys[key]
        if len(parts) != 2 or field in values:
            raise ValueError(f"{key} must report exactly one value")
        try:
            values[field] = number(field, parts[1])
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{key} has invalid value {parts[1]!r}: {error}") from error
    missing = set(fields).difference(values)
    if missing:
        raise ValueError(f"{producer} did not report {', '.join(sorted(missing))}")
    return values


def matches(field: str, expected: float, actual: float) -> bool:
    if field == "h4":
        # coloc permits a relative difference of at most 1e-12 against the oracle.
        return abs(actual - expected) <= 1e-12 * abs(expected)
    return actual == expected


def main(args: list[str]) -> int:
    if len(args) < 5 or len(args) % 2 == 0 or args[0] not in FIELDS:
        print(
            "usage: perf-compare.py <kind> <producer> <output> <producer> <output> ...",
            file=sys.stderr,
        )
        return 2
    fields = FIELDS[args[0]]
    reports = zip(args[1::2], args[2::2], strict=True)
    try:
        producer, output = next(reports)
        expected = measurements(fields, producer, output)
        for producer, output in reports:
            actual = measurements(fields, producer, output)
            for field in fields:
                if not matches(field, expected[field], actual[field]):
                    raise ValueError(
                        f"{producer}_{field} is {actual[field]}, expected {expected[field]}"
                    )
    except ValueError as error:
        print(f"performance result: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
