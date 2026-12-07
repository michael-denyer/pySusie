"""Check formal/vectors/cs.json against the Lean models in formal/lean/Model.

Usage: python3 formal/vectors/check_cs.py [--keep FILE]

Every double in the vectors is an exact rational, so the Lean definitions can run on R's inputs
exactly. This script

1. checks R's floating-point sums against an emulation of x87 extended precision: each row's
   `cumsum(sort(x, decreasing = TRUE))` and each set's claimed coverage `sum(x[members])` must
   equal a 64-bit-significand running sum rounded once to double, bit for bit. It also reports
   the rows where plain double accumulation would have given a different `n`;
2. writes a Lean file of `#guard` checks and runs it with `lake env lean` in formal/lean:
   - `CredibleSet.order`, `nWith` and `membersWith`, fed R's own cumulative sums, equal R's
     `order`, `n_in_CS_x` and `which(in_CS_x(...) != 0)` for every row;
   - `CredibleSet.nInCS` in exact arithmetic equals R's `n` except on the rows where exact and
     rounded prefix sums fall on different sides of the coverage, which this script finds
     itself; there the guard requires the two to differ;
   - `CsDedup.getCS` over those per-row sets equals R's `cs` with `cs_index`, in order, for every
     case, and in exact arithmetic for every case without such a row;
   - `Pip.pipMatrix` equals R's PIP bit for bit on the cases R computes exactly (dyadic alphas).

Exit 0 on agreement, 1 on any disagreement, 3 when lake is unavailable.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAN = HERE.parent / "lean"
VECTORS = HERE / "cs.json"


def f64(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def bits_of(x: float) -> str:
    return struct.pack(">d", x).hex()


def round_bits(x: Fraction, p: int) -> Fraction:
    """Round to nearest, ties to even, at p significant bits (normal numbers only)."""
    if x == 0:
        return x
    sign = -1 if x < 0 else 1
    x = abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** e > x:
        e -= 1
    if Fraction(2) ** (e + 1) <= x:
        e += 1
    q = x / Fraction(2) ** (e - p + 1)
    n, r = divmod(q.numerator, q.denominator)
    frac = Fraction(r, q.denominator)
    if frac > Fraction(1, 2) or (frac == Fraction(1, 2) and n % 2 == 1):
        n += 1
    return sign * n * Fraction(2) ** (e - p + 1)


def x87_running(xs: list[float]) -> list[float]:
    """R's cumsum and sum on x86_64: a long double accumulator, each partial sum stored as double."""
    s, out = Fraction(0), []
    for v in xs:
        s = round_bits(s + Fraction(v), 64)
        out.append(float(round_bits(s, 53)))
    return out


def double_running(xs: list[float]) -> list[float]:
    s, out = 0.0, []
    for v in xs:
        s += v
        out.append(s)
    return out


def q(x: float) -> str:
    fr = Fraction(x)
    return (
        f"({fr.numerator} : ℚ)" if fr.denominator == 1 else f"({fr.numerator}/{fr.denominator} : ℚ)"
    )


def qlist(xs) -> str:
    return "[" + ", ".join(q(x) for x in xs) + "]"


def nlist(xs) -> str:
    return "[" + ", ".join(str(n) for n in xs) + "]"


def opt(x) -> str:
    return "none" if x is None else f"some {x}"


class Failure(Exception):
    pass


def n_from(cums, c) -> int:
    return sum(1 for v in cums if v < c) + 1


def check_case(case: dict, guards: list[str], stats: dict) -> None:
    cid = case["id"]
    inp = case["inputs"]
    rows = [[f64(b) for b in r] for r in inp["alpha"]]
    p = len(rows[0])
    cov = f64(inp["coverage"])
    effects = case["effects"]
    has_corr = inp["X"] is not None or inp["Xcorr"] is not None
    V = None if inp["V"] is None else [f64(b) for b in inp["V"]]
    vkeep = [True] * len(rows) if V is None else [v > 1e-9 for v in V]
    null_index = inp["null_index"]

    r_cums, boundary = [], False
    for row_no, (x, e) in enumerate(zip(rows, effects), start=1):
        sorted_r = [f64(b) for b in e["sorted"]]
        if sorted(x, reverse=True) != sorted_r:
            raise Failure(
                f"{cid} L{row_no}: sort(x, decreasing = TRUE) is not the descending values"
            )
        cums = [f64(b) for b in e["cumsum"]]
        if [bits_of(v) for v in x87_running(sorted_r)] != e["cumsum"]:
            raise Failure(f"{cid} L{row_no}: R's cumsum is not an x87 long-double running sum")
        if n_from(double_running(sorted_r), cov) != e["n"]:
            stats["double_differs"].append(f"{cid} L{row_no}")
        if n_from(cums, cov) != e["n"]:
            raise Failure(f"{cid} L{row_no}: n_in_CS_x is not sum(cumsum < coverage) + 1")
        members = e["members"]
        claimed = x87_running([x[i - 1] for i in members])[-1]
        if bits_of(claimed) != e["claimed_coverage"]:
            raise Failure(f"{cid} L{row_no}: claimed coverage is not an x87 sum over the members")
        r_cums.append(cums)

        # Exact arithmetic: prefix sums of the exact rationals.
        acc, exact = Fraction(0), []
        for v in sorted_r:
            acc += Fraction(v)
            exact.append(acc)
        n_exact = n_from(exact, Fraction(cov))
        row, rc = qlist(x), qlist(cums)
        guards.append(f"#guard CredibleSet.order {row} == {nlist(i - 1 for i in e['order'])}")
        guards.append(f"#guard CredibleSet.nWith {rc} {q(cov)} == {e['n']}")
        guards.append(
            f"#guard CredibleSet.membersWith {rc} {row} {q(cov)} == {nlist(i - 1 for i in members)}"
        )
        if n_exact == e["n"]:
            guards.append(f"#guard CredibleSet.nInCS {row} {q(cov)} == {e['n']}")
        else:
            boundary = True
            stats["exact_differs"].append(f"{cid} L{row_no} (exact n {n_exact}, R n {e['n']})")
            guards.append(f"#guard CredibleSet.nInCS {row} {q(cov)} != {e['n']}")
            guards.append(f"#guard CredibleSet.nInCS {row} {q(cov)} == {n_exact}")

    # R's returned sets, with their 1-based effect indices, in output order.
    sets = case["expected"]["sets"]
    if sets["cs"] is None:
        expected = "none"
    else:
        idx = [int(re.fullmatch(r"L(\d+)", s["name"]).group(1)) for s in sets["cs"]]
        if sets["cs_index"] is not None and sets["cs_index"] != idx:
            raise Failure(f"{cid}: cs names {idx} disagree with cs_index {sets['cs_index']}")
        claimed = [effects[i - 1]["claimed_coverage"] for i in idx]
        if sets["coverage"] != claimed:
            raise Failure(f"{cid}: returned coverage is not each set's claimed coverage")
        expected = (
            "some ["
            + ", ".join(f"({i}, {nlist(s['members'])})" for i, s in zip(idx, sets["cs"]))
            + "]"
        )

    def threshold(name):
        b = inp[name]
        if b is None:
            return None
        t = f64(b)
        return q(t * t if inp["squared"] else t)

    pur = []
    for e in effects:
        tri = [f64(b) for b in e["purity"]] if e["purity"] is not None else [0.0, 0.0, 0.0]
        pur.append(f"({q(tri[0])}, {q(tri[1])}, {q(tri[2])})")
    rows_l = "[" + ", ".join(qlist(x) for x in rows) + "]"
    cums_l = "[" + ", ".join(qlist(c) for c in r_cums) + "]"
    exact_l = f"({rows_l}).map (fun x => CredibleSet.cumsum (CredibleSet.sortDesc x))"
    vk = "[" + ", ".join("true" if b else "false" for b in vkeep) + "]"
    tail = (
        f"{null_index} {'true' if inp['dedup'] else 'false'} {'true' if has_corr else 'false'} "
        f"({opt(threshold('min_abs_corr'))}) ({opt(threshold('median_abs_corr'))})"
    )
    pur_l = "[" + ", ".join(pur) + "]"
    guards.append(f"-- {cid}")
    guards.append(
        f"#guard CsDedup.getCS (CsDedup.effectsOf {rows_l} {cums_l} {q(cov)} {vk} "
        f"{pur_l}) {tail} == {expected}"
    )
    op = "!=" if boundary else "=="
    guards.append(
        f"#guard CsDedup.getCS (CsDedup.effectsOf {rows_l} ({exact_l}) {q(cov)} {vk} "
        f"{pur_l}) {tail} {op} {expected}"
    )

    pip = [f64(b) for b in case["expected"]["pip"]]
    if not all(0 <= v <= 1 for v in pip):
        raise Failure(f"{cid}: a PIP lies outside [0, 1]")
    if case["pip_exact"]:
        guards.append(f"#guard Pip.pipMatrix {rows_l} {vk} {null_index} {p} == {qlist(pip)}")
        stats["pip_exact"] += 1


def main(argv: list[str]) -> int:
    keep = Path(argv[argv.index("--keep") + 1]) if "--keep" in argv else None
    data = json.loads(VECTORS.read_text())
    if data.get("format") != "susie-formal-cs" or data.get("format_version") != 1:
        print("FAIL cs.json: unknown format")
        return 1
    guards = [
        "import Model.CsDedup",
        "import Model.Pip",
        "import Mathlib.Algebra.Order.Ring.Rat",
        "import Mathlib.Algebra.Field.Rat",
        "",
    ]
    stats = {"exact_differs": [], "double_differs": [], "pip_exact": 0}
    try:
        for case in data["cases"]:
            check_case(case, guards, stats)
    except Failure as err:
        print(f"FAIL cs {err}")
        return 1
    n_rows = sum(len(c["effects"]) for c in data["cases"])
    print(
        f"PASS cs arithmetic: {len(data['cases'])} cases, {n_rows} rows; every cumsum and claimed "
        "coverage equals an x87 long-double running sum bit for bit"
    )
    print("  rows where exact arithmetic gives another n: " + "; ".join(stats["exact_differs"]))
    print(
        "  rows where double accumulation would give another n: "
        + ("; ".join(stats["double_differs"]) or "none")
    )

    if shutil.which("lake") is None:
        print("UNAVAILABLE lake is not on PATH; install elan")
        return 3
    work = Path(tempfile.mkdtemp(prefix="cs-replay."))
    src = work / "CsReplay.lean"
    src.write_text("\n".join(guards) + "\n")
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(src)], cwd=LEAN, capture_output=True, text=True, check=False
        )
    finally:
        if keep is not None:
            shutil.copy(src, keep)
        shutil.rmtree(work)
    out = (proc.stdout + proc.stderr).strip()
    n_guards = sum(1 for g in guards if g.startswith("#guard"))
    if proc.returncode != 0 or "error" in out:
        print(out[-4000:])
        print(f"FAIL cs replay: lake env lean exited {proc.returncode}")
        return 1
    print(
        f"PASS cs replay: {n_guards} Lean #guard checks agree with R "
        f"({stats['pip_exact']} exact PIP cases)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
