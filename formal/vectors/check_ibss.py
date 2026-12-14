"""Check formal/vectors/ibss_control.json against formal/tla/IBSSLoop.tla.

Usage: python3 formal/vectors/check_ibss.py <formal-verify skill dir> [--mutants FILE] [--keep DIR]

The vectors hold R's inputs, the arithmetic R compared (ELBO diffs, and at each check the
alpha/PIP state diff against every history entry, lag 1 first), and R's control-flow outcomes. This script

1. checks what plain IEEE double arithmetic can confirm: the ELBO diffs, the returned ELBO
   vector, the final sigma2 count, the exact text of every message, and each cycle average as a
   left-to-right sum divided by the lag;
2. builds a replay IBSSInputs module whose arithmetic comes from those numbers, and an
   IBSSReplay module whose AgreesWithR invariant requires the loop's iteration count,
   convergence flag and reason, final alpha, messages, and per-step trace (sigma2 seen by
   each fit, alpha history after each check) to equal R's;
3. runs every case through IBSSLoop in one model-checker run with the skill's tlc-matrix.sh,
   together with the exploration invariants and the Termination property. The checker is the one
   TLC_ENGINE names, everystate when it is unset or blank;
4. with --mutants, applies each plausible port bug in that file to a copy of IBSSLoop.tla and
   requires the replay to reject it, which shows the vectors can tell those bugs apart.

It never feeds R's control-flow outcomes into the model's inputs. Exit 0 on agreement, 1 on any
disagreement, 3 when the model checker is unavailable.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TLA_DIR = HERE.parent / "tla"
VECTORS = HERE / "ibss_control.json"


def f64(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def bits_of(x: float) -> str:
    return struct.pack(">d", x).hex()


def mat(rows: list[list[str]]) -> list[list[float]]:
    return [[f64(b) for b in r] for r in rows]


def mat_bits(m: list[list[float]]) -> list[list[str]]:
    return [[bits_of(x) for x in r] for r in m]


def tla_str(s: str) -> str:
    return '"' + s + '"'


def tla_set(items) -> str:
    return "{" + ", ".join(items) + "}"


def tla_seq(items) -> str:
    return "<<" + ", ".join(items) + ">>"


def tla_bool(b: bool) -> str:
    return "TRUE" if b else "FALSE"


class Failure(Exception):
    pass


def reason_tla(r: str | None) -> str:
    if r is None:
        return '[kind |-> "none", lag |-> 0]'
    if r == "alpha_pip_fixed_point":
        return '[kind |-> "fixed", lag |-> 1]'
    m = re.fullmatch(r"alpha_pip_cycle_(\d+)", r)
    if m:
        return f'[kind |-> "cycle", lag |-> {int(m.group(1))}]'
    if re.fullmatch(r"lambda_infl_changed\(.+\)", r):
        return '[kind |-> "lambda", lag |-> 0]'
    raise Failure(f"unknown convergence_reason {r!r}")


def diff_class(d: float, tol: float) -> str:
    if not math.isfinite(d):
        return "fail"
    if d < -tol:
        return "dec"
    if 0 <= d < tol:
        return "conv"
    return "other"


def check_case(case: dict) -> dict:
    """Run the arithmetic checks on one case and return what the replay modules need."""
    cid = case["id"]
    p = case["params"]
    tol = f64(p["tol"])
    max_iter = p["max_iter"]
    window = p["pip_stall_window"] if p["pip_stall_window"] is not None else 5
    script = case["script"]
    exp = case["expected"]
    niter = exp["niter"]
    events = exp["events"]
    tokens = {name: mat(rows) for name, rows in case["derived"]["tokens"].items()}

    # ELBO diffs: elbo[i] - prev_elbo, with prev_elbo = -Inf before iteration 1.
    elbo = [f64(s["elbo"]) for s in script]
    diffs = [elbo[0] - (-math.inf)] + [elbo[i] - elbo[i - 1] for i in range(1, len(elbo))]
    r_diffs = [f64(b) for b in case["derived"]["elbo_diff"]]
    if len(r_diffs) != niter:
        raise Failure(f"{cid}: {len(r_diffs)} recorded ELBO diffs for {niter} iterations")
    for i, (mine, theirs) in enumerate(zip(diffs, r_diffs), start=1):
        agree = (math.isnan(mine) and math.isnan(theirs)) or bits_of(mine) == bits_of(theirs)
        if not agree:
            raise Failure(f"{cid}: ELBO diff at iteration {i} is {theirs!r} in R, {mine!r} here")
    # The class of elbo[i] - elbo[j] for every pair, j = 0 meaning the initial -Inf, so a model
    # that diffs against the wrong previous value reads a different class.
    prev = [-math.inf] + elbo
    classes = [[diff_class(e - q, tol) for q in prev] for e in elbo]

    # model$elbo is elbo[2:(iter + 1)]: the scripted values, bit for bit, NA payloads included.
    if exp["elbo"] != [s["elbo"] for s in script[:niter]]:
        raise Failure(f"{cid}: returned ELBO vector is not the first niter scripted values")

    # sigma2 starts at 1 and each update_model_variance adds 1.
    updates = f64(exp["sigma2"]) - 1
    n_var = sum(1 for e in events if e["event"] == "variance")
    if updates != n_var:
        raise Failure(f"{cid}: sigma2 - 1 = {updates} but {n_var} variance updates")

    # Messages: exact text, mapped to the model's abstract messages.
    msgs = []
    for m in exp["messages"]:
        text, cls = m["text"], m["class"]
        hit = re.fullmatch(
            r"WARNING: Iteration (\d+) produced an NA/infinite ELBO value\. "
            r"Using pip-based convergence this iteration\.\n",
            text,
        )
        if hit and cls == "message":
            msgs.append(("nonfinite", int(hit.group(1))))
            continue
        hit = re.fullmatch(r"WARNING: ELBO decreased by (\S+) at iteration (\d+)\n", text)
        if hit and cls == "message":
            i = int(hit.group(2))
            want = "%.2e" % (-diffs[i - 1])
            if hit.group(1) != want:
                raise Failure(f"{cid}: decrease message says {hit.group(1)}, -diff is {want}")
            msgs.append(("decrease", i))
            continue
        if (
            cls == "message"
            and text == f"WARNING: IBSS algorithm did not converge in {max_iter} iterations!\n"
        ):
            msgs.append(("noconv_message", max_iter))
            continue
        if (
            cls == "warning"
            and text == f"IBSS algorithm did not converge in {max_iter} iterations!"
        ):
            msgs.append(("noconv_warning", max_iter))
            continue
        raise Failure(f"{cid}: unrecognised {cls} {text!r}")

    # Cycle averages: alpha = Reduce(`+`, c(tail(history, lag - 1), list(current))) / lag.
    # The lag is the one whose left-to-right double sum reproduces R's matrix bit for bit.
    accept_members: dict[int, list[list[str]]] = {}
    checks = {e["iter"]: e for e in events if e["event"] == "check"}
    for name, token in tokens.items():
        if not name.startswith("avg@"):
            continue
        i = int(name[4:])
        # The history after the check ends with the average; the entries before it are the
        # tail of the history the check started from (the oldest may have been trimmed).
        before = checks[i]["history"][:-1]
        cur = f"a{i}"
        found = []
        for lag in range(2, min(window, len(before) + 1) + 1):
            members = before[len(before) - (lag - 1) :] + [[cur]]
            ms = [tokens[ts[0]] for ts in members]
            acc = [row[:] for row in ms[0]]
            for m in ms[1:]:
                acc = [[x + y for x, y in zip(ra, rm)] for ra, rm in zip(acc, m)]
            avg = [[x / lag for x in row] for row in acc]
            if mat_bits(avg) == mat_bits(token):
                found.append((lag, members))
        if not found:
            raise Failure(f"{cid}: {name} is not the mean of any lag's history tail")
        lag, members = found[0]
        r = checks[i]["reason"]
        if r is not None and r.startswith("alpha_pip_cycle_") and r != f"alpha_pip_cycle_{lag}":
            raise Failure(f"{cid}: {name} averages lag {lag} but R reports {r}")
        # Every way of naming the members: identical matrices are interchangeable.
        accept_members[i] = [list(names) for names in itertools.product(*members)]

    final_alpha = mat_bits(mat(exp["alpha"]))
    final_set = sorted(n for n in tokens if mat_bits(tokens[n]) == final_alpha)
    if not final_set:
        raise Failure(f"{cid}: final alpha matches no token")

    # R's state diff at each check, one per history entry, lag 1 first. They must line up with
    # the history the check starts from: the history after the previous check, or prev_alpha
    # alone while it is still NULL.
    lag_rows = case["derived"]["lag_diff"]
    if len(lag_rows) != niter:
        raise Failure(f"{cid}: {len(lag_rows)} lag-diff rows for {niter} iterations")
    lag_close, before = [], 1
    for i, row in enumerate(lag_rows, start=1):
        want = 0 if i == 1 else before
        if len(row) != want:
            raise Failure(f"{cid}: {len(row)} lag diffs at iteration {i}, history holds {want}")
        lag_close.append([f64(b) < tol for b in row])
        after = len(checks[i]["history"])
        before = after if after > 0 else 1

    lam = [s["lambda_bias_diff"] for s in script]
    lam_big = [x is not None and f64(x) > tol for x in lam]

    trace = []
    for e in events:
        if e["event"] == "fit":
            trace.append(
                f'[ev |-> "fit", iter |-> {e["iter"]}, sig |-> {round(e["sigma2_seen"]) - 1}, '
                f"tok |-> {tla_set(tla_str(t) for t in e['alpha_in'])}]"
            )
        elif e["event"] == "check":
            hist = tla_seq(tla_set(tla_str(t) for t in ts) for ts in e["history"])
            trace.append(
                f'[ev |-> "check", iter |-> {e["iter"]}, conv |-> {tla_bool(e["converged"])}, '
                f"reason |-> {reason_tla(e['reason'])}, hist |-> {hist}]"
            )
        else:
            trace.append(f'[ev |-> "{e["event"]}", iter |-> {e["iter"]}]')

    return {
        "id": cid,
        "method": p["convergence_method"],
        "max_iter": max_iter,
        "window": window,
        "n_script": len(script),
        "classes": classes,
        "lam_big": lam_big,
        "tokens": sorted(tokens),
        "lag": lag_close,
        "accept": accept_members,
        "niter": niter,
        "converged": exp["converged"],
        "reason": reason_tla(exp["convergence_reason"]),
        "final": final_set,
        "updates": int(updates),
        "msgs": msgs,
        "trace": trace,
    }


def inputs_module(cases: list[dict]) -> str:
    n_max = max(c["n_script"] for c in cases)
    lines = [
        "---- MODULE IBSSInputs ----",
        "(* Generated by formal/vectors/check_ibss.py from ibss_control.json. Case k is the *)",
        "(* k-th vector; ELBO value i is the scripted ELBO of iteration i, 0 the initial -Inf. *)",
        "EXTENDS Integers, Sequences",
        f"Cases == 1..{len(cases)}",
        "MaxIterOf(c) == " + tla_seq(str(c["max_iter"]) for c in cases) + "[c]",
        "MethodOf(c) == " + tla_seq(tla_str(c["method"]) for c in cases) + "[c]",
        "WindowOf(c) == " + tla_seq(str(c["window"]) for c in cases) + "[c]",
        'InitAlpha(c) == "a0"',
        "InitElbo == 0",
        "ScriptLen == " + tla_seq(str(c["n_script"]) for c in cases),
        "TokenSet(c) == "
        + tla_seq(tla_set(tla_str(t) for t in c["tokens"]) for c in cases)
        + '[c] \\cup {"wrong-average"}',
        "ElboChoices(c, i) == IF i <= ScriptLen[c] THEN {i} ELSE {}",
        "AlphaName == " + tla_seq(tla_str(f"a{i}") for i in range(1, n_max + 1)),
        "AlphaChoices(c, i) == IF i <= ScriptLen[c] THEN {AlphaName[i]} ELSE {}",
        "ClassTab == "
        + tla_seq(tla_seq(tla_seq(tla_str(k) for k in row) for row in c["classes"]) for c in cases),
        "DiffClass(c, e, prev) == ClassTab[c][e][prev + 1]",
        "LamTab == " + tla_seq(tla_seq(tla_bool(b) for b in c["lam_big"]) for c in cases),
        "LamChoices(c, i) == IF i <= ScriptLen[c] THEN {LamTab[c][i]} ELSE {}",
        "LagTab == "
        + tla_seq(tla_seq(tla_seq(tla_bool(b) for b in row) for row in c["lag"]) for c in cases),
        "CloseLag(c, i, cur, h, k) ==",
        "  i <= Len(LagTab[c]) /\\ k <= Len(LagTab[c][i]) /\\ LagTab[c][i][k]",
    ]
    # AvgToken names R's average only when the members are the ones R averaged.
    accept = []
    for c in cases:
        accept.append(
            tla_set(
                tla_seq([str(i), tla_set(tla_seq(tla_str(t) for t in s) for s in seqs)])
                for i, seqs in sorted(c["accept"].items())
            )
        )
    lines += [
        "Accept == " + tla_seq(accept),
        "AvgSuffix == " + tla_seq(tla_str(str(i)) for i in range(1, n_max + 1)),
        "AvgToken(c, i, ms) ==",
        '  IF \\E pr \\in Accept[c] : pr[1] = i /\\ ms \\in pr[2] THEN "avg@" \\o AvgSuffix[i]',
        '  ELSE "wrong-average"',
        "====",
    ]
    return "\n".join(lines) + "\n"


def replay_module(cases: list[dict]) -> str:
    def msg(kind, i):
        return f'[kind |-> "{kind}", iter |-> {i}]'

    lines = [
        "---- MODULE IBSSReplay ----",
        "(* Generated by formal/vectors/check_ibss.py: R's outcome for every case. *)",
        "EXTENDS IBSSLoop",
        "ExpNiter == " + tla_seq(str(c["niter"]) for c in cases),
        "ExpConverged == " + tla_seq(tla_bool(c["converged"]) for c in cases),
        "ExpReason == " + tla_seq(c["reason"] for c in cases),
        "ExpAlpha == " + tla_seq(tla_set(tla_str(t) for t in c["final"]) for c in cases),
        "ExpUpdates == " + tla_seq(str(c["updates"]) for c in cases),
        "ExpMsgs == " + tla_seq(tla_seq(msg(k, i) for k, i in c["msgs"]) for c in cases),
        "ExpTrace == " + tla_seq(tla_seq(c["trace"]) for c in cases),
        "Match(e, x) ==",
        "  /\\ e.ev = x.ev /\\ e.iter = x.iter",
        '  /\\ e.ev = "fit" => e.sig = x.sig /\\ e.tok \\in x.tok',
        '  /\\ e.ev = "check" => /\\ e.conv = x.conv /\\ e.reason = x.reason',
        "                        /\\ Len(e.hist) = Len(x.hist)",
        "                        /\\ \\A k \\in 1..Len(e.hist) : e.hist[k] \\in x.hist[k]",
        "TraceAgrees ==",
        "  /\\ Len(trace) <= Len(ExpTrace[c])",
        "  /\\ \\A k \\in 1..Len(trace) : Match(trace[k], ExpTrace[c][k])",
        "AgreesWithR ==",
        "  /\\ TraceAgrees",
        '  /\\ pc = "done" =>',
        "       /\\ Len(trace) = Len(ExpTrace[c])",
        "       /\\ iter = ExpNiter[c] /\\ converged = ExpConverged[c] /\\ reason = ExpReason[c]",
        "       /\\ alpha \\in ExpAlpha[c] /\\ updates = ExpUpdates[c] /\\ msgs = ExpMsgs[c]",
        "====",
    ]
    return "\n".join(lines) + "\n"


ALL_INVARIANTS = (
    "TypeOK IterBound StepOrder VarianceCount NoConvergenceAtIter1 ElboRule "
    "PrevElboIsLastElbo AveragingOnlyOnCycle HistoryGrowth MessageRule WarningRule "
    "AgreesWithR"
)


def replay(
    skill: Path,
    cases: list[dict],
    spec: str,
    invariants: str,
    properties: str,
    keep: Path | None = None,
) -> subprocess.CompletedProcess:
    """Run every case through the given IBSSLoop text in one tlc-matrix.sh run."""
    work = Path(tempfile.mkdtemp(prefix="ibss-replay."))
    try:
        (work / "IBSSLoop.tla").write_text(spec)
        (work / "IBSSInputs.tla").write_text(inputs_module(cases))
        (work / "IBSSReplay.tla").write_text(replay_module(cases))
        (work / "IBSSReplay.matrix").write_text(
            "spec IBSSReplay.tla\n"
            f"check INVARIANTS {invariants}\n"
            + (f"check PROPERTIES {properties}\n" if properties else "")
            + f"run replay of {len(cases)} R vectors |\n"
        )
        return subprocess.run(
            ["bash", str(skill / "scripts" / "tlc-matrix.sh"), str(work / "IBSSReplay.matrix")],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if keep is not None:
            shutil.copytree(work, keep, dirs_exist_ok=True)
        shutil.rmtree(work)


def parse_mutations(path: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    """Read mutations in mutate.py's format: `mutation <label>`, then `- ` lines to replace and
    `+ ` lines that replace them. A `- ` line after a `+ ` line starts a second edit."""
    muts: list[tuple[str, list[tuple[str, str]]]] = []
    label = None
    edits: list[tuple[list[str], list[str]]] = []
    for line in path.read_text().splitlines() + ["mutation"]:
        if line.startswith("mutation"):
            if label is not None:
                muts.append((label, [("\n".join(o), "\n".join(n)) for o, n in edits]))
            label, edits = line[len("mutation") :].strip(), []
        elif line.startswith("- ") or line == "-":
            if not edits or edits[-1][1]:
                edits.append(([], []))
            edits[-1][0].append(line[2:])
        elif line.startswith("+ ") or line == "+":
            edits[-1][1].append(line[2:])
    return muts


def run_mutants(skill: Path, cases: list[dict], spec: str, path: Path) -> int:
    """Each mutant is a plausible port bug; the R vectors must reject every one."""
    bad = 0
    muts = parse_mutations(path)
    for label, edits in muts:
        text = spec
        for old, new in edits:
            if text.count(old) != 1:
                print(f"BROKEN {label}: an edit's text does not occur exactly once in IBSSLoop.tla")
                bad += 1
                break
            text = text.replace(old, new)
        else:
            proc = replay(skill, cases, text, "TypeOK AgreesWithR", "")
            fail = next((ln for ln in proc.stdout.splitlines() if ln.startswith("FAIL")), "")
            if proc.returncode == 1 and ("AgreesWithR" in fail or "Deadlock" in fail):
                print(f"DETECTED {label}: {fail.split(': ', 1)[-1]}")
            elif proc.returncode == 0:
                print(f"MISSED {label}")
                bad += 1
            else:
                print(f"BROKEN {label}: {fail or proc.stdout[-300:]}")
                bad += 1
    print(f"SUMMARY {len(muts) - bad} of {len(muts)} port bugs rejected by the R vectors")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(
            "usage: check_ibss.py <formal-verify skill dir> [--mutants FILE] [--keep DIR]",
            file=sys.stderr,
        )
        return 2
    skill = Path(argv[1])
    os.environ["TLC_ENGINE"] = os.environ.get("TLC_ENGINE", "").strip() or "everystate"
    keep = Path(argv[argv.index("--keep") + 1]) if "--keep" in argv else None
    mutants = Path(argv[argv.index("--mutants") + 1]) if "--mutants" in argv else None
    data = json.loads(VECTORS.read_text())
    if data.get("format") != "susie-formal-ibss-control" or data.get("format_version") != 1:
        print("FAIL ibss_control.json: unknown format")
        return 1
    try:
        cases = [check_case(c) for c in data["cases"]]
    except Failure as err:
        print(f"FAIL ibss_control {err}")
        return 1
    n_avg = sum(len(c["accept"]) for c in cases)
    print(
        f"PASS ibss_control arithmetic: {len(cases)} cases, {n_avg} cycle averages "
        "reproduced bit for bit, every message text matched"
    )

    spec = (TLA_DIR / "IBSSLoop.tla").read_text()
    proc = replay(skill, cases, spec, ALL_INVARIANTS, "Termination", keep)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"FAIL ibss_control replay: tlc-matrix.sh exited {proc.returncode}")
        return 3 if proc.returncode == 3 else 1
    print(f"PASS ibss_control replay: IBSSLoop reproduces all {len(cases)} R outcomes")
    return run_mutants(skill, cases, spec, mutants) if mutants else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
