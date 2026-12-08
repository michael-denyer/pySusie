"""Check the built wheel and sdist: names, tags, license files and source contents.

Usage: python check_artifacts.py <dist dir>

Exits 1 and names each problem when a check fails. Standard library only.
"""

import sys
import tarfile
import zipfile
from pathlib import Path

WHEEL_SUFFIX = "-cp310-abi3-manylinux_2_28_x86_64.whl"
LICENSE_FILES = (
    "LICENSE",
    "NOTICE",
    "licenses/Apache-2.0.txt",
    "licenses/GCC-exception-3.1.txt",
    "licenses/GPL-3.0.txt",
    "licenses/LAPACK.txt",
    "licenses/LGPL-2.1.txt",
)


def check_wheel(path):
    problems = []
    if not path.name.endswith(WHEEL_SUFFIX):
        problems.append(f"{path.name}: expected a name ending {WHEEL_SUFFIX}")
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
    for name in LICENSE_FILES:
        if not any(n.endswith(f".dist-info/licenses/{name}") for n in names):
            problems.append(f"{path.name}: no .dist-info/licenses/{name}")
    if not any(n.startswith("susie_rs/_core.") and n.endswith(".so") for n in names):
        problems.append(f"{path.name}: no susie_rs/_core extension module")
    for name in names:
        if name.startswith(("susie_rs/_parity", "susie_rs/parity.py", "susie_parity/")):
            problems.append(f"{path.name}: includes development tooling {name}")
    return names, problems


def check_sdist(path):
    problems = []
    with tarfile.open(path) as sdist:
        names = sdist.getnames()
    root = names[0].split("/")[0]
    for name in (*LICENSE_FILES, "pyproject.toml", "Cargo.lock"):
        if f"{root}/{name}" not in names:
            problems.append(f"{path.name}: no {name}")
    if any(n.endswith((".so", ".pyd", ".dylib")) for n in names):
        problems.append(f"{path.name}: contains a compiled binary")
    return names, problems


def main(dist):
    dist = Path(dist)
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    problems = []
    if len(wheels) != 1 or len(sdists) != 1:
        problems.append(f"expected one wheel and one sdist in {dist}, found {wheels + sdists}")
    for path, check in [*((w, check_wheel) for w in wheels), *((s, check_sdist) for s in sdists)]:
        names, found = check(path)
        problems += found
        print(f"{path.name}  {path.stat().st_size} bytes  {len(names)} members")
        for name in names:
            print(f"  {name}")
    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
