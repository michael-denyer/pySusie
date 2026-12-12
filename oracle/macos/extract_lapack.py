"""Write the macOS arm64 LAPACK overlay from R 4.5.2's source tarball.

    python3 -I oracle/macos/extract_lapack.py <R-4.5.2.tar.gz> crates/susie-lapack/fortran-macos

The macOS oracle's libRlapack is R 4.5.2's LAPACK 3.12.1; crates/susie-lapack/fortran holds
3.12.0. Of the routines the vendored tree has, these differ from R's in their statements
(continuation lines joined, comments and spacing ignored), and dlarf1f and dlarf1l are new
routines they call. Each is written verbatim from src/modules/lapack/dlapack.f, with the
comment block before it, to SRC/<routine>.f, and R's LICENSE beside them. A unit that ends with
"END SUBROUTINE" runs to the next unit's header, so it carries that unit's comment block too
(dlarft.f ends with DLARFX's). The tarball is read in place, after its SHA-256 is checked, and
nothing in it runs. A rerun writes the same bytes; it removes nothing, so an SRC/ holding other
files must be emptied first, since crates/susie-lapack/build.rs compiles every file there.
"""

import hashlib
import pathlib
import re
import sys
import tarfile

# Computed from the download; CRAN publishes no checksum for it.
SHA256 = "0d71ff7106ec69cd7c67e1e95ed1a3cee355880931f2eb78c530014a9e379f20"
LAPACK = "R-4.5.2/src/modules/lapack/"
ROUTINES = (
    "dbdsqr", "dgebd2", "dgebrd", "dgelq2", "dgelqf", "dgelsd", "dgeqr2", "dgesdd", "dlarf1f",
    "dlarf1l", "dlarft", "dorg2r", "dorgl2", "dorm2l", "dorm2r", "dorml2", "dsyevr", "dsytrd",
)  # fmt: skip
HEAD = re.compile(
    r"^ {6}\s*(?:(?:DOUBLE PRECISION|INTEGER|LOGICAL)\s+)?(?:RECURSIVE\s+)?"
    r"(?:SUBROUTINE|FUNCTION)\s+(\w+)",
    re.IGNORECASE,
)
END = re.compile(r"^\s+END\s*$", re.IGNORECASE)


def units(lines: list[str]) -> dict[str, list[str]]:
    """Each program unit of a fixed-form file by name, with the comment block before it."""
    out: dict[str, list[str]] = {}
    name, body, before = None, [], []
    for line in lines:
        head = None if line[:1] in "cC*!" else HEAD.match(line)
        if head:
            # A unit that ends with "END SUBROUTINE" ends where the next one starts.
            if name is not None:
                out[name] = body
            name, body, before = head.group(1).lower(), before + [line], []
        elif name is None:
            before.append(line)
        else:
            body.append(line)
            if END.match(line):
                out[name], name, body = body, None, []
    return out


def main(tarball: str, dest: str) -> None:
    data = pathlib.Path(tarball).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"{tarball}: sha256 {digest}, expected {SHA256}")
    with tarfile.open(tarball) as tar:
        member = tar.extractfile(LAPACK + "dlapack.f")
        licence = tar.extractfile(LAPACK + "LICENSE")
        assert member is not None and licence is not None
        source = member.read().decode("latin-1")  # verbatim bytes, a few comments are not ASCII
        licence_bytes = licence.read()
    found = units(source.splitlines())
    out = pathlib.Path(dest)
    (out / "SRC").mkdir(parents=True, exist_ok=True)
    for name in ROUTINES:
        (out / "SRC" / f"{name}.f").write_text("\n".join(found[name]) + "\n", encoding="latin-1")
    (out / "LICENSE").write_bytes(licence_bytes)
    print(f"wrote {len(ROUTINES)} routines and LICENSE to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
