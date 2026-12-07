"""Pack a golden case directory into one fuzz seed, in the layout `parity::unpack_bundle` reads.

The layout is the manifest, a NUL byte, then one chunk per distinct leaf file name in the
manifest, in sorted order. Each chunk is a little-endian u32 length followed by the file's bytes.

Usage: python3 make_seed.py <case-dir> <seed-file>
"""

import json
import pathlib
import struct
import sys


def leaf_files(node, out):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "file" and isinstance(value, str):
                out.add(value)
            else:
                leaf_files(value, out)
    elif isinstance(node, list):
        for value in node:
            leaf_files(value, out)


def main(case_dir, seed_file):
    case = pathlib.Path(case_dir)
    manifest = (case / "manifest.json").read_bytes()
    names = set()
    raw = json.loads(manifest)
    leaf_files(raw["inputs"], names)
    leaf_files(raw["output"], names)
    for record in raw["trace"]:
        leaf_files(record["fields"], names)
    for name in names:
        if name in {"", ".", "..", "manifest.json"} or any(c in name for c in ("/", "\\", "\0")):
            raise ValueError(f"expected a plain leaf file name, got {name!r}")
    chunks = b"".join(
        struct.pack("<I", len(data)) + data
        for data in ((case / name).read_bytes() for name in sorted(names))
    )
    pathlib.Path(seed_file).write_bytes(manifest + b"\0" + chunks)


if __name__ == "__main__":
    main(*sys.argv[1:])
