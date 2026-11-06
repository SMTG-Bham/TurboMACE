"""Static schedule statistics of generated TPC kernels: the compile-only tuning loop.

    python bench/gaudi/bundles.py KERNEL.c [KERNEL.c ...] [--cflags=-O2]

Compiles each kernel with ``tpc-clang -march=gaudi2 -S`` and reports, for its largest basic block
(the edge loop of the conv kernels), the VLIW bundles including stall NOPs, the NOP-only bundles,
the local-memory (VLM) and tensor loads and stores, and the vector MACs, multiplies and adds. On the
conv receiver pass the bundle count predicts the measured time within 3% at 0.0243 ns/edge per bundle
(about 1.7 G bundles/s on each of the 24 TPCs; docs/workflow/gaudi.md, E3 backward), which the
``predicted_ns_per_edge`` column uses. It assumes one loop iteration per edge.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

NS_PER_BUNDLE = 0.0243  # measured: ns per edge per static bundle of the edge loop, 24 TPCs


def bundles(asm: str):
    """Bundles (lists of instructions) of the largest basic block of tpc-clang assembly."""
    blocks, cur, name = {}, [], None
    for line in asm.splitlines():
        if re.match(r"^\.?[A-Za-z_$.][\w$.]*:", line):
            if name is not None:
                blocks[name] = cur
            name, cur = line.split(":")[0], []
        else:
            cur.append(line)
    blocks[name] = cur
    body = max(blocks.values(), key=len)
    out, group, inside = [], [], False
    for x in (x.strip() for x in body):
        if not x or x.startswith(("//", ".")):
            continue
        if x == "{":
            inside, group = True, []
        elif x == "}":
            inside = False
            out.append(group)
        elif inside:
            group.append(x)
        else:
            out.append([x])
    return out


def stats(asm: str) -> dict:
    b = bundles(asm)
    count = lambda pat: sum(1 for g in b for x in g if re.search(pat, x))
    return {"bundles": len(b), "nop": sum(1 for g in b if all(re.match(r"(?i)^nop$", x) for x in g)),
            "ld_l_v": count(r"\bld_l_v\b"), "st_l_v": count(r"\bst_l_v\b"), "ld_tnsr": count(r"\bld_tnsr\b"),
            "st_tnsr": count(r"\bst_tnsr\b"), "mac": count(r"\bmac\.f32"), "mul": count(r"\bmul\.f32"),
            "add": count(r"\badd\.f32"), "predicted_ns_per_edge": round(len(b) * NS_PER_BUNDLE, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kernels", nargs="+")
    ap.add_argument("--cflags", default="-O2", help="tpc-clang flags (write --cflags=...)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for k in args.kernels:
            out = os.path.join(tmp, "k.s")
            subprocess.run(["tpc-clang", "-march=gaudi2", *args.cflags.split(), "-S", k, "-o", out], check=True)
            with open(out) as f:
                s = stats(f.read())
            print(os.path.basename(k).ljust(28), "  ".join(f"{key} {v}" for key, v in s.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
