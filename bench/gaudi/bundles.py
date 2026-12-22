"""Static schedule statistics of generated TPC kernels: the compile-only tuning loop.

    python bench/gaudi/bundles.py KERNEL.c [KERNEL.c ...] [--cflags=-O2]

Compiles each kernel with ``tpc-clang -march=gaudi2 -S`` and reports, for its largest basic block
(the edge loop of the conv kernels), the VLIW bundles including stall NOPs, the NOP-only bundles,
the local-memory (VLM) and tensor loads and stores, and the vector MACs, multiplies and adds. On the
conv receiver pass the bundle count predicts the measured time within 3% at 0.0243 ns/edge per bundle
(about 1.7 G bundles/s on each of the 24 TPCs; Gaudi report linked from docs/guide/gaudi.md, E3 backward), which the
``predicted_ns_per_edge`` column uses. It assumes one loop iteration per edge.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

from turbomace.gaudi.tune import NS_PER_BUNDLE, best_backward_recv, bundles, count_source, stats  # noqa: E402,F401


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
