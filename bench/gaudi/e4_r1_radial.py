"""E4 detail: the R1 path's own TPC kernels, the 64-column hidden-layer spline and its backward.

    python bench/gaudi/e4_r1_radial.py [--edges 600640] [--n-int 1024] [--no-check]

Runs gen_conv.generate_radial_hidden forward (h3 = spline(t), written as the GEMM's [E, 64] input)
and backward (dE/dt = <dE/dh3, dh3/dt>, lane-reduced 16 edges at a time) through
build/gaudi/run_node and prints one JSON line with ns/edge and the maximum relative error against
float64.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e3_conv import GLUE, ROOT, RUN_NODE  # noqa: E402
from turbomace.gaudi.gen_conv import generate_radial_hidden, reduce_lanes, reduce_masks, shuffle_patterns  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--edges", type=int, default=600640)
    ap.add_argument("--n-int", type=int, default=1024)
    ap.add_argument("--chunks", type=int, default=24 * 16)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--prefetch-fwd", default=None, help="all, rw or none (default: generator's)")
    ap.add_argument("--prefetch-bwd", default=None, help="all, rw or none (default: generator's)")
    args = ap.parse_args()
    rng = np.random.default_rng(3)
    E16 = -(-args.edges // 16) * 16
    nb = E16 // 16
    table = (rng.standard_normal((args.n_int, 4, 64)) * 0.5).astype(np.float32)
    erow = rng.integers(0, args.n_int, E16).astype(np.int32)
    et = rng.uniform(0, 1, E16).astype(np.float32)
    g = rng.standard_normal((E16, 64)).astype(np.float32)
    blocks = np.unique(np.linspace(0, nb, args.chunks + 1).astype(np.int32))
    out = {"experiment": "E4-r1-radial", "edges": E16}
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build", "gaudi")) as tmp:
        path = lambda n: os.path.join(tmp, n)

        def tensor(name, arr, dims):
            np.ascontiguousarray(arr).tofile(path(name + ".bin"))
            return f"input {name} {'i32' if arr.dtype == np.int32 else 'f32'} {path(name + '.bin')} {dims}"

        common = [tensor("table", table.reshape(args.n_int * 4, 64), f"64 {args.n_int * 4}"),
                  tensor("erow", erow, f"{E16}"), tensor("et", et, f"{E16}")]
        for bwd in (False, True):
            src, meta = generate_radial_hidden(bwd, args.prefetch_bwd if bwd else args.prefetch_fwd)
            out[("bwd" if bwd else "fwd") + "_prefetch"] = meta["prefetch"]
            name = "bwd" if bwd else "fwd"
            with open(path(name + ".c"), "w") as f:
                f.write(src)
            subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-c", path(name + ".c"), "-o", path(name + ".o")],
                           check=True)
            lines = [f"elf {path(name + '.o')}", f"index_space {len(blocks) - 1}", *common]
            if bwd:
                lines += [tensor("g", g, f"64 {E16}"), tensor("blocks", blocks, f"{len(blocks)}"),
                          tensor("masks", reduce_masks(), "64 5"), tensor("pats", shuffle_patterns(), "64 3"),
                          f"output gt f32 {path('gt.bin') if not args.no_check else '-'} 64 {nb}"]
            else:
                lines += [tensor("blocks", blocks, f"{len(blocks)}"),
                          f"output h3 f32 {path('h3.bin') if not args.no_check else '-'} 64 {E16}"]
            lines.append(f"reps {args.reps}")
            with open(path(name + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
            res = subprocess.run([RUN_NODE, GLUE, path(name + ".txt")], check=True, capture_output=True, text=True)
            out[name + "_ns_per_edge"] = float(res.stdout.split()[1]) * 1e6 / E16
        if not args.no_check:
            c = table[erow].astype(np.float64)
            t = et.astype(np.float64)[:, None]
            h3 = c[:, 0] + t * (c[:, 1] + t * (c[:, 2] + t * c[:, 3]))
            got = np.fromfile(path("h3.bin"), np.float32).reshape(E16, 64)
            out["fwd_rel_err"] = float(np.abs(got - h3).max() / np.abs(h3).max())
            gt = (g.astype(np.float64) * (c[:, 1] + t * (2 * c[:, 2] + 3 * t * c[:, 3]))).sum(axis=1)
            vecs = np.fromfile(path("gt.bin"), np.float32).reshape(nb, 64)
            got = vecs[:, reduce_lanes(16, False)].reshape(E16)
            out["bwd_rel_err"] = float(np.abs(got - gt).max() / np.abs(gt).max())
    print(json.dumps(out))
    return 0 if args.no_check or max(out["fwd_rel_err"], out["bwd_rel_err"]) < 1e-5 else 2


if __name__ == "__main__":
    sys.exit(main())
