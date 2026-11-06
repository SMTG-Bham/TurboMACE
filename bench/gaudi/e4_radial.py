"""E4: radial path R0 (fused spline in the conv kernels) against R1 (matrix-engine GEMM + precomputed R).

    python bench/gaudi/e4_radial.py PROGRAM.tmace [--op 11] [--atoms 10000] [--degree 60]

R1 evaluates the 64-wide last hidden layer of the radial MLP from a spline and forms
R = h3 [E,64] x W [64,n_cols] on the matrix engine (MME); the backward pass maps dE/dR back with
[E,n_cols] x [n_cols,64]. This script times, at one graph size and on one card:
  * the conv kernels of both paths (forward and receiver pass, via e3_conv.py / e3_conv_bwd.py with
    --keep, so the same generated kernels and inputs);
  * the two GEMMs alone, in a graph of their own;
  * each R1 conv kernel together with its GEMM as two independent nodes of one graph, which shows
    whether the graph compiler runs MME and TPC work at the same time.
It prints one JSON line. The small R1 TPC kernels (64-column spline and its slope) are not
generated here; they read or write 256 B per edge, about 0.2-0.5 ns/edge at E2's bandwidths.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN_NODE = os.path.join(ROOT, "build", "gaudi", "run_node")
GLUE = os.path.join(ROOT, "build", "gaudi", "libtm_bench.so")


def run_spec(lines, path) -> float:
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    res = subprocess.run([RUN_NODE, GLUE, path], check=True, capture_output=True, text=True)
    return float(res.stdout.split()[1])


def harness(script, args, keep, extra):
    cmd = [sys.executable, os.path.join(HERE, script), args.program, "--op", str(args.op), "--atoms", str(args.atoms),
           "--degree", str(args.degree), "--no-check", "--keep", keep, "--reps", str(args.reps), *extra]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("program")
    ap.add_argument("--op", type=int, default=11)
    ap.add_argument("--atoms", type=int, default=10000)
    ap.add_argument("--degree", type=int, default=60)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()

    out = {"experiment": "E4-radial", "op": args.op}
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build", "gaudi")) as tmp:
        runs = {
            "fwd_R0": ("e3_conv.py", ["--radial", "spline"]),
            "fwd_R1": ("e3_conv.py", ["--radial", "input", "--reg-acc", "4"]),
            "recv_R0": ("e3_conv_bwd.py", ["--radial", "spline"]),
            "recv_R1": ("e3_conv_bwd.py", ["--radial", "input"]),
        }
        specs = {}
        for name, (script, extra) in runs.items():
            keep = os.path.join(tmp, name)
            rep = harness(script, args, keep, extra)
            E, nc = rep["edges"], rep["n_blocks"] * 64
            out[name + "_ns_per_edge"] = rep.get("ns_per_edge", rep.get("recv_ns_per_edge"))
            if "seg_ns_per_edge" in rep:
                out[name.replace("recv", "seg") + "_ns_per_edge"] = rep["seg_ns_per_edge"]
            spec = os.path.join(keep, "spec.txt" if script == "e3_conv.py" else "recv.txt")
            with open(spec) as f:
                specs[name] = [l for l in f.read().splitlines() if not l.startswith("reps")]
            # outputs are not needed for timing; skip the device-to-host copies
            specs[name] = [" ".join(l.split()[:3] + ["-"] + l.split()[4:]) if l.startswith("output") else l
                           for l in specs[name]]
        out["edges"], out["n_cols"] = E, nc
        reps = f"reps {args.reps}"
        gemm_fwd, gemm_bwd = f"gemm {E} 64 {nc}", f"gemm {E} {nc} 64"
        ns = lambda ms: ms * 1e6 / E
        out["gemm_fwd_ns_per_edge"] = ns(run_spec(["no_custom", gemm_fwd, reps], os.path.join(tmp, "g1.txt")))
        out["gemm_bwd_ns_per_edge"] = ns(run_spec(["no_custom", gemm_bwd, reps], os.path.join(tmp, "g2.txt")))
        out["fwd_R1_with_gemm_ns_per_edge"] = ns(run_spec(specs["fwd_R1"] + [gemm_fwd, reps],
                                                          os.path.join(tmp, "o1.txt")))
        out["recv_R1_with_gemm_ns_per_edge"] = ns(run_spec(specs["recv_R1"] + [gemm_bwd, reps],
                                                           os.path.join(tmp, "o2.txt")))
    # serial totals per edge for this conv (forward + receiver pass + segment sum)
    out["R0_total_ns_per_edge"] = out["fwd_R0_ns_per_edge"] + out["recv_R0_ns_per_edge"] + out["seg_R0_ns_per_edge"]
    out["R1_total_serial_ns_per_edge"] = (out["fwd_R1_ns_per_edge"] + out["recv_R1_ns_per_edge"]
                                          + out["seg_R1_ns_per_edge"] + out["gemm_fwd_ns_per_edge"]
                                          + out["gemm_bwd_ns_per_edge"])
    out["R1_total_overlapped_ns_per_edge"] = (out["fwd_R1_with_gemm_ns_per_edge"]
                                              + out["recv_R1_with_gemm_ns_per_edge"] + out["seg_R1_ns_per_edge"])
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
