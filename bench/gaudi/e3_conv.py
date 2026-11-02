"""E3: model-specialised conv forward kernel on Gaudi2 against a float64 numpy reference.

    python bench/gaudi/e3_conv.py PROGRAM.tmace --op 11 --atoms 4096 --degree 50 [--budget 21]

Builds a random receiver-sorted graph with the given mean degree, random node features,
spherical-harmonic values and spline coefficients, runs the generated kernel through
build/gaudi/run_node, and reports the maximum relative error and time per edge. --no-check skips
the reference (for timing large graphs).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_conv import generate_forward, spec_from_program  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def balanced_chunks(rptr: np.ndarray, n_chunks: int) -> np.ndarray:
    """Receiver boundaries so that each chunk holds about the same number of edges (+1 per node)."""
    N = len(rptr) - 1
    work = rptr + np.arange(N + 1)  # edges plus a per-node cost
    targets = np.linspace(0, work[-1], n_chunks + 1)
    b = np.searchsorted(work, targets, side="left").astype(np.int64)
    b[0], b[-1] = 0, N
    return np.unique(b).astype(np.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--op", type=int, default=11)
    ap.add_argument("--atoms", type=int, default=4096)
    ap.add_argument("--degree", type=int, default=50)
    ap.add_argument("--budget", type=int, default=21)
    ap.add_argument("--unroll", type=int, default=1)
    ap.add_argument("--cflags", default="-O2", help="tpc-clang optimisation flags")
    ap.add_argument("--chunks", type=int, default=24 * 16)
    ap.add_argument("--n-int", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--keep", help="directory to keep generated files in")
    args = ap.parse_args()

    from turbomace.program import Program

    spec = spec_from_program(Program.load(args.program), args.op)
    src, meta = generate_forward(spec, args.budget, args.unroll)
    C, N = spec.C, args.atoms
    rng = np.random.default_rng(5)
    deg = np.clip(rng.poisson(args.degree, N), 1, None)
    rptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int32)
    E = int(rptr[-1])
    rcv = np.repeat(np.arange(N), deg)
    snd = rng.integers(0, N, E).astype(np.int32)
    n_cols = max(i.w_off for i in spec.instrs) + C - spec.col0
    H = rng.standard_normal((N * spec.rows_in, C)).astype(np.float32)  # [rows, C] == device [C, rows]
    Y = rng.uniform(-1, 1, (E, 16)).astype(np.float32)
    table = (rng.standard_normal((args.n_int, 4, n_cols)) * 0.5).astype(np.float32)
    erow = rng.integers(0, args.n_int, E).astype(np.int32)
    et = rng.uniform(0, 1, E).astype(np.float32)
    chunks = balanced_chunks(rptr, args.chunks)
    n_chunks = len(chunks) - 1

    work = args.keep or tempfile.mkdtemp(prefix="e3_", dir=os.path.join(ROOT, "build", "gaudi"))
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "conv_fwd.c"), "w") as f:
        f.write(src)
    elf = os.path.join(work, "conv_fwd.o")
    t0 = time.time()
    subprocess.run(["tpc-clang", "-march=gaudi2", *args.cflags.split(), "-c", os.path.join(work, "conv_fwd.c"),
                    "-o", elf], check=True)
    tpc_compile_s = time.time() - t0
    files = {}
    for name, arr in [("H", H), ("Y", Y), ("table", table), ("erow", erow), ("et", et), ("snd", snd),
                      ("rptr", rptr), ("chunks", chunks)]:
        files[name] = os.path.join(work, name + ".bin")
        np.ascontiguousarray(arr).tofile(files[name])
    out_file = os.path.join(work, "out.bin")
    spec_txt = [f"elf {elf}", f"index_space {n_chunks} {meta['n_groups']} {meta['ncb']}", f"scalar_i32 {N}",
                f"input H f32 {files['H']} {C} {N * spec.rows_in}",
                f"input Y f32 {files['Y']} 16 {E}",
                f"input table f32 {files['table']} {n_cols} 4 {args.n_int}",
                f"input erow i32 {files['erow']} {E}", f"input et f32 {files['et']} {E}",
                f"input snd i32 {files['snd']} {E}", f"input rptr i32 {files['rptr']} {N + 1}",
                f"input chunks i32 {files['chunks']} {n_chunks + 1}",
                f"output out f32 {out_file} {C} {N * spec.rows_out}", f"reps {args.reps}"]
    with open(os.path.join(work, "spec.txt"), "w") as f:
        f.write("\n".join(spec_txt) + "\n")
    res = subprocess.run([os.path.join(ROOT, "build/gaudi/run_node"), os.path.join(ROOT, "build/gaudi/libtm_bench.so"),
                          os.path.join(work, "spec.txt")], check=True, capture_output=True, text=True)
    ms = float(res.stdout.split()[1])
    got = np.fromfile(out_file, dtype=np.float32).reshape(N * spec.rows_out, C)
    report = {"experiment": "E3-conv-fwd", "op": args.op, "C": C, "atoms": N, "edges": E,
              "groups": meta["groups"], "budget": args.budget, "unroll": args.unroll, "cflags": args.cflags, "chunks": n_chunks, "ms": ms,
              "ns_per_edge": ms * 1e6 / E, "tpc_compile_s": round(tpc_compile_s, 2)}

    if not args.no_check:
        ref = np.zeros((N * spec.rows_out, C))
        Hd = H.astype(np.float64)
        starts = rptr[:-1]
        nonempty = deg > 0
        roff_in, roff_out = spec.roff_in, spec.roff_out
        for ins in spec.instrs:
            cols = slice(ins.w_off - spec.col0, ins.w_off - spec.col0 + C)
            coef = table[erow][:, :, cols].astype(np.float64)  # [E, 4, C]
            t = et.astype(np.float64)[:, None]
            R = coef[:, 0] + t * (coef[:, 1] + t * (coef[:, 2] + t * coef[:, 3]))
            d1 = 2 * spec.in_l[ins.in_block] + 1
            d_out = 2 * spec.out_l[ins.out_block] + 1
            for M, m1, m2, cg in ins.triples:
                hrow = Hd[N * roff_in[ins.in_block] + snd.astype(np.int64) * d1 + m1]
                contrib = cg * Y[:, ins.sh_off + m2, None].astype(np.float64) * hrow * R
                seg = np.add.reduceat(contrib, starts[nonempty], axis=0)
                rows = N * roff_out[ins.out_block] + np.nonzero(nonempty)[0] * d_out + M
                ref[rows] += seg
        err = np.abs(got - ref).max()
        scale = np.abs(ref).max()
        report.update(max_abs_err=float(err), rel_err=float(err / scale))
    print(json.dumps(report))
    return 0 if args.no_check or report["rel_err"] < 1e-5 else 2


if __name__ == "__main__":
    sys.exit(main())
