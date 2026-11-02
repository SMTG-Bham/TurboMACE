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
from gen_conv import generate_forward, generate_forward_vlm, generate_forward_vlm2, spec_from_program  # noqa: E402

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
    ap.add_argument("--cflags", default="-O2", help="tpc-clang optimisation flags (use --cflags=...)")
    ap.add_argument("--prefetch", action="store_true", help="rotate next-edge scalar loads")
    ap.add_argument("--table2d", action="store_true", help="vlm design: 2D spline table layout")
    ap.add_argument("--radial-input", action="store_true",
                    help="vlm design: read precomputed R [E, n_cols] (the R1 path) instead of the spline")
    ap.add_argument("--table-mem", choices=["input", "hbm", "sram"], default="input",
                    help="vlm design: table as a graph input, or as a glue auxiliary tensor in HBM or SRAM")
    ap.add_argument("--edges-per-iter", type=int, default=1, help="vlm2 design: edges per loop iteration")
    ap.add_argument("--reg-acc", type=int, default=0, help="vlm2 design: accumulator vectors kept in registers")
    ap.add_argument("--graph", choices=["random", "lattice"], default="random",
                    help="random senders, or a jittered periodic cubic lattice in spatial order")
    ap.add_argument("--design", choices=["groups", "vlm", "vlm2"], default="groups",
                    help="groups: (chunk, group, channel block) members with register accumulators; "
                         "vlm: one member per chunk over everything, accumulators in VLM")
    ap.add_argument("--ablate", default="", help="comma list of accesses to remove (timing only)")
    ap.add_argument("--chunks", type=int, default=24 * 16)
    ap.add_argument("--n-int", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--keep", help="directory to keep generated files in")
    args = ap.parse_args()

    from turbomace.program import Program

    spec = spec_from_program(Program.load(args.program), args.op)
    ablate = [a for a in args.ablate.split(',') if a]
    if args.design == "vlm2":
        src, meta = generate_forward_vlm2(spec, "input" if args.radial_input else "spline", args.edges_per_iter,
                                          args.prefetch, args.reg_acc)
    elif args.design == "vlm":
        src, meta = generate_forward_vlm(spec, table2d=args.table2d, prefetch=args.prefetch,
                                         table_aux=args.table_mem != "input", radial_input=args.radial_input)
    else:
        src, meta = generate_forward(spec, args.budget, args.unroll, ablate, args.prefetch)
    if ablate:
        args.no_check = True
    C, N = spec.C, args.atoms
    rng = np.random.default_rng(5)
    if args.graph == "lattice":
        # jittered simple-cubic lattice (periodic), atoms numbered in spatial order; neighbours are
        # the `degree` nearest lattice sites, so senders are local in index space as in real systems
        n_side = int(round(N ** (1 / 3)))
        N = n_side ** 3
        offs = []
        r = 1
        while len(offs) < args.degree:
            cand = [(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
                    if (i, j, k) != (0, 0, 0)]
            cand.sort(key=lambda v: v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            offs = cand[:args.degree]
            r += 1
        idx = np.arange(N)
        x, y, z = idx // (n_side * n_side), (idx // n_side) % n_side, idx % n_side
        deg = np.full(N, len(offs))
        snd = np.stack([((x + i) % n_side) * n_side * n_side + ((y + j) % n_side) * n_side + (z + k) % n_side
                        for i, j, k in offs], axis=1).reshape(-1).astype(np.int32)
        rptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int32)
        E = int(rptr[-1])
    else:
        deg = np.clip(rng.poisson(args.degree, N), 1, None)
        rptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int32)
        E = int(rptr[-1])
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
    table_dev, table_dims = table, f"{n_cols} 4 {args.n_int}"
    if meta.get("table2d"):
        nb = n_cols // 64  # [n_int, 4, nb, 64] -> [n_int, nb, 4, 64]
        table_dev = table.reshape(args.n_int, 4, nb, 64).transpose(0, 2, 1, 3)
        table_dims = f"64 {args.n_int * nb * 4}"
    if args.radial_input:  # R evaluated on the host from the same spline (what the MME would produce)
        tq = et.astype(np.float32)[:, None, None]
        cf = table[erow]  # [E, 4, n_cols]
        R_host = (cf[:, 0] + tq[:, 0] * (cf[:, 1] + tq[:, 0] * (cf[:, 2] + tq[:, 0] * cf[:, 3]))).astype(np.float32)
        table_dev, table_dims = R_host, f"64 {E * (n_cols // 64)}"
    files = {}
    for name, arr in [("H", H), ("Y", Y), ("table", table_dev), ("erow", erow), ("et", et), ("snd", snd),
                      ("rptr", rptr), ("chunks", chunks)]:
        files[name] = os.path.join(work, name + ".bin")
        np.ascontiguousarray(arr).tofile(files[name])
    out_file = os.path.join(work, "out.bin")
    if args.radial_input:
        spec_txt = [f"elf {elf}", f"index_space {n_chunks}", f"scalar_i32 {N}",
                    f"input H f32 {files['H']} {C} {N * spec.rows_in}", f"input Y f32 {files['Y']} 16 {E}",
                    f"input R f32 {files['table']} {table_dims}", f"input snd i32 {files['snd']} {E}",
                    f"input rptr i32 {files['rptr']} {N + 1}", f"input chunks i32 {files['chunks']} {n_chunks + 1}",
                    f"output out f32 {out_file} {C} {N * spec.rows_out}", f"reps {args.reps}"]
    else:
      spec_txt = [f"elf {elf}", f"index_space {n_chunks} {meta['n_groups']} {meta['ncb']}", f"scalar_i32 {N}",
                f"input H f32 {files['H']} {C} {N * spec.rows_in}",
                f"input Y f32 {files['Y']} 16 {E}",
                *([f"input table f32 {files['table']} {table_dims}"] if args.table_mem == "input" else
                  [f"aux {files['table']} {args.table_mem} {table_dims}"]),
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
              "groups": meta["groups"], "budget": args.budget, "unroll": args.unroll, "cflags": args.cflags, "design": args.design, "graph": args.graph, "reg_acc": args.reg_acc, "edges_per_iter": args.edges_per_iter, "radial_input": args.radial_input, "table2d": args.table2d, "table_mem": args.table_mem, "n_int": args.n_int, "ablate": ablate, "prefetch": args.prefetch, "chunks": n_chunks, "ms": ms,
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
