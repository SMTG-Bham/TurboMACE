"""E3: model-specialised conv backward kernels on Gaudi2 against a float64 numpy reference.

    python bench/gaudi/e3_conv_bwd.py PROGRAM.tmace [--op 11] [--atoms 10000] [--degree 60]
        [--radial spline|input] [--no-sender-grad] [--no-prefetch] [--graph random|lattice] [--no-check]

Runs the receiver pass (gen_conv.generate_backward_recv: dE/dY and dE/dt, or dE/dR on the R1 path,
plus each edge's share P of dE/dH) and the sender segment sum (gen_conv.generate_segment_sum) through
build/gaudi/run_node, and prints one JSON line with the time per edge of each kernel and, unless
--no-check, the maximum relative error of every output against float64. Inputs are random, as in
e3_conv.py. Generated files go to a temporary directory unless --keep is given.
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
from e3_conv import GLUE, ROOT, RUN_NODE, balanced_chunks, make_graph, spline_values  # noqa: E402
from turbomace.gaudi.gen_conv import (ConvSpec, backward_terms, generate_backward_recv, generate_segment_sum,  # noqa: E402
                      reduce_lanes, reduce_masks, shuffle_patterns, spec_from_program)


def spline_slope(table: np.ndarray, erow: np.ndarray, et: np.ndarray, cols: slice) -> np.ndarray:
    """dR/dt [E, ncols] of the cubic table[n_int, 4, n_cols] (float64)."""
    c = table[erow][:, :, cols].astype(np.float64)
    t = et.astype(np.float64)[:, None]
    return c[:, 1] + t * (2 * c[:, 2] + 3 * t * c[:, 3])


def reference(spec: ConvSpec, N, rptr, snd, H, Y, G, table, erow, et):
    """float64 gradients: dE/dY [E,16], dE/dt [E], dE/dR [E, n_cols], P [E, n_hrows, C], dE/dH."""
    C, E = spec.C, len(snd)
    rcv = np.repeat(np.arange(N), np.diff(rptr))
    snd64 = snd.astype(np.int64)
    h_rows, _ = backward_terms(spec)
    hidx = {r: i for i, r in enumerate(h_rows)}
    gY, gt = np.zeros((E, 16)), np.zeros(E)
    gR = np.zeros((E, spec.n_cols))
    P = np.zeros((E, len(h_rows), C))
    for ins in spec.instrs:
        cols = slice(ins.w_off - spec.col0, ins.w_off - spec.col0 + C)
        R = spline_values(table, erow, et, cols, np.float64)
        dR = spline_slope(table, erow, et, cols)
        d1, d_out = 2 * spec.in_l[ins.in_block] + 1, 2 * spec.out_l[ins.out_block] + 1
        gw = np.zeros((E, C))
        for M, m1, m2, cg in ins.triples:
            g = G[N * spec.roff_out[ins.out_block] + rcv * d_out + M].astype(np.float64)
            h = H[N * spec.roff_in[ins.in_block] + snd64 * d1 + m1].astype(np.float64)
            y = Y[:, ins.sh_off + m2].astype(np.float64)[:, None]
            gh = g * h
            gY[:, ins.sh_off + m2] += cg * (gh * R).sum(axis=1)
            gw += cg * y * gh
            P[:, hidx[(ins.in_block, m1)]] += cg * y * g * R
        gt += (gw * dR).sum(axis=1)
        gR[:, cols] = gw
    gH = np.zeros((N * spec.rows_in, C))
    for (bi, m1), i in hidx.items():
        d1 = 2 * spec.in_l[bi] + 1
        acc = np.zeros((N, C))
        np.add.at(acc, snd64, P[:, i])
        gH[N * spec.roff_in[bi] + np.arange(N) * d1 + m1] = acc
    return gY, gt, gR, P, gH


def rel(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-300))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("program")
    ap.add_argument("--op", type=int, default=11, help="index of the conv op in the program")
    ap.add_argument("--atoms", type=int, default=10000)
    ap.add_argument("--degree", type=int, default=60)
    ap.add_argument("--graph", default="random", help="random, lattice or fixture:<case.npz>")
    ap.add_argument("--radial", choices=["spline", "input"], default="spline")
    ap.add_argument("--no-sender-grad", action="store_true", help="receiver pass only (no P, no segment sum)")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--order", choices=["auto", "chain", "ilp", "rr", "lgroup"], default="auto",
                    help="emission order of the per-instruction work (see generate_backward_recv); auto "
                         "compiles every order and reduction style and keeps the fewest static bundles")
    ap.add_argument("--quad-reduction", action="store_true",
                    help="with an explicit --order: emit the lane reduction quad by quad")
    ap.add_argument("--chunks", type=int, default=24 * 16)
    ap.add_argument("--n-int", type=int, default=1024)
    ap.add_argument("--cflags", default="-O2", help="tpc-clang flags (write --cflags=...)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-check", action="store_true", help="skip the float64 reference (outputs not copied)")
    ap.add_argument("--keep", help="keep the generated kernels and data in this directory")
    args = ap.parse_args()

    from turbomace.program import Program

    spec = spec_from_program(Program.load(args.program), args.op)
    sender_grad = not args.no_sender_grad
    spline = args.radial == "spline"
    if args.order == "auto":  # fewest static bundles over the orders and reduction styles
        from bundles import best_backward_recv
        src, meta = best_backward_recv(spec, args.radial, sender_grad, not args.no_prefetch)
    else:
        src, meta = generate_backward_recv(spec, args.radial, sender_grad, not args.no_prefetch, args.order,
                                           not args.quad_reduction)
    rng = np.random.default_rng(7)
    N, rptr, snd = make_graph(args.graph, args.atoms, args.degree, rng)
    E, C, nc, nb, n_p = int(rptr[-1]), spec.C, spec.n_cols, meta["n_blocks"], meta["n_p"]
    H = rng.standard_normal((N * spec.rows_in, C)).astype(np.float32)
    G = rng.standard_normal((N * spec.rows_out, C)).astype(np.float32)
    Y = rng.uniform(-1, 1, (E, 16)).astype(np.float32)
    table = (rng.standard_normal((args.n_int, 4, nc)) * 0.5).astype(np.float32)
    erow = rng.integers(0, args.n_int, E).astype(np.int32)
    et = rng.uniform(0, 1, E).astype(np.float32)
    chunks = balanced_chunks(rptr, args.chunks)
    order = np.argsort(snd, kind="stable").astype(np.int32)
    sptr = np.concatenate([[0], np.cumsum(np.bincount(snd, minlength=N))]).astype(np.int32)
    schunks = balanced_chunks(sptr, args.chunks)
    keep_out = not args.no_check or sender_grad  # P feeds the segment sum

    report = {"experiment": "E3-conv-bwd", "op": args.op, "C": C, "graph": args.graph, "atoms": N, "edges": E,
              "chunks": len(chunks) - 1, **{k: v for k, v in meta.items() if k not in ("ys", "candidates")},
              "candidates": meta.get("candidates"), "cflags": args.cflags}
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build", "gaudi")) as tmp:
        work = args.keep or tmp
        os.makedirs(work, exist_ok=True)
        path = lambda name: os.path.join(work, name)

        def compile_kernel(name, source):
            with open(path(name + ".c"), "w") as f:
                f.write(source)
            t0 = time.time()
            subprocess.run(["tpc-clang", "-march=gaudi2", *args.cflags.split(), "-c", path(name + ".c"),
                            "-o", path(name + ".o")], check=True)
            return round(time.time() - t0, 2)

        def tensor(kind, name, arr, dims):
            np.ascontiguousarray(arr).tofile(path(name + ".bin"))
            dt = "i32" if arr.dtype == np.int32 else "f32"
            return f"{kind} {name} {dt} {path(name + '.bin')} {dims}"

        def output(name, dims, keep=True):
            return f"output {name} f32 {path(name + '.bin') if keep else '-'} {dims}"

        def run(name, lines):
            with open(path(name + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
            res = subprocess.run([RUN_NODE, GLUE, path(name + ".txt")], check=True, capture_output=True, text=True)
            return float(res.stdout.split()[1])

        report["tpc_compile_s"] = compile_kernel("recv", src)
        lines = [f"elf {path('recv.o')}", f"index_space {len(chunks) - 1}", f"scalar_i32 {N}",
                 tensor("input", "H", H, f"{C} {N * spec.rows_in}"), tensor("input", "Y", Y, f"16 {E}")]
        if spline:
            lines += [tensor("input", "table", table.reshape(args.n_int, 4, nb, 64).transpose(0, 2, 1, 3),
                             f"64 {args.n_int * nb * 4}"),
                      tensor("input", "erow", erow, f"{E}"), tensor("input", "et", et, f"{E}")]
        else:
            R = spline_values(table, erow, et, slice(0, nc), np.float32).astype(np.float32)
            lines.append(tensor("input", "R", R, f"64 {E * nb}"))
        lines += [tensor("input", "snd", snd, f"{E}"), tensor("input", "rptr", rptr, f"{N + 1}"),
                  tensor("input", "chunks", chunks, f"{len(chunks)}"),
                  tensor("input", "G", G, f"{C} {N * spec.rows_out}"),
                  tensor("input", "masks", reduce_masks(), "64 5"),
                  tensor("input", "pats", shuffle_patterns(), "64 3"),
                  output("gyr", f"64 {E}", not args.no_check)]
        if not spline:
            lines.append(output("gR", f"64 {E * nb}", not args.no_check))
        if sender_grad:
            lines.append(output("P", f"64 {E * n_p}", keep_out))
        lines.append(f"reps {args.reps}")
        ms = run("recv", lines)
        report.update(recv_ms=ms, recv_ns_per_edge=ms * 1e6 / E)

        if sender_grad:
            ssrc, smeta = generate_segment_sum(spec, not args.no_prefetch)
            report["seg_compile_s"] = compile_kernel("seg", ssrc)
            sl = [f"elf {path('seg.o')}", f"index_space {len(schunks) - 1}", f"scalar_i32 {N}",
                  f"input P f32 {path('P.bin')} 64 {E * n_p}", tensor("input", "sptr", sptr, f"{N + 1}"),
                  tensor("input", "sedge", order, f"{E}"), tensor("input", "schunks", schunks, f"{len(schunks)}"),
                  output("gH", f"{C} {N * spec.rows_in}", not args.no_check), f"reps {args.reps}"]
            ms = run("seg", sl)
            report.update(seg_ms=ms, seg_ns_per_edge=ms * 1e6 / E)

        if not args.no_check:
            gyr = np.fromfile(path("gyr.bin"), dtype=np.float32).reshape(E, 64)
            gY, gt, gR, P, gH = reference(spec, N, rptr, snd, H, Y, G, table, erow, et)
            ys = meta["ys"]
            lanes = reduce_lanes(len(ys), spline)
            report["err_dY"] = rel(gyr[:, lanes[:len(ys)]], gY[:, ys])
            if spline:
                report["err_dt"] = rel(gyr[:, lanes[-1]], gt)
            else:
                got = np.fromfile(path("gR.bin"), dtype=np.float32).reshape(E, nb, 64).reshape(E, nc)
                report["err_dR"] = rel(got, gR)
            if sender_grad:
                got = np.fromfile(path("P.bin"), dtype=np.float32).reshape(E, len(P[0]), spec.C // 64, 64)
                report["err_P"] = rel(got.reshape(E, len(P[0]), C), P)
                got = np.fromfile(path("gH.bin"), dtype=np.float32).reshape(N * spec.rows_in, C)
                report["err_dH"] = rel(got, gH)
    print(json.dumps(report))
    errs = [v for k, v in report.items() if k.startswith("err_")]
    return 0 if all(e < 1e-5 for e in errs) else 2


if __name__ == "__main__":
    sys.exit(main())
