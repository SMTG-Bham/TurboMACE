"""E3: model-specialised conv forward kernel on Gaudi2 against a float64 numpy reference.

    python bench/gaudi/e3_conv.py PROGRAM.tmace [--op 11] [--atoms 10000] [--degree 60]
        [--radial spline|input] [--reg-acc N] [--no-prefetch] [--graph random|lattice] [--no-check]

Builds a receiver-sorted graph, random node features, spherical-harmonic values and spline
coefficients, generates the kernel with gen_conv.generate_forward, runs it through
build/gaudi/run_node (build with bench/gaudi/build.sh) and prints one JSON line with the time per
edge and, unless --no-check, the maximum relative error against float64. With --radial input the
kernel reads radial weights evaluated on the host from the same spline (what the matrix engine
would supply on the R1 path). Generated files go to a temporary directory unless --keep is given.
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
from turbomace.gaudi.gen_conv import ConvSpec, generate_forward, spec_from_program  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN_NODE = os.path.join(ROOT, "build", "gaudi", "run_node")
GLUE = os.path.join(ROOT, "build", "gaudi", "libtm_bench.so")


def make_graph(kind: str, atoms: int, degree: int, rng):
    """Receiver-sorted CSR: (N, rptr, snd). ``lattice`` is a periodic cubic lattice in spatial
    order whose neighbours are the ``degree`` nearest sites (senders local in index space).
    ``fixture:<file.npz>`` takes the neighbour graph of a bench/gaudi_fixtures case (atoms and
    degree are then ignored)."""
    if kind.startswith("fixture:"):
        z = np.load(kind.split(":", 1)[1])
        rcv, snd = z["receiver"].astype(np.int64), z["sender"].astype(np.int32)
        N = len(z["positions"])
        order = np.argsort(rcv, kind="stable")
        rptr = np.concatenate([[0], np.cumsum(np.bincount(rcv, minlength=N))]).astype(np.int32)
        return N, rptr, snd[order]
    if kind == "random":
        deg = np.clip(rng.poisson(degree, atoms), 1, None)
        rptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int32)
        return atoms, rptr, rng.integers(0, atoms, int(rptr[-1])).astype(np.int32)
    side = round(atoms ** (1 / 3))
    N = side ** 3
    r = 1
    while True:
        offs = sorted(((i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
                       if (i, j, k) != (0, 0, 0)), key=lambda v: v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if len(offs) >= degree:
            offs = offs[:degree]
            break
        r += 1
    idx = np.arange(N)
    x, y, z = idx // (side * side), (idx // side) % side, idx % side
    snd = np.stack([((x + i) % side) * side * side + ((y + j) % side) * side + (z + k) % side
                    for i, j, k in offs], axis=1).reshape(-1).astype(np.int32)
    return N, (np.arange(N + 1) * degree).astype(np.int32), snd


def balanced_chunks(rptr: np.ndarray, n_chunks: int) -> np.ndarray:
    """Receiver boundaries so that each chunk holds about the same number of edges (+1 per node)."""
    N = len(rptr) - 1
    work = rptr + np.arange(N + 1)
    b = np.searchsorted(work, np.linspace(0, work[-1], n_chunks + 1), side="left")
    b[0], b[-1] = 0, N
    return np.unique(b).astype(np.int32)


def spline_values(table: np.ndarray, erow: np.ndarray, et: np.ndarray, cols: slice, dtype) -> np.ndarray:
    """Radial values [E, ncols] from cubic coefficients table[n_int, 4, n_cols]."""
    c = table[erow][:, :, cols].astype(dtype)
    t = et.astype(dtype)[:, None]
    return c[:, 0] + t * (c[:, 1] + t * (c[:, 2] + t * c[:, 3]))


def reference(spec: ConvSpec, N, rptr, snd, H, Y, table, erow, et) -> np.ndarray:
    """float64 conv forward, aggregated by receiver with segment sums."""
    C, ref = spec.C, np.zeros((N * spec.rows_out, spec.C))
    deg = np.diff(rptr)
    nz = deg > 0
    for ins in spec.instrs:
        R = spline_values(table, erow, et, slice(ins.w_off - spec.col0, ins.w_off - spec.col0 + C), np.float64)
        d1, d_out = 2 * spec.in_l[ins.in_block] + 1, 2 * spec.out_l[ins.out_block] + 1
        for M, m1, m2, cg in ins.triples:
            h = H[N * spec.roff_in[ins.in_block] + snd.astype(np.int64) * d1 + m1].astype(np.float64)
            seg = np.add.reduceat(cg * Y[:, ins.sh_off + m2, None].astype(np.float64) * h * R, rptr[:-1][nz], axis=0)
            ref[N * spec.roff_out[ins.out_block] + np.nonzero(nz)[0] * d_out + M] += seg
    return ref


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("program")
    ap.add_argument("--op", type=int, default=11, help="index of the conv op in the program")
    ap.add_argument("--atoms", type=int, default=10000)
    ap.add_argument("--degree", type=int, default=60)
    ap.add_argument("--graph", default="random", help="random, lattice or fixture:<case.npz>")
    ap.add_argument("--radial", choices=["spline", "input"], default="spline",
                    help="evaluate the spline table in the kernel, or read precomputed R (R1 path)")
    ap.add_argument("--reg-acc", type=int, default=0, help="accumulator vectors kept in registers")
    ap.add_argument("--no-prefetch", action="store_true", help="disable the next-edge prefetch")
    ap.add_argument("--chunks", type=int, default=24 * 16, help="receiver chunks (index-space size)")
    ap.add_argument("--n-int", type=int, default=1024, help="spline intervals")
    ap.add_argument("--cflags", default="-O2", help="tpc-clang flags (write --cflags=...)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-check", action="store_true", help="skip the float64 reference")
    ap.add_argument("--keep", help="keep the generated kernel and data in this directory")
    args = ap.parse_args()

    from turbomace.program import Program

    spec = spec_from_program(Program.load(args.program), args.op)
    src, meta = generate_forward(spec, args.radial, args.reg_acc, not args.no_prefetch)
    rng = np.random.default_rng(5)
    N, rptr, snd = make_graph(args.graph, args.atoms, args.degree, rng)
    E, C, nc, nb = int(rptr[-1]), spec.C, spec.n_cols, meta["n_blocks"]
    H = rng.standard_normal((N * spec.rows_in, C)).astype(np.float32)  # [rows, C] == device [C, rows]
    Y = rng.uniform(-1, 1, (E, 16)).astype(np.float32)
    table = (rng.standard_normal((args.n_int, 4, nc)) * 0.5).astype(np.float32)
    erow = rng.integers(0, args.n_int, E).astype(np.int32)
    et = rng.uniform(0, 1, E).astype(np.float32)
    chunks = balanced_chunks(rptr, args.chunks)

    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, "build", "gaudi")) as tmp:
        work = args.keep or tmp
        os.makedirs(work, exist_ok=True)
        path = lambda name: os.path.join(work, name)
        with open(path("conv_fwd.c"), "w") as f:
            f.write(src)
        t0 = time.time()
        subprocess.run(["tpc-clang", "-march=gaudi2", *args.cflags.split(), "-c", path("conv_fwd.c"),
                        "-o", path("conv_fwd.o")], check=True)
        compile_s = time.time() - t0

        def tensor(kind, name, arr, dims):
            np.ascontiguousarray(arr).tofile(path(name + ".bin"))
            dt = "i32" if arr.dtype == np.int32 else "f32"
            return f"{kind} {name} {dt} {path(name + '.bin')} {dims}"

        lines = [f"elf {path('conv_fwd.o')}", f"index_space {len(chunks) - 1}", f"scalar_i32 {N}",
                 tensor("input", "H", H, f"{C} {N * spec.rows_in}"), tensor("input", "Y", Y, f"16 {E}")]
        if args.radial == "spline":  # [n_int, 4, nb, 64] -> [n_int, nb, 4, 64] = device [64, n_int*nb*4]
            lines += [tensor("input", "table", table.reshape(args.n_int, 4, nb, 64).transpose(0, 2, 1, 3),
                             f"64 {args.n_int * nb * 4}"),
                      tensor("input", "erow", erow, f"{E}"), tensor("input", "et", et, f"{E}")]
        else:
            R = spline_values(table, erow, et, slice(0, nc), np.float32).astype(np.float32)
            lines.append(tensor("input", "R", R, f"64 {E * nb}"))
        lines += [tensor("input", "snd", snd, f"{E}"), tensor("input", "rptr", rptr, f"{N + 1}"),
                  tensor("input", "chunks", chunks, f"{len(chunks)}"),
                  f"output out f32 {path('out.bin')} {C} {N * spec.rows_out}", f"reps {args.reps}"]
        with open(path("spec.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        res = subprocess.run([RUN_NODE, GLUE, path("spec.txt")], check=True, capture_output=True, text=True)
        ms = float(res.stdout.split()[1])
        got = np.fromfile(path("out.bin"), dtype=np.float32).reshape(N * spec.rows_out, C)

    report = {"experiment": "E3-conv-fwd", "op": args.op, "C": C, "graph": args.graph, "atoms": N, "edges": E,
              "chunks": len(chunks) - 1, **meta, "cflags": args.cflags, "n_int": args.n_int,
              "ms": ms, "ns_per_edge": ms * 1e6 / E, "tpc_compile_s": round(compile_s, 2)}
    if not args.no_check:
        ref = reference(spec, N, rptr, snd, H, Y, table, erow, et)
        report["rel_err"] = float(np.abs(got - ref).max() / np.abs(ref).max())
    print(json.dumps(report))
    return 0 if args.no_check or report["rel_err"] < 1e-5 else 2


if __name__ == "__main__":
    sys.exit(main())
