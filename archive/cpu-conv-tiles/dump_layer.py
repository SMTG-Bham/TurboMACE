#!/usr/bin/env python
"""Dump what conv_tiles_bench.cpp needs from a .tmace model (issue #316).

Writes into --out:
  layer_instr.txt   one conv op (default: the last, MACE-OMAT-0 medium's layer 2): channel count, irreps and the
                    instruction list with its Clebsch-Gordan triples, as the engine's ConvOp reads them
  graph<N>.bin      (unless --no-graph) the engine-ordered edge list of the SrTiO3 timing case with <N> atoms
                    (scratch/2026-11/supervisor/cpu_case_bench.py: 0.02 A rattle, seed 1): per edge its sender and
                    the row and fraction t of the spline table it reads, so the benchmark touches the table and
                    the sender features in the pattern of a real call

The spline grids are not exposed by the Python API. The engine prints them with TM_DEBUG=1 when it builds the
tables ("radial grid a-b: n_0 n_1 ...", one line per element-pair table, per-pair grids of TM_PAIR_SEGS segments
over [0, r_max)); this script sets TM_DEBUG, captures the engine's stderr during the first call and parses those
lines. A row of table p, segment g, interval i is the cumulative interval count before it, as in
RadialOp::spline_eval (cpp/src/cpu/radial_host.hpp). Only per-pair grids are handled (models with a distance
transform, such as MACE-OMAT-0); the total is checked against the table size the engine prints.

Run it in a job with the worktree's Python:
  python archive/cpu-conv-tiles/dump_layer.py --model omat.tmace --out <folder> --atoms 1080
"""
import argparse
import os
import re
import struct
import sys
import tempfile

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def srtio3(n_atoms):
    from ase import Atoms

    n = round((n_atoms / 5) ** (1 / 3))
    if 5 * n ** 3 != n_atoms:
        raise SystemExit(f"--atoms: {n_atoms} is not 5 n^3")
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 cell=[a, a, a], pbc=True)
    at = unit * (n, n, n)
    at.rattle(0.02, seed=1)
    return at


class Stderr:
    """Capture fd 2 (the engine's TM_DEBUG lines) into a temporary file."""

    def __enter__(self):
        sys.stderr.flush()
        self.f = tempfile.TemporaryFile(mode="w+b")
        self.saved = os.dup(2)
        os.dup2(self.f.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stderr.flush()
        os.dup2(self.saved, 2)
        os.close(self.saved)
        self.f.seek(0)
        self.text = self.f.read().decode(errors="replace")
        self.f.close()


def write_instr(prog, conv, path):
    a = conv.attrs
    ir_in, ir_out = a["irreps_in"], a["irreps_out"]
    with open(path, "w", newline="\n") as f:
        f.write(f"# conv op '{conv.output}' (inputs {conv.inputs}); cg lines: M m1 m2 value\n")
        f.write(f"C {ir_in[0][0]}\n")
        for name, ir in (("irreps_in", ir_in), ("irreps_out", ir_out)):
            f.write(f"{name} {len(ir)}\n")
            for mul, l, p in ir:
                f.write(f"{mul} {l} {p}\n")
        f.write(f"instructions {len(a['instructions'])}\n")
        for k, ins in enumerate(a["instructions"]):
            idx = np.asarray(prog.tensors[conv.params[f"cg_idx{k}"]]).reshape(-1, 3)
            val = np.asarray(prog.tensors[conv.params[f"cg_val{k}"]]).reshape(-1)
            f.write(f"I {ins['in_block']} {ins['out_block']} {ins['sh_off']} {ins['w_off']} {len(val)}\n")
            for (M, m1, m2), v in zip(idx, val):
                f.write(f"{M} {m1} {m2} {v:.17g}\n")


def describe(prog, conv):
    a = conv.attrs
    ir_in, ir_out = a["irreps_in"], a["irreps_out"]
    pairs = triples = 0
    print(f"conv '{conv.output}': in {ir_in} out {ir_out}")
    for k, ins in enumerate(a["instructions"]):
        idx = np.asarray(prog.tensors[conv.params[f"cg_idx{k}"]]).reshape(-1, 3)
        np_k = len({(int(M), int(m1)) for M, m1, _ in idx})
        l1, lo = ir_in[ins["in_block"]][1], ir_out[ins["out_block"]][1]
        print(f"  ins {k}: l_in {l1} l_sh {ins.get('sh_l')} l_out {lo} sh_off {ins['sh_off']} w_off {ins['w_off']} "
              f"triples {len(idx)} pairs {np_k} M {len({int(M) for M, _, _ in idx})} "
              f"m1 {len({int(m1) for _, m1, _ in idx})}")
        pairs += np_k
        triples += len(idx)
    w = [ins["w_off"] for ins in a["instructions"]]
    C = ir_in[0][0]
    print(f"  total: {len(w)} instructions, {pairs} pairs, {triples} triples, weight columns "
          f"{min(w)}..{max(w) + C} ({max(w) + C - min(w)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--atoms", type=int, default=1080)
    ap.add_argument("--layer", type=int, default=-1, help="index among the conv ops (default: the last)")
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from turbomace.program import Program

    prog = Program.load(args.model)
    convs = [op for op in prog.ops if op.op == "conv"]
    print(f"{len(convs)} conv ops; meta r_max {prog.meta.get('r_max')} sh_lmax {prog.meta.get('sh_lmax')}")
    for c in convs:
        describe(prog, c)
    conv = convs[args.layer]
    write_instr(prog, conv, os.path.join(args.out, "layer_instr.txt"))
    print(f"wrote layer_instr.txt for conv '{conv.output}'")
    if args.no_graph:
        return

    os.environ["TM_DEBUG"] = "1"
    import turbomace
    from turbomace.neighbors import build_graph

    model = turbomace.load(args.model, device="cpu", precision="fp64")
    at = srtio3(args.atoms)
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    with Stderr() as cap:
        res = model.compute_graph(g, forces=True, virial=True)  # builds the spline tables
    print(f"energy per atom {float(np.atleast_1d(res['energy'])[0]) / len(at):.10f}")
    grids = re.findall(r"^radial grid (\d+)-(\d+):((?: \d+)+)$", cap.text, re.M)
    info = re.search(r"^radial: (\d+) pair tables x ([0-9.]+) intervals \(mean, per-pair grids\) x (\d+) cols, "
                     r"err \S+ ([0-9.]+) MB$", cap.text, re.M)
    for line in cap.text.splitlines():
        if line.startswith("radial:"):
            print("engine:", line)
    if not grids or not info:
        raise SystemExit("no per-pair spline grids in the engine's TM_DEBUG output: not handled by this script")
    P, n_out = int(info.group(1)), int(info.group(3))
    if len(grids) != P:
        raise SystemExit(f"{len(grids)} grid lines for {P} tables (more than one radial op?)")
    tab_of, seg_n, seg_start, n_rows = {}, [], [], 0
    for p, (a, b, counts) in enumerate(grids):
        n = np.array(counts.split(), dtype=np.int64)
        tab_of[(int(a), int(b))] = tab_of[(int(b), int(a))] = p
        seg_n.append(n)
        seg_start.append(n_rows + np.concatenate([[0], np.cumsum(n)[:-1]]))
        n_rows += int(n.sum())
        print(f"  table {p} ({a}-{b}): {int(n.sum())} intervals in {len(n)} segments")
    nsp = len(seg_n[0])
    mb = n_rows * 4 * n_out * 8 / 1048576
    print(f"spline table: {P} tables, {n_rows} rows of {4 * n_out * 8} bytes ({n_out} columns), {mb:.1f} MB as "
          f"float64 (engine: {info.group(4)} MB)")
    if abs(mb - float(info.group(4))) > 0.06:
        raise SystemExit("the parsed grids do not give the engine's table size")
    seg_len = model.r_max / nsp

    # the engine's order: nodes stable by species, edges stable by (internal) receiver
    species = np.asarray(g.species).astype(np.int64)
    snd, rcv = np.asarray(g.sender, dtype=np.int64), np.asarray(g.receiver, dtype=np.int64)
    pos, shifts = np.asarray(g.positions), np.asarray(g.shifts)
    N = len(species)
    node_perm = np.argsort(species, kind="stable")
    node_inv = np.empty(N, dtype=np.int64)
    node_inv[node_perm] = np.arange(N)
    r = np.linalg.norm(pos[rcv] - pos[snd] + shifts, axis=1)
    tab = np.array([tab_of[(int(a), int(b))] for a, b in zip(species[snd], species[rcv])], dtype=np.int64)
    s_i, r_i = node_inv[snd], node_inv[rcv]
    order = np.argsort(r_i, kind="stable")
    s_i, r_i, r, tab = s_i[order], r_i[order], r[order], tab[order]
    keep = r < model.r_max
    s_i, r_i, r, tab = s_i[keep], r_i[keep], r[keep], tab[keep]
    E = len(r)
    row_ptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(row_ptr, r_i + 1, 1)
    row_ptr = np.cumsum(row_ptr)
    sgi = np.minimum((r / seg_len).astype(np.int64), nsp - 1)
    nn = np.array([seg_n[p][q] for p, q in zip(tab, sgi)], dtype=np.int64)
    st = np.array([seg_start[p][q] for p, q in zip(tab, sgi)], dtype=np.int64)
    s = (r - sgi * seg_len) * (nn / seg_len)
    i = np.minimum(s.astype(np.int64), nn - 1)
    row = st + i
    t = s - i
    deg = np.diff(row_ptr)
    uniq, counts = np.unique(row, return_counts=True)
    print(f"graph: N {N} E {E} degree min {deg.min()} mean {deg.mean():.2f} max {deg.max()}; r min {r.min():.4f} "
          f"max {r.max():.4f}; distinct table rows read {len(uniq)} of {n_rows} "
          f"({len(uniq) * 4 * n_out * 8 / 1048576:.1f} MB as float64)")
    cs = np.sort(counts)[::-1].cumsum() / E
    print("share of the edges in the most-read rows: " + ", ".join(
        f"{k} rows {100 * cs[min(k, len(cs)) - 1]:.0f}%" for k in (8, 16, 32, 64, 128, 256, 512)))
    per_node = [len(np.unique(row[row_ptr[n]:row_ptr[n + 1]])) for n in range(N)]
    print(f"distinct rows per node: mean {np.mean(per_node):.1f} of {deg.mean():.1f} edges")
    print("edges per table:", np.bincount(tab, minlength=P).tolist())
    path = os.path.join(args.out, f"graph{N}.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<5q", 0x316E0001, N, E, n_rows, n_out))
        f.write(row_ptr.astype("<i8").tobytes())
        f.write(s_i.astype("<i4").tobytes())
        f.write(row.astype("<i4").tobytes())
        f.write(t.astype("<f8").tobytes())
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
