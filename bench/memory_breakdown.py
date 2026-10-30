"""Device memory of the CUDA engine by buffer category, per atom and per edge.

Each size runs in a freshly loaded model (engine buffers only grow, so a smaller system after a larger
one would report the larger capacity). The structure is a rattled SrTiO3 perovskite supercell.

    python -m bench.memory_breakdown omat.tmace --sizes 6 12 20 --precision fp32 fp64 --output mem.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

CATEGORIES = ("edge_values", "node_values", "graph", "edge_geometry", "op_workspaces", "outputs",
              "graph_replay_staging", "tile_arena", "tile_lists", "tile_edges", "node_forces")


def perovskite(n: int, seed: int = 0):
    from ase import Atoms
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * a, pbc=True)
    at = unit * (n, n, n)
    at.rattle(0.02, seed=seed)
    return at


def measure(model_path: str, n: int, precision: str, spline_budget: int, checkpoint: bool = False,
            tile_rows: int = 0, forces: bool = True, stress: bool = True) -> dict:
    import torch

    from turbomace import load

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tm = load(model_path, device="cuda", precision=precision)
    tm.engine.set_options(True, tm.spline_tol, int(spline_budget))  # see #21: OMAT tables exceed 512 MB
    tm.engine.checkpointing = checkpoint
    tm.engine.tile_rows = tile_rows
    at = perovskite(n)
    tm.compute(at, forces=forces, stress=stress, max_atoms=len(at))
    torch.cuda.synchronize()
    rep = dict(tm.engine.memory_report())
    rep["torch_peak_allocated"] = int(torch.cuda.max_memory_allocated())
    atoms, edges = rep["n_nodes"], rep["n_edges"]
    out = {"cells": n, "atoms": atoms, "edges": edges, "precision": precision, "checkpoint": checkpoint,
           "tile_rows": tile_rows,
           "bytes": rep,
           "bytes_per_atom": {k: rep.get(k, 0) / atoms for k in CATEGORIES + ("torch_peak_allocated",)},
           "values": {k: v for k, v in rep.items() if k.startswith("value ")}}
    out["engine_scaling_bytes_per_atom"] = sum(rep.get(k, 0) for k in CATEGORIES) / atoms
    del tm
    torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help=".tmace file")
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 12, 20], help="supercell repeats per axis")
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp64"])
    ap.add_argument("--spline-budget", type=float, default=4.0, help="spline table budget in GB")
    ap.add_argument("--checkpoint", action="store_true", help="recompute layer internals in the backward (#24)")
    ap.add_argument("--tile-rows", type=int, default=0, help="run layers over receiver tiles of this size (#25)")
    ap.add_argument("--output", help="write the results as JSON")
    args = ap.parse_args(argv)
    rows = []
    for precision in args.precision:
        for n in args.sizes:
            r = measure(args.model, n, precision, int(args.spline_budget * (1 << 30)), args.checkpoint,
                        args.tile_rows)
            rows.append(r)
            per = r["bytes_per_atom"]
            mode = (" ckpt" if args.checkpoint else "") + (f" tile{args.tile_rows}" if args.tile_rows else "")
            print(f"{precision}{mode} {r['atoms']:>8} atoms {r['edges'] / r['atoms']:6.1f} edges/atom  "
                  f"engine {r['engine_scaling_bytes_per_atom'] / 1024:6.1f} KB/atom  "
                  + "  ".join(f"{k} {per[k] / 1024:.1f}" for k in CATEGORIES if per[k])
                  + f"  torch_peak {per['torch_peak_allocated'] / 1024:.1f}", flush=True)
            top = sorted(r["values"].items(), key=lambda kv: -kv[1])[:8]
            print("    largest values (KB/atom): "
                  + ", ".join(f"{k[6:]} {v / r['atoms'] / 1024:.2f}" for k, v in top), flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
