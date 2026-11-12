"""Per-kernel device times of one GaudiModel step, with a sync around every launch (#153).

    python bench/gaudi/kernel_times.py CASE [--no-factorise] [--radial-path auto|R0|R1] [--top 30]

CASE is a fixture in ``build/gaudi/fixtures`` (for example mp0_864). Plans are switched off so that every
kernel is a separate launch. Each launch is timed between two syncs, which adds about 0.4 ms per launch, so
the total is far above the real step; use the ranking and the per-kernel times, not the sum.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def kernel_names(m):
    """Readable names for the model's kernels, keyed by kernel handle."""
    names = {}
    for attr, label in (("k_geo", "geometry"), ("k_force", "forces"), ("k_mul", "act-bwd mul"), ("k_add2", "add2")):
        if hasattr(m, attr):
            names[getattr(m, attr)] = label
    for k, v in getattr(m, "_kcache", {}).items():
        names[v] = "dvec" if isinstance(k[0], tuple) else str(k[0])
    for kind, op, obj, _ in m.steps:
        if kind == "fused":
            for j, (_, key) in enumerate(obj.sym.fwd_parts):
                names[key] = f"{op.output}.sym_fwd{j}"
            for j, (_, key) in enumerate(obj.sym.parts):
                names[key] = f"{op.output}.sym_bwd{j}"
            names[obj.lin.k_add], names[obj.lin.k_zero] = "lin add", "lin zero"
        elif kind in ("add", "act"):
            names[obj] = f"{kind}:{op.output}"
        elif kind == "linear":
            names[obj.k_add], names[obj.k_zero] = "lin add", "lin zero"
    for i, c in enumerate(m.conv_list):
        for attr in ("k_fwd", "k_recv", "k_seg", "k_fwd_r1", "k_recv_r1", "k_hid_f", "k_hid_b"):
            if hasattr(c, attr):
                names[getattr(c, attr)] = f"conv{i}.{attr}"
        for p, (kf, kr) in getattr(c, "z_kernels", {}).items():
            names[kf], names[kr] = f"conv{i}.z_fwd{p}", f"conv{i}.z_recv{p}"
    return names


def node_names(rt, names):
    """Readable names for the runtime's graph nodes, keyed by node handle."""
    inv = {}
    for sig, h in rt._nodes.items():
        if sig[0] == "gemm":
            inv[h] = f"gemm{sig[1:4]}"
        elif sig[0] == "group":
            inv[h] = "group:" + names.get(sig[1], f"k{sig[1] % 1000}") + "+" + ",".join(str(g[:3]) for g in sig[-1])
        elif sig[0] == "transpose":
            inv[h] = f"transpose{sig[1:]}"
        else:
            inv[h] = names.get(sig[0], f"k{sig[0] % 1000}")
    return inv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case")
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--no-factorise", action="store_true")
    ap.add_argument("--radial-path", default="auto")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args(argv)
    from ase import Atoms

    from turbomace.gaudi import GaudiModel

    z = np.load(os.path.join(args.fixtures, args.case + ".npz"))
    at = Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])
    m = GaudiModel(os.path.join(args.fixtures, "mp0_medium.tmace"), factorise=not args.no_factorise,
                   radial_path=args.radial_path, plans=False)
    m.compute(at)
    rt, orig, log = m.rt, m.rt.launch, []

    def timed(node, addrs, stream=0):
        rt.sync()
        t = time.perf_counter()
        orig(node, addrs, stream)
        rt.sync()
        log.append((node, time.perf_counter() - t))

    rt.launch = timed
    for _ in range(3):  # keep the last step
        log.clear()
        m.compute(at)
    rt.launch = orig
    inv = node_names(rt, kernel_names(m))
    agg, cnt = {}, {}
    for h, t in log:
        k = inv.get(h, "?")
        agg[k] = agg.get(k, 0.0) + t
        cnt[k] = cnt.get(k, 0) + 1
    print(f"{args.case}: {len(at)} atoms, factorise {not args.no_factorise}, {len(log)} launches, "
          f"launch-synced total {1e3 * sum(t for _, t in log):.1f} ms")
    for k, t in sorted(agg.items(), key=lambda x: -x[1])[:args.top]:
        print(f"   {k:<44s} {1e3 * t:8.2f} ms  x{cnt[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
