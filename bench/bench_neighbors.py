"""GPU neighbour-list benchmark: turbomace.neighbors.cuda_neighbor_list vs torch-sim's alchemiops cell list.

Usage: python bench/bench_neighbors.py [--repeats 30] [--model model.tmace]
Both implementations are called through the torch-sim neighbour-list signature
(positions, cell, pbc, cutoff, system_idx) with CUDA tensors; times are wall-clock medians with a device
synchronisation around every call (so they include host-side work and allocations). The edge sets are
compared first. The CPU native list (one process, OpenMP threads as set) is shown for reference.
"""

import argparse
import json
import time

import numpy as np
import torch
from ase.build import bulk

from turbomace.neighbors import _single_nl, cuda_neighbor_list


def systems():
    for n_rep, name in ((4, "128"), (6, "432"), (8, "1024"), (12, "3456"), (20, "16000")):
        at = bulk("Li", "bcc", a=3.5, cubic=True) * (n_rep, n_rep, n_rep)
        at.rattle(0.1, seed=0)
        yield f"Li bcc {len(at)} atoms (cubic)", [at]
    tri = bulk("Cu", "fcc", a=3.6) * (10, 10, 10)
    tri.set_cell(tri.cell.array + np.array([[0, 0, 0], [2.0, 0, 0], [1.5, 1.0, 0]]), scale_atoms=True)
    tri.rattle(0.1, seed=1)
    yield f"Cu fcc {len(tri)} atoms (triclinic)", [tri]
    batch = []
    for k in range(8):
        a = bulk("Li", "bcc", a=3.5, cubic=True) * (4, 4, 4)
        a.rattle(0.1, seed=10 + k)
        batch.append(a)
    yield f"8 x Li bcc {len(batch[0])} atoms (batched)", batch


def tensors(atoms_list, dev):
    pos = torch.as_tensor(np.concatenate([a.positions for a in atoms_list]), device=dev)
    cell = torch.as_tensor(np.stack([a.cell.array for a in atoms_list]), device=dev)
    sysidx = torch.as_tensor(np.repeat(np.arange(len(atoms_list)), [len(a) for a in atoms_list]), device=dev)
    return pos, cell, torch.ones(3, dtype=torch.bool, device=dev), sysidx


def keys(result, n):
    m, _, s = result
    m, s = m.long().cpu().numpy(), s.long().cpu().numpy()
    return np.sort(((m[0] * n + m[1]) * 4913 + (s[:, 0] + 8) * 289 + (s[:, 1] + 8) * 17 + (s[:, 2] + 8)))


def timed(fn, repeats, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


def end_to_end(model_path, repeats):
    """Whole-step cost with each neighbour list: a torch-sim step that rebuilds the list on every call, and an ASE evaluation."""
    import torch_sim as ts
    import torch_sim.neighbors as tsn
    from ase.spacegroup import crystal

    import turbomace
    from turbomace.ase import TurboMACECalculator
    from turbomace.torchsim import TorchSimModel

    dev = torch.device("cuda")
    tm = turbomace.load(model_path, device="cuda", precision="fp32")
    a = 3.905
    at = crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221,
                 cellpar=[a, a, a, 90, 90, 90]) * (6, 6, 6)
    at.rattle(0.03, seed=0)
    state = ts.io.atoms_to_state([at], device=dev, dtype=torch.float64)
    print(f"end to end, {len(at)} atoms (SrTiO3), model r_max {tm.r_max}")
    out = {}
    for label, fn in (("torch-sim default", None), ("alchemiops_nl_cell_list", tsn.alchemiops_nl_cell_list),
                      ("turbomace cuda_neighbor_list", cuda_neighbor_list)):
        step = TorchSimModel(tm, skin=0.0, neighbor_list_fn=fn)  # skin 0: rebuild on every call
        out[f"torch-sim step, rebuild every call: {label}"] = timed(lambda: step(state), repeats)
    reuse = TorchSimModel(tm, skin=0.5)
    reuse(state)
    out["torch-sim step, list reused (no rebuild)"] = timed(lambda: reuse(state), repeats)
    for backend in ("native", "vesin", "cuda"):
        calc = TurboMACECalculator(tm, skin=0.0, neighbor_backend=backend)  # skin 0: a fresh list on every call
        atoms = at.copy()
        atoms.calc = calc

        def evaluate():
            atoms.positions += 1e-5  # defeats ASE's cache
            atoms.get_forces()
            atoms.get_stress()

        out[f"ASE evaluation (forces + stress), fresh list: {backend}"] = timed(evaluate, repeats)
    for k, v in out.items():
        print(f"{k:70s} {v:8.2f} ms")
    print("E2EBENCH", json.dumps({k: round(v, 3) for k, v in out.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--cutoff", type=float, default=6.5)
    ap.add_argument("--model", help="a .tmace file: also time whole steps (torch-sim and ASE)")
    args = ap.parse_args()
    import torch_sim.neighbors as tsn

    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0), "cutoff", args.cutoff)
    rows = []
    for label, atoms_list in systems():
        pos, cell, pbc, sysidx = tensors(atoms_list, dev)
        n = pos.shape[0]
        ours = lambda: cuda_neighbor_list(pos, cell, pbc, args.cutoff, sysidx)  # noqa: E731
        ref = lambda: tsn.alchemiops_nl_cell_list(pos, cell, pbc, args.cutoff, sysidx)  # noqa: E731
        a, b = ours(), ref()
        same = bool(np.array_equal(keys(a, n), keys(b, n)))
        t_ours, t_ref = timed(ours, args.repeats), timed(ref, args.repeats)
        t_cpu = None
        if len(atoms_list) == 1:
            at = atoms_list[0]
            t0 = time.perf_counter()
            for _ in range(5):
                _single_nl(at, args.cutoff, "native")
            t_cpu = (time.perf_counter() - t0) / 5 * 1e3
        row = {"system": label, "edges": int(a[0].shape[1]), "same_edges": same, "turbomace_ms": round(t_ours, 3),
               "alchemiops_ms": round(t_ref, 3), "speedup": round(t_ref / t_ours, 2),
               "cpu_native_ms": None if t_cpu is None else round(t_cpu, 2),
               "dtypes_ours": [str(x.dtype).replace("torch.", "") for x in a],
               "dtypes_alchemiops": [str(x.dtype).replace("torch.", "") for x in b]}
        rows.append(row)
        print("NLBENCH", json.dumps(row), flush=True)
    print(f"{'system':42s} {'edges':>9s} {'same':>5s} {'ours ms':>9s} {'alch ms':>9s} {'x':>6s} {'cpu ms':>8s}")
    for r in rows:
        print(f"{r['system']:42s} {r['edges']:9d} {str(r['same_edges']):>5s} {r['turbomace_ms']:9.3f} "
              f"{r['alchemiops_ms']:9.3f} {r['speedup']:6.2f} {'-' if r['cpu_native_ms'] is None else r['cpu_native_ms']:>8}")


    if args.model:
        end_to_end(args.model, max(10, args.repeats // 2))


if __name__ == "__main__":
    main()
