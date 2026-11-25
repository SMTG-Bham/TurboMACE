"""crossover.py MODEL PREC SIZES: compute() per call with the GPU neighbour list forced against the host list forced.

MODEL: a .tmace file, a mace-torch checkpoint, or ``synthetic`` (the bench suite's residual model, 16x0e+16x1o, H/C/O,
r_max 4.5, on its bulk structures); SIZES: comma-separated Si supercell repeats of the 8-atom cubic cell as AxBxC
(``1x1x1,2x1x1,...``), or bench-suite repeats for ``synthetic``. For each structure, ROUNDS rounds alternate the two
lists (order reversed every round), each NCALL calls with positions jittered by 1e-3 A (a new list every call, as an
ASE loop does). Also the engine alone on a prepared graph (graph replay) at each size, as a measure of the model's
cost. Prints 'NL_JSON {...}' per structure: median ms of the per-round medians for each list, the expected edges
(N^2 / V * 4/3 pi r_max^3), the edges of the list, and the engine-only ms.
"""
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
import turbomace  # noqa: E402
import turbomace.model as M  # noqa: E402

ROUNDS = int(os.environ.get("ROUNDS", "5"))
NCALL = int(os.environ.get("NCALL", "40"))


def load(spec, prec):
    if spec == "synthetic":
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model
        return turbomace.load(export_model(make_model(seed=0)), device="cuda", precision=prec)
    if spec.endswith(".tmace"):
        return turbomace.load(spec, device="cuda", precision=prec)
    from turbomace.export.mace_export import export_model
    return turbomace.load(export_model(torch.load(spec, map_location="cpu", weights_only=False)), device="cuda",
                          precision=prec)


def structures(spec, sizes, tm):
    out = []
    if spec == "synthetic":
        from turbomace._testing import bulk_structures
        for s in sizes:
            r = int(s)
            out.append((f"bulk{8 * r ** 3}", bulk_structures(8 * r ** 3, 1, tm.atomic_numbers, seed=1)[0]))
        return out
    from ase.build import bulk
    for s in sizes:
        a, b, c = (int(x) for x in s.split("x"))
        at = bulk("Si", "diamond", a=5.43, cubic=True) * (a, b, c)
        at.rattle(0.02, seed=1)
        out.append((f"Si{len(at)}", at))
    return out


def timed(tm, at, rng, gpu):
    M._CUDA_NL_MIN_ATOMS = 0 if gpu else 10 ** 9
    ts = []
    for _ in range(NCALL):
        at.positions += 1e-3 * rng.normal(size=at.positions.shape)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tm.compute(at, forces=True, stress=True)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def engine_only(tm, at):
    from turbomace._graph_version import next_graph_version
    from turbomace.neighbors import batched_neighbor_list
    dev = torch.device("cuda")
    f64 = dict(dtype=torch.float64, device=dev)
    pos = torch.as_tensor(at.positions, **f64).contiguous()
    cell = torch.as_tensor(at.cell.array[None], **f64).contiguous()
    pbc = torch.as_tensor(at.pbc[None], dtype=torch.bool, device=dev)
    system = torch.zeros(len(at), dtype=torch.int64, device=dev)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, 1, compact=True)
    species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
    sys32 = system.to(torch.int32)
    version = next_graph_version()
    tm.prepare_graph(species, sys32, snd, rcv, sh, 1, version)
    ne = int(snd.numel())

    def call():
        tm.compute_torch(pos, species, sys32, None, None, None, 1, version, forces=True, virial=True, cells=cell)

    for _ in range(10):
        call()
    torch.cuda.synchronize()
    ms = []
    for _ in range(50):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        call()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b))
    return statistics.median(ms), ne


def main():
    spec, prec, sizes = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    tm = load(spec, prec)
    rng = np.random.default_rng(0)
    for name, at in structures(spec, sizes, tm):
        tm.compute(at)  # warm-up: tables, kernels
        M._CUDA_NL_MIN_ATOMS = 0
        tm.compute(at)
        gpu, host = [], []
        for r in range(ROUNDS):
            order = (True, False) if r % 2 == 0 else (False, True)
            for g in order:
                (gpu if g else host).append(timed(tm, at, rng, g))
        eng, ne = engine_only(tm, at)
        vol = abs(float(np.linalg.det(at.cell.array)))
        exp_edges = len(at) ** 2 / vol * 4.0 / 3.0 * np.pi * tm.r_max ** 3
        out = dict(model=os.path.basename(spec), prec=prec, structure=name, atoms=len(at), r_max=tm.r_max,
                   expected_edges=round(exp_edges), edges=ne, gpu_ms=statistics.median(gpu),
                   host_ms=statistics.median(host), gpu_rounds=[round(x, 4) for x in gpu],
                   host_rounds=[round(x, 4) for x in host], engine_ms=eng, job=os.environ.get("SLURM_JOB_ID"))
        out["gpu_vs_host"] = out["gpu_ms"] / out["host_ms"] - 1
        print("NL_JSON " + json.dumps(out), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
