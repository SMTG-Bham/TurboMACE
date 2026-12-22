"""Optimiser-inclusive force-training step time on changing structures, reference against projected contraction,
across edge counts (#798, box 2).

``python -m bench.training_changing MODEL.tmace [--sizes 2 3 4 6 8 10] [--steps 8] [--dtype float32] [--json OUT]``

Cubic SrTiO3 n x n x n (5 n^3 atoms) with MACE-OMAT-0 medium and the exact radial MLP. Every step trains on a new
structure: the cell rattled by 0.05 Angstrom with that step's seed, so positions and edges change from step to step
(the edge count is reported as min-max). One step is the full training update: energies and forces with
``create_graph=True``, energy plus force MSE, backward and ``Adam.step`` (fused on CUDA). The graph is built on the
host for each structure; its time and the host-to-device copy are reported apart from the step. Two warm-up steps
per size and path (after a process-wide warm-up), then the median of ``--steps``; the paths alternate by size and share the structures. On CUDA the
peak allocation above the pre-step allocation is reported too. The largest viable batch at equal accuracy is in the
capacity table of ``bench/baselines/training-conv-2026-12-16.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 6, 8, 10])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from ase import Atoms

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.program import Program
    from turbomace.training import TrainableProgram

    prog = Program.load(a.model)
    tm = load(prog, radial="exact")
    lat = 3.905
    sto = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                cell=[lat] * 3, pbc=True)
    dt = getattr(torch, a.dtype)
    cuda = a.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    nets = {way: TrainableProgram(prog, contraction=way).to(a.device, dt) for way in ("reference", "projected")}
    opts = {way: torch.optim.Adam(net.parameters(), lr=1e-5, fused=cuda) for way, net in nets.items()}
    out = dict(device=torch.cuda.get_device_name(0) if cuda else "cpu", torch=torch.__version__, dtype=a.dtype,
               steps=a.steps, rows=[])
    def step(way, g):
        t = lambda x, d=dt: torch.as_tensor(np.asarray(x), dtype=d, device=a.device)  # noqa: E731
        args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long),
                t(g.receiver, torch.long), t(g.shifts), 1)
        opts[way].zero_grad(set_to_none=True)
        e, f = nets[way].energy_forces(*args)
        ((e ** 2).mean() + (f ** 2).mean()).backward()
        opts[way].step()

    # process-wide warm-up (CUDA context, libraries, plans, the fused optimiser), on a size of its own
    w = sto * (2, 2, 2)
    for i in range(4):
        w.rattle(0.05, seed=i)
        for way in nets:
            step(way, build_graph([w], tm.r_max, tm.species_of)[0])
    sync()
    for n in a.sizes:
        structures, graphs, build_s, edges = [], [], [], []
        for i in range(a.steps + 2):
            s = sto * (n, n, n)
            s.rattle(0.05, seed=1000 * n + i)
            t0 = time.perf_counter()
            g, _, _ = build_graph([s], tm.r_max, tm.species_of)
            build_s.append(time.perf_counter() - t0)
            graphs.append(g)
            edges.append(int(len(g.sender)))
        for way in ("reference", "projected") if n % 2 else ("projected", "reference"):
            net, opt = nets[way], opts[way]
            times, copy_s, peak, ok = [], [], 0.0, True
            for i, g in enumerate(graphs):
                t = lambda x, d=dt: torch.as_tensor(np.asarray(x), dtype=d, device=a.device)  # noqa: E731
                sync(); t0 = time.perf_counter()
                args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long),
                        t(g.receiver, torch.long), t(g.shifts), 1)
                sync(); t1 = time.perf_counter()
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                try:
                    opt.zero_grad(set_to_none=True)
                    e, f = net.energy_forces(*args)
                    loss = (e ** 2).mean() + (f ** 2).mean()
                    loss.backward()
                    opt.step()
                    sync()
                except torch.OutOfMemoryError:
                    ok = False
                    break
                t2 = time.perf_counter()
                if i >= 2:
                    times.append(t2 - t1)
                    copy_s.append(t1 - t0)
                    if cuda:
                        peak = max(peak, (torch.cuda.max_memory_allocated() - base) / 2 ** 20)
                del args, e, f, loss
            if cuda:
                torch.cuda.empty_cache()
            row = dict(way=way, n=n, atoms=5 * n ** 3, edges=[min(edges), max(edges)], ok=ok,
                       step_ms=statistics.median(times) * 1e3 if ok else None,
                       step_ms_min_max=[min(times) * 1e3, max(times) * 1e3] if ok else None,
                       copy_ms=statistics.median(copy_s) * 1e3 if ok else None,
                       graph_build_ms=statistics.median(build_s) * 1e3,
                       atoms_per_s=5 * n ** 3 / statistics.median(times) if ok else None,
                       peak_mib=peak if cuda and ok else None)
            out["rows"].append(row)
            print(row, flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
