"""Replayed training steps over batches of changing shapes: ``GraphedSteps``' bounded cache against eager steps (#802).

``python -m bench.training_graph_buckets MODEL.tmace DATA_DIR [--batches 400] [--size 8] [--buckets 64 256]
[--max-graphs 4 16 64] [--dtype float32] [--json OUT]``

A pass over ``--batches`` batches of ``--size`` molecules each drawn at random from rMD17 ethanol, malonaldehyde and
uracil (train split 01, ``DATA_DIR`` as for ``bench.readout_ridge``): 9 or 12 atoms per molecule, so the atom count
of a batch takes one of ``size + 1`` values and its edge count changes with every batch. Energies are offset per
element by a least-squares fit of the labels to the compositions; the loss is energy plus force MSE and Adam steps
at 1e-6. Graphs are built on the host and copied to the device once, before timing (the "packing" time is
reported apart).

* ``eager``: ``TrainableProgram.energy_forces``, backward and fused Adam per batch;
* ``replay``: :class:`~turbomace.training_graph.GraphedSteps` with capturable Adam, for each ``--buckets`` edge
  bucket and each ``--max-graphs``.

For each it reports the wall time of the whole pass (recordings included), the median step over the second half of
the pass, and for replay the recordings, hits, evictions, hit rate, recording seconds, the memory the held
recordings keep and the fraction of padding edges. The largest weight difference between each replay run and the
eager run at the end measures how far the two drift apart (capturable and fused Adam round differently in fp32).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # e3nn's packaged constants on PyTorch >= 2.6

KCAL = 0.0433641153087705  # eV per kcal/mol
MOLECULES = ("ethanol", "malonaldehyde", "uracil")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--batches", type=int, default=400)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--buckets", type=int, nargs="+", default=[64, 256])
    p.add_argument("--max-graphs", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--dtype", default="float32")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from ase import Atoms

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.program import Program
    from turbomace.training import TrainableProgram
    from turbomace.training_graph import GraphedSteps

    dtype, dev = getattr(torch, a.dtype), "cuda"
    program = Program.load(a.model)
    tm = load(program, radial="exact")
    data = {m: np.load(os.path.join(a.data, f"rmd17_{m}_train_01.npz")) for m in MOLECULES}
    rng = np.random.default_rng(802)
    t0 = time.perf_counter()
    batches, comps, labels = [], [], []
    elements = sorted({int(z) for d in data.values() for z in d["nuclear_charges"]})
    for _ in range(a.batches):
        mols = rng.choice(len(MOLECULES), size=a.size)
        frames = rng.integers(0, 1000, size=a.size)
        ats, e, f = [], [], []
        for m, i in zip(mols, frames):
            d = data[MOLECULES[m]]
            ats.append(Atoms(numbers=d["nuclear_charges"], positions=d["coords"][i]))
            e.append(d["energies"][i] * KCAL)
            f.append(d["forces"][i] * KCAL)
        g, _, _ = build_graph(ats, tm.r_max, tm.species_of)
        t = lambda x, dt=dtype: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)  # noqa: E731
        batches.append(dict(positions=t(g.positions), species=t(g.species, torch.long),
                            system=t(g.system, torch.long), sender=t(g.sender, torch.long),
                            receiver=t(g.receiver, torch.long), shifts=t(g.shifts),
                            forces=t(np.concatenate(f).reshape(-1, 3))))
        comps.append([[int(np.sum(at.numbers == z)) for z in elements] for at in ats])
        labels.append(e)
    packing = time.perf_counter() - t0
    # per-element offsets: the labels' least-squares fit to the compositions (minimum norm)
    c = np.linalg.lstsq(np.concatenate(comps).astype(float), np.concatenate(labels), rcond=None)[0]
    for b, comp, e in zip(batches, comps, labels):
        b["energy"] = torch.as_tensor(np.asarray(e) - np.asarray(comp, dtype=float) @ c, dtype=dtype, device=dev)
    atoms = sorted({int(b["positions"].shape[0]) for b in batches})
    edges = [int(b["sender"].shape[0]) for b in batches]
    print(f"{a.batches} batches of {a.size}: atom counts {atoms}, edges {min(edges)}-{max(edges)}; packing "
          f"{packing:.1f} s", flush=True)

    base = TrainableProgram(program).to(dev, dtype)
    sizes = [int(torch.unique(b["system"]).numel()) for b in batches]

    def loss_fn(e, f, b):
        return ((e - b["energy"]) ** 2).mean() + ((f - b["forces"]) ** 2).mean()

    def run(step):
        times = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for b, n in zip(batches, sizes):
            t1 = time.perf_counter()
            step(b, n)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t1)
        return time.perf_counter() - start, float(np.median(times[len(times) // 2:]))

    net_e = copy.deepcopy(base)
    opt_e = torch.optim.Adam(net_e.parameters(), lr=1e-6, fused=True)

    def eager(b, n):
        opt_e.zero_grad(set_to_none=True)
        e, f = net_e.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                   b["shifts"], n)
        loss_fn(e, f, b).backward()
        opt_e.step()

    total, median = run(eager)
    rows = [dict(way="eager", seconds=total, median_step_ms=median * 1e3)]
    print(rows[-1], flush=True)
    for bucket in a.buckets:
        for max_graphs in a.max_graphs:
            net = copy.deepcopy(base)
            opt = torch.optim.Adam(net.parameters(), lr=1e-6, capturable=True)
            steps = GraphedSteps(net, opt, loss_fn, r_max=tm.r_max, edge_bucket=bucket, max_graphs=max_graphs,
                                 warmup=2)
            total, median = run(lambda b, n: steps(b))
            diff = max(float((x - y).detach().abs().max())
                       for x, y in zip(net_e.weights.values(), net.weights.values()))
            st = dict(steps.stats)
            rows.append(dict(way="replay", edge_bucket=bucket, max_graphs=max_graphs, seconds=total,
                             median_step_ms=median * 1e3, hit_rate=steps.hit_rate,
                             padding_fraction=st["padded_edges"] / (st["edges"] + st["padded_edges"]),
                             weight_diff_vs_eager=diff, **st))
            print(rows[-1], flush=True)
            del steps, net, opt
            torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(torch=torch.__version__, device=torch.cuda.get_device_name(), dtype=a.dtype,
                           batches=a.batches, size=a.size, atom_counts=atoms, edges=[min(edges), max(edges)],
                           packing_seconds=packing, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
