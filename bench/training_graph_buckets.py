"""Training epochs over batches of changing shapes: ``GraphedSteps``' bounded cache against eager steps (#802).

``python -m bench.training_graph_buckets MODEL.tmace DATA_DIR [--molecules ...] [--epochs 3] [--batches 200]
[--size 8] [--buckets 64 256] [--max-graphs 4 16 64] [--pools own shared] [--lr 1e-5] [--validation 100]
[--dtype float32] [--json OUT] [--plan-only]``

``--plan-only`` builds the host graphs and predicts cache counts for the same batches without CUDA,
training or validation labels. GPU runs compare the measured cache counts to this plan.

Each epoch is ``--batches`` batches of ``--size`` molecules, each drawn at random from ``--molecules`` of rMD17
(train split 01, ``DATA_DIR`` as for ``bench.readout_ridge``). The default, ethanol, malonaldehyde and uracil (9 or 12
atoms), gives a batch one of ``size + 1`` atom counts, the rare ones rarely; these molecules lie within the cutoff, so
the atom count fixes the edge count. Larger molecules (``--molecules aspirin paracetamol naphthalene toluene``) give
more atom counts and edge counts that change from frame to frame, which the edge buckets then absorb. Every epoch
draws new batches; all runs train on the same ones. Energies are offset per element by a least-squares fit of the
training labels minus the untrained model's energies to the compositions; the loss is energy plus force MSE, Adam at
``--lr``.

Packing (building the graphs on the host into pinned tensors) is timed once per epoch and reported apart, since the
ways share it. A step's time includes the host-to-device copy of its batch.

* ``eager``: ``TrainableProgram.energy_forces``, backward and fused Adam per batch;
* ``replay``: :class:`~turbomace.training_graph.GraphedSteps` with capturable Adam, for each ``--buckets`` edge
  bucket and each ``--max-graphs``, each recording with its own memory pool (``own``) or all sharing one
  (``shared``, ``share_pool=True``).

For each it reports the time of every epoch (recordings included), the median step of the last epoch, and for
replay the recordings, hits, evictions, hit rate, recording seconds, the memory the held recordings keep and the
fraction of padding edges. After the last epoch it reports the validation energy (meV/atom) and force (meV/Å) mean
absolute errors on ``--validation`` frames per molecule of the test split, and the largest weight difference from
the eager run (capturable and fused Adam round differently in fp32).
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
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--buckets", type=int, nargs="+", default=[64, 256])
    p.add_argument("--max-graphs", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--pools", nargs="+", choices=["own", "shared"], default=["own", "shared"])
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--validation", type=int, default=100)
    p.add_argument("--molecules", nargs="+", default=list(MOLECULES))
    p.add_argument("--dtype", default="float32")
    p.add_argument("--plan-only", action="store_true", help="predict cache counts on the CPU without training")
    p.add_argument("--json")
    a = p.parse_args(argv)
    if min(a.epochs, a.batches, a.size, a.validation, *a.buckets, *a.max_graphs) < 1:
        p.error("counts, buckets and cache sizes must be positive")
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
    molecules = tuple(a.molecules)
    train = {m: np.load(os.path.join(a.data, f"rmd17_{m}_train_01.npz")) for m in molecules}
    if not a.plan_only:
        test = {m: np.load(os.path.join(a.data, f"rmd17_{m}_test_01.npz")) for m in molecules}
    elements = sorted({int(z) for d in train.values() for z in d["nuclear_charges"]})

    def pack(picks, data):
        """A host batch (pinned tensors) of the (molecule, frame) picks, its compositions and energies."""
        ats = [Atoms(numbers=data[m]["nuclear_charges"], positions=data[m]["coords"][i]) for m, i in picks]
        g, _, _ = build_graph(ats, tm.r_max, tm.species_of)

        def t(x, dt=dtype):
            host = torch.as_tensor(np.asarray(x), dtype=dt)
            return host if a.plan_only else host.pin_memory()

        forces = np.concatenate([data[m]["forces"][i] for m, i in picks]) * KCAL
        batch = dict(positions=t(g.positions), species=t(g.species, torch.long), system=t(g.system, torch.long),
                     sender=t(g.sender, torch.long), receiver=t(g.receiver, torch.long), shifts=t(g.shifts),
                     forces=t(forces))
        comp = np.array([[np.sum(at.numbers == z) for z in elements] for at in ats], dtype=float)
        return batch, comp, np.array([data[m]["energies"][i] * KCAL for m, i in picks])

    rng = np.random.default_rng(802)
    epochs, packing = [], []
    for _ in range(a.epochs):
        t0 = time.perf_counter()
        epochs.append([pack([(molecules[m], int(i)) for m, i in zip(rng.integers(0, len(molecules), a.size),
                                                                     rng.integers(0, 1000, a.size))], train)
                       for _ in range(a.batches)])
        packing.append(time.perf_counter() - t0)

    # Energy calibration changes values only. The shape plan needs no model predictions.
    def batches():
        for ep in epochs:
            for b, _, e in ep:
                yield dict(b, energy=torch.as_tensor(e, dtype=dtype))

    plans = {}
    for bucket in a.buckets:
        for slots in a.max_graphs:
            policy = GraphedSteps(None, None, None, r_max=tm.r_max, edge_bucket=bucket, max_graphs=slots)
            plans[bucket, slots] = policy.plan(batches())
    if a.plan_only:
        rows = []
        for (bucket, slots), plan in plans.items():
            rows.append(dict(edge_bucket=bucket, max_graphs=slots, **plan,
                             hit_rate=plan["hits"] / plan["calls"],
                             padding_fraction=plan["padded_edges"] / (plan["edges"] + plan["padded_edges"])))
            print(rows[-1], flush=True)
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(dict(device="cpu", plan_only=True, torch=torch.__version__, dtype=a.dtype,
                               epochs=a.epochs, batches=a.batches, size=a.size, molecules=molecules,
                               packing_seconds=packing, rows=rows), fh, indent=1)
        return

    base = TrainableProgram(program).to(dev, dtype)
    # per-element offsets: the least-squares fit (minimum norm) of the labels minus the untrained model's energies
    # to the compositions, over all training batches; subtracted from the training and validation labels
    model_e = []
    for ep in epochs:
        for b, _, _ in ep:
            d = {k: v.to(dev) for k, v in b.items()}
            e, _ = base.energy_forces(d["positions"], d["species"], d["system"], d["sender"], d["receiver"],
                                      d["shifts"], int(d["system"].max()) + 1, create_graph=False)
            model_e.append(e.detach().double().cpu().numpy())
    comps = np.concatenate([c for ep in epochs for _, c, _ in ep])
    labels = np.concatenate([e for ep in epochs for _, _, e in ep])
    c0 = np.linalg.lstsq(comps, labels - np.concatenate(model_e), rcond=None)[0]
    for ep in epochs:
        for b, comp, e in ep:
            b["energy"] = torch.as_tensor(e - comp @ c0, dtype=dtype).pin_memory()
    epochs = [[b for b, _, _ in ep] for ep in epochs]
    validation = []
    for m in molecules:
        for i in range(0, a.validation, 50):
            b, comp, e = pack([(m, j) for j in range(i, min(i + 50, a.validation))], test)
            b["energy"] = torch.as_tensor(e - comp @ c0, dtype=dtype)
            validation.append({k: v.to(dev) for k, v in b.items()})
    atoms = [int(b["positions"].shape[0]) for ep in epochs for b in ep]
    edges = [int(b["sender"].shape[0]) for ep in epochs for b in ep]
    counts = {n: atoms.count(n) for n in sorted(set(atoms))}
    print(f"{a.epochs} epochs of {a.batches} batches of {a.size}: atom counts (batches) {counts}, edges "
          f"{min(edges)}-{max(edges)}; packing {np.mean(packing):.2f} s per epoch", flush=True)

    def loss_fn(e, f, b):
        return ((e - b["energy"]) ** 2).mean() + ((f - b["forces"]) ** 2).mean()

    def n_systems(b):
        return int(b["energy"].shape[0])

    def run(step):
        seconds, times = [], []
        for ep in epochs:
            times = []
            torch.cuda.synchronize()
            start = time.perf_counter()
            for host in ep:
                t1 = time.perf_counter()
                step({k: v.to(dev, non_blocking=True) for k, v in host.items()})
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t1)
            seconds.append(time.perf_counter() - start)
        return seconds, float(np.median(times)) * 1e3

    def validate(net):
        de, df, n_atoms = [], [], []
        for b in validation:
            e, f = net.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                     b["shifts"], n_systems(b), create_graph=False)
            per = torch.bincount(b["system"]).to(dtype)
            de.append(((e.detach() - b["energy"]).abs() / per).cpu())
            df.append((f.detach() - b["forces"]).abs().mean().cpu())
            n_atoms.append(len(b["positions"]))
        w = np.array(n_atoms, dtype=float)
        return dict(val_energy_mae_mev_atom=float(torch.cat(de).mean()) * 1e3,
                    val_force_mae_mev_a=float(np.dot([float(x) for x in df], w) / w.sum()) * 1e3)

    net_e = copy.deepcopy(base)
    opt_e = torch.optim.Adam(net_e.parameters(), lr=a.lr, fused=True)

    def eager(b):
        opt_e.zero_grad(set_to_none=True)
        e, f = net_e.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                   b["shifts"], n_systems(b))
        loss_fn(e, f, b).backward()
        opt_e.step()

    warm = copy.deepcopy(base)  # the process's first eager steps (kernel loading), outside the timings
    warm_opt = torch.optim.Adam(warm.parameters(), lr=a.lr, fused=True)
    for host in epochs[0][:5]:
        b = {k: v.to(dev) for k, v in host.items()}
        warm_opt.zero_grad(set_to_none=True)
        e, f = warm.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                  b["shifts"], n_systems(b))
        loss_fn(e, f, b).backward()
        warm_opt.step()
    del warm, warm_opt
    rows = [dict(way="untrained", **validate(base))]
    print(rows[-1], flush=True)
    seconds, median = run(eager)
    rows.append(dict(way="eager", epoch_seconds=seconds, median_step_ms=median, **validate(net_e)))
    print(rows[-1], flush=True)
    for pool, bucket, max_graphs in [(p_, b_, m_) for p_ in a.pools for b_ in a.buckets for m_ in a.max_graphs]:
        net = copy.deepcopy(base)
        opt = torch.optim.Adam(net.parameters(), lr=torch.tensor(a.lr, device=dev), capturable=True)
        steps = GraphedSteps(net, opt, loss_fn, r_max=tm.r_max, edge_bucket=bucket, max_graphs=max_graphs,
                             warmup=2, share_pool=pool == "shared")
        seconds, median = run(steps)
        diff = max(float((x - y).detach().abs().max())
                   for x, y in zip(net_e.weights.values(), net.weights.values()))
        st = dict(steps.stats)
        plan = plans[bucket, max_graphs]
        if any(st[k] != plan[k] for k in st.keys() & plan.keys()):
            raise RuntimeError(f"cache activity disagrees with the shape plan {plan}. Observed {st}")
        st["unique_shapes"] = plan["unique_shapes"]
        rows.append(dict(way="replay", pool=pool, edge_bucket=bucket, max_graphs=max_graphs, epoch_seconds=seconds,
                         median_step_ms=median, hit_rate=steps.hit_rate,
                         padding_fraction=st["padded_edges"] / (st["edges"] + st["padded_edges"]),
                         weight_diff_vs_eager=diff, **validate(net), **st))
        print(rows[-1], flush=True)
        del steps, net, opt
        torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(torch=torch.__version__, device=torch.cuda.get_device_name(), dtype=a.dtype,
                           epochs=a.epochs, batches=a.batches, size=a.size, lr=a.lr, molecules=molecules,
                           atom_counts=counts,
                           edges=[min(edges), max(edges)], packing_seconds=packing, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
