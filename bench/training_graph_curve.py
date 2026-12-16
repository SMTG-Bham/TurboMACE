"""Long training curves: replayed CUDA-graph steps against eager steps over thousands of updates (#802).

``python -m bench.training_graph_curve MODEL.tmace DATA_DIR [--steps 2000] [--dtype float32]``

Two copies of MACE-OMAT-0 medium (exact radial) are fine-tuned on rMD17 ethanol, train-file frames [0, 512) of split
01, with the same batches of eight frames (seed 5): one by eager steps with prepared inputs, the other by
:class:`~turbomace.training_graph.GraphedStep`. Both use capturable Adam at 1e-4, so they run the same optimiser
code, and the energy-plus-force MSE with the energy labels shifted by the initial model's mean training residual.
Every ``--every`` steps it records both losses on the step's batch and, at the end, the test MAE on test-file frames
[0, 256) after a train-only offset fit. CUDA's atomic sums make the two runs differ by rounding from the first step,
so this measures how far that drift goes over a long run.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

KCAL = 0.0433641153087705


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from ase import Atoms

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.program import Program
    from turbomace.training import TrainableProgram
    from turbomace.training_graph import GraphedStep, pad_edges

    dtype, dev = getattr(torch, a.dtype), "cuda"
    program = Program.load(a.model)
    tm = load(program, radial="exact")

    def frames(name, rows):
        d = np.load(os.path.join(a.data, f"rmd17_ethanol_{name}_01.npz"))
        return ([Atoms(numbers=d["nuclear_charges"], positions=d["coords"][i]) for i in rows],
                d["energies"][rows] * KCAL, d["forces"][rows] * KCAL)

    def batch(ats, e, f):
        g, _, _ = build_graph(ats, tm.r_max, tm.species_of)
        t = lambda x, dt=dtype: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)  # noqa: E731
        return dict(positions=t(g.positions), species=t(g.species, torch.long), system=t(g.system, torch.long),
                    sender=t(g.sender, torch.long), receiver=t(g.receiver, torch.long), shifts=t(g.shifts),
                    energy=torch.as_tensor(e, dtype=torch.float64, device=dev), forces=t(f.reshape(-1, 3)))

    tr_at, tr_e, tr_f = frames("train", range(512))
    ts_at, ts_e, ts_f = frames("test", range(256))
    train = [batch(tr_at[i:i + 8], tr_e[i:i + 8], tr_f[i:i + 8]) for i in range(0, 512, 8)]
    test = [batch(ts_at[i:i + 8], ts_e[i:i + 8], ts_f[i:i + 8]) for i in range(0, 256, 8)]
    n_edges = max(b["sender"].shape[0] for b in train)
    train = [pad_edges(b, n_edges, tm.r_max) for b in train]

    def predict(net, bs):
        es, fs = [], []
        for b in bs:
            e, f = net.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                     b["shifts"], 8, create_graph=False)
            es.append(e.detach().double())
            fs.append(f.detach().double())
        return torch.cat(es), torch.cat(fs)

    base = TrainableProgram(program).to(dev, dtype)
    e0, _ = predict(base, train)
    shift = float((torch.cat([b["energy"] for b in train]) - e0).mean())
    for b in train:
        b["energy"] = (b["energy"] - shift).to(dtype)  # shifted in float64, then cast

    def loss_fn(e, f, b):
        return ((e - b["energy"]) ** 2).mean() + ((f - b["forces"]) ** 2).mean()

    nets = {w: copy.deepcopy(base) for w in ("eager", "replay")}
    opts = {w: torch.optim.Adam(nets[w].parameters(), lr=a.lr, capturable=True) for w in nets}
    inputs = nets["eager"].prepare_inputs(train[0]["system"], 8)
    rng = np.random.default_rng(5)
    order = rng.integers(0, len(train), size=a.steps)

    def eager(b):
        opt = opts["eager"]
        opt.zero_grad(set_to_none=True)
        e, f = nets["eager"].energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                           b["shifts"], 8, inputs=inputs)
        loss = loss_fn(e, f, b)
        loss.backward(inputs=[p_ for p_ in nets["eager"].parameters() if p_.requires_grad])
        opt.step()
        return loss.detach()

    warm = 3
    graphed = GraphedStep(nets["replay"], opts["replay"], loss_fn, train[order[0]], n_systems=8, warmup=warm)
    for _ in range(warm):
        eager(train[order[0]])
    curve = []
    seconds = {"eager": 0.0, "replay": 0.0}
    for s, i in enumerate(order, 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        le = eager(train[i])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lg = graphed(train[i])
        torch.cuda.synchronize()
        seconds["eager"] += t1 - t0
        seconds["replay"] += time.perf_counter() - t1
        if s % a.every == 0 or s == a.steps:
            curve.append(dict(step=s, eager=float(le), replay=float(lg)))
    wdiff = max(float((x - y).abs().max()) for x, y in zip(nets["eager"].weights.values(),
                                                           nets["replay"].weights.values()))
    wscale = max(float(x.abs().max()) for x in nets["eager"].weights.values())
    out = dict(steps=a.steps, dtype=a.dtype, lr=a.lr, torch=torch.__version__, curve=curve, weight_diff=wdiff,
               weight_scale=wscale, seconds=seconds)
    pe_tr = {w: predict(nets[w], train)[0] for w in nets}
    tr_ref = torch.cat([b["energy"].double() for b in train])
    for w in nets:
        offset = float((tr_ref - pe_tr[w]).mean()) + shift  # train-only calibration
        pe, pf = predict(nets[w], test)
        out[f"{w}_energy_mae_mev"] = float((pe + offset - torch.as_tensor(ts_e, device=dev)).abs().mean() * 1e3)
        out[f"{w}_force_mae_mev"] = float((pf - torch.as_tensor(ts_f.reshape(-1, 3), device=dev)).abs().mean() * 1e3)
    rel = max(abs(c["eager"] - c["replay"]) / max(abs(c["eager"]), 1e-30) for c in curve)
    out["max_relative_loss_diff"] = rel
    print(f"{a.dtype}, {a.steps} steps: loss {curve[0]['eager']:.4g} -> {curve[-1]['eager']:.4g} (eager) / "
          f"{curve[-1]['replay']:.4g} (replay); largest relative loss difference {rel:.2e}; weight diff {wdiff:.2e} "
          f"(largest weight {wscale:.3g}); test MAE eager {out['eager_energy_mae_mev']:.2f} / "
          f"{out['eager_force_mae_mev']:.2f}, replay {out['replay_energy_mae_mev']:.2f} / "
          f"{out['replay_force_mae_mev']:.2f} meV, meV/A; {seconds['eager']:.1f} s eager, {seconds['replay']:.1f} s "
          "replay", flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
