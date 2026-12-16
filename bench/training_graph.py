"""Full force-training step replayed as a CUDA graph against the eager step (#802).

``python -m bench.training_graph MODEL.tmace DATA_DIR [--sizes 1 8 16] [--dtype float32] [--contraction projected]``

#802's protocol: rMD17 ethanol train split 01 (``DATA_DIR`` as for ``bench.readout_ridge``), four different prebuilt
batches of ``size`` structures cycled; energy labels minus one offset fitted to them; a step copies the batch from
GPU-resident tensors, clears the gradients, evaluates energies and forces with ``create_graph=True``, back-propagates
energy plus force MSE and steps Adam at 1e-6. Three ways:

* ``eager``: ``TrainableProgram.energy_forces`` as documented, fused Adam;
* ``prepared``: the same with :meth:`~turbomace.training.TrainableProgram.prepare_inputs` (no host copy), fused Adam;
* ``replay``: :class:`~turbomace.training_graph.GraphedStep` with capturable Adam.

All three use ``TrainableProgram(contraction=--contraction)``: ``projected`` (the default, #798 and #799) or
``reference``.

Medians of ``--rounds`` steps after ``--warmup``, the three ways interleaved in shuffled order per round. Also
reports the recording time, the eager steps' CUDA peak above the pre-step allocation, the memory the recorded step
keeps allocated (its buffers and graph pool, with the replay model's Adam state and the prepared model's), and the
largest weight difference between the ``prepared`` and ``replay`` models after their steps (the two take the same
steps on the same batches; fused and capturable Adam round differently).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

KCAL = 0.0433641153087705  # eV per kcal/mol


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 16])
    p.add_argument("--dtype", default="float32")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--contraction", choices=["projected", "reference"], default="projected")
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
    d = np.load(os.path.join(a.data, "rmd17_ethanol_train_01.npz"))
    rows = []
    for size in a.sizes:
        batches = []
        for i in range(4):
            sl = slice(i * size, (i + 1) * size)
            ats = [Atoms(numbers=d["nuclear_charges"], positions=x) for x in d["coords"][sl]]
            g, _, _ = build_graph(ats, tm.r_max, tm.species_of)
            t = lambda x, dt=dtype: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)  # noqa: E731
            batches.append(dict(positions=t(g.positions), species=t(g.species, torch.long),
                                system=t(g.system, torch.long), sender=t(g.sender, torch.long),
                                receiver=t(g.receiver, torch.long), shifts=t(g.shifts),
                                energy=t(d["energies"][sl] * KCAL), forces=t(d["forces"][sl].reshape(-1, 3) * KCAL)))
        n_edges = max(b["sender"].shape[0] for b in batches)
        batches = [pad_edges(b, n_edges, tm.r_max) for b in batches]
        base = TrainableProgram(program, contraction=a.contraction).to(dev, dtype)
        e0 = torch.cat([base.energy_forces(b["positions"], b["species"], b["system"], b["sender"], b["receiver"],
                                           b["shifts"], size, create_graph=False)[0].detach() for b in batches])
        offset = float((e0 - torch.cat([b["energy"] for b in batches])).mean())

        def loss_fn(e, f, b):
            return ((e - offset - b["energy"]) ** 2).mean() + ((f - b["forces"]) ** 2).mean()

        nets = {w: copy.deepcopy(base) for w in ("eager", "prepared", "replay")}
        opts = {w: torch.optim.Adam(nets[w].parameters(), lr=1e-6, fused=True) for w in ("eager", "prepared")}
        opts["replay"] = torch.optim.Adam(nets["replay"].parameters(), lr=1e-6, capturable=True)
        inputs = nets["prepared"].prepare_inputs(batches[0]["system"], size)
        staged = {k: v.clone() for k, v in batches[0].items()}

        def eager(way, b):
            for k, v in staged.items():
                v.copy_(b[k], non_blocking=True)
            net, opt = nets[way], opts[way]
            opt.zero_grad(set_to_none=True)
            kw = dict(inputs=inputs) if way == "prepared" else {}
            e, f = net.energy_forces(staged["positions"], staged["species"], staged["system"], staged["sender"],
                                     staged["receiver"], staged["shifts"], size, **kw)
            loss = loss_fn(e, f, staged)
            loss.backward()
            opt.step()

        torch.cuda.synchronize()
        kept = torch.cuda.memory_allocated()
        graphed = GraphedStep(nets["replay"], opts["replay"], loss_fn, batches[0], n_systems=size, warmup=2)
        for _ in range(2):  # the same two warm-up steps for the prepared model, so the two stay comparable
            eager("prepared", batches[0])
        torch.cuda.synchronize()
        kept = (torch.cuda.memory_allocated() - kept) / 2 ** 20  # replay: buffers, graph pool, Adam state; prepared: Adam state
        steps = {"eager": lambda b: eager("eager", b), "prepared": lambda b: eager("prepared", b),
                 "replay": graphed}
        times = {w: [] for w in steps}
        peaks = {w: 0.0 for w in ("eager", "prepared")}
        rng = np.random.default_rng(size)
        for r in range(a.warmup + a.rounds):
            order = list(steps)
            rng.shuffle(order)
            if r % 2:
                order.reverse()
            for w in order:
                b = batches[r % 4]
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                steps[w](b)
                torch.cuda.synchronize()
                if r >= a.warmup:
                    times[w].append(time.perf_counter() - t0)
                    if w in peaks:
                        peaks[w] = max(peaks[w], (torch.cuda.max_memory_allocated() - before) / 2 ** 20)
        diff = max(float((x - y).abs().max()) for x, y in zip(nets["prepared"].weights.values(),
                                                              nets["replay"].weights.values()))
        row = dict(size=size, edges=int(n_edges), dtype=a.dtype, contraction=a.contraction, record_ms=graphed.record_seconds * 1e3,
                   weight_diff=diff, **{f"{w}_ms": float(np.median(times[w]) * 1e3) for w in steps},
                   **{f"{w}_peak_mib": peaks[w] for w in peaks}, recorded_mib=kept)
        rows.append(row)
        print(f"{size} ethanol ({n_edges} edges): eager {row['eager_ms']:.2f} ms, prepared {row['prepared_ms']:.2f}, "
              f"replay {row['replay_ms']:.2f} ({row['eager_ms'] / row['replay_ms']:.2f}x); recorded in "
              f"{row['record_ms']:.0f} ms; eager peak {peaks['eager']:.0f} MiB, kept by recording {kept:.0f} MiB; "
              f"weight diff {diff:.1e}", flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(torch=torch.__version__, device=torch.cuda.get_device_name(), rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
