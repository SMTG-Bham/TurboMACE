"""What ``loss.backward(inputs=trainable)`` removes from a force-matching backward pass, per PyTorch version (#800).

One training step of the guide (energies and forces of :class:`turbomace.training.TrainableProgram` with
``create_graph=True``, an energy + force MSE, then the backward) is run with ``loss.backward()`` and with
``loss.backward(inputs=trainable)``. For each, the autograd engine's evaluated nodes are counted by type under
``torch.profiler`` (the ``autograd::engine::evaluate_function`` events), which shows how much of the branch that
ends in the position gradient the engine prunes. Every trainable weight gradient is compared between the two, and the
step is timed (median of ``--repeats`` after warm-up, the two modes alternating). On CUDA the peak allocated memory of
a step above the pre-step baseline is reported too.

The structures are ethanol and a rattled 64-atom silicon cell (0.02 A, seed 0). The program is any ``.tmace`` file;
#800 used MACE-OMAT-0 medium.

    python -m bench.training_backward_trace MODEL.tmace --device cpu --dtype float64 --output trace.json
"""

from __future__ import annotations

import argparse
import collections
import json
import platform
import statistics
import time

import numpy as np

PREFIX = "autograd::engine::evaluate_function: "


def structures():
    from ase.build import bulk, molecule

    si = bulk("Si", "diamond", a=5.43, cubic=True).repeat(2)
    si.rattle(0.02, seed=0)
    return {"ethanol": molecule("CH3CH2OH"), "Si-64": si}


def arguments(program, atoms, device, dtype):
    import torch

    from turbomace import load
    from turbomace.neighbors import build_graph

    tm = load(program, radial="exact")
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return (t(g.positions, dtype), t(g.species), t(g.system), t(g.sender), t(g.receiver), t(g.shifts, dtype),
            g.n_systems)


def step(net, args, restrict, trainable, targets):
    net.zero_grad(set_to_none=True)
    e, f = net.energy_forces(*args)
    loss = (e - targets[0]).square().mean() + (f - targets[1]).square().mean()
    loss.backward(inputs=trainable) if restrict else loss.backward()
    return {k: p.grad.detach().clone() for k, p in net.weights.items() if p.grad is not None}


def run(program, name, atoms, device, dtype, repeats):
    import torch
    from torch.profiler import ProfilerActivity, profile

    from turbomace.training import TrainableProgram

    net = TrainableProgram(program).to(device=device, dtype=dtype)
    trainable = tuple(p for p in net.parameters() if p.requires_grad)
    args = arguments(program, atoms, device, dtype)
    gen = torch.Generator().manual_seed(724)
    e, f = (x.detach() for x in net.energy_forces(*args, create_graph=False))
    targets = (e + 0.03 * torch.randn(e.shape, generator=gen, dtype=dtype).to(device),
               f + 0.1 * torch.randn(f.shape, generator=gen, dtype=dtype).to(device))
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    out = {"structure": name, "atoms": len(atoms), "edges": int(args[3].numel())}
    grads, nodes, times, peaks = {}, {}, {0: [], 1: []}, {}
    for restrict in (0, 1):
        for _ in range(2):
            grads[restrict] = step(net, args, restrict, trainable, targets)
        sync()
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.startswith("cuda") else [])
        with profile(activities=activities) as prof:
            step(net, args, restrict, trainable, targets)
            sync()
        nodes[restrict] = collections.Counter(ev.name[len(PREFIX):] for ev in prof.events()
                                              if ev.name.startswith(PREFIX))
        if device.startswith("cuda"):
            net.zero_grad(set_to_none=True)
            sync()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            step(net, args, restrict, trainable, targets)
            sync()
            peaks[restrict] = (torch.cuda.max_memory_allocated() - base) / 2**20
    for r in range(repeats):
        for restrict in ((0, 1) if r % 2 == 0 else (1, 0)):
            sync()
            t0 = time.perf_counter()
            step(net, args, restrict, trainable, targets)
            sync()
            times[restrict].append(time.perf_counter() - t0)
    worst = max(float((grads[1][k] - grads[0][k]).abs().max() / grads[0][k].abs().max().clamp_min(1e-300))
                for k in grads[0])
    pruned = nodes[0] - nodes[1]
    added = nodes[1] - nodes[0]
    out.update(nodes_full=sum(nodes[0].values()), nodes_restricted=sum(nodes[1].values()),
               pruned=dict(pruned.most_common()), added=dict(added.most_common()),
               same_weights=sorted(grads[0]) == sorted(grads[1]), worst_relative_gradient_difference=worst,
               ms_full=1e3 * statistics.median(times[0]), ms_restricted=1e3 * statistics.median(times[1]))
    if peaks:
        out.update(peak_mib_full=peaks[0], peak_mib_restricted=peaks[1])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#800 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", nargs="+", default=["float64", "float32"])
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    import torch

    from turbomace.program import Program

    program = Program.load(args.model)
    rows = []
    for dtype in args.dtype:
        for name, atoms in structures().items():
            row = run(program, name, atoms, args.device, getattr(torch, dtype), args.repeats)
            row.update(dtype=dtype, device=args.device, torch=torch.__version__)
            rows.append(row)
            top = ", ".join(f"{k} {v}" for k, v in list(row["pruned"].items())[:4])
            print(f"torch {torch.__version__} {args.device} {dtype} {name}: nodes {row['nodes_full']} -> "
                  f"{row['nodes_restricted']} (pruned {row['nodes_full'] - row['nodes_restricted']}: {top}; added "
                  f"{sum(row['added'].values())}), grads {row['worst_relative_gradient_difference']:.1e}, "
                  f"{row['ms_full']:.1f} -> {row['ms_restricted']:.1f} ms"
                  + (f", peak {row['peak_mib_full']:.0f} -> {row['peak_mib_restricted']:.0f} MiB"
                     if "peak_mib_full" in row else ""), flush=True)
    meta = dict(model=args.model, host=platform.node(), python=platform.python_version(),
                numpy=np.__version__, threads=torch.get_num_threads())
    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
    return rows


if __name__ == "__main__":
    main()
