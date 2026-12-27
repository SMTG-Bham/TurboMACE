"""Compare exact and OneShift force training on identical eager and CUDA graph steps (#1073).

Use ``turbomace bench training-changing --paired MODEL.tmace --plan-only`` to check all
shapes without training. Each size has one padded edge count and a single recording.
The benchmark uses the mean squared force to isolate the gradient through forces.
See ``hybrid-muon --gradients exact one-shift`` for held-out energy and force errors.
"""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path


def _structures(case, count):
    from ase.build import molecule

    if case == "ethanol":
        template, seed = molecule("CH3CH2OH"), 17000
    else:
        from bench.structures import perovskite

        n = int(case)
        template, seed = perovskite(n, rattle=0.), 1000 * n
    for index in range(count):
        atoms = template.copy()
        atoms.rattle(.05, seed=seed + index)
        yield atoms


def _inputs(model, case, steps, dtype):
    """Build on the host once per case. Use identical input padding for every arm."""
    import numpy as np
    import torch

    from turbomace.neighbors import build_graph
    from turbomace.training_graph import pad_edges

    batches, edges = [], []
    for atoms in _structures(case, steps + 2):
        graph, _, _ = build_graph([atoms], model.r_max, model.species_of)
        batch = {key: torch.as_tensor(np.asarray(getattr(graph, key)),
                                      dtype=dtype if key in ("positions", "shifts") else torch.long)
                 for key in ("positions", "species", "system", "sender", "receiver", "shifts")}
        batches.append(batch)
        edges.append(len(batch["sender"]))
    target = max(edges)
    padded = [pad_edges(batch, target, model.r_max) for batch in batches]
    shape = dict(case=case, atoms=len(padded[0]["positions"]), edges=edges, padded_to=target,
                 added_edges=target * len(edges) - sum(edges))
    return shape, padded


def _loss(energy, forces, batch):
    return forces.square().mean()


def _eager(net, opt, shift, batch, inputs):
    opt.zero_grad(set_to_none=True)
    args = tuple(batch[k] for k in ("positions", "species", "system", "sender", "receiver", "shifts")) + (1,)
    if shift is not None:
        loss = shift.backward(lambda e, f: _loss(e, f, batch), *args, inputs=inputs)
    else:
        loss = _loss(*net.energy_forces(*args, inputs=inputs), batch)
        loss.backward(inputs=[p for p in net.parameters() if p.requires_grad])
    opt.step()
    return loss.detach()


def _trial(program, batches, args, estimated, replay):
    import torch

    from turbomace.training import OneShift, TrainableProgram
    from turbomace.training_graph import GraphedStep

    cuda = args.device == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.manual_seed(args.seed)
    else:
        torch.random.default_generator.manual_seed(args.seed)
    net = TrainableProgram(program).to(args.device, getattr(torch, args.dtype))
    opt = torch.optim.Adam(net.parameters(), lr=1.e-5, capturable=cuda)
    shift = OneShift(net) if estimated else None
    # One system with the same atoms on every step. Avoid reading the owner
    # tensor back to the host in the timed eager forward or estimator.
    inputs = net.prepare_inputs(batches[0]["system"], 1) if not replay else None
    times, losses, memory = [], [], {}
    record_s = None
    for i, host in enumerate(batches):
        b = {k: v.to(args.device) for k, v in host.items()}
        sync()
        if replay and i == 0:
            start = time.perf_counter()
            step = GraphedStep(net, opt, _loss, b, n_systems=1, warmup=2, train_warmup=False, one_shift=shift)
            sync()
            record_s = time.perf_counter() - start
        start = time.perf_counter()
        loss = step(b) if replay else _eager(net, opt, shift, b, inputs)
        sync()
        times.append(time.perf_counter() - start)
        losses.append(float(loss))
        del b, loss
        if cuda and i == 1:
            memory["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() - baseline
            memory["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved() - reserved
            torch.cuda.reset_peak_memory_stats()
    if cuda:
        memory["peak_allocated_bytes"] = torch.cuda.max_memory_allocated() - baseline
        memory["peak_reserved_bytes"] = torch.cuda.max_memory_reserved() - reserved
    weights = {k: v.detach().cpu() for k, v in net.weights.items()}
    if not all(map(math.isfinite, losses)) or not all(torch.isfinite(v).all() for v in weights.values()):
        raise FloatingPointError("non-finite loss or final weights")
    row = dict(update_s=times, median_ms=1000 * statistics.median(times[2:]), record_s=record_s,
               loss=losses, limited=None if shift is None else shift.limited, **memory)
    return row, weights


def _measure(program, batches, args):
    import torch

    cuda = args.device == "cuda"
    rows = []
    for estimated in (False, True):
        eager = None
        for replay in ([False, True] if cuda else [False]):
            row = dict(gradient="one-shift" if estimated else "exact", mode="replay" if replay else "eager")
            gc.collect()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
                try:
                    stats, weights = _trial(program, batches, args, estimated, replay)
                except torch.OutOfMemoryError:
                    row["status"] = "oom"
                else:
                    row.update(stats, status="ok")
                    if not replay:
                        eager = row, weights
                    elif eager is not None:
                        previous, ref = eager
                        row["weight_max_abs"] = max(float((weights[k] - w).abs().max()) for k, w in ref.items())
                        row["loss_max_abs"] = max(abs(x - y) for x, y in zip(row["loss"], previous["loss"]))
                        row["same_limited"] = row["limited"] == previous["limited"]
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--cases", nargs="+", default=["ethanol", "2", "3", "4", "6", "8", "10"],
                        help="ethanol or positive SrTiO3 cube repeats")
    parser.add_argument("--steps", type=int, default=8, help="timed updates after two warm-up updates")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=1073, help="OneShift signs")
    parser.add_argument("--plan-only", action="store_true", help="build and pad host graphs only")
    parser.add_argument("--json", type=Path)
    a = parser.parse_args(argv)
    if any(c != "ethanol" and (not c.isdecimal() or int(c) < 1 or str(int(c)) != c) for c in a.cases):
        parser.error("use ethanol or positive cube repeats")
    if len(set(a.cases)) != len(a.cases) or a.steps < 1 or not 0 <= a.seed < 2 ** 64:
        parser.error("provide unique cases, positive steps and an unsigned 64-bit seed")

    import torch

    from turbomace import Program, load

    program = Program.load(a.model)
    model = load(program, radial="exact", device="cpu")
    out = dict(device="cpu" if a.plan_only else a.device, plan_only=a.plan_only, torch=torch.__version__,
               dtype=a.dtype, seed=a.seed, warmup=2, steps=a.steps, model=Path(a.model).name, rows=[])
    if not a.plan_only and a.device == "cuda":
        out.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    for case in a.cases:
        shape, batches = _inputs(model, case, a.steps, getattr(torch, a.dtype))
        if not a.plan_only:
            shape["runs"] = _measure(program, batches, a)
            for run in shape["runs"]:
                if run["status"] == "ok":
                    run["atoms_per_s"] = 1000 * shape["atoms"] / run["median_ms"]
        out["rows"].append(shape)
        print(shape, flush=True)
        del batches
        if a.json:
            a.json.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
