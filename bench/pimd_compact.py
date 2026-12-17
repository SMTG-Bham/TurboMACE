"""Measure the experimental compact CUDA list against independent and replicated lists."""

import argparse
import itertools
import json
import time

import numpy as np
import torch

from bench._pimd_compact import path
from bench.ase_overhead import srtio3
from bench.pimd import engine_device_bytes, water_box
from turbomace import load
from turbomace.pimd import PILE, pimd
from turbomace.pimd.forces import BeadForces
from turbomace.pimd.state import RingPolymerState


def _rebuild(model, atoms, initial, skin, mode):
    """Warm rebuilds from a thermally broadened ring. Count scalar reads separately."""
    state = RingPolymerState.build(
        [atoms.positions], [atoms.numbers], [atoms.get_masses()], np.array([atoms.cell.array]),
        [True], np.arange(1), np.array([300.]), len(initial), torch.device(model.device))
    state.q.copy_(torch.as_tensor(initial))
    with path(mode):
        bf = BeadForces(model, state, skin=skin)
        for _ in range(4):
            bf.rebuild(state)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(32):
            bf.rebuild(state)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000 / 32
        peak = torch.cuda.max_memory_allocated()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            bf.rebuild(state)
        reads = sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense")
        edges = sum(len(p["graph"]["sender"]) for p in bf.parts)
        out = [a.cpu().numpy().copy() for a in bf(state, virial=True)]
        return dict(rebuild_ms=ms, rebuild_peak=peak, scalar_reads=reads, edges=edges,
                    active=hasattr(bf, "_screen_cache")), out


def _measure(model, atoms, beads, skin, steps, warmup, method):
    modes = ("plain", "shared", method)
    kw = dict(beads=beads, timestep=.25, temperature=300., thermostat=PILE(tau=100.), log_interval=10, skin=skin)
    with path("plain"):
        start = pimd(atoms, model, steps=warmup, seed=8, **kw)
        assert not start.failed
    kw["initial_beads"] = [start.beads]
    data, stats, times = {}, {}, {m: [] for m in modes}
    for mode in modes:
        stats[mode], data[mode] = _rebuild(model, atoms, start.beads, skin, mode)
        with path(mode):
            _, metrics = pimd(atoms, model, steps=steps, return_stats=True, seed=90, **kw)
            stats[mode].update(rebuilds=metrics.rebuilds, driver_syncs=metrics.host_syncs)
        stats[mode]["max_abs_efs"] = [float(np.max(np.abs(a - b))) for a, b in zip(data["plain"], data[mode])]
    if stats[method]["edges"] != stats["plain"]["edges"] or not stats[method]["active"]:
        raise RuntimeError("the compact graph was unused or had an unexpected edge count")
    for seed, order in enumerate(itertools.permutations(modes), 90):
        run = {}
        for mode in order:
            with path(mode):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = time.perf_counter()
                run[mode] = pimd(atoms, model, steps=steps, seed=seed, **kw)
                torch.cuda.synchronize()
                times[mode].append((time.perf_counter() - before) * 1000 / steps)
                assert not run[mode].failed and run[mode].steps == steps
                stats[mode]["peak"] = max(stats[mode].get("peak", 0), torch.cuda.max_memory_allocated())
                stats[mode]["engine"] = max(stats[mode].get("engine", 0), engine_device_bytes(model))
        for mode in modes:
            diff = np.abs(run[mode].beads - run["plain"].beads).max()
            error = abs(run[mode].energy - run["plain"].energy) / len(atoms)
            stats[mode]["max_pos"] = max(stats[mode].get("max_pos", 0), float(diff))
            stats[mode]["max_e"] = max(stats[mode].get("max_e", 0), float(error))
    for mode in modes:
        median = np.median(times[mode])
        stats[mode].update(ms=times[mode], median_ms=median, atom_steps_s=1000 * beads * len(atoms) / median)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--method", choices=("compact", "buffered"), default="compact")
    parser.add_argument("--material", choices=("water", "oxide"), default="water")
    parser.add_argument("--beads", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--skins", nargs="+", type=float, default=[.5, 1.0])
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args()
    atoms = water_box(27) if args.material == "water" else srtio3(3)
    model = load(args.model, device="cuda", precision=args.precision, elements=sorted(set(map(int, atoms.numbers))))
    for beads, skin in itertools.product(args.beads, args.skins):
        stats = _measure(model, atoms, beads, skin, args.steps, args.warmup, args.method)
        print(json.dumps(dict(material=args.material, precision=args.precision, beads=beads, skin=skin,
                              steps=args.steps, warmup=args.warmup, device=torch.cuda.get_device_name(),
                              results=stats)), flush=True)


if __name__ == "__main__":
    main()
