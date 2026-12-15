"""Time or trace grouped FP64 linears on a moving resident CUDA graph (#763)."""

import argparse
import json
import resource
import time

import numpy as np
import torch
from ase.build import bulk

import turbomace
from bench.ase_overhead import srtio3
from turbomace.neighbors import build_graph


def measure(model, case, args):
    if case == "oxide":
        atoms = srtio3(16)
        atoms.numbers[atoms.numbers == 38] = 56
    else:
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * int(case)
        atoms.rattle(.02, seed=0)
    rng = np.random.default_rng(763)
    frames = [atoms.positions + rng.uniform(-.003, .003, atoms.positions.shape) for _ in range(66)]
    # Twice the maximum displacement is below the skin.
    host, *_ = build_graph([atoms], model.r_max + .012, model.species_of)
    graph = model.device_graph(host)

    def step(i):
        graph.positions = frames[i]
        return model.compute_graph(graph, forces=True, virial=True)

    first = step(0)
    if not all(np.isfinite(x).all() for x in first.values()):
        raise ValueError(f"nonfinite output on {case}")
    if args.save:
        np.savez(f"{args.save}-{case}.npz", **first)
    report = dict(model=args.model, case=case, atoms=len(atoms), edges=len(host.sender), volume=atoms.get_volume())
    if args.profile:
        for i in range(1, 6):
            step(i)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for i in range(6, 16):
                step(i)
            torch.cuda.synchronize()
        patterns = ("k_lin_dmma", "k_lin_small", "dgemm", "gemm_", "gemmtn")
        events = [e for e in prof.key_averages() if any(p in e.key.lower() for p in patterns)]
        if not events:
            raise RuntimeError("No matrix kernels recognised. Check the profiler and vendor kernel names.")
        report.update(matrix_calls=sum(e.count for e in events) / 10,
                      matrix_ms=sum(e.device_time_total for e in events) / 10000,
                      kernels=[e.key for e in events])
    else:
        end = time.perf_counter() + .75
        while time.perf_counter() < end:
            step(0)
        for i in range(30):
            step(i)
        start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = []
        start.record()
        for i in range(30, 66):
            t = time.perf_counter_ns()
            step(i)
            samples.append((time.perf_counter_ns() - t) / 1e6)
        finish.record()
        finish.synchronize()
        wall = float(np.median(samples))
        free, total = torch.cuda.mem_get_info()
        report.update(wall_ms=wall, event_ms=start.elapsed_time(finish) / 36, atoms_s=len(atoms) * 1000 / wall,
                      device_snapshot_mib=(total - free) / 2**20,
                      rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("cases", nargs="*", default=["4", "8", "16", "oxide"], help="Si repeats or oxide")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--save", help="output prefix for first-frame arrays")
    args = parser.parse_args()
    model = turbomace.load(args.model, device="cuda", precision="fp64")
    for case in args.cases:
        measure(model, case, args)


if __name__ == "__main__":
    main()
