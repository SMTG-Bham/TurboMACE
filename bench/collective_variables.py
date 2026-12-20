"""Cost of a 10,000-pair coordination sum and a 1,000-atom RMSD alongside a resident force/virial call.

``--steinhardt N [N ...]`` instead times the Steinhardt Q6 CV (local and global) on fcc Cu cells of N atoms, every
atom a site, against the model on the same cell, with peak memory (#963)."""

import argparse
import statistics
import time

import numpy as np
import torch

from bench.pimd import water_box
from turbomace import cv, load
from turbomace.neighbors import build_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steinhardt", type=int, nargs="+", metavar="N",
                        help="fcc Cu cells of these sizes (32, 108, 256, 500, 864, 1372 or 2048 atoms)")
    args = parser.parse_args()
    tm = load(args.model, device=args.device, precision="fp32")
    if args.steinhardt:
        return steinhardt(tm, args)
    at = water_box(334)
    n = len(at)
    x = torch.tensor(at.positions, device=args.device)
    cell = torch.tensor(np.asarray(at.cell)[None], device=args.device)
    coord = cv.Coordination(list(range(100)), list(range(100, 200)), 2.0)
    rmsd = cv.RMSD(
        list(range(1000)),
        (at.positions[:1000] + np.random.default_rng(728).normal(0, 0.1, (1000, 3))).tolist(),
        mic=False,
    )
    graph, cells, pbc = build_graph([at], tm.r_max, tm.species_of)
    graph = tm.device_graph(graph)

    def measure(fun):
        times = []
        for i in range(35):
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            fun()
            if args.device == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                times.append(1.0e3 * (time.perf_counter() - start))
        return statistics.median(times)

    for name, variable in (("coordination", coord), ("RMSD", rmsd)):
        bound = variable.bind([0, n], cell, at.pbc[None])
        print(name, "eager ms", measure(lambda: bound(x, cell)), flush=True)
        if args.device == "cuda":
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                outputs = bound(x, cell)
            print(name, "replay ms", measure(captured.replay), "value", float(outputs[0][0]), flush=True)
    print(
        "model ms",
        measure(lambda: tm.compute_graph(graph, forces=True, virial=True, cells=cells, pbc=pbc)),
        flush=True,
    )


def _measure(fun, device, calls=35, warmup=5):
    times = []
    for i in range(calls):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fun()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(1.0e3 * (time.perf_counter() - start))
    return statistics.median(times)


def steinhardt(tm, args):
    import resource

    from ase.build import bulk

    reps = {32: 2, 108: 3, 256: 4, 500: 5, 864: 6, 1372: 7, 2048: 8}
    dev = args.device
    for n in args.steinhardt:
        at = bulk("Cu", "fcc", a=3.61, cubic=True) * ((reps[n],) * 3)
        at.rattle(0.1, seed=963)
        graph, cells, pbc = build_graph([at], tm.r_max, tm.species_of)
        graph = tm.device_graph(graph)
        model_ms = _measure(lambda: tm.compute_graph(graph, forces=True, virial=True, cells=cells, pbc=pbc), dev)
        for dtype in (torch.float32, torch.float64):
            x = torch.tensor(at.positions, device=dev, dtype=dtype)
            cell = torch.tensor(np.asarray(at.cell)[None], device=dev, dtype=dtype)
            for mode in ("local", "global"):
                # first shell at 2.55 A, second at 3.61 A: r0 3.0 A, n=6, m=12, cut at 3.4 A
                variable = cv.Steinhardt(list(range(n)), 3.0, l=6, mode=mode, cutoff=3.4)
                if dev == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                bound = variable.bind([0, n], cell, at.pbc[None])
                value = float(bound(x, cell)[0][0])
                eager = _measure(lambda: bound(x, cell), dev)
                peak = ((torch.cuda.max_memory_allocated() - base) / 2**20 if dev == "cuda"
                        else (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1024)
                replay = None
                if dev == "cuda":
                    captured = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(captured):
                        bound(x, cell)
                    replay = _measure(captured.replay, dev)
                print(f"steinhardt atoms {n} pairs {n * (n - 1)} {str(dtype)[6:]} {mode} Q6 {value:.4f} "
                      f"eager ms {eager:.3f} replay ms {replay if replay is None else round(replay, 3)} "
                      f"peak MiB {peak:.1f} model ms {model_ms:.3f}", flush=True)
                del bound
                if dev == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
