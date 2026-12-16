"""Cost of a 10,000-pair coordination sum and a 1,000-atom RMSD alongside a resident force/virial call."""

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
    args = parser.parse_args()
    tm = load(args.model, device=args.device, precision="fp32")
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


if __name__ == "__main__":
    main()
