"""Measure variance-only contraction against materialising every member's force."""
import argparse
import gc
from statistics import median
from time import perf_counter
import tracemalloc

parser = argparse.ArgumentParser(description=__doc__)
parser.parse_args()

import numpy as np

rng = np.random.default_rng(792)
for atoms in (512, 4096, 32768):
    for k in (2, 7):
        c = rng.normal(0, .25, (8, k))
        c[:, 0] = 1 - c[:, 1:].sum(1)
        forces = rng.normal(size=(k, atoms, 3))
        centred = c - c.mean(0)
        gram = centred.T @ centred / len(c)
        delta = forces - forces[0]

        def full():
            members = forces[0] + (c @ delta.reshape(k, -1)).reshape(-1, atoms, 3)
            return members.var(0).sum(-1)

        def covariance():
            flat = delta.reshape(k, -1)
            return np.einsum("iac,iac->a", delta, (gram @ flat).reshape(delta.shape))

        np.testing.assert_allclose(full(), covariance(), rtol=1e-12, atol=1e-12)
        times = [[], []]
        funcs = [full, covariance]
        for i in range(12):
            for idx in [(i+j) % 2 for j in range(2)]:
                start = perf_counter()
                funcs[idx]()
                times[idx].append(perf_counter()-start)
        peaks = []
        for fn in funcs:
            gc.collect()
            tracemalloc.start()
            fn()
            peaks.append(tracemalloc.get_traced_memory()[1] / 2**20)
            tracemalloc.stop()
        print("atoms", atoms, "basis", k, "materialised/covariance median ms",
              [round(1000*median(x), 4) for x in times], "peak temporary MiB", peaks, flush=True)
