"""Isolate storage, FD diagnostics and NVE with inspect.patch in a disposable CUDA build."""

import argparse
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from ase import units

from cases import make
import turbomace as tm
from turbomace.md import MD, NVE
from turbomace.neighbors import build_graph


def probe(args, case):
    a = make("compressed" if case == "contact" else case)
    if case == "contact":
        delta = a.positions[1] - a.positions[0]
        a.positions[1] = a.positions[0] + delta * (1.30 / np.linalg.norm(delta))
        assert np.isclose(a.get_distance(0, 1), 1.30)
    n = len(a)
    exact = args.precision == "exact"
    torch.cuda.reset_peak_memory_stats()
    model = tm.load(args.model, device="cuda", precision="fp64" if exact else args.precision,
                    radial="exact" if exact else "spline")
    if case == "cutoff":
        a.positions[1, 0] = model.r_max - .001
    g, *_ = build_graph([a], model.r_max + .015, model.species_of)
    dg = model.device_graph(g, repeated=False)
    x = a.positions.copy()

    def call(pos):
        dg.positions = pos
        return model.compute_graph(dg, forces=True, virial=True, node_energy=True)

    torch.cuda.synchronize()
    start = perf_counter()
    val = {k: v.copy() for k, v in call(x).items()}
    first_ms = 1000 * (perf_counter() - start)
    assert all(np.isfinite(v).all() for v in val.values())
    out = dict(tag=args.tag, case=case, n=n, edges=len(g.sender), first_ms=first_ms,
               first_peak=torch.cuda.max_memory_allocated(), resident=torch.cuda.memory_allocated(),
               tracked=os.getenv("TM_CUDA_ALLOCATOR") == "torch")
    dx = .0002 if case == "cutoff" else .002
    direction = np.zeros_like(x)
    direction[1, 0] = dx
    fd = (call(x - direction)["energy"].copy() - call(x + direction)["energy"].copy()) / (2 * dx)
    out["fd_error"] = float(abs(fd[0] - val["forces"][1, 0]))
    np.savez(args.dest / f"{args.tag}-{case}.npz", **val, fd=fd, volume=a.get_volume())
    if not exact and case != "cutoff":
        frames = x + np.random.default_rng(83).uniform(-.003, .003, (70, n, 3))
        samples = []
        for pos in frames:
            t = perf_counter()
            call(pos)
            samples.append(1e6 * (perf_counter() - t))
        out["us"] = float(np.median(samples[30:]))
        out["atom_steps_s"] = round(n * 1e6 / out["us"])
    if case in ("alloy", "contact", "si4", "oxide"):
        masses = a.get_masses()[:, None]
        v = np.random.default_rng(66).normal(size=x.shape) * np.sqrt(units.kB * 300 / masses)
        a.set_velocities(v - (v * masses).sum(axis=0) / masses.sum())
        dt = .1 if case == "contact" else .5
        for steps in (10, 200 if case in ("alloy", "contact") else 100):
            md = MD(model, ensemble=NVE(), timestep=dt, log_interval=5, seed=11, skin=.5)
            t = perf_counter()
            result = md.run(a.copy(), temperature=300, steps=steps)
            assert not result.failed and result.steps == steps
            cons = np.asarray(result.log["conserved"]) / n
            assert np.isfinite(cons).all() and len(cons) >= steps // 5
            out.update(md_steps_s=steps / (perf_counter() - t), span=float(np.ptp(cons)),
                       drift=float(cons[-1] - cons[0]))
    out.update(peak=torch.cuda.max_memory_allocated(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("precision", choices=("exact", "fp32", "mixed"))
    parser.add_argument("dest", type=Path)
    parser.add_argument("tag")
    parser.add_argument("cases", nargs="+", choices=("si4", "si8", "oxide", "alloy", "cutoff", "contact"))
    opts = parser.parse_args()
    for name in opts.cases:
        probe(opts, name)
