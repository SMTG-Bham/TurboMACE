"""Run the fixed-cell NVE comparison for the grouped sender experiment."""

import argparse
import json
import time

import numpy as np
import torch
from ase import units

import turbomace
from bench.ase_overhead import srtio3
from turbomace.md import MD, NVE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", help="save final Cartesian coordinates as a NumPy array")
    p.add_argument("--liquid", help="run a periodic liquid snapshot at 1250 K instead of the oxide")
    args = p.parse_args()
    model = turbomace.load(args.model, device="cuda", precision="fp32")
    if args.liquid:
        from ase.io import read

        a = read(args.liquid)
        temperature = 1250.
    else:
        a = srtio3(16)
        temperature = 300.
    masses = a.get_masses()[:, None]
    v = np.random.default_rng(91).normal(size=a.positions.shape) * np.sqrt(units.kB * temperature / masses)
    a.set_velocities(v - (masses * v).sum(0) / masses.sum())

    for steps in (10, 60):
        driver = MD(model, ensemble=NVE(), timestep=.5, log_interval=10, seed=28, skin=.5)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out, stats = driver.run(a.copy(), temperature=temperature, steps=steps, return_stats=True)
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        assert not out.failed and out.steps == steps
        mem = model.engine.memory_report()
        print(json.dumps(dict(steps=steps, atoms=len(a), rebuilds=stats.rebuilds,
                              ms=wall * 1000 / steps, atoms_s=steps * len(a) / wall,
                              rows=mem.get("group8_records", 0), edges=mem["n_edges"],
                              gh_bytes=mem["conv_gh_edge"], metadata=mem.get("group8_metadata", 0),
                              device_bytes=mem["device_used"],
                              conserved_range_atom=float(np.ptp(out.log["conserved"])) / len(a))))
    np.save(args.output, out.atoms.positions)


if __name__ == "__main__":
    main()
