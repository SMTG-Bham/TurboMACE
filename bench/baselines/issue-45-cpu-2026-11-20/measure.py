"""Measure the two CPU driver cases in one checkout and a fresh process."""
import argparse
import json
import resource
import statistics
import time
from pathlib import Path

from ase import Atoms

import turbomace as tm
from turbomace.md import MD, NVT, NoseHooverChain
from turbomace.relax import GradientDescent, NoCell, Relaxation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atoms", type=int, choices=(1000, 100000))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()

    if not args.model.exists():
        import torch
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model

        torch.set_default_dtype(torch.float64)
        fixture = make_model(hidden="4x0e+4x1o", max_ell=1, correlation=2, zs=(6,), r_max=3.0)
        export_model(fixture).save(args.model)
    model = tm.load(args.model, precision="fp32", num_threads=1)
    shape = (10, 10, 10) if args.atoms == 1000 else (40, 50, 50)
    atoms = Atoms("C", positions=[[0, 0, 0]], cell=[2.5] * 3, pbc=True).repeat(shape)
    atoms.rattle(0.015, seed=7)
    cases = [
        ("chain", MD(model, ensemble=NVT(NoseHooverChain()), skin=0.3, timestep=0.5), {"temperature": 300}),
        ("gradient_descent", Relaxation(model, optimizer=GradientDescent(), cell=NoCell(), skin=0.3), {"fmax": 1e-14}),
    ]
    steps = 12 if args.atoms == 1000 else 3
    for name, driver, options in cases:
        elapsed = []
        for sample in range(6):
            start = time.perf_counter()
            result = driver.run(atoms, steps=steps, **options)
            wall = time.perf_counter() - start
            if result.failed or result.steps != steps:
                raise RuntimeError(f"{name} stopped after {result.steps} of {steps} steps")
            if sample:
                elapsed.append(wall)
        print(json.dumps({
            "atoms": len(atoms),
            "driver": name,
            "seconds": elapsed,
            "steps": steps,
            "atom_steps_per_s": len(atoms) * steps / statistics.median(elapsed),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }))


if __name__ == "__main__":
    main()
