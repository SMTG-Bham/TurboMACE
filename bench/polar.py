"""Polar models (MACE-POLAR): TurboMACE against mace-torch on rattled NaCl cells (k-space) and water clusters
(real space), energy + forces (+ stress for the crystals) through the ASE calculators.

python -m bench.polar --model ~/.cache/mace/MACE-POLAR-1-S.model --device cuda --precision fp32 \
    [--sizes 2 4 6] [--clusters 64 216] [--repeat 10] [--no-mace] [--output polar.json]

Each case reports the median wall time of ``repeat`` warm calls (after one warm-up; the first atom moves by
1e-4 Angstrom before every call, so nothing is cached between calls) and atom-steps per second. mace-torch needs
graph_longrange and mace-torch >= 0.3.17 (see docs/guide/polar.md).
"""

import argparse
import json
import os
import time

import numpy as np


def nacl(n):
    from ase.build import bulk

    a = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (n, n, n)
    a.rattle(0.05, seed=1)
    return a


def water_cluster(n):
    from ase import Atoms
    from ase.build import molecule

    w = molecule("H2O")
    rng = np.random.default_rng(0)
    g = int(np.ceil(n ** (1 / 3)))
    pos, nums = [], []
    for idx in np.ndindex(g, g, g):
        if len(nums) // 3 >= n:
            break
        pos.extend(w.positions + 3.1 * np.array(idx) + 0.05 * rng.normal(size=(3, 3)))
        nums.extend(w.numbers)
    return Atoms(numbers=nums, positions=pos)


def time_calc(calc, atoms, repeat, sync_device=None):
    atoms = atoms.copy()
    atoms.calc = calc
    times = []
    for i in range(repeat + 1):
        atoms.positions[0, 0] += 1e-4
        if sync_device is not None:
            import torch

            torch.cuda.synchronize(sync_device)
        t0 = time.perf_counter()
        atoms.get_forces()
        if all(atoms.pbc):
            atoms.get_stress()
        if sync_device is not None:
            torch.cuda.synchronize(sync_device)
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times[1:]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default=os.path.expanduser("~/.cache/mace/MACE-POLAR-1-S.model"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--sizes", type=int, nargs="*", default=[2, 4, 6], help="NaCl cubic repeats (8 n^3 atoms)")
    p.add_argument("--clusters", type=int, nargs="*", default=[64], help="water molecules per cluster")
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--no-mace", action="store_true", help="time TurboMACE only")
    p.add_argument("--output")
    a = p.parse_args()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    model = torch.load(a.model, map_location="cpu", weights_only=False)
    tm = TurboMACECalculator(load(export_model(model), device=a.device, precision=a.precision))
    mc = None
    cuda = a.device if a.device.startswith("cuda") else None
    if not a.no_mace:
        from mace.calculators import MACECalculator

        mc = MACECalculator(model_paths=a.model, device=cuda or "cpu",
                            default_dtype="float64" if a.precision == "fp64" else "float32", model_type="PolarMACE")
    cases = [(f"nacl{8 * n ** 3}", nacl(n)) for n in a.sizes] + [(f"water{3 * n}", water_cluster(n)) for n in a.clusters]
    rows = []
    print(f"{'case':12s} {'atoms':>6s} {'TurboMACE ms':>13s} {'atom-steps/s':>13s} {'mace-torch ms':>14s} {'speed-up':>9s}")
    for name, at in cases:
        t = time_calc(tm, at, a.repeat)
        m = time_calc(mc, at, max(2, a.repeat // 4), sync_device=cuda) if mc is not None else float("nan")
        rows.append({"case": name, "atoms": len(at), "turbomace_ms": t, "mace_ms": m,
                     "device": a.device, "precision": a.precision})
        print(f"{name:12s} {len(at):6d} {t:13.2f} {len(at) / t * 1e3:13.0f} {m:14.2f} {m / t:9.1f}")
    if a.output:
        with open(a.output, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
