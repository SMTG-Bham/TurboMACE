"""Path-integral MD timing (#59, #67): step time, its stages, throughput and memory.

Times ``turbomace.pimd.pimd`` on boxes of liquid-density water (one walker per box, ``P`` beads) and, for the same
number of bead atoms, classical ``turbomace.md`` on ``P`` replicas, so the ring-polymer overhead (normal modes,
estimators, the two host syncs per step) is visible. ``--plumed`` adds a PLUMED restraint per walker.

    python -m bench.pimd --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda --precision fp32 \\
        --molecules 32 64 --beads 8 32 --steps 200 --output bench/results/pimd-cuda.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np


def water_box(n_molecules: int, seed: int = 0):
    """``n`` randomly oriented waters on a cubic grid at about 1 g/cm^3 (periodic)."""
    from ase import Atoms
    from ase.build import molecule
    from scipy.spatial.transform import Rotation

    side = int(np.ceil(n_molecules ** (1 / 3)))
    a = (n_molecules * 18.015 / 0.6022) ** (1 / 3)  # A, 1 g/cm^3
    spacing = a / side
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    w.positions -= w.get_center_of_mass()
    pos, sym = [], []
    for i in range(n_molecules):
        idx = np.array(np.unravel_index(i, (side,) * 3))
        R = Rotation.random(random_state=rng).as_matrix()
        pos.append(w.positions @ R.T + (idx + 0.5) * spacing)
        sym += w.get_chemical_symbols()
    return Atoms(sym, positions=np.concatenate(pos), cell=np.eye(3) * a, pbc=True)


def _sync(device):
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run_case(model, n_mol, beads, steps, device, plumed, warmup):
    import torch

    from turbomace.md import NVT, Langevin, md
    from turbomace.pimd import PILE, PlumedBias, pimd

    box = water_box(n_mol)
    bias, tmp = None, None
    if plumed:
        tmp = tempfile.TemporaryDirectory()
        p = Path(tmp.name) / "plumed.dat"
        p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                     f"RESTRAINT ARG=d AT=0.97 KAPPA=5.0\nPRINT ARG=d STRIDE=100 FILE={tmp.name}/COLVAR\n")
        bias = PlumedBias([p])
    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), log_interval=0)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    pimd(box, model, steps=warmup, **kw, bias=PlumedBias([p]) if plumed else None)  # warm-up: compile, tables
    _sync(device)
    t0 = time.perf_counter()
    _, stats = pimd(box, model, steps=steps, return_stats=True, bias=bias, **kw)
    _sync(device)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
    md(box, model, ensemble=NVT(Langevin(friction=0.01)), timestep=0.25, steps=warmup, log_interval=steps)
    reps = [box] * beads
    _sync(device)
    t0 = time.perf_counter()
    md(reps, model, ensemble=NVT(Langevin(friction=0.01)), timestep=0.25, steps=steps, log_interval=steps)
    _sync(device)
    classical = time.perf_counter() - t0
    if tmp is not None:
        tmp.cleanup()
    _, timed = pimd(box, model, steps=min(steps, 50), return_stats=True, **kw)  # per-stage times (with syncs)
    n_bead_atoms = beads * len(box)
    return {"molecules": n_mol, "atoms": len(box), "beads": beads, "plumed": plumed, "steps": steps,
            "ms_per_step": 1e3 * wall / steps, "bead_atom_steps_per_s": n_bead_atoms * steps / wall,
            "classical_replicas_ms_per_step": 1e3 * classical / steps,
            "overhead_vs_classical": wall / classical, "peak_torch_bytes": peak,
            "rebuilds": stats.rebuilds, "force_batches": stats.force_batches,
            "stage_ms_per_step": {k: 1e3 * v / max(1, timed.steps) for k, v in timed.times.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--molecules", type=int, nargs="+", default=[32, 64])
    p.add_argument("--beads", type=int, nargs="+", default=[8, 32])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--plumed", action="store_true")
    p.add_argument("--output")
    args = p.parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    import turbomace

    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    meta = {"model": args.model, "device": args.device, "precision": args.precision,
            "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
            "turbomace": turbomace.__version__, "torch": torch.__version__}
    rows = []
    for n in args.molecules:
        for P in args.beads:
            r = run_case(model, n, P, args.steps, args.device, args.plumed, args.warmup)
            rows.append(r)
            print(json.dumps(r))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
