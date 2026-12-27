"""Share of a path-integral step spent in the D3/D4 dispersion correction ("measure first").

Ring-polymer contraction (Markland and Manolopoulos 2008) would evaluate the dispersion on fewer beads than MACE.
Whether that pays depends on how much of a step the dispersion costs when it is evaluated on every bead, as
``turbomace.pimd`` does now. This script times the same ``pimd`` run (one walker, ``P`` beads, PILE-L, 0.25 fs,
best of ``--repeat`` runs of ``--steps`` steps after a warm-up) with the model alone, with D3(BJ) and with D4 (its
default three-body ATM term on), and reports the step time and the dispersion share ``1 - t_plain / t_disp``.
``--disp-skin`` sets the dispersion neighbour list's skin (``Dispersion(skin=)``, default 0.5 A): beads move about
``sqrt(P)`` times faster than atoms, and each rebuild costs more in a small periodic cell (more images).

Systems: ``water`` (``bench.pimd.water_box``: waters on a grid at 1 g/cm^3) and ``benzene``, a columnar molecular
crystal (flat molecules stacked 3.7 A apart in columns 6.8 A apart, 0.76 g/cm^3; no relaxation needed, no close
contacts). The parameters are PBE's from the bundled tables; the cutoffs are the defaults.

    python -m bench.pimd_dispersion --model ~/.cache/mace/MACE-OFF23_small.tmace --beads 32 \\
        --systems water:32 water:64 benzene:2 --output bench/results/pimd-dispersion.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def benzene_crystal(k: int):
    """Columnar benzene crystal of ``(2k)^3`` molecules (12 atoms each; see the module docstring)."""
    import numpy as np
    from ase import Atoms
    from ase.build import molecule

    m = molecule("C6H6")
    m.positions -= m.positions.mean(0)
    # ASE's benzene lies in the xy plane; columns along z
    a, c = 6.8, 3.7
    n = 2 * k
    pos, sym = [], []
    for i in range(n):
        for j in range(n):
            for z in range(n):
                rot = np.pi / 6 * ((i + j + z) % 2)  # alternate the in-plane orientation
                R = np.array([[np.cos(rot), -np.sin(rot), 0], [np.sin(rot), np.cos(rot), 0], [0, 0, 1]])
                pos.append(m.positions @ R.T + [(i + 0.5) * a, (j + 0.5) * a, (z + 0.5) * c])
                sym += m.get_chemical_symbols()
    return Atoms(sym, positions=np.concatenate(pos), cell=[n * a, n * a, n * c], pbc=True)


def system(spec: str):
    kind, n = spec.split(":")
    if kind == "water":
        from bench.pimd import water_box

        return water_box(int(n))
    if kind == "benzene":
        return benzene_crystal(int(n))
    raise SystemExit(f"unknown system {kind!r} (water:N or benzene:K)")


def time_pimd(model, atoms, beads, steps, warmup, repeat, device):
    import torch

    from turbomace.pimd import PILE, pimd

    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), init="classical",
              log_interval=1 << 30)
    pimd(atoms, model, steps=warmup, **kw)
    walls = []
    for _ in range(repeat):
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        res = pimd(atoms, model, steps=steps, **kw)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        walls.append(time.perf_counter() - t0)
        if res.failed:
            raise RuntimeError("a walker failed: the timing is not of a complete run")
    return walls


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", nargs="+", default=["fp32", "fp64"], choices=["fp32", "fp64"])
    p.add_argument("--systems", nargs="+", default=["water:32", "water:64", "benzene:2"])
    p.add_argument("--beads", type=int, default=32)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--models", nargs="+", default=["d3", "d4"], choices=["d3", "d4"])
    p.add_argument("--disp-skin", type=float, nargs="+", default=[0.5],
                   help="Dispersion(skin=) values in A (0.5 is the default; ring-polymer beads move faster than atoms)")
    p.add_argument("--output")
    args = p.parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    import turbomace as tm

    meta = {"model": args.model, "device": args.device, "beads": args.beads, "steps": args.steps,
            "repeat": args.repeat, "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
            "turbomace": tm.__version__, "torch": torch.__version__,
            "dispersion": "PBE parameters, default cutoffs; D3 without ATM, D4 with ATM (the defaults)",
            "disp_skin": args.disp_skin}
    rows = []
    for prec in args.precision:
        for spec in args.systems:
            atoms = system(spec)
            t = {}
            cases = [("none", None)] + [(f"{m}_skin{sk:g}", tm.Dispersion(model=m, method="pbe", skin=sk))
                                         for m in args.models for sk in args.disp_skin]
            for name, disp in cases:
                model = tm.load(args.model, device=args.device, precision=prec, dispersion=disp)
                walls = time_pimd(model, atoms, args.beads, args.steps, args.warmup, args.repeat, args.device)
                t[name] = min(walls) / args.steps * 1e3
                del model
            share = {k: 1 - t["none"] / t[k] for k in t if k != "none"}
            row = {"system": spec, "atoms": len(atoms), "precision": prec, "beads": args.beads,
                   "ms_per_step": t, "dispersion_share": share}
            rows.append(row)
            print(f"{prec} {spec} ({len(atoms)} atoms, P={args.beads}): ms/step none {t['none']:.2f}, "
                  + ", ".join(f"{k} {t[k]:.2f} (share {share[k]:.0%})" for k in share), flush=True)
            if args.output:  # after every row, so a stopped run keeps what it measured
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
