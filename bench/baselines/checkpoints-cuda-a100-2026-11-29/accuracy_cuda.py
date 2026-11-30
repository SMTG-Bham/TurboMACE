"""Accuracy of trained checkpoints against mace-torch (fp64): TurboMACE CPU fp64 (spline), CPU fp32 and Metal fp32.

    python bench/baselines/checkpoints-metal-2026-11-29/accuracy.py MODEL.model [--heads all|a,b] -o OUT.json

Each engine runs on mace-torch's own neighbour graph (tests/support/model_cases.engine_on_oracle_graph), so the
differences are the engine's alone. Structures: a rattled 64-atom diamond cell of the model's Si (else C), ethanol
(neutral singlet, and for an embedding model the cation doublet) and a periodic 96-atom water box; the molecules sit
in a 20 A periodic box (no image within the cutoff) so that stress is defined.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore")


def structures(zs, embedding):
    from ase.build import bulk, molecule

    out = []
    z = 14 if 14 in zs else 6
    si = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    si.numbers[:] = z
    si.rattle(0.05, seed=0)
    out.append(("diamond64", si))
    if {1, 6, 8} <= set(zs):
        eth = molecule("CH3CH2OH")
        eth.set_cell([20, 20, 20]); eth.center(); eth.pbc = True
        out.append(("ethanol", eth))
        if embedding:
            cat = eth.copy(); cat.info.update(total_charge=1, total_spin=2)
            out.append(("ethanol+ doublet", cat))
        rng = np.random.default_rng(1)
        w = molecule("H2O")
        box = []
        for i in range(32):  # 32 molecules on a 4x4x2 grid at about 1 g/cm3, random orientations
            m = w.copy(); m.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COM")
            m.translate(np.array([i % 4, (i // 4) % 4, i // 16]) * 3.1 + rng.normal(scale=0.1, size=3) + 1.0)
            box.extend(m)
        from ase import Atoms
        water = Atoms(box, cell=[12.4, 12.4, 6.2], pbc=True)
        out.append(("water96", water))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--heads", default=None)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    import torch
    from support.helpers import mace_oracle
    from support.model_cases import engine_on_oracle_graph
    from turbomace import load
    from turbomace.embedding import features_from_atoms
    from turbomace.export.mace_export import export_model

    model = torch.load(args.model, map_location="cpu", weights_only=False).double().eval()
    heads = list(getattr(model, "heads", None) or ["Default"])
    if args.heads and args.heads != "all":
        heads = args.heads.split(",")
    elif not args.heads:
        heads = heads[:1]
    zs = [int(z) for z in model.atomic_numbers]
    rows = []
    for head in heads:
        program = export_model(model, head=head)
        embedding = bool(program.meta.get("embedding"))
        engines = {"cpu fp64": load(program, device="cpu", precision="fp64"),
                   "cpu fp32": load(program, device="cpu", precision="fp32"),
                   "cuda fp64": load(program, device="cuda", precision="fp64"), "cuda fp32": load(program, device="cuda", precision="fp32")}
        for label, at in structures(zs, embedding):
            feats = features_from_atoms(program, [at]) if embedding else None
            t = time.time()
            o = mace_oracle(model, [at], head=head, features=feats)
            t_ref = time.time() - t
            for eng, tm in engines.items():
                r = engine_on_oracle_graph(tm, o)
                n = len(at)
                row = dict(head=head, structure=label, atoms=n, engine=eng,
                           energy_per_atom=float(abs(o["energy"][0] - r["energy"][0]) / n),
                           forces=float(np.abs(o["forces"] - r["forces"]).max()),
                           stress=float(np.abs(o["stress"] - r["stress"]).max()),
                           ref_energy=float(o["energy"][0]), ref_max_force=float(np.abs(o["forces"]).max()),
                           ref_seconds=t_ref)
                rows.append(row)
                print(f"{head:18s} {label:18s} {eng:10s} dE/atom {row['energy_per_atom']:.2e}  dF {row['forces']:.2e}"
                      f"  dS {row['stress']:.2e}", flush=True)
    Path(args.output).write_text(json.dumps(dict(model=Path(args.model).name, rows=rows), indent=1))


if __name__ == "__main__":
    main()
