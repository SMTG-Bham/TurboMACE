"""Probe batching, molecular invariants, coordinate conditioning and collisions.

Collision cases intentionally include invalid coincident atoms. Large global
translations probe finite-precision conditioning, not mathematical invariance.
"""

import os
from pathlib import Path
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
from ase import Atoms

from helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model


def main():
    for radial in ["exact", "spline"]:
        model = load(export_model(make_model()), radial=radial, spline_tol=1e-10)
        atoms = sample_structures()
        batch = model.compute(atoms)
        split = np.cumsum([0] + [len(a) for a in atoms])
        for i, at in enumerate(atoms):
            separate = model.compute(at)
            print("BATCH", radial, "system", i,
                  "energy_error_eV", abs(separate["energy"] - batch["energy"][i]),
                  "force_error_eV_per_A", np.abs(separate["forces"] -
                      batch["forces"][split[i]:split[i + 1]]).max())
        at = atoms[-1]
        base = model.compute(at)
        centered = at.positions - at.positions.mean(0)
        print("INVARIANTS", radial,
              "net_force_norm_eV_per_A", np.linalg.norm(base["forces"].sum(axis=0)),
              "torque_norm_eV", np.linalg.norm(np.cross(centered, base["forces"]).sum(axis=0)))
        for shift in [1, 1e3, 1e6, 1e9]:
            translated = at.copy()
            translated.positions += np.array([1, -2, 3]) * shift
            actual = model.compute(translated)
            print("TRANSLATION", radial, "origin_scale_A", shift,
                  "energy_error_eV", abs(actual["energy"] - base["energy"]),
                  "force_error_eV_per_A", np.abs(actual["forces"] - base["forces"]).max())
    for zbl in [False, True]:
        original = make_model(pair_repulsion=zbl,
                              distance_transform="Agnesi" if zbl else "None")
        model = load(export_model(original), radial="exact")
        for radius in [0, 1e-8, 1e-5]:
            atoms = Atoms(numbers=[1, 1], positions=[[0, 0, 0], [radius, 0, 0]],
                          cell=np.eye(3) * 10, pbc=False)
            try:
                result = model.compute(atoms)
                print("COLLISION", "zbl", zbl, "radius_A", radius,
                      "energy_eV", result["energy"],
                      "forces_eV_per_A", result["forces"].tolist(),
                      "all_outputs_finite", all(np.isfinite(v).all() for v in result.values()))
            except Exception as exc:
                print("COLLISION", "zbl", zbl, "radius_A", radius,
                      "exception", type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
