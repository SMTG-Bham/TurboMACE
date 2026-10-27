"""Probe stored spline continuity and energy/force consistency at radial knots.

Uses a seeded synthetic MACE model through the repository's public-API fixture.
These radial and dimer diagnostics do not measure molecular-dynamics drift.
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


def build_context(spline_tol=1e-7):
    """Return spline/exact models and a stored/exact radial evaluation helper."""
    program = export_model(make_model())
    spline = load(program, radial="spline", spline_tol=spline_tol)
    exact = load(program, radial="exact")
    spline.compute(sample_structures())  # Prepare the stored tables.
    radial_id = spline.value_ids[next(op.output for op in program.ops if op.op == "radial")]

    def radial(distances, stored=True):
        distances = np.asarray(distances)
        result = spline.engine.debug_radial(radial_id, distances.tolist(), 0, 0, stored)
        return tuple(np.asarray(values).reshape(len(distances), -1) for values in result)

    return spline, exact, radial


def pair(distance, model):
    atoms = Atoms(numbers=[1, 1], positions=[[0, 0, 0], [distance, 0, 0]],
                  cell=np.eye(3) * 30, pbc=False)
    result = model.compute(atoms)
    return float(result["energy"]), float(result["forces"][1, 0])


def main():
    spline, exact, radial = build_context()
    knots = np.arange(8, 32) * spline.r_max / 32  # At least 1.125 Angstrom.
    left, right = np.nextafter(knots, -np.inf), np.nextafter(knots, np.inf)
    vl, dl = radial(left)
    vr, dr = radial(right)
    el, edl = radial(left, False)
    er, edr = radial(right, False)
    value_jump = np.max(np.abs(vr - vl), axis=1)
    derivative_jump = np.max(np.abs(dr - dl), axis=1)
    radius = float(knots[np.argmax(value_jump)])
    print("spline_tol=1e-7; synthetic residual model; species pair=(0, 0)")
    print("max_radial_value_jump", value_jump.max(), "radius_A", radius)
    print("max_radial_derivative_jump", derivative_jump.max(),
          "radius_A", knots[np.argmax(derivative_jump)])
    print("exact_radial_adjacent_value_difference", np.abs(er - el).max())
    print("exact_radial_adjacent_derivative_difference", np.abs(edr - edl).max())
    for label, model in [("spline", spline), ("exact", exact)]:
        e0, f0 = pair(radius, model)
        em, fm = pair(np.nextafter(radius, -np.inf), model)
        ep, fp = pair(np.nextafter(radius, np.inf), model)
        print("DIMER", label, "radius_A", radius, "energy_eV", e0,
              "force_eV_per_A", f0, "adjacent_energy_jump_eV", ep - em,
              "adjacent_force_jump_eV_per_A", fp - fm)
        for h in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]:
            ep, fp = pair(radius + h, model)
            em, fm = pair(radius - h, model)
            fd_force = -(ep - em) / (2 * h)
            print("FD", label, "h_A", h, "energy_FD_force_eV_per_A", fd_force,
                  "force_error_eV_per_A", abs(fd_force - f0),
                  "force_FD_curvature_eV_per_A2", -(fp - fm) / (2 * h))


if __name__ == "__main__":
    main()
