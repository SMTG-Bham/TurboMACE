"""Pinned dispersion fixture conversions, independent of production constants."""

from pathlib import Path

import numpy as np

from turbomace import Dispersion

BOHR = 0.5291772105638411
HARTREE = 27.211386024367243
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "dispersion"


def fixture_config(model, row, skin=0.5):
    return Dispersion(model=model, parameters=row["parameters"],
                      cutoff={k: v * BOHR for k, v in row["cutoffs_bohr"].items()},
                      skin=skin, charge=row["charge"] if model == "d4" else None)


def fixture_geometry(row):
    positions = np.array(row["positions_bohr"], dtype=np.float64) * BOHR
    cell = np.zeros((3, 3)) if row["cell_bohr"] is None else np.array(row["cell_bohr"]) * BOHR
    return positions, np.ascontiguousarray(cell), list(row["pbc"])


def periodic_water():
    from ase import Atoms
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
                 cell=[12, 12, 12], pbc=True)
