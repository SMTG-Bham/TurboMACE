"""Compare cutoff crossings with the original model's public MACE API.

The models are synthetic fixtures with randomized weights, not trained
checkpoints. Matching source-model artifacts are not TurboMACE conversion bugs.
"""

import os
from pathlib import Path
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
from ase import Atoms

from helpers import make_model, mace_oracle
from test_export_reference import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model


def main():
    for name in ["residual", "nonlinear", "nonlinear_mixed", "att"]:
        original = make_model(**VARIANTS[name])
        model = load(export_model(original), radial="exact")
        for delta in [-1e-6, 0, 1e-6]:
            atoms = Atoms(numbers=[1, 1],
                          positions=[[0, 0, 0], [model.r_max + delta, 0, 0]],
                          cell=np.eye(3) * 30, pbc=False)
            actual = model.compute(atoms)
            expected = mace_oracle(original, [atoms])
            print(name, "cutoff_offset_A", delta,
                  "tm_energy_eV", actual["energy"],
                  "tm_force_eV_per_A", actual["forces"][1, 0],
                  "mace_energy_eV", expected["energy"][0],
                  "mace_force_eV_per_A", expected["forces"][1, 0], flush=True)


if __name__ == "__main__":
    main()
