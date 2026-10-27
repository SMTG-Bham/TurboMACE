"""ASE calculator."""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from .model import TurboMACE, load


class TurboMACECalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress", "energies"]

    def __init__(self, model, radial: str = "spline", spline_tol: float = 1e-7, **kwargs):
        super().__init__(**kwargs)
        self.model = model if isinstance(model, TurboMACE) else load(
            model, radial=radial, spline_tol=spline_tol)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        want_stress = "stress" in properties and bool(np.all(self.atoms.pbc))
        res = self.model.compute(self.atoms, forces=True, stress=want_stress)
        self.results["energy"] = self.results["free_energy"] = float(res["energy"])
        self.results["forces"] = res["forces"]
        if want_stress:
            self.results["stress"] = full_3x3_to_voigt_6_stress(res["stress"])
