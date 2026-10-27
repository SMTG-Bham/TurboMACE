"""ASE calculator."""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from .embedding import features_from_atoms
from .model import TurboMACE, load


class TurboMACECalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress", "energies"]

    def __init__(self, model, radial: str = "spline", spline_tol: float = 1e-7, **kwargs):
        super().__init__(**kwargs)
        self.model = model if isinstance(model, TurboMACE) else load(
            model, radial=radial, spline_tol=spline_tol)
        self._feature_state = None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if self.atoms is not None and self.model.program.meta.get("embedding"):
            features = features_from_atoms(self.model.program, [atoms])
            if (self._feature_state is None
                    or features.keys() != self._feature_state.keys()
                    or any(not np.array_equal(v, self._feature_state[k])
                           for k, v in features.items())):
                changes.append("features")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        want_stress = "stress" in properties and bool(np.all(self.atoms.pbc))
        want_energies = "energies" in properties
        res = self.model.compute(self.atoms, forces=True, stress=want_stress,
                                 node_energy=want_energies)
        self.results["energy"] = self.results["free_energy"] = float(res["energy"])
        self.results["forces"] = res["forces"]
        if want_energies:
            self.results["energies"] = res["node_energy"]
        if want_stress:
            self.results["stress"] = full_3x3_to_voigt_6_stress(res["stress"])
        # ASE's atom comparison omits atoms.info, whose values can also be
        # mutated in place. Keep independent copies of the effective inputs.
        self._feature_state = {
            k: v.copy() for k, v in features_from_atoms(self.model.program, [self.atoms]).items()
        }
