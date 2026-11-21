"""MD stand-ins shared by the thermostat and barostat tests: thermal fcc argon, a harmonic model with no neighbour
pairs and an ideal gas."""

import numpy as np
import torch

from support.relax_helpers import thermal_argon
from support.stub_model import StubModel


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.3):
    return thermal_argon(cells, temperature, seed, a)


class HarmonicModel(StubModel):
    """Every atom bound to its input position by a spring ``k/2 |r - r0|^2`` (eV/A^2); a TurboMACE stand-in.

    The reference positions are those of ``structures`` concatenated in input order (one batch)."""

    r_max = 0.1  # no pairs: the springs do not need the neighbour list

    def __init__(self, structures, k):
        super().__init__()
        self.ref = torch.as_tensor(np.concatenate([a.positions for a in structures]))
        self.k = float(k)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        d = positions - self.ref
        e = 0.5 * self.k * (d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -self.k * d}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3))
        return out


class IdealGasModel(StubModel):
    """No interactions: energy, forces and virial zero (no neighbour pairs either)."""

    r_max = 0.1

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        return {"energy": positions.new_zeros(n_systems), "forces": torch.zeros_like(positions),
                "dE_dstrain": positions.new_zeros((n_systems, 3, 3))}
