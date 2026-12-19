"""MD stand-ins shared by the thermostat and barostat tests: thermal fcc argon, a harmonic model with no neighbour
pairs and an ideal gas."""

import numpy as np
import torch

from support.relax_helpers import thermal_argon
from support.stub_model import StubModel


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.3):
    return thermal_argon(cells, temperature, seed, a)


# Lennard-Jones argon at 60 K and 0.05 GPa under stochastic cell rescaling: the state point and the CRescale reference
# of the volume checks in tests/md/test_md_montecarlo.py (Monte-Carlo barostat) and test_md_molecular_barostats.py
# (molecular pressure); one home for both (#741)
ARGON_NPT = dict(temperature=60.0, pressure=0.05, timestep=4.0, friction=0.02)  # K, GPa, fs, 1/fs


def argon_crescale(**kw):
    """``CRescale`` at ``ARGON_NPT``'s pressure (compressibility 0.3/GPa, tau 400 fs); ``kw``: e.g. ``molecular``."""
    from turbomace.md import CRescale

    return CRescale(ARGON_NPT["pressure"], compressibility=0.3, tau=400.0, **kw)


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
