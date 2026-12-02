"""The symmetric Eckart barrier of the RPMD rate tests (#66, #536): ``V = V0 sech^2(x/a)`` along x, free along y
and z, and its exact quantum rate (Craig and Manolopoulos, J. Chem. Phys. 122, 084106 (2005))."""

import numpy as np
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units

V0, A, MH = 0.425, 0.388, 1.008


class Eckart(HarmonicTrap):
    """``V0 sech^2(x/a)`` along x only (free along y and z)."""

    def __init__(self):
        super().__init__(1.0)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        x = positions[:, 0] / A
        s2 = 1.0 / torch.cosh(x) ** 2
        f = torch.zeros_like(positions)
        f[:, 0] = 2 * V0 / A * s2 * torch.tanh(x)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), V0 * s2), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def exact_rate(T, m=MH):
    """Exact quantum rate (A/fs) from the Eckart transmission probability."""
    beta = 1.0 / (units.kB * T)
    e = np.linspace(1e-7, 12 * V0, 400001)
    k = np.sqrt(2 * m * e) / units.hbar
    root = np.sqrt(8 * m * V0 * A * A / units.hbar ** 2 - 1)
    y, x = np.pi * root / 2, np.pi * k * A  # P = 1 / (1 + cosh^2(y)/sinh^2(x)), in logs (no overflow)
    log_cosh = np.logaddexp(y, -y) - np.log(2)
    log_sinh = x + np.log1p(-np.exp(-2 * x)) - np.log(2)
    prob = 1.0 / (1.0 + np.exp(np.minimum(2 * (log_cosh - log_sinh), 700.0)))
    return np.sqrt(beta / (2 * np.pi * m)) * np.trapezoid(prob * np.exp(-beta * e), e) * units.fs


def hydrogen():
    return Atoms("H", positions=[[0.0, 0.0, 0.0]])
