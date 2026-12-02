"""A periodic bond crystal with an exactly integrable quartic perturbation."""

import numpy as np
import torch
from ase import Atoms

from support.stub_model import StubModel
from turbomace.pimd.crystal import HarmonicCrystal


class PairCrystal(StubModel):
    """Periodic bond with harmonic relative coordinates and an optional x quartic, free translation."""

    r_max = 0.1

    def __init__(self, quartic=0.0, offset=-1.0):
        super().__init__()
        self.quartic = quartic
        self.offset = offset

    def checkpoint_fingerprint(self):
        return dict(quartic=self.quartic, offset=self.offset)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        q = positions.view(n_systems, 2, 3)
        d = q[:, 1] - q[:, 0] - q.new_tensor([1., 0., 0.])
        d = d - torch.round(d / 10) * 10
        energy = self.offset + 0.5 * (d * d).sum(1) + self.quartic * d[:, 0]**4
        grad = d.clone()
        grad[:, 0] += 4 * self.quartic * d[:, 0]**3
        return dict(energy=energy, forces=torch.stack((grad, -grad), dim=1).reshape(-1, 3))


def crystal():
    atoms = Atoms("H2", positions=[[3., 3., 3.], [4., 3., 3.]], masses=[1., 2.],
                  cell=[10., 10., 10.], pbc=True)
    hessian = np.kron([[1., -1.], [-1., 1.]], np.eye(3))
    return HarmonicCrystal(atoms, hessian, energy=-1.0)
