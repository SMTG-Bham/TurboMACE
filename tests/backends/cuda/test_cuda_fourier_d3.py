"""FourierD3 on CUDA tensors against the CPU (#551): energy, forces and stress agree to rounding for both summations."""

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace import FourierD3, _core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (getattr(_core, "has_host_dispersion", False) and torch.cuda.is_available()),
    reason="needs the dispersion component and a CUDA device")]

PBE = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}


@pytest.mark.parametrize("kwargs", [dict(mesh=24), dict(summation="direct", k_cut=8.0)], ids=["mesh", "direct"])
def test_cuda_matches_cpu(kwargs):
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]])
    atoms = Atoms(numbers=[8, 1, 1, 6, 7, 1], cell=cell, pbc=True, positions=np.array(
        [[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5], [2.1, 5.1, 0.9]]))
    cpu = FourierD3(parameters=PBE, **kwargs).compute(atoms)
    gpu = FourierD3(parameters=PBE, device="cuda", **kwargs).compute(atoms)
    assert gpu["energy"] == pytest.approx(cpu["energy"], rel=1e-11)
    np.testing.assert_allclose(gpu["forces"], cpu["forces"], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(gpu["stress"], cpu["stress"], rtol=1e-8, atol=1e-13)