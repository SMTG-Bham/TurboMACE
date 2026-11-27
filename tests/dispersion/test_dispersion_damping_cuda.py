"""DFT-D2 and the D3 zero damping on the CUDA device against the host (#550): energy, forces, virial and per-atom
energies agree to rounding, including the three-body term with zero damping."""

import numpy as np
import pytest
import torch

from turbomace import Dispersion, _core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (getattr(_core, "has_dispersion", False) and getattr(_core, "has_host_dispersion", False)
         and torch.cuda.is_available()), reason="needs native CUDA and host dispersion builds and a device")]

CUT = {"cn": 8.0, "disp2": 12.0, "disp3": 8.0}


def _system():
    numbers = [8, 1, 1, 6, 7, 17, 6, 1]
    positions = np.array([[0.2, 0.1, 0.0], [1.1, 0.3, 0.2], [-0.5, 0.9, 0.3], [3.0, 3.2, 3.1], [4.2, 3.0, 3.5],
                          [2.1, 5.1, 0.9], [5.0, 1.0, 5.5], [5.9, 1.4, 5.1]])
    cell = np.array([[6.1, 0.0, 0.0], [0.7, 6.6, 0.0], [0.4, 0.5, 7.2]])
    return numbers, positions, cell


@pytest.mark.parametrize("config", [
    Dispersion(model="d2", method="pbe", cutoff=CUT),
    Dispersion(model="d3", method="pbe", damping="zero", cutoff=CUT),
    Dispersion(model="d3", method="b3lyp", damping="zero", atm=True, cutoff=CUT),
    Dispersion(model="d3", method="pbe", damping="zerom", cutoff=CUT),
    Dispersion(model="d3", method="b2plyp", damping="zerom", atm=True, cutoff=CUT),
    Dispersion(model="d3", method="pbe0", damping="bjm", atm=True, cutoff=CUT),
], ids=["d2", "d3-zero", "d3-zero-atm", "d3m-zero", "d3m-zero-atm", "d3m-bj-atm"])
@pytest.mark.parametrize("periodic", [True, False])
def test_cuda_matches_the_host(config, periodic):
    numbers, positions, cell = _system()
    pbc = [periodic] * 3
    cell = cell if periodic else np.zeros((3, 3))
    host = config.create_context(numbers, device="cpu").evaluate(positions, cell, pbc, True, True, True)
    device = config.create_context(numbers, device=0).evaluate(positions, cell, pbc, True, True, True)
    for key in ("energy", "forces", "virial", "node_energy"):
        np.testing.assert_allclose(device[key], host[key], rtol=1e-9, atol=1e-12, err_msg=key)


def test_cuda_d2_rejects_elements_beyond_xenon():
    with pytest.raises(Exception, match="DFT-D2 supports the elements H to Xe"):
        Dispersion(model="d2", method="pbe").create_context([8, 55], device=0)
