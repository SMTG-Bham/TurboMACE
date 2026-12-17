"""Non-equilibrium force accuracy when few senders contribute to each receiver."""
import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda


@pytest.mark.cuda
@pytest.mark.parametrize("distance, oxygen", [
    (1.43, [-0.08754329567947249, 1.6764732385490164, 0.17208190718220304]),
    (1.19, [-0.05345927866319023, 1.7556719540341972, -0.11493375719924669]),
])
def test_mp0_three_atom_contact(monkeypatch, distance, oxygen):
    from ase import Atoms

    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0 medium")
    monkeypatch.delenv("TM_CONV_ATOMIC", raising=False)
    atoms = Atoms("Si2O", cell=16 * np.eye(3), pbc=True,
                  positions=[[0, 0, 0], [distance, 0, 0], oxygen])
    ref = TurboMACECalculator(load(path, device="cuda", precision="fp64", radial="exact"))
    calc = TurboMACECalculator(load(path, device="cuda", precision="fp32"))
    properties = ["energy", "forces", "stress"]
    ref.calculate(atoms, properties=properties)
    for _ in range(64):
        calc.calculate(atoms, properties=properties)
        for key, tol in zip(properties, (len(atoms) * 5e-7, 1e-5, 5e-8)):
            np.testing.assert_allclose(calc.results[key], ref.results[key], rtol=0, atol=tol)
