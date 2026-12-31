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
    """The forces reach 59 and 114 eV/A here, so rounding the Si-Si distance to fp32 once already changes the energy and
    the forces by more than the usual limits. The limits allow that change on top. The error of one geometry also depends
    on the order of the sums, so the test takes the median over geometries that differ by about 1e-6 A."""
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
    limits = {"energy": len(atoms) * 5e-7, "forces": 1e-5, "stress": 5e-8}

    def results(calculator, positions):
        atoms.positions = positions
        calculator.calculate(atoms, properties=list(limits))
        return {key: np.copy(calculator.results[key]) for key in limits}

    def difference(a, b):
        return [np.abs(a[key] - b[key]).max() for key in limits]

    start = atoms.positions.copy()
    rounded = start.copy()
    rounded[1, 0] += np.spacing(np.float32(distance)) / 2
    rounding = difference(results(ref, rounded), results(ref, start))
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(64):
        positions = start + rng.normal(scale=1e-6, size=start.shape)
        errors.append(difference(results(calc, positions), results(ref, positions)))
    for key, error, one in zip(limits, np.median(errors, axis=0), rounding):
        assert error < limits[key] + one, key
