"""Test projection, restore and budgeting with the actual MPA-0 medium model."""
import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import load
from turbomace.ase import TurboMACECalculator

pytestmark = pytest.mark.cuda


def _prepare(monkeypatch):
    import torch

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires the compact MPA-0 table and TM_REPEATED_MPA0")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.setenv("TM_GRAPH", "0")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_CONV_ATOMIC", "0")
    for name in ("TM_TABLE_DEVICE", "TM_SPLINE_PLANES", "TM_CONV_BASIS",
                 "TM_CONV_BASIS_FOLD", "TM_PAIR_SEGS", "TM_GRID_STEPS", "TM_PAIR_GRID"):
        monkeypatch.delenv(name, raising=False)
    return path


def _values(calc, atoms):
    calc.calculate(atoms, properties=["energy", "forces", "stress"])
    return (calc.results["energy"] / len(atoms), calc.results["forces"].copy(),
            calc.results["stress"].copy())


def test_projection_restore(monkeypatch, capfd):
    from ase import Atoms

    path = _prepare(monkeypatch)
    x = Atoms("BaTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0],
                                         [.5, 0, .5], [0, .5, .5]], cell=np.eye(3) * 4, pbc=True) * 10
    rng = np.random.default_rng(4254)
    x.positions += rng.normal(0, .022, x.positions.shape)
    near = x.copy()
    near.positions += rng.uniform(-.003, .003, x.positions.shape)
    far = x.copy()
    far.positions[167] += [.48, .11, .03]
    model = load(path, device="cuda", precision="fp64", radial="spline")
    calc = TurboMACECalculator(model)
    exact = TurboMACECalculator(load(path, device="cuda", precision="fp64", radial="exact"))
    for k, atoms in enumerate((x, near, far, x)):
        capfd.readouterr()
        actual = _values(calc, atoms)
        messages = capfd.readouterr().err
        if k == 0:
            assert "conv basis: projection pad" in messages and "pass 1" in messages
        assert ("restoring full projection" in messages) == (k == 2)
        assert 0 < model.spline_error <= 1e-7
        for a, b, tol in zip(actual, _values(exact, atoms), (5e-10, 1e-6, 1e-8)):
            np.testing.assert_allclose(a, b, atol=tol, rtol=0)


@pytest.mark.parametrize("elements,full,packed", [([8, 22, 56], 400, 700),
                                                  ([24, 25, 26, 27, 28], 800, 1400)])
def test_compact_budget_preserves_full_spline(monkeypatch, capfd, elements, full, packed):
    from ase.build import bulk

    path = _prepare(monkeypatch)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.numbers[:] = np.resize(elements, len(atoms))
    atoms.rattle(.021, seed=533)
    for budget, expected in ((full, False), (packed, True)):
        capfd.readouterr()
        model = load(path, device="cuda", precision="fp64", radial="spline",
                     spline_mem_budget=budget << 20)
        out = _values(TurboMACECalculator(model), atoms)
        assert all(np.all(np.isfinite(t)) for t in out)
        assert ("compact fp64 columns" in capfd.readouterr().err) == expected
        assert 0 < model.spline_error <= 1e-7
