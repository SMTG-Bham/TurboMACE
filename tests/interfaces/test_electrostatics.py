"""Charge lattice energy, forces and cell derivatives for standalone and composed potentials."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from turbomace import Electrostatics, SumModel
from turbomace.electrostatics import COULOMB
from turbomace.md import MD, NVE
from turbomace.relax import FIRE, ExpCell, Relaxation


def salt():
    at = bulk("NaCl", "rocksalt", a=5.64)
    at.set_initial_charges([1.0, -1.0])
    return at


@pytest.mark.parametrize("method", ["ewald", "pme"])
def test_rocksalt_madelung(method):
    at = salt()
    model = Electrostatics(method, cutoff=13, alpha=0.5)
    result = model.compute(at, node_energy=True)
    np.testing.assert_allclose(result["energy"], -COULOMB * 1.747564594633 / 2.82, atol=2e-6)
    np.testing.assert_allclose(result["forces"], 0, atol=1e-10)
    np.testing.assert_allclose(result["node_energy"].sum(), result["energy"])
    # Coulomb energy scales inversely with length at fixed fractional coordinates.
    np.testing.assert_allclose(result["stress"] * at.get_volume(), -np.eye(3)*result["energy"]/3, atol=2e-5)


@pytest.mark.parametrize("method", ["dsf", "ewald", "pme"])
def test_charged_triclinic_derivatives_and_batching(method):
    at = salt()
    at.rattle(0.2, seed=4)
    at.set_initial_charges([0.8, -1.1])
    model = Electrostatics(method, cutoff=8.1, alpha=0.5)
    pair = [at, at.repeat((2, 1, 1))]
    result = model.compute(pair, node_energy=True)
    separate = model.compute(at)
    np.testing.assert_allclose(result["energy"], [separate["energy"], model.compute(pair[1])["energy"]])
    np.testing.assert_allclose(result["node_energy"][:2].sum(), result["energy"][0])
    def energy(displacement, deformation):
        trial = at.copy()
        trial.positions += displacement
        trial.set_cell(at.cell @ deformation, scale_atoms=True)
        return model.compute(trial, forces=False, stress=False)["energy"]
    h = 1e-5
    dx = np.zeros((2, 3))
    dx[1, 0] = h
    ds = np.zeros((3, 3))
    ds[0, 2] = ds[2, 0] = h/2
    eye = np.eye(3)
    np.testing.assert_allclose(separate["forces"][1, 0], (energy(-dx, eye)-energy(dx, eye))/(2*h), atol=1e-8)
    np.testing.assert_allclose(separate["stress"][0, 2] * at.get_volume(),
                               (energy(0, eye+ds)-energy(0, eye-ds))/(2*h), atol=1e-8)
    if method == "pme":
        direct = Electrostatics("ewald", cutoff=8.1, alpha=0.5).compute(at)
        for key in ("energy", "forces", "stress"):
            np.testing.assert_allclose(separate[key], direct[key], atol=3e-5)
    if method == "ewald":
        # For a charged cell, agreement as alpha varies needs the uniform background term.
        one = Electrostatics(method, cutoff=15, alpha=0.4).compute(at)["energy"]
        two = Electrostatics(method, cutoff=15, alpha=0.55).compute(at)["energy"]
        assert abs(one - two) < 2e-8


def test_dsf_isolated_pair_cutoff_and_missing_data():
    at = Atoms("HH", positions=[[0,0,0], [2,0,0]])
    model = Electrostatics("dsf", alpha=0, cutoff=4)
    with pytest.raises(ValueError, match="initial_charges"):
        model.compute(at)
    at.set_initial_charges([1, -1])
    result = model.compute(at)
    assert result["energy"] == pytest.approx(-COULOMB * (1/2 - 1/4 + (2-4)/16))
    assert result["forces"][0, 0] == pytest.approx(COULOMB * (1/4 - 1/16))
    for r in (4, 4.1):
        at.positions[1, 0] = r
        result = model.compute(at)
        assert result["energy"] == 0
        assert not result["forces"].any()
    with pytest.raises(ValueError, match="periodic"):
        Electrostatics("ewald").compute(at)


def _drivers(device):
    a = salt()
    a.rattle(0.02)
    b = a.repeat((2, 1, 1))
    b.set_initial_charges([0.8, -0.9, 0.7, -0.6])
    model = SumModel(Electrostatics("pme", device=device), Electrostatics("dsf", device=device))
    for run in (MD(model, ensemble=NVE(), timestep=0.1, skin=0.3).run([a, b], steps=8),
                Relaxation(model, optimizer=FIRE(), cell=ExpCell()).run([a, b], steps=3, fmax=1e-12)):
        for result in run:
            assert not result.failed
            ref = model.compute(result.atoms)
            np.testing.assert_allclose(result.energy, ref["energy"], atol=2e-9)
            np.testing.assert_allclose(result.atoms.get_forces(), ref["forces"], atol=2e-9)


def test_charged_drivers_cpu():
    _drivers("cpu")


@pytest.mark.cuda
def test_charged_drivers_cuda(cuda_device):
    _drivers("cuda")


def test_mlip_plus_charges_with_different_cutoffs(variant_cases):
    import torch
    from support.helpers import sample_structures
    from turbomace import load

    at = sample_structures()[0]
    at.set_initial_charges(np.linspace(-0.1, 0.1, len(at)))
    mlip = load(variant_cases()[0][0])
    coulomb = Electrostatics("pme", cutoff=6.2, grid=(12, 14, 16))
    model = SumModel(mlip, coulomb)
    run = MD(model, ensemble=NVE(), timestep=0.1, skin=0.3).run(at, steps=3)
    with torch.inference_mode():
        charge_result = coulomb.compute(run.atoms)
    mace_result = mlip.compute(run.atoms)
    np.testing.assert_allclose(run.energy, mace_result["energy"] + charge_result["energy"], atol=1e-9)
    np.testing.assert_allclose(run.atoms.get_forces(), mace_result["forces"] + charge_result["forces"], atol=1e-9)


def test_direct_ewald_force_blocks_match_the_primitive_cell():
    # 72 atoms at 17^3 Fourier modes exercises the bounded-memory backward pass.
    primitive = salt()
    primitive.rattle(0.02, seed=8)
    supercell = primitive.repeat((3, 3, 4))
    model = Electrostatics("ewald", cutoff=12.0, alpha=0.4)
    unit = model.compute(primitive)
    repeated = model.compute(supercell)
    np.testing.assert_allclose(repeated["energy"] / 36, unit["energy"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(repeated["forces"], np.tile(unit["forces"], (36, 1)), atol=1e-7, rtol=0)
    np.testing.assert_allclose(repeated["stress"], unit["stress"], atol=1e-8, rtol=0)
