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
    model = Electrostatics(method, cutoff=13, alpha=0.5, grid=(32,) * 3 if method == "pme" else None)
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
    model = Electrostatics(method, cutoff=8.1, alpha=0.5, grid=(32,) * 3 if method == "pme" else None)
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


def ions(length, n=60, seed=3):
    rng = np.random.default_rng(seed)
    at = Atoms(f"Na{n}", positions=rng.uniform(0, length, (n, 3)), cell=[length] * 3, pbc=True)
    at.set_initial_charges(np.where(np.arange(n) % 2, 1.0, -1.0))
    return at


@pytest.mark.parametrize("length", [12.0, 40.0])
@pytest.mark.parametrize("method,tolerance", [("ewald", 2e-5), ("pme", 5e-4)])
def test_default_grid_follows_the_cell(method, tolerance, length):
    """Fixed default grids lost accuracy in long cells (#1080): the force error must not grow with the cell."""
    at = ions(length)
    # another split between the two sums, converged in both
    exact = Electrostatics("ewald", cutoff=18.0, alpha=0.28, grid=(int(length / 2) + 4,) * 3).compute(at)
    result = Electrostatics(method).compute(at)
    assert np.sqrt(np.mean((result["forces"] - exact["forces"])**2)) < tolerance  # eV/Å
    assert abs(result["energy"] - exact["energy"]) / len(at) < tolerance


@pytest.mark.parametrize("n", [15, 16])
def test_mesh_smoothing_sums_the_aliases(n):
    import torch
    from turbomace.electrostatics import _smoothing

    h = torch.fft.fftfreq(n, d=1/n, dtype=torch.float64)
    aliases = torch.sinc(h[:, None] / n + torch.arange(-50, 51))**8
    np.testing.assert_allclose(_smoothing(h, n), aliases.sum(1) / torch.sinc(h / n)**4, rtol=1e-12)


@pytest.mark.parametrize("grid,tolerance", [(None, 1e-5), ((32,) * 3, 5e-5)])
def test_pme_energy_is_unbiased(grid, tolerance):
    """Old weights lowered every energy (#1080), by 0.03 meV per atom on the default grid and 0.3 at 0.75 Å."""
    structures = [ions(24.0, seed=seed) for seed in range(4)]
    exact = Electrostatics("ewald", grid=(16,) * 3).compute(structures, forces=False, stress=False)["energy"]
    energy = Electrostatics("pme", grid=grid).compute(structures, forces=False, stress=False)["energy"]
    np.testing.assert_allclose(energy / 60, exact / 60, atol=tolerance, rtol=0)  # eV per atom


@pytest.mark.parametrize("method,tolerance", [("ewald", 2e-5), ("pme", 1e-3)])
def test_default_grid_in_a_skewed_cell(method, tolerance):
    """The vectors' lengths set the grid, not the distances between lattice planes, which a skew leaves alone."""
    at = ions(12.0)
    skewed = at.copy()
    skewed.set_cell(np.array([[1, 0, 0], [2, 1, 0], [-1, 2, 1]]) @ at.cell.array, scale_atoms=False)
    model = Electrostatics(method)
    a, b = model.compute(at), model.compute(skewed)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=5 * tolerance, rtol=0)
    np.testing.assert_allclose(a["energy"], b["energy"], atol=tolerance * len(at), rtol=0)


def test_a_relaxation_keeps_the_grid_of_its_input_cell(monkeypatch):
    from turbomace import electrostatics

    seen = []
    direct = electrostatics._direct_potential
    monkeypatch.setattr(electrostatics, "_direct_potential",
                        lambda *args: (seen.append(args[3]), direct(*args))[1])
    model = Electrostatics("ewald", cutoff=8.0, alpha=0.5)
    small, large = salt(), salt().repeat((3, 1, 1))
    for at in (small, large):
        at.set_cell(1.6 * at.cell.array, scale_atoms=True)
    grids = {model._grid(at.cell) for at in (small, large)}
    out = Relaxation(model, optimizer=FIRE(), cell=ExpCell(pressure=-20.0)).run([small, large], steps=6, fmax=1e-12)
    assert len(grids) == 2 and set(seen) == grids
    assert model._grid(out[1].atoms.cell) not in grids  # the pull did stretch the cell past a grid change


@pytest.mark.parametrize("method", ["ewald", "pme", "dsf"])
def test_gradients_avoid_the_slow_backward_pass_of_indexing(method):
    """On CUDA, accumulating the gradient of ``x[index]`` is far slower than that of ``x.index_select(0, index)``."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as run:
        Electrostatics(method, cutoff=6.0).compute(ions(12.0))
    names = {event.name for event in run.events()}
    assert "IndexSelectBackward0" in names and "IndexBackward0" not in names
