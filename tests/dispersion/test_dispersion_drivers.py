"""Dispersion through the batched entry points: GPU-neighbour-list ``compute``, ``relax`` and ``md``.

Each must hand the correction the cells, periodicity and per-structure total charges. The references are
host-graph ``compute`` calls on single structures and ASE's ``VelocityVerlet`` with the dispersion
calculator, which take the paths already covered by ``test_dispersion_api.py``.
"""

import numpy as np
import pytest
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from turbomace import Dispersion, _core, load

pytestmark = pytest.mark.cuda

ZS = (1, 6, 8)


@pytest.fixture(scope="module")
def program():
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(zs=ZS))


def models(program, kind):
    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    return load(program, device="cuda", dispersion=config), load(program, device="cuda")


def crystal(seed, charge=None):
    """64 atoms of H/C/O on rattled diamond sites."""
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice(ZS, size=len(at)))
    at.rattle(0.05, seed=seed)
    if charge is not None:
        at.info["charge"] = charge
    return at


def structures(kind):
    """Three crystals (192 atoms, so ``compute`` takes the GPU neighbour list) and an isolated molecule;
    with D4 one crystal is charged, so the per-structure charges must follow the chunking."""
    from support.helpers import sample_structures
    return [crystal(0), crystal(1, charge=1.0 if kind == "d4" else None), crystal(2), sample_structures()[2]]


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("max_atoms", [None, 70])
def test_gpu_compute_includes_dispersion(program, kind, max_atoms):
    tm, base = models(program, kind)
    batch = structures(kind)
    actual = tm.compute(batch, max_atoms=max_atoms)
    without = base.compute(batch, max_atoms=max_atoms)
    offset = 0
    for s, at in enumerate(batch):
        ref = tm.compute(at)  # under 128 atoms: host neighbour list and compute_graph
        n = len(at)
        np.testing.assert_allclose(actual["energy"][s], ref["energy"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual["forces"][offset:offset + n], ref["forces"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual["stress"][s], ref["stress"], rtol=0, atol=1e-9)
        offset += n
    assert np.abs(actual["energy"] - without["energy"]).min() > 1e-3  # the correction is present


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("relax_cell", [False, True])
def test_relax_uses_dispersion(program, kind, relax_cell):
    from turbomace.relax import ExpCell, NoCell, Relaxation

    tm, base = models(program, kind)
    batch = structures(kind)[:3]
    results = Relaxation(tm, cell=ExpCell() if relax_cell else NoCell()).run(batch, fmax=1e-3, steps=15)
    for r, at in zip(results, batch):
        assert not r.failed
        assert r.atoms.info.get("charge") == at.info.get("charge")
        ref = tm.compute(r.atoms)
        np.testing.assert_allclose(r.energy, ref["energy"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(r.atoms.get_forces(), ref["forces"], rtol=0, atol=1e-8)
        if relax_cell:
            np.testing.assert_allclose(r.atoms.get_stress(voigt=False), ref["stress"], rtol=0, atol=1e-9)
        assert abs(r.energy - base.compute(r.atoms)["energy"]) > 1e-3


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_md_nve_matches_ase_with_dispersion(program, kind):
    from ase import units
    from ase.md.verlet import VelocityVerlet
    from turbomace.ase import TurboMACECalculator
    from turbomace.md import NVE, MD

    tm, base = models(program, kind)
    batch = structures(kind)[:3]
    for s, at in enumerate(batch):
        MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(s))
        Stationary(at)
    results = MD(tm, ensemble=NVE(), timestep=0.5).run(batch, steps=10)
    for r, at in zip(results, batch):
        ref = at.copy()
        ref.calc = TurboMACECalculator(tm)
        VelocityVerlet(ref, timestep=0.5 * units.fs).run(10)
        assert not r.failed and r.steps == 10
        np.testing.assert_allclose(r.atoms.positions, ref.positions, rtol=0, atol=1e-8)
        np.testing.assert_allclose(r.atoms.get_velocities(), ref.get_velocities(), rtol=0, atol=1e-8)
        np.testing.assert_allclose(r.energy, ref.get_potential_energy(), rtol=0, atol=1e-8)
        assert abs(r.energy - base.compute(r.atoms)["energy"]) > 1e-3
