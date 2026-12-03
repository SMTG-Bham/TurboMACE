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


@pytest.mark.parametrize("kind,max_atoms", [("d3", None), ("d4", 70)])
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


@pytest.mark.parametrize("kind,relax_cell", [("d3", False), ("d4", True)])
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


def test_md_nve_matches_ase_with_dispersion(program):
    from ase import units
    from ase.md.verlet import VelocityVerlet
    from turbomace.ase import TurboMACECalculator
    from turbomace.md import NVE, MD

    tm, base = models(program, "d4")
    batch = structures("d4")[:3]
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


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_md_hands_dispersion_host_cells_and_pbc(program, ensemble, monkeypatch):
    """#479: MD reads the periodic flags, and a fixed cell, from host copies taken once per neighbour list instead
    of copying them from the device at every step (one host sync each); a moving cell is still copied per call.
    The trajectory is the one with the per-call copies, bit for bit (D3 without ATM is reproducible on CUDA)."""
    import torch
    import turbomace.dispersion as dispersion
    from turbomace.md import MD, NPT, NVT, Bussi, CRescale, Langevin

    tm, _ = models(program, "d3")
    ens = NVT(Langevin(friction=0.01)) if ensemble == "nvt" else NPT(Bussi(), CRescale(pressure=0.0))
    batch = structures("d3")[:2]
    run = lambda: MD(tm, ensemble=ens, timestep=0.5, seed=3).run(batch, temperature=300, steps=40)  # noqa: E731
    device_copies = []
    host = dispersion._host
    monkeypatch.setattr(dispersion, "_host",
                        lambda v: (device_copies.append(tuple(v.shape)) if isinstance(v, torch.Tensor) and v.is_cuda
                                   else None, host(v))[1])
    results = run()
    assert all(not r.failed and r.steps == 40 for r in results)
    cells = device_copies.count((2, 3, 3))
    assert device_copies.count((2, 3)) == 0  # the flags (species and system indices are copied at rebuilds)
    if ensemble == "nvt":
        assert cells == 0
    else:  # the cell moves: one copy of the cells per call
        assert cells >= 40

    from turbomace import _evaluation

    monkeypatch.setattr(_evaluation.BatchedEvaluator, "host_geometry",
                        lambda self, batch, cell, graph: (batch.pbc, None))  # the per-call copies of before
    before = run()
    for r, b in zip(results, before):
        assert np.array_equal(r.atoms.positions, b.atoms.positions)
        assert np.array_equal(r.atoms.get_velocities(), b.atoms.get_velocities())
        assert np.array_equal(np.asarray(r.atoms.cell), np.asarray(b.atoms.cell))


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("graph", ["1", "0"])
@pytest.mark.parametrize("disp_skin", [0.3, 2.0])
def test_md_dispersion_probe_keeps_the_trajectory(program, kind, graph, disp_skin, monkeypatch):
    """#479: inside speculative chunks the D3 contexts trust a probe taken beside the skin bound instead of syncing
    on their own movement check, and a step whose probe reached the dispersion skin is taken again alone. With a
    dispersion skin below and above the MD skin, on the step graphs and eagerly, the trajectory is the one of one
    sync per step (TM_MD_SYNC=1, where every evaluation checks for itself) bit for bit, and the trust was used.
    D3 and D4 (EEQ charges, one charged structure), both without ATM, whose CUDA term is not bit-reproducible."""
    import turbomace.dispersion as dispersion
    from turbomace.md import MD, NVT, Langevin

    if not hasattr(_core.DispersionContext, "probe_ptr"):
        pytest.skip("extension built before the dispersion probe")
    config = Dispersion(model=kind, method="pbe", atm=False, cutoff={"cn": 6, "disp2": 8, "disp3": 6}, skin=disp_skin)
    tm = load(program, device="cuda", dispersion=config)
    batch = structures(kind)[:2]
    monkeypatch.setenv("TM_MD_GRAPH", graph)
    trusted = []
    trust = dispersion._DispersionState.trust_next
    monkeypatch.setattr(dispersion._DispersionState, "trust_next",
                        lambda self, value=True: (trusted.append(value), trust(self, value))[1])

    def run():
        out, stats = MD(tm, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, seed=3, skin=0.6).run(
            batch, temperature=600, steps=120, return_stats=True)
        assert all(not r.failed and r.steps == 120 for r in out)
        return out, stats

    probed, stats = run()
    assert trusted.count(True) > 0 and (stats.graph_chunks > 0 or graph == "0")
    monkeypatch.setenv("TM_MD_SYNC", "1")
    trusted.clear()
    checked, _ = run()
    assert trusted == []
    for r, c in zip(probed, checked):
        assert np.array_equal(r.atoms.positions, c.atoms.positions)
        assert np.array_equal(r.atoms.get_velocities(), c.atoms.get_velocities())
        assert np.array_equal(r.log["energy"], c.log["energy"])
