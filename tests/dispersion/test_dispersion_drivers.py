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


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_precision_of_the_pairs_of_d3(program, precision):
    """2,096 atoms, which need no list: beside a model in fp64 the terms of D3's pairs are in fp64, else in fp32."""
    at = (bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 66))[:2096]
    at.rattle(0.05, seed=4)
    config = Dispersion(method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    with_d3, without = (load(program, device="cuda", dispersion=d, precision=precision) for d in (config, None))
    added = with_d3.compute(at)["forces"] - without.compute(at)["forces"]
    options = with_d3._dispersion_state._context_options
    assert options == ({} if precision == "fp64" else {"single_pairs": True})
    context = config.create_context(at.numbers, device=0, **options)
    reference = context.evaluate(at.positions, np.array(at.cell), [True] * 3, True, False, False)["forces"]
    np.testing.assert_allclose(added, reference, rtol=0, atol=1e-10 if precision == "fp64" else 1e-4)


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


def count_device_copies(monkeypatch, counting=lambda: True):
    """Two lists that collect the shapes of the tensors the dispersion copies from the device: those the host waits
    for at once, and the cells it waits for after the engine's kernels are queued."""
    import torch
    import turbomace.dispersion as dispersion

    at_once, ahead = [], []
    host, read_ahead = dispersion._host, dispersion._DispersionState.read_ahead

    def counted_host(value):
        if counting() and isinstance(value, torch.Tensor) and value.is_cuda:
            at_once.append(tuple(value.shape))
        return host(value)

    def counted_ahead(self, version, n_atoms, n_systems, cells, pbc):
        wait = read_ahead(self, version, n_atoms, n_systems, cells, pbc)
        if counting() and wait is not None:
            ahead.append(tuple(cells.shape))
        return wait

    monkeypatch.setattr(dispersion, "_host", counted_host)
    monkeypatch.setattr(dispersion._DispersionState, "read_ahead", counted_ahead)
    return at_once, ahead


@pytest.mark.parametrize("relax_cell", [False, True])
def test_relax_hands_dispersion_a_fixed_cell_once_per_list(program, relax_cell, monkeypatch):
    """A fixed-cell relaxation hands the dispersion host copies of the cells taken once per neighbour list (a
    refill starts a new list) instead of copying them from the device at every force call; a cell filter still copies
    them per call. The relaxation is the one with the per-call copies, bit for bit (D3 without ATM)."""
    from turbomace import _evaluation
    from turbomace.relax import ExpCell, NoCell, Relaxation, driver

    tm, _ = models(program, "d3")
    # The unrattled diamond has no forces: without a cell filter it converges at once and a queued structure joins the
    # two still running (a partial refill, same number of systems), so a stale host cell would go unnoticed by shape.
    perfect = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    batch = [perfect] + (structures("d3")[:3] if relax_cell else structures("d3"))  # ExpCell refuses the molecule
    run = lambda: Relaxation(tm, cell=ExpCell() if relax_cell else NoCell(), max_atoms=140).run(  # noqa: E731
        batch, fmax=1e-3, steps=25)
    partial_refills, evaluating = [], []
    merge, evaluate = driver._merge, _evaluation.BatchedEvaluator.evaluate

    def counted(self, *args, **kwargs):  # the relaxation's force calls (not the one-atom probe of a new element group)
        evaluating.append(1)
        try:
            return evaluate(self, *args, **kwargs)
        finally:
            evaluating.pop()

    monkeypatch.setattr(_evaluation.BatchedEvaluator, "evaluate", counted)
    device_copies, ahead = count_device_copies(monkeypatch, lambda: evaluating)
    monkeypatch.setattr(driver, "_merge", lambda old, keep, new, *a, **k: (
        partial_refills.append(1) if old is not None and keep and new is not None else None,
        merge(old, keep, new, *a, **k))[1])
    results = run()
    assert all(not r.failed for r in results)
    assert relax_cell or (results[0].converged and results[0].steps == 0 and partial_refills)
    cells = sum(1 for shape in device_copies if len(shape) == 3 and shape[1:] == (3, 3))
    if relax_cell:
        assert cells + len(ahead) >= 25 and ahead
    else:
        assert cells == len(ahead) == 0
    monkeypatch.setattr(_evaluation.BatchedEvaluator, "host_geometry",
                        lambda self, batch, cell, graph: (batch.pbc, None))  # the per-call copies of before
    before = run()
    for r, b in zip(results, before):
        assert r.steps == b.steps
        assert np.array_equal(r.atoms.positions, b.atoms.positions)
        assert np.array_equal(np.asarray(r.atoms.cell), np.asarray(b.atoms.cell))
        assert r.energy == b.energy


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
def test_md_with_one_evaluator_matches_a_context_per_structure(program, ensemble, monkeypatch):
    """D3 of a batch as one set of kernels (the default) against a neighbour-list context per structure."""
    from turbomace.md import MD, NPT, NVT, Bussi, CRescale, Langevin

    ens = NVT(Langevin(friction=0.01)) if ensemble == "nvt" else NPT(Bussi(), CRescale(pressure=0.0))
    batch = structures("d3")[:3]
    results = []
    for images in ("1", "0"):
        monkeypatch.setenv("TM_D3_IMAGES", images)
        tm, _ = models(program, "d3")
        results.append(MD(tm, ensemble=ens, timestep=0.5, seed=3).run(batch, temperature=300, steps=20))
        assert (tm._dispersion_state.batch is not None) == (images == "1")
        assert len(tm.dispersion_stats) == (1 if images == "1" else 3)
    for new, old in zip(*results):
        assert not new.failed and new.steps == 20
        np.testing.assert_allclose(new.energy, old.energy, rtol=0, atol=1e-8)
        np.testing.assert_allclose(new.atoms.positions, old.atoms.positions, rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.asarray(new.atoms.cell), np.asarray(old.atoms.cell), rtol=0, atol=1e-8)


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_committee_evaluates_a_shared_correction_once(program, kind, precision, monkeypatch):
    """Calls, MD and a relaxation of two members with the same correction against members that each evaluate it."""
    from support.helpers import make_model
    from turbomace import Committee, committee
    from turbomace.dispersion import _DispersionState
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, Relaxation

    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    members = [load(p, device="cuda", dispersion=config, precision=precision)
               for p in (program, export_model(make_model(seed=1, zs=ZS, r_max=3.7)))]
    batch, model, runs, used = structures(kind)[:3], Committee(members), [], []
    prepare = _DispersionState.prepare
    monkeypatch.setattr(_DispersionState, "prepare", lambda self, *args: (used.append(self), prepare(self, *args))[1])
    for shared in (True, False):
        if not shared:
            monkeypatch.setattr(committee, "_same_correction", lambda models: False)
        del used[:]
        calls = [model.compute(x, node_energy=True) for x in (batch, batch[1])]
        assert {id(state) for state in used} == {id(m._dispersion_state) for m in members[:1 if shared else 2]}
        # one relaxation changes the cell, which then lies on the GPU
        drivers = (MD(model, ensemble=NVE(), timestep=0.5, log_interval=8, seed=3), dict(temperature=300, steps=32)), (
            Relaxation(model, optimizer=FIRE()), dict(fmax=1e-9, steps=8))
        runs.append((calls, [driver.run(batch, **options) for driver, options in drivers]))
    tol = 1e-9 if precision == "fp64" else 1e-4
    for one, two in zip(*(calls for calls, _ in runs)):
        for key in two:
            np.testing.assert_allclose(one[key], two[key], rtol=0, atol=1e-10 if precision == "fp64" else 2e-4, err_msg=key)
    for one, two in zip(*(results for _, results in runs)):
        for a, b, start in zip(one, two, batch):
            assert np.abs(a.atoms.positions - start.positions).max() > 1e-3
            np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, rtol=0, atol=tol)
            np.testing.assert_allclose(a.atoms.cell.array, b.atoms.cell.array, rtol=0, atol=tol)


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_md_with_the_correction_every_few_steps_takes_one_engine(program, kind, precision, monkeypatch):
    """``fast_model`` as the program of the model itself, in captured and in eager steps, against a second engine."""
    from turbomace.md import MD, NVE
    from turbomace.md._multistep import CorrectionSplit

    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    model, fast = (load(program, device="cuda", dispersion=d, precision=precision) for d in (config, None))
    batch, results = structures(kind)[:3], []
    for graph, other in (("1", program), ("0", program), ("1", fast)):
        monkeypatch.setenv("TM_MD_GRAPH", graph)
        md = MD(model, fast_model=other, full_every=4, ensemble=NVE(), timestep=0.5, log_interval=8, log_stress=True, seed=3)
        runs, stats = md.run(batch, temperature=300, steps=64, return_stats=True)
        assert isinstance(md.__dict__["_split_model"], CorrectionSplit) == (other is program)
        assert (stats.graph_steps > 0) == (graph == "1") and stats.full_evaluations >= 17
        results.append(runs)
    tol = 1e-9 if precision == "fp64" else 1e-4
    for other in results[:2]:
        for new, old, start in zip(other, results[2], batch):
            assert not new.failed and np.abs(old.atoms.positions - start.positions).max() > 0.01
            np.testing.assert_allclose(new.atoms.positions, old.atoms.positions, rtol=0, atol=tol)
            for name in new.log.dtype.names:
                np.testing.assert_allclose(new.log[name], old.log[name], rtol=1e3 * tol, atol=1e2 * tol, err_msg=name)
    last = results[0][1].atoms
    assert abs(results[0][1].energy - model.compute(last)["energy"]) < (1e-9 if precision == "fp64" else 1e-3)


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_md_hands_dispersion_host_cells_and_pbc(program, ensemble, monkeypatch):
    """MD reads the periodic flags, and a fixed cell, from host copies taken once per neighbour list instead
    of copying them from the device at every step (one host sync each); a moving cell is still copied per call, and
    the engine's kernels are queued before the host waits for it.
    The trajectory is the one with the per-call copies, bit for bit (D3 without ATM is reproducible on CUDA)."""
    from turbomace.md import MD, NPT, NVT, Bussi, CRescale, Langevin

    tm, _ = models(program, "d3")
    ens = NVT(Langevin(friction=0.01)) if ensemble == "nvt" else NPT(Bussi(), CRescale(pressure=0.0))
    batch = structures("d3")[:2]
    run = lambda: MD(tm, ensemble=ens, timestep=0.5, seed=3).run(batch, temperature=300, steps=40)  # noqa: E731
    device_copies, ahead = count_device_copies(monkeypatch)
    results = run()
    assert all(not r.failed and r.steps == 40 for r in results)
    cells = device_copies.count((2, 3, 3))
    assert device_copies.count((2, 3)) == 0  # the flags (species and system indices are copied at rebuilds)
    if ensemble == "nvt":
        assert cells == len(ahead) == 0
    else:  # the cell moves: one copy of the cells per call
        assert cells + len(ahead) >= 40 and ahead

    from turbomace import _evaluation

    monkeypatch.setattr(_evaluation.BatchedEvaluator, "host_geometry",
                        lambda self, batch, cell, graph: (batch.pbc, None))  # the per-call copies of before
    before = run()
    for r, b in zip(results, before):
        assert np.array_equal(r.atoms.positions, b.atoms.positions)
        assert np.array_equal(r.atoms.get_velocities(), b.atoms.get_velocities())
        assert np.array_equal(np.asarray(r.atoms.cell), np.asarray(b.atoms.cell))


@pytest.mark.parametrize("form", ["d4", "d3"])
def test_molecules_of_a_batch_in_one_context_match_a_context_each(program, form, monkeypatch):
    """Energies, forces and MD of molecules with D4 or the three-body term, all in one context (the default) or not."""
    from turbomace.md import MD, NVT, Langevin

    batch = []
    for at in structures("d4" if form == "d4" else "d3")[:3]:
        at = at.copy()
        at.pbc, at.cell = False, None
        batch.append(at)
    dispersion = Dispersion(model=form, method="pbe", atm=True)
    results = []
    for images in ("1", "0"):
        monkeypatch.setenv("TM_D3_IMAGES", images)
        tm = load(program, device="cuda", dispersion=dispersion)
        single = tm.compute(batch, stress=False, node_energy=True)
        assert (tm._dispersion_state.batch is not None) == (images == "1")
        assert len(tm.dispersion_stats) == (1 if images == "1" else 3)
        results.append((single, MD(tm, ensemble=NVT(Langevin(friction=0.01)), timestep=0.5, seed=3).run(
            batch, temperature=300, steps=20)))
    for key in ("energy", "forces", "node_energy"):
        np.testing.assert_allclose(results[0][0][key], results[1][0][key], rtol=0, atol=1e-10)
    for new, old in zip(results[0][1], results[1][1]):
        assert not new.failed and new.steps == 20
        np.testing.assert_allclose(new.energy, old.energy, rtol=0, atol=1e-8)
        np.testing.assert_allclose(new.atoms.positions, old.atoms.positions, rtol=0, atol=1e-8)
