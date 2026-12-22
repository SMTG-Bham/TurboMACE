"""CPU checks for the host-side decisions used by the CUDA compute paths."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk

from turbomace import _auto_skin, _crystal, _local_updates
from turbomace._repeated import _MP, _WAIT, Repeated, prepare_strain
from turbomace.neighbors import build_graph


class PairModel:
    """Evaluate a quadratic pair sum on host arrays to check graph construction and lifting."""

    r_max = 6.
    dispersion = _hx_id = _head_id = None
    takes_system_inputs = False
    program = SimpleNamespace(ops=[SimpleNamespace(op=op) for op in _MP.split()])

    def __init__(self):
        self.engine = SimpleNamespace(_repeated_allowed=True)
        self.uploads = 0

    @staticmethod
    def species_of(numbers):
        return np.asarray(numbers, dtype=np.int32)

    def device_graph(self, graph, *, repeated):
        assert not repeated
        self.uploads += 1
        return graph

    def compute_graph(self, g, **kwargs):
        x = g.positions
        d = x[g.receiver] - x[g.sender] + g.shifts
        d2 = np.einsum("ij,ij->i", d, d)
        inside = d2 < self.r_max ** 2
        forces = np.zeros_like(x)
        np.add.at(forces, g.sender[inside], d[inside])
        np.add.at(forces, g.receiver[inside], -d[inside])
        site = np.bincount(g.receiver[inside], weights=.5 * d2[inside], minlength=len(x))
        return dict(energy=np.array([site.sum()]), forces=forces, node_energy=site,
                    dE_dstrain=(d[inside].T @ d[inside])[None])

    @staticmethod
    def _finish(out, *args):
        return out

    def full(self, atoms):
        graph, *_ = build_graph([atoms], self.r_max, self.species_of)
        return self.compute_graph(graph)


def check_fields(actual, reference):
    for key in reference:
        np.testing.assert_allclose(actual[key], reference[key], rtol=2e-12, atol=2e-8)


def test_cached_basis_tracks_geometry_and_rejects_single_defect():
    model = PairModel()
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    unit.rattle(.01, seed=10)
    original = unit * 8

    def verify(atoms):
        out = _crystal.try_crystal(model, atoms, True, True, True)
        check_fields(out, model.full(atoms))

    verify(original)
    plan = model._crystal_plan
    assert plan is not None
    verify(original.copy())
    moved = unit.copy()
    moved.positions[1, 2] += .006
    verify(moved * 8)
    strained = original.copy()
    strained.set_cell(original.cell.array @ np.diag([1.002, .998, 1.]), scale_atoms=True)
    verify(strained)
    assert model._crystal_plan is plan and model.uploads == 1
    broken = strained.copy()
    broken.positions[-1, 1] += 1.e-8
    assert _crystal.try_crystal(model, broken, True, True, True) is None
    # Padding is measured from the build, even after many small successful moves.
    moved.positions[1, 2] += .19
    assert plan.match(moved * 8, model.r_max) is None
    verify(moved * 8)
    assert model.uploads == 2


def test_strain_scan_uses_original_coordinates_and_shifts():
    model = PairModel()
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    transform = _crystal.prepare_basis_strain(model, atoms, 6.35)
    assert transform is not None
    for scale in (1.01, .99, 1.):
        f = np.diag([1., scale, 1.])
        other = atoms.copy()
        other.set_cell(atoms.cell.array @ f, scale_atoms=True)
        check_fields(transform(f, True, True, True), model.full(other))
    assert model.uploads == 1
    atoms.numbers[-1] = 6
    assert _crystal.prepare_basis_strain(model, atoms, 6.35) is None


@pytest.fixture
def no_device(monkeypatch):
    """Enter ``torch.cuda.device`` blocks without a CUDA device."""
    from contextlib import nullcontext

    import torch

    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(PairModel, "_cuda_index", lambda self: 0, raising=False)


def repeated_graph(n, step=1.0):
    x = np.zeros((n, 3))
    x[:, 0] = step * np.arange(n)
    return SimpleNamespace(positions=x, sender=np.zeros(4, dtype=np.int32), n_systems=1, _repeated=object())


def test_repeated_classifier_waits_for_stable_positions(monkeypatch, no_device):
    """The automatic classifier runs once a graph's positions have repeated for long enough, or on the first call of
    a large graph with a short species motif on a plausible grid; a moved atom or a miss disables it."""
    model, calls = PairModel(), []
    result = {"energy": 1.0}

    def answer(value):
        monkeypatch.setattr(Repeated, "_evaluate", lambda self, *a: calls.append(1) or value)

    answer(result)
    small, graph = Repeated(automatic=True, species=[1] * 600), repeated_graph(600)
    run = lambda state, g: state.evaluate(model, g, True, True, False)  # noqa: E731
    assert not small.early
    for _ in range(7):
        assert run(small, graph) is None
    assert not calls and run(small, graph) is result and small.ready
    assert run(small, graph) is result and len(calls) == 2

    moved = Repeated(automatic=True, species=[1] * 600)
    run(moved, graph)
    graph.positions = graph.positions + 0.1
    assert run(moved, graph) is None and graph._repeated is None and moved.previous is None

    calls.clear()
    species = [1, 2] * 2048
    early = Repeated(automatic=True, species=np.array(species))
    answer(_WAIT)
    assert early.early and run(early, repeated_graph(4096)) is None and calls == [1]  # not a grid: wait
    rattled = Repeated(automatic=True, species=species)
    assert run(rattled, repeated_graph(4096, step=0.3)) is None and rattled.grid_tested and calls == [1]
    answer(None)
    graph, missed = repeated_graph(600), Repeated(automatic=False, species=[1] * 600)
    assert run(missed, graph) is None and graph._repeated is not None  # an explicit request stays enabled


def test_repeated_classifier_input_and_memory_checks(monkeypatch, no_device):
    import torch

    model, graph = PairModel(), repeated_graph(600)
    state = Repeated(automatic=True, species=[1] * 600)
    for x in (graph.positions.astype(np.float32), graph.positions[:, :2], torch.zeros(600, 3), None):
        assert not state._stable(x, 600)
    assert Repeated(automatic=False, species=[1] * 600).evaluate(model, repeated_graph(100), 1, 1, 0) is None

    def full(self, *a):
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(Repeated, "_evaluate", full)
    state.ready = True
    assert state.evaluate(model, graph, True, True, False) is None and graph._repeated is None
    with pytest.raises(torch.cuda.OutOfMemoryError):
        Repeated(automatic=False, species=[1] * 600).evaluate(model, graph, True, True, False)


def test_strain_preparation_checks_and_basis_path():
    model = PairModel()
    model._sm100_repeated = lambda: True
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    for limit in (True, -0.1, 0.2, "0.1"):
        with pytest.raises(ValueError, match="max_strain"):
            prepare_strain(model, atoms, limit)
    with pytest.raises(ValueError, match="512"):
        prepare_strain(model, atoms[:8], 0.02)
    evaluate = prepare_strain(model, atoms, 0.02)
    strain = np.diag([1.0, 1.01, 1.0])
    other = atoms.copy()
    other.set_cell(atoms.cell.array @ strain, scale_atoms=True)
    check_fields(evaluate(strain, node_energy=True), model.full(other))
    for matrix, match in ((np.eye(2), "3 by 3"), (np.eye(3) * np.nan, "nonfinite"), (np.eye(3) * 1.05, "exceeds")):
        with pytest.raises(ValueError, match=match):
            evaluate(matrix)
    model.engine._repeated_allowed = False
    with pytest.raises(ValueError, match="no longer"):
        evaluate(np.eye(3))


def test_local_update_on_small_cell_and_invalid_inputs():
    model = PairModel()
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    for rows in ([], [1, 1], [-1], [8], [1.5]):
        with pytest.raises(ValueError, match="mobile"):
            _local_updates.prepare(model, atoms, rows, .1)
    for limit in (True, 0, np.nan, 6.01):
        with pytest.raises(ValueError, match="max_displacement"):
            _local_updates.prepare(model, atoms, [1], limit)
    ids = np.array([4, 2])
    update = _local_updates.prepare(model, atoms, ids, .1)
    atoms.positions[ids, 0] += [.04, -.06]
    check_fields(update(atoms.positions[ids]), model.full(atoms))
    with pytest.raises(ValueError, match="shape"):
        update(atoms.positions)
    for shift in (np.nan, .2):
        with pytest.raises(ValueError, match="max_displacement"):
            update(atoms.positions[ids] + shift)
    model.engine._repeated_allowed = False
    with pytest.raises(ValueError, match="no longer"):
        update(atoms.positions[ids])


def test_local_dependency_halo_and_frozen_pair_pruning():
    # A line with a gap just beyond the cutoff. The two frozen endpoints
    # cannot close that gap, but a mobile endpoint can.
    from ase import Atoms

    x = np.arange(30) * 4.
    x[12:] += 2.08
    atoms = Atoms("Si30", positions=np.column_stack([x, x * 0., x * 0.]))
    graph, *_ = build_graph([atoms], 6.2, PairModel.species_of)
    for mobile, last in [(10, 11), (11, 15)]:
        sites, ix, edges = _local_updates._region(graph, [mobile], 6., .1)
        assert ix[-1] == last
        assert np.flatnonzero(sites)[-1] == min(last, mobile + 2)
        assert np.isin(graph.sender[edges], ix).all()
        assert np.isin(graph.receiver[edges], ix).all()


def test_padding_policy_does_not_authorise_sampled_motion():
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    model = PairModel()
    assert _auto_skin._build_width(model, atoms, None) is None
    ref = dict(n=len(atoms), pos=atoms.positions.copy(), cell=atoms.cell.array.copy(),
               pbc=atoms.pbc.copy(), numbers=atoms.numbers.copy())
    nl = SimpleNamespace(_ref=ref, skin=.16)
    atoms.positions[1, 0] += .3
    assert _auto_skin._build_width(model, atoms, None) == .04
    assert not _auto_skin._core._skin_fixed_motion(atoms.positions, ref["pos"], nl.skin)
    model._auto_hits = 3
    assert _auto_skin._build_width(model, atoms, nl) == .32
    model._auto_hits = 12
    assert _auto_skin._build_width(model, atoms, nl) == .16
    atoms.positions[0, 0] += 2.
    assert _auto_skin._build_width(model, atoms, nl) is None
    assert _auto_skin._build_width(model, atoms[:-1], nl) is None


def test_padding_backoff_after_unused_lists():
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    model = PairModel()
    nl = _auto_skin.SkinGraphBuilder(model.r_max, model.species_of, skin=.32)
    nl.topology(atoms)
    atoms.positions[1, 0] += .5  # Outside the skin, invisible to the width sample.
    model._auto_hits = 0
    for delay in (0, 1, 2, 4, 8, 16, 32, 32):
        model._auto_nl = nl
        assert _auto_skin._run(model, atoms, False, False) is None
        assert model._auto_nl is None
        # The expiry call itself consumes the first skipped build.
        for _ in range(delay - 1):
            assert _auto_skin._build_width(model, atoms, None) is None
        assert _auto_skin._build_width(model, atoms, None) == .04

    model._auto_nl, model._auto_hits = nl, 1
    atoms.positions[0, 0] += 2.
    assert _auto_skin._run(model, atoms, False, False) is None
    assert model._auto_backoff == 0


def test_padding_retry_clears_backoff(monkeypatch):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    model = PairModel()
    model._auto_skin_supported = (True, False)
    model._auto_skip, model._auto_backoff = 3, 4

    def fail(*args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(_auto_skin, "_run", fail)
    assert _auto_skin.evaluate(model, atoms, False, True) is None
    assert model._auto_skip == model._auto_backoff == 0


def test_a_full_rejection_is_remembered_for_identical_inputs(monkeypatch):
    """A rebuilt repeat within the probe tolerance is tested in full once, and again only after an edit."""
    model = PairModel()
    exact = bulk("Si", "diamond", a=5.431, cubic=True) * 8
    rebuilt = exact.copy()
    rebuilt.set_cell(exact.cell, scale_atoms=True)  # fractional coordinates times the cell: ulps off the repeat
    assert not np.array_equal(rebuilt.positions, exact.positions)
    assert np.abs(rebuilt.positions - exact.positions).max() < 1e-12
    full = []
    original = _crystal._verified_unit
    monkeypatch.setattr(_crystal, "_verified_unit", lambda *a: full.append(1) or original(*a))

    assert _crystal.try_crystal(model, rebuilt, True, True, True) is None
    tests = len(full)
    assert tests and model._crystal_rejected is not None
    assert _crystal.try_crystal(model, rebuilt.copy(), True, True, True) is None
    assert len(full) == tests  # identical inputs: no second full test

    # Any edit clears the match. Restoring the exact repeat is accepted.
    rebuilt.positions[:] = exact.positions
    check_fields(_crystal.try_crystal(model, rebuilt, True, True, True), model.full(rebuilt))
    assert len(full) > tests

    # A new reference clears it too: the stored rejection was against no reference.
    again = exact.copy()
    again.set_cell(exact.cell, scale_atoms=True)
    before = len(full)
    assert _crystal.try_crystal(model, again, True, True, True) is None
    assert len(full) > before


def test_cheap_rejections_are_not_stored():
    """Rattled frames fail before any full test and leave nothing behind."""
    model = PairModel()
    atoms = bulk("Si", "diamond", a=5.431, cubic=True) * 8
    atoms.rattle(.01, seed=3)
    assert _crystal.try_crystal(model, atoms, True, True, True) is None
    assert getattr(model, "_crystal_rejected", None) is None
