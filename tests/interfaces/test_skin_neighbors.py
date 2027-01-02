"""Verlet-skin neighbour list reuse for ase.Atoms (SkinGraphBuilder) and the ASE calculator."""

import sys

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import turbomace
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import SkinGraphBuilder, _single_nl

CUT, SKIN = 3.0, 0.5


def species_of(numbers):
    return np.zeros(len(numbers), dtype=np.int32)


def cu(rattle=0.05, seed=0):
    at = bulk("Cu", cubic=True) * (2, 2, 2)
    at.rattle(rattle, seed=seed)
    return at


def strained(at, F):
    new = at.copy()
    new.set_cell(at.cell.array @ F, scale_atoms=True)
    return new


def pair_set(i, j, S):
    return set(map(tuple, np.column_stack([i, j, np.rint(S).astype(int)]).tolist()))


def pairs_within(builder, atoms):
    """Pairs of the (possibly reused) list that are inside the cutoff for the current geometry."""
    g, cells, _ = builder(atoms)
    ref = builder._ref
    vec = g.positions[g.receiver] - g.positions[g.sender] + g.shifts
    inside = np.linalg.norm(vec, axis=1) < CUT
    return pair_set(ref["i"][inside], ref["j"][inside], ref["S"][inside])


def fresh_pairs(atoms):
    i, j, S = _single_nl(atoms, CUT)
    return pair_set(i, j, S)


def test_reuse_and_rebuild_rules():
    b = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    at = cu()
    g0, _, _ = b(at)
    assert b.n_builds == 1 and g0.version > 0
    assert b(at)[0].version == g0.version and b.n_builds == 1  # unchanged: reused
    moved = at.copy()
    moved.positions[0] += [0.2, 0.0, 0.0]  # 2 * 0.2 < 0.5
    assert b(moved)[0].version == g0.version
    moved.positions[0] += [0.1, 0.0, 0.0]  # only one atom moved 0.3: two distinct residuals still fit
    assert b(moved)[0].version == g0.version
    moved.positions[0] += [0.3, 0.0, 0.0]  # relative motion of 0.6 exceeds the skin
    assert b(moved)[0].version != g0.version and b.n_builds == 2
    v = b.version
    assert b(strained(moved, np.diag([1.001] * 3)))[0].version == v  # tiny strain: reused
    assert b(strained(moved, np.diag([1.2] * 3)))[0].version == v  # uniform expansion keeps omitted pairs outside the cutoff
    n = b.n_builds
    other = at.copy()
    other.numbers[0] = 29
    other.numbers[1] = 30  # numbers change
    b(other)
    assert b.n_builds == n + 1
    p = other.copy()
    p.pbc = [True, True, False]
    b(p)
    assert b.n_builds == n + 2


def test_zero_skin_rebuilds_every_call():
    b = SkinGraphBuilder(CUT, species_of, skin=0.0)
    at = cu()
    assert b(at)[0].version == -1 and b(at)[0].version == -1 and b.n_builds == 2


def test_non_periodic_ignores_the_cell():
    b = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    mol = Atoms("H4", positions=np.random.default_rng(0).normal(size=(4, 3)) * 1.2, pbc=False)
    mol.cell = np.eye(3) * 20
    v = b(mol)[0].version
    mol.cell = np.eye(3) * 55  # irrelevant without periodic directions
    mol.positions[0] += 0.1
    assert b(mol)[0].version == v and b.n_builds == 1


def test_invalid_skin_rejected():
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="skin"):
            SkinGraphBuilder(CUT, species_of, skin=bad)


@pytest.mark.parametrize("seed", range(8))
def test_no_pair_is_ever_missed_under_random_motion_and_strain(seed):
    """After every step the reused list holds exactly the pairs a fresh list finds within the cutoff."""
    rng = np.random.default_rng(seed)
    at = bulk("Cu", cubic=True) * (2, 2, 2)
    at.rattle(0.1, seed=seed)
    b = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    reused = 0
    for _ in range(40):
        F = np.eye(3) + rng.normal(scale=0.004, size=(3, 3))  # random strain incl. shear and rotation
        at = strained(at, F)
        at.positions += rng.normal(scale=0.05, size=at.positions.shape)
        before = b.n_builds
        got = pairs_within(b, at)
        reused += b.n_builds == before
        assert got == fresh_pairs(at)
    assert reused >= 4  # the test really exercises reuse


def test_image_pair_pulled_into_the_cutoff_by_cell_shrinkage_alone_forces_a_rebuild():
    """A periodic-image pair outside the list enters the cutoff although no atom moves.

    The atoms keep their Cartesian positions while the cell shrinks; the image distance
    ``L - 3.55`` drops from 3.55 (outside the list) below the cutoff at ``L = 6.55``. Only the
    strain term can detect this: a rule based on atomic displacements alone would keep the stale list.
    """
    L0 = 7.1
    at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [3.55, 0.0, 0.0]], cell=np.eye(3) * L0, pbc=True)
    b = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    assert pairs_within(b, at) == fresh_pairs(at)
    rebuilt_at = None
    for k in range(1, 60):
        delta = 0.02 * k
        cur = at.copy()
        cur.set_cell(np.eye(3) * (L0 - delta), scale_atoms=False)  # positions stay where they are
        before = b.n_builds
        assert pairs_within(b, cur) == fresh_pairs(cur), f"shrinkage {delta:.2f}"
        if b.n_builds > before and rebuilt_at is None:
            rebuilt_at = delta
        if delta > 0.9:
            break
    # the image pair enters the cutoff at delta = L0 - 3.55 - CUT = 0.55: the rule fires earlier
    assert rebuilt_at is not None and rebuilt_at < 0.55


# ------------------------------------------------------------------ calculator
@pytest.fixture(scope="module")
def model():
    return load(export_model(make_model()))


def periodic_atoms():
    return sample_structures()[0]


def test_stress_comes_from_the_same_engine_call_as_the_forces(model):
    calls = []
    original = model.compute_graph
    model.compute_graph = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    try:
        at = periodic_atoms()
        at.calc = TurboMACECalculator(model)
        at.get_forces()
        at.get_stress()
        at.get_potential_energy()
        assert len(calls) == 1
    finally:
        model.compute_graph = original


def test_skin_reuse_matches_fresh_lists_along_a_trajectory_with_cell_changes(model):
    rng = np.random.default_rng(3)
    at = periodic_atoms()
    calc = TurboMACECalculator(model, skin=0.5)
    ref = TurboMACECalculator(model, skin=0.0)
    steps = 25
    for _ in range(steps):
        at = strained(at, np.eye(3) + rng.normal(scale=0.002, size=(3, 3)))
        at.positions += rng.normal(scale=0.02, size=at.positions.shape)
        at.calc = calc  # copy() drops the calculator; the same object (and its list) is reused
        e, f, s = at.get_potential_energy(), at.get_forces(), at.get_stress()
        other = at.copy()
        other.calc = ref
        np.testing.assert_allclose(e, other.get_potential_energy(), atol=1e-9)
        np.testing.assert_allclose(f, other.get_forces(), atol=1e-9)
        np.testing.assert_allclose(s, other.get_stress(), atol=1e-10)
    assert calc.neighbors.n_builds < steps  # the list was reused
    assert ref.neighbors.n_builds == steps


def _close(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-12, atol=1e-12, err_msg=k)


def test_compute_skin_reuses_the_list_and_matches_fresh_lists(model):
    """compute(atoms, skin=...): one list kept by the model, reused while the skin rule holds, rebuilt when
    an atom moves beyond it, the cell strains, the numbers or the periodic flags change; results agree with fresh
    lists to rounding throughout, including a two-atom cell with many images."""
    rng = np.random.default_rng(7)
    tiny = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]],
                 cell=[[2.6, 0.1, 0.0], [0.3, 2.4, 0.1], [0.0, 0.2, 2.7]], pbc=True)
    for at in (periodic_atoms(), tiny):
        model._skin_nl = None
        kw = dict(forces=True, stress=True, node_energy=True)
        _close(model.compute(at, skin=0.5, **kw), model.compute(at, **kw))
        nl = model._skin_nl
        assert nl.n_builds == 1
        for _ in range(5):  # small moves: reused
            cur = at.copy()
            cur.positions += rng.normal(scale=0.01, size=cur.positions.shape)
            _close(model.compute(cur, skin=0.5, **kw), model.compute(cur, **kw))
        assert nl.n_builds == 1 and model._skin_nl is nl
        cases = [at.copy(), strained(at, np.diag([0.76] * 3)), at.copy(), at.copy()]
        cases[0].positions[0] += [0.65, 0.0, 0.0]  # exceeds the skin even for a two-atom list
        cases[2].numbers[0] = 6 if at.numbers[0] != 6 else 8
        cases[3].pbc = [True, True, False]
        for k, cur in enumerate(cases):
            _close(model.compute(cur, skin=0.5, **kw), model.compute(cur, **kw))
            assert nl.n_builds == 2 + k
    assert model.compute([tiny], skin=0.5)["energy"].shape == (1,)  # a list of one


def test_repeated_calls_on_one_list_give_the_bits_of_the_ordinary_way(model):
    """From the third call on a list, a CPU model takes the forces and the stress in one call into the engine, as long
    as the cell, the numbers and the periodic directions are those of the list and no atom has moved by half the skin.
    Same bits, types and keys as through the graph's arrays; anything else takes the ordinary way, which decides about
    the list as before. Also without periodic directions, with a cell of volume zero and through the ASE calculator."""
    if model.is_cuda or model.is_metal:
        pytest.skip("CPU models only")
    rng = np.random.default_rng(3)
    slab = periodic_atoms()
    slab.pbc = [True, True, False]
    slab.cell[2] = 0.0
    short, usual = load(model.program), load(model.program)
    usual._keep_list = lambda *args: None
    taken, inner = [], short._compute_kept
    short._compute_kept = lambda *args: taken.append(inner(*args)) or taken[-1]

    def same(at, **kw):
        a, b = short.compute(at, skin=0.5, **kw), usual.compute(at, skin=0.5, **kw)
        assert list(a) == list(b)
        for k in a:
            assert type(a[k]) is type(b[k]) and np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k
        assert short._skin_nl.n_builds == usual._skin_nl.n_builds

    for at in (periodic_atoms(), sample_structures()[2], slab):
        cur = at.copy()
        same(cur)
        same(cur)
        assert short._skin_nl._kept is not None and not taken
        for k in range(4):
            cur.positions = at.positions + rng.normal(scale=0.02, size=cur.positions.shape)
            same(cur, stress=k % 2 == 0)
        assert len(taken) == 4 and None not in taken
        same([cur])
        same(cur, node_energy=True)
        same(cur, forces=False)
        assert len(taken) == 4
        changed = [cur.copy() for _ in range(4)]
        changed[0].positions[0, 0] += 0.26  # past half the skin, where twice the relative motion may still fit
        changed[1].set_cell(cur.cell.array * 1.001, scale_atoms=True)
        changed[2].numbers[0] = 6 if cur.numbers[0] != 6 else 8
        changed[3].pbc = ~cur.pbc if cur.cell.rank == 3 else [True, False, False]
        for other in changed:
            same(other)
            same(cur)
        same(cur[:-1])
        taken.clear()
    for m in (short, usual):
        m._skin_nl = None

    a, b = (TurboMACECalculator(m, skin=0.5) for m in (short, usual))
    at = periodic_atoms()
    for _ in range(5):
        at.positions += rng.normal(scale=0.01, size=at.positions.shape)
        for c in (a, b):
            c.calculate(at, ["forces"])
        assert a.results.keys() == b.results.keys()
        for k in a.results:
            assert np.asarray(a.results[k]).tobytes() == np.asarray(b.results[k]).tobytes(), k
    assert len(taken) == 3 and None not in taken


def test_compute_skin_zero_is_the_fresh_path_and_bad_skins_raise(model):
    at = periodic_atoms()
    a, b = model.compute(at), model.compute(at, skin=0.0)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    for bad in (-0.1, float("nan"), "auto", True):
        with pytest.raises(ValueError, match="skin"):
            model.compute(at, skin=bad)
    with pytest.raises(ValueError, match="one structure"):
        model.compute([at, at], skin=0.5)


def test_compute_skin_on_the_cpu_needs_no_torch(model, monkeypatch):
    """PyTorch is an optional dependency: a CPU model's skin list must not import it."""
    if model.is_cuda or model.is_metal:
        pytest.skip("CPU models only")
    at = periodic_atoms()
    ref = model.compute(at)
    monkeypatch.setitem(sys.modules, "torch", None)  # "import torch" raises
    monkeypatch.delitem(sys.modules, "turbomace._driver_graph", raising=False)
    monkeypatch.delattr(turbomace, "_driver_graph", raising=False)
    _close(model.compute(at, skin=0.5), ref)


def test_non_periodic_structures_still_work(model):
    mol = sample_structures()[2]
    mol.calc = TurboMACECalculator(model)
    assert mol.get_forces().shape == (len(mol), 3)


def test_auto_skin_follows_size_and_device():
    """``skin="auto"``: 1.0 for calls of under 1024 atoms on CUDA, 0.5 otherwise; a number is itself."""
    from turbomace.neighbors import AUTO_SKIN_ATOMS, call_atoms, check_skin, resolve_skin

    assert AUTO_SKIN_ATOMS == 1024
    assert resolve_skin("auto", 64, True) == 1.0 and resolve_skin("auto", 1023, True) == 1.0
    assert resolve_skin("auto", 1024, True) == 0.5 and resolve_skin("auto", 64, False) == 0.5
    assert resolve_skin(0.3, 64, True) == 0.3 and resolve_skin(0, 5000, True) == 0.0
    assert check_skin("auto") == "auto" and check_skin(0.25) == 0.25
    # the atoms of one engine call: every structure, the largest max_systems of them, or the budget
    assert call_atoms([500, 700, 500], 10**6) == 1700 and call_atoms([500, 700, 500], 10**6, 1) == 700
    assert call_atoms([500, 700], 600) == 600
    for bad in ("big", -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="skin"):
            check_skin(bad)


def test_skin_record_copies_a_device_list_to_the_host_on_first_read():
    """A GPU search's list stays in the record as device arrays; the host i, j, S (int64, int64, float64, as
    _single_nl returns them) are made from them when first read (#762)."""
    import torch

    from turbomace.neighbors import _SkinRecord

    snd = torch.tensor([0, 1, 1], dtype=torch.int32)
    rcv = torch.tensor([1, 0, 2], dtype=torch.int32)
    img = torch.tensor([[0, 0, 0], [0, -1, 0], [1, 0, 0]], dtype=torch.int32)
    ref = _SkinRecord(n=3, dev=(snd, rcv, img))
    assert "i" not in ref and ref.get("S") is None
    assert ref["S"].dtype == np.float64 and ref["S"].shape == (3, 3)
    assert ref["i"].dtype == ref["j"].dtype == np.int64
    np.testing.assert_array_equal(ref["i"], [0, 1, 1])
    np.testing.assert_array_equal(ref["j"], [1, 0, 2])
    np.testing.assert_array_equal(ref["S"], img.numpy())
    with pytest.raises(KeyError):
        ref["version"]
    with pytest.raises(KeyError):
        _SkinRecord(n=3)["i"]


def test_auto_skin_in_the_builder_and_the_drivers():
    from support.relax_helpers import LJModel, thermal_argon
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    small, large = cu(), bulk("Cu", cubic=True) * (7, 7, 6)  # 32 and 1176 atoms
    host = SkinGraphBuilder(CUT, species_of, skin="auto")
    host(small)
    assert host.skin == 0.5  # not a CUDA model
    gpu = SkinGraphBuilder(CUT, species_of, skin="auto", cuda=True)
    gpu(small)
    assert gpu.skin == 1.0 and gpu.n_builds == 1
    moved = small.copy()
    moved.positions += 0.2  # 0.35 A: inside the 1.0 A skin, outside a 0.5 A one
    gpu(moved)
    assert gpu.n_builds == 1
    gpu(large)
    assert gpu.skin == 0.5 and gpu.n_builds == 2
    gpu(small)  # back to the small structure: its skin again, and a list for it
    assert gpu.skin == 1.0 and gpu.n_builds == 3
    with pytest.raises(ValueError, match="skin"):
        SkinGraphBuilder(CUT, species_of, skin="wide")
    # the drivers: the CPU stand-in keeps 0.5, a number is taken as given, and the statistics report it
    argon = [thermal_argon((2, 2, 2), temperature=40, seed=0)]
    _, stats = MD._run_with_options(argon, LJModel(), steps=3, return_stats=True)
    assert stats.skin == 0.5
    _, stats = MD._run_with_options(argon, LJModel(), steps=3, skin=0.3, return_stats=True)
    assert stats.skin == 0.3
    _, stats = Relaxation._run_with_options(argon, LJModel(), steps=3, return_stats=True)
    assert stats.skin == 0.5
    for driver in (MD, Relaxation):
        with pytest.raises(ValueError, match="skin"):
            driver._run_with_options(argon, LJModel(), steps=3, skin="wide")


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("cuda, repeat", [(False, (8, 4, 4)), (True, (4, 2, 2))])
def test_large_motion_check(periodic, cuda, repeat):
    """The sufficient test must fall back near the exact boundary."""
    from turbomace import _core

    at = bulk("Cu", cubic=True, a=4.0) * repeat
    at.pbc = periodic
    b = SkinGraphBuilder(CUT, species_of, skin=SKIN, cuda=cuda)
    b(at)
    ref = at.positions.copy()
    for x, expected in ((0.0, True), (0.124, True), (0.125, True), (0.24, True),
                        (np.nextafter(.25, 0.), True), (.25, periodic), (.26, periodic),
                        (.49, periodic), (.51, False),
                        (np.nan, False), (np.inf, False)):
        at.positions[0, 0] = x
        assert _core._skin_small_motion(at.positions, ref, SKIN) == (x < SKIN / 4)
        assert b.reusable(at) is expected
    at.positions[:] = ref
    at.positions[-1] += [.124] * 3
    assert b.reusable(at)
    at.positions[-1] += [.025] * 3
    assert b.reusable(at) is periodic
    at.positions[:] = ref
    at.arrays["positions"] = np.asfortranarray(ref)
    assert b.reusable(at)
    at.positions[0] = [.20, .20, .20]
    assert b.reusable(at) is periodic
    if periodic:
        at.positions[:] = ref
        assert b.reusable(strained(at, np.eye(3) * 1.001))
        assert b.reusable(strained(at, np.eye(3) * 1.2))
        assert not b.reusable(strained(at, np.eye(3) * 0.8))


def test_fixed_motion_uses_all_coordinates_and_a_strict_bound():
    from turbomace import _core

    ref = np.zeros((512, 3))
    x = ref.copy()
    x[-1, 0] = .199
    assert not _core._skin_small_motion(x, ref, .4)
    assert _core._skin_fixed_motion(x, ref, .4)
    for bad in ([.2, 0., 0.], [.16, .12, 0.], [.15, .14, 0.],
                [0., 0., np.nan], [np.inf, 0., 0.]):
        x[-1] = bad
        assert not _core._skin_fixed_motion(x, ref, .4)
    assert not _core._skin_fixed_motion(ref[:-1], ref, .4)
    assert not _core._skin_fixed_motion(ref, ref, 0.)
    rng = np.random.default_rng(26)
    for _ in range(64):
        x = rng.normal(0., .04, ref.shape)
        limit = 2. * np.linalg.norm(x - ref, axis=1).max()
        assert not _core._skin_fixed_motion(x, ref, limit)
        assert _core._skin_fixed_motion(x, ref, limit * 1.001)


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True)])
def test_rigid_motion_keeps_image_pairs(pbc):
    atoms = cu()
    atoms.pbc = pbc
    builder = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    builder(atoms)
    atoms.rotate(57, "z", rotate_cell=True)
    atoms.translate([12, -9, 4])
    assert pairs_within(builder, atoms) == fresh_pairs(atoms)
    assert builder.n_builds == 1


def test_wrap_and_extreme_offset_do_not_allow_unsafe_reuse():
    atoms = cu()
    builder = SkinGraphBuilder(CUT, species_of, skin=SKIN)
    builder(atoms)
    wrapped = atoms.copy()
    wrapped.positions[0] += atoms.cell[0]
    assert not builder.reusable(wrapped)
    assert pairs_within(builder, wrapped) == fresh_pairs(wrapped)
    distant = wrapped.copy()
    distant.translate([1e15, 0, 0])
    assert not builder.reusable(distant)
    compressed = wrapped.copy()
    compressed.set_cell(wrapped.cell.array @ np.diag([1e-10, 1, 1]), scale_atoms=True)
    assert not builder.reusable(compressed)


def test_owned_skin_releases_engine(model):
    """Dropping a model releases its cached builder without a cyclic collection."""
    import gc
    import weakref

    atoms = periodic_atoms()
    active = gc.isenabled()
    gc.disable()
    try:
        m = load(model.program)
        m.compute(atoms, skin=.32)
        owner = weakref.ref(m)
        assert m._skin_nl is not None
        del m
        assert owner() is None
    finally:
        if active:
            gc.enable()
