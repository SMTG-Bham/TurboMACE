import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace import load


def test_ase_calculator_matches_mace():
    from mace.calculators import MACECalculator

    model = make_model(block="RealAgnosticDensityResidualInteractionBlock",
                       first_block="RealAgnosticDensityInteractionBlock")
    calc = TurboMACECalculator(load(export_model(model), radial="exact"))
    ref = MACECalculator(models=[model], device="cpu", default_dtype="float64")
    for at in sample_structures()[:2]:
        a, b = at.copy(), at.copy()
        a.calc, b.calc = calc, ref
        assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
        assert np.abs(a.get_forces() - b.get_forces()).max() < 1e-9
        assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-10
        np.testing.assert_allclose(a.get_potential_energies(), b.get_potential_energies(),
                                   rtol=0, atol=1e-10)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ase_per_atom_stresses(precision):
    """``"stresses"``: ASE's per-atom stress, Voigt ``(N, 6)``, ``compute``'s per-atom virials over the cell
    volume, summing to ``get_stress()`` (the convention of ASE's Lennard-Jones calculator) and equal to mace-torch's
    ``stresses``; asking for them leaves the other results unchanged; an open structure has none."""
    from ase.calculators.calculator import PropertyNotImplementedError
    from ase.stress import full_3x3_to_voigt_6_stress

    model = make_model()
    tm = load(export_model(model), radial="exact", precision=precision)
    tol = 1e-12 if precision == "fp64" else 1e-5
    at = sample_structures()[0].copy()
    at.calc = TurboMACECalculator(tm)
    assert "stresses" in at.calc.implemented_properties
    s = at.get_stresses()
    assert s.shape == (len(at), 6)
    stress = at.get_stress()
    scale = max(1e-3, float(np.abs(stress).max()))
    np.testing.assert_allclose(s.sum(0), stress, rtol=0, atol=1e-11 * scale)
    ref = tm.compute(at, atom_virial=True)
    np.testing.assert_allclose(s, full_3x3_to_voigt_6_stress(ref["atom_virial"]) / at.get_volume(), rtol=0,
                               atol=tol * scale)
    plain = at.copy()
    plain.calc = TurboMACECalculator(tm)
    np.testing.assert_array_equal(plain.get_forces(), at.get_forces())
    np.testing.assert_array_equal(plain.get_stress(), stress)
    assert plain.get_potential_energy() == at.get_potential_energy()
    if precision == "fp64":
        from mace.calculators import MACECalculator

        import torch  # noqa: F401  (mace-torch's calculator needs it imported)

        theirs = at.copy()
        theirs.calc = MACECalculator(models=[model], device="cpu", default_dtype="float64",
                                     compute_atomic_stresses=True)
        np.testing.assert_allclose(s, theirs.get_stresses(), rtol=0, atol=1e-10 * scale)
    open_ = sample_structures()[2].copy()  # a molecule in a 40 A box: stress over the box volume
    open_.calc = TurboMACECalculator(tm)
    np.testing.assert_allclose(open_.get_stresses().sum(0), open_.get_stress(), rtol=0, atol=1e-14)
    open_.cell = np.zeros((3, 3))  # no cell: no stress
    open_.calc = TurboMACECalculator(tm)
    with pytest.raises(PropertyNotImplementedError):
        open_.get_stresses()


@pytest.fixture(scope="module")
def embedded_tm():
    return load(export_model(make_model(embedding=True)), radial="exact")


@pytest.mark.parametrize("scan", [False, True])
def test_ase_energy_scan_and_late_derivatives(embedded_tm, monkeypatch, scan):
    from copy import copy

    from ase.constraints import Hookean

    a = sample_structures()[0]
    a.info["total_spin"] = np.array([1.])
    a.set_constraint(Hookean(0, 1, k=0.5, rt=0.1))
    a.calc = TurboMACECalculator(embedded_tm, energy_only=scan)
    requests = []
    compute = embedded_tm._compute_built

    def record(atoms, g, cells, pbcs, forces, stress, *args, **kwargs):
        requests.append((forces, stress))
        return compute(atoms, g, cells, pbcs, forces, stress, *args, **kwargs)

    monkeypatch.setattr(embedded_tm, "_compute_built", record)
    energy = a.get_potential_energy()
    assert a.get_potential_energy(force_consistent=True) == energy
    assert requests == [(not scan, not scan)]
    assert ("forces" in a.calc.results) == (not scan)
    assert ("stress" in a.calc.results) == (not scan)
    force = a.get_forces()
    stress = a.get_stress()
    assert requests == [(not scan, not scan)] + [(True, True)] * scan
    other = a.copy()
    other.calc = copy(a.calc)
    other.positions[0, 0] += 0.01
    other.get_potential_energies()
    assert requests[-1] == (not scan, not scan)
    assert ("forces" in other.calc.results) == (not scan)
    assert a.get_potential_energy() == energy
    # Compare against the normal route, including ASE's constraint contribution.
    reference = a.copy()
    reference.calc = TurboMACECalculator(embedded_tm)
    np.testing.assert_allclose(energy, reference.get_potential_energy(), atol=1e-11, rtol=0)
    np.testing.assert_allclose(force, reference.get_forces(), atol=1e-11, rtol=0)
    np.testing.assert_allclose(stress, reference.get_stress(), atol=1e-11, rtol=0)
    a.info["total_spin"][0] = 2.
    changed = a.get_potential_energy()
    assert abs(changed - energy) > 1.e-8
    assert requests[-1] == (not scan, not scan)
    a.calc.calculate(a, ("forces", "energy"))
    assert requests[-1] == (True, True)
    np.testing.assert_allclose(a.get_potential_energy(), changed, atol=1e-11, rtol=0)


def test_ase_energy_only_flag(embedded_tm):
    with pytest.raises(TypeError, match="energy_only"):
        TurboMACECalculator(embedded_tm, energy_only="False")


@pytest.mark.parametrize("feature,initial,updated", [("charge", 1.0, -2.0), ("total_spin", 1.0, 3.0)])
def test_ase_recalculates_changed_features(embedded_tm, feature, initial, updated):
    atoms = sample_structures()[2]
    atoms.info[feature] = initial
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    atoms.info[feature] = updated
    fresh = embedded_tm.compute(atoms)
    assert abs(fresh["energy"] - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(fresh["energy"], abs=1e-12)
    np.testing.assert_allclose(atoms.get_forces(), fresh["forces"], rtol=0, atol=1e-12)


def test_ase_feature_snapshot_survives_inplace_mutation(embedded_tm):
    atoms = sample_structures()[2]
    atoms.info["total_spin"] = np.array([1.0])
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    atoms.info["total_spin"][0] = 3.0
    expected = embedded_tm.compute(atoms)["energy"]
    assert abs(expected - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-12)


def test_ase_reuses_cache_for_unchanged_effective_features(embedded_tm, monkeypatch):
    atoms = sample_structures()[2]
    atoms.info["total_charge"] = 1.0
    atoms.calc = TurboMACECalculator(embedded_tm)
    expected = atoms.get_potential_energy()

    def unexpected_compute(*args, **kwargs):
        raise AssertionError("unchanged model inputs should reuse the ASE result")

    monkeypatch.setattr(embedded_tm, "compute", unexpected_compute)
    atoms.info["label"] = "unrelated metadata"
    atoms.info["charge"] = 4.0  # canonical total_charge takes precedence
    assert atoms.get_potential_energy() == expected


def test_ase_removed_feature_reverts_to_default(embedded_tm):
    atoms = sample_structures()[2]
    atoms.info["total_charge"] = 2.0
    atoms.calc = TurboMACECalculator(embedded_tm)
    before = atoms.get_potential_energy()
    del atoms.info["total_charge"]
    expected = embedded_tm.compute(atoms)["energy"]
    assert abs(expected - before) > 1e-8
    assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-12)


def test_ase_reads_features_once_per_calculation(embedded_tm, monkeypatch):
    """A step that moves the atoms reads the features from ``atoms.info`` twice (the calculation, then the check of
    the cached result), not four times; features changed together with the positions are still used."""
    import turbomace.ase as tase
    import turbomace.embedding as emb

    atoms = sample_structures()[2]
    atoms.info["total_charge"] = 1.0
    atoms.calc = TurboMACECalculator(embedded_tm)
    atoms.get_forces()
    reads = []
    real = emb.features_from_atoms

    def counted(*args):
        reads.append(1)
        return real(*args)

    monkeypatch.setattr(emb, "features_from_atoms", counted)
    monkeypatch.setattr(tase, "features_from_atoms", counted)
    atoms.positions[0, 0] += 0.01
    atoms.info["total_charge"] = -1.0
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    assert len(reads) == 2
    monkeypatch.undo()
    fresh = embedded_tm.compute(atoms)
    assert energy == pytest.approx(fresh["energy"], abs=1e-12)
    np.testing.assert_allclose(forces, fresh["forces"], rtol=0, atol=1e-12)


def test_ase_snapshot_refreshed_in_place_equals_a_copy(monkeypatch):
    """The calculator's copy of the atoms is refreshed in place while the layout is unchanged; it holds what
    ``atoms.copy()`` would, and the results do not depend on it."""
    from ase.constraints import FixAtoms

    tm = load(export_model(make_model()), radial="exact")
    atoms = sample_structures()[0].copy()
    fast, slow = TurboMACECalculator(tm), TurboMACECalculator(tm)
    rng = np.random.default_rng(0)
    base = atoms.positions.copy()
    kept = None
    for step in range(6):
        atoms.positions = base + rng.normal(scale=0.01, size=base.shape)
        if step == 2:
            atoms.set_cell(atoms.cell.array * 1.01, scale_atoms=False)
        if step == 3:
            atoms.info["note"] = "changed"
        if step == 4:
            atoms.set_constraint(FixAtoms([0]))  # constraints are not refreshed: a new copy
        if step == 5:
            atoms.set_constraint()
        if step % 2:  # with and without ASE's reset in between
            fast.reset()
        monkeypatch.setenv("TM_ASE_SNAPSHOT", "1")
        fast.calculate(atoms, ["energy", "forces"])
        monkeypatch.setenv("TM_ASE_SNAPSHOT", "0")
        slow.calculate(atoms, ["energy", "forces"])
        a, b = fast.atoms, slow.atoms
        assert a is not atoms and fast.check_state(atoms) == [] and slow.check_state(atoms) == []
        assert a.arrays.keys() == b.arrays.keys() == atoms.arrays.keys()
        for name in a.arrays:
            np.testing.assert_array_equal(a.arrays[name], atoms.arrays[name], err_msg=name)
            assert not np.shares_memory(a.arrays[name], atoms.arrays[name])
        np.testing.assert_array_equal(a.cell.array, atoms.cell.array)
        np.testing.assert_array_equal(a.pbc, atoms.pbc)
        np.testing.assert_array_equal(a.get_celldisp(), atoms.get_celldisp())
        assert a.info == atoms.info and a.info is not atoms.info
        assert len(a.constraints) == len(b.constraints) == len(atoms.constraints)
        assert fast.results["energy"] == slow.results["energy"]
        np.testing.assert_array_equal(fast.results["forces"], slow.results["forces"])
        if step in (1, 2, 3):
            assert a is kept  # same layout: the earlier copy, refreshed
        if step == 4:
            assert a is not kept
        kept = a
    monkeypatch.setenv("TM_ASE_SNAPSHOT", "1")
    atoms.calc = fast  # and through ASE's own caching, which drops the copy without calling reset
    e0 = atoms.get_potential_energy()
    snap = fast.atoms
    assert fast.check_state(atoms) == []
    atoms.positions[0, 0] += 0.01
    assert fast.check_state(atoms) == ["positions"]
    assert atoms.get_potential_energy() != e0
    assert fast.atoms is snap
    np.testing.assert_array_equal(fast.atoms.positions, atoms.positions)
    theirs = atoms.copy()  # an object the calculator did not make is never written to
    fast.atoms = theirs
    atoms.positions[0, 0] += 0.01
    fast.calculate(atoms, ["energy"])
    assert fast.atoms is not theirs and theirs.positions[0, 0] != atoms.positions[0, 0]


def test_ase_launch_first_order_is_invisible(monkeypatch):
    """TM_ASE_LAUNCH_FIRST (default on; the CUDA fast path copies the atoms while the device runs) and its A/B
    order (the copy first) leave the same copy, results and list builds."""
    tm = load(export_model(make_model()), radial="exact")
    atoms = sample_structures()[0].copy()
    on, off = TurboMACECalculator(tm), TurboMACECalculator(tm)
    rng = np.random.default_rng(1)
    base = atoms.positions.copy()
    for step in range(4):
        atoms.positions = base + rng.normal(scale=0.01, size=base.shape)
        monkeypatch.setenv("TM_ASE_LAUNCH_FIRST", "1")
        on.calculate(atoms, ["energy", "forces", "stress"])
        monkeypatch.setenv("TM_ASE_LAUNCH_FIRST", "0")
        off.calculate(atoms, ["energy", "forces", "stress"])
        assert on.atoms is not atoms and off.atoms is not atoms
        assert on.check_state(atoms) == [] and off.check_state(atoms) == []
        assert on.neighbors.n_builds == off.neighbors.n_builds
        for k in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(on.results[k], off.results[k], err_msg=k)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ase_partial_pbc_singular_cell(precision):
    """The ASE calculator takes a slab or wire whose cell is singular along its open directions (ASE's
    ``Atoms(pbc=[1, 1, 0], cell=[a, b, 0])``), through its skin list too: the results are bit for bit those of the same
    structure with the search's frame written out. The stress is not available: the singular cell has no volume."""
    from ase.calculators.calculator import PropertyNotImplementedError

    from support.helpers import open_cell_cases

    tm = load(export_model(make_model()), radial="exact", precision=precision)
    for name, (bad, frame, _) in open_cell_cases().items():
        out = []
        for at in (bad.copy(), frame.copy()):
            at.calc = TurboMACECalculator(tm)
            first = (at.get_potential_energy(), at.get_forces())
            at.positions[0] += 0.05  # within the skin: the list is reused
            out.append(first + (at.get_potential_energy(), at.get_forces()))
            if abs(np.linalg.det(at.cell.array)) < 1e-10:
                with pytest.raises(PropertyNotImplementedError):
                    at.get_stress()
        for a, b in zip(*out):
            assert np.array_equal(a, b), name


# ---- check_state returns ASE's change list, 10x cheaper ----


@pytest.fixture(scope="module")
def plain_tm():
    return load(export_model(make_model()), radial="exact")


def _ase_changes(calc, atoms, tol):
    from ase.calculators.calculator import compare_atoms

    return compare_atoms(calc.atoms, atoms, tol=tol, excluded_properties=set(calc.ignored_changes))


def _kinds():
    """(name, edit) pairs: one edit per property ASE compares, edge cases of its tolerance, and arrays on one side."""
    def pos(d):
        def edit(a):
            a.positions[0, 0] += d
        return edit

    def pos_zero(v):  # atom 0 sits at the origin: a change of v from exactly 0
        def edit(a):
            a.positions[0] = 0.0
            a.positions[0, 2] = v
        return edit

    return [
        ("none", lambda a: None),
        ("positions", pos(0.01)),
        ("positions-tiny", pos(1e-12)),
        ("positions-one-ulp", lambda a: a.positions.__setitem__((1, 1), np.nextafter(a.positions[1, 1], 9.0))),
        ("positions-within-tol", pos_zero(5e-16)),
        ("positions-over-tol", pos_zero(2e-15)),
        ("positions-nan", lambda a: a.positions.__setitem__((2, 0), np.nan)),
        ("positions-inf", lambda a: a.positions.__setitem__((2, 0), np.inf)),
        ("numbers", lambda a: a.numbers.__setitem__(0, 7)),
        ("cell", lambda a: a.set_cell(a.cell.array * 1.001, scale_atoms=False)),
        ("cell-within-tol", lambda a: a.cell.array.__setitem__((0, 1), 5e-16)),
        ("cell-over-tol", lambda a: a.cell.array.__setitem__((0, 1), 2e-15)),
        ("pbc", lambda a: a.set_pbc([True, True, False])),
        ("pbc-all-off", lambda a: a.set_pbc(False)),
        ("initial_charges", lambda a: a.set_initial_charges(np.arange(len(a)) * 0.1)),
        ("initial_magmoms", lambda a: a.set_initial_magnetic_moments(np.ones(len(a)))),
        ("initial_magmoms-vectors", lambda a: a.set_initial_magnetic_moments(np.ones((len(a), 3)))),
        ("add-atom", lambda a: a.extend(a[:1].copy())),
        ("remove-atom", lambda a: a.pop()),
        ("positions+cell+numbers", lambda a: (pos(0.1)(a), a.set_cell(a.cell.array * 0.99, scale_atoms=False),
                                              a.numbers.__setitem__(1, 8))),
        ("all", lambda a: (pos(0.1)(a), a.numbers.__setitem__(1, 8), a.set_pbc(False),
                           a.set_cell(a.cell.array * 0.99, scale_atoms=False), a.set_initial_charges(np.ones(len(a))),
                           a.set_initial_magnetic_moments(np.ones(len(a))))),
        ("info-only", lambda a: a.info.update(note="x")),
        ("momenta-only", lambda a: a.set_momenta(np.ones((len(a), 3)))),
    ]


@pytest.mark.parametrize("tol", [1e-15, 1e-8, 0.0])
@pytest.mark.parametrize("base_charges", [False, True])
def test_check_state_matches_ase_for_every_kind_of_change(plain_tm, monkeypatch, tol, base_charges):
    """The calculator's changed-property list is ASE's ``compare_atoms`` list (the same names, ``cell`` and ``pbc``
    first, then the arrays) for each property ASE compares, each tolerance edge, an array present on one side only
    (``base_charges``: the calculator's copy has initial charges, the new atoms do not, then the reverse) and a
    different number of atoms; ``TM_ASE_CHECK=0`` (ASE's own check) gives the same list."""
    base = sample_structures()[0].copy()
    base.set_pbc(True)
    if base.cell.rank < 3:
        base.set_cell(np.eye(3) * 9.0)
    calc = TurboMACECalculator(plain_tm)
    for name, edit in _kinds():
        before = base.copy()
        before.positions[0] = 0.0  # exactly zero: the tolerance edge cases start from it
        if base_charges:
            before.set_initial_charges(np.zeros(len(before)))
        calc.atoms = before.copy()
        atoms = before.copy()
        with np.errstate(all="ignore"):
            edit(atoms)
        want = _ase_changes(calc, atoms, tol)
        monkeypatch.setenv("TM_ASE_CHECK", "1")
        got = calc.check_state(atoms, tol=tol)
        monkeypatch.setenv("TM_ASE_CHECK", "0")
        via_ase = calc.check_state(atoms, tol=tol)
        assert sorted(got) == sorted(want) == sorted(via_ase), (name, got, want)
        assert len(set(got)) == len(got)
        head = [c for c in got if c in ("cell", "pbc")]
        assert got[:len(head)] == head, (name, got)  # cell and pbc first, as ASE lists them


def test_check_state_with_nothing_calculated_yet(plain_tm):
    """No earlier atoms: every change, as ASE's (``self.atoms`` is None)."""
    from ase.calculators.calculator import all_changes

    calc = TurboMACECalculator(plain_tm)
    assert calc.atoms is None and calc.check_state(sample_structures()[0]) == all_changes
    # ASE's Calculator.check_state skips ``ignored_changes`` and does not look at use_cache
    base = sample_structures()[0].copy()
    calc.atoms = base.copy()
    moved = base.copy()
    moved.positions[0, 0] += 0.1
    moved.set_pbc(not moved.pbc[0])
    for ignored in (set(), {"positions"}, {"pbc", "cell"}, {"positions", "pbc", "numbers"}):
        calc.ignored_changes = ignored
        assert sorted(calc.check_state(moved)) == sorted(_ase_changes(calc, moved, 1e-15)), ignored

def test_check_state_random_edits_match_ase(plain_tm):
    """Random mixes of edits, many repeats: the same list as ASE every time."""
    rng = np.random.default_rng(11)
    base = sample_structures()[0].copy()
    base.set_pbc(True)
    if base.cell.rank < 3:
        base.set_cell(np.eye(3) * 9.0)
    calc = TurboMACECalculator(plain_tm)
    calc.atoms = base.copy()
    scales = (0.0, 5e-16, 2e-15, 1e-9, 1e-2)
    for _ in range(300):
        atoms = base.copy()
        if rng.random() < 0.5:
            atoms.positions[rng.integers(len(atoms))] += rng.choice(scales) * rng.normal(size=3)
        if rng.random() < 0.2:
            atoms.numbers[rng.integers(len(atoms))] = rng.choice((1, 6, 8))
        if rng.random() < 0.3:
            atoms.cell.array[rng.integers(3), rng.integers(3)] += rng.choice(scales)
        if rng.random() < 0.1:
            atoms.set_pbc(rng.random(3) < 0.5)
        if rng.random() < 0.1:
            atoms.set_initial_charges(rng.choice((0.0, 1.0), size=len(atoms)))
        assert sorted(calc.check_state(atoms)) == sorted(_ase_changes(calc, atoms, 1e-15))


def test_check_state_does_not_call_allclose_for_finite_float_arrays(plain_tm):
    """Not a timing gate (the node is shared): the unchanged and the moved case are decided without ``np.allclose``."""
    import numpy

    calc = TurboMACECalculator(plain_tm)
    atoms = sample_structures()[0].copy()
    calc.atoms = atoms.copy()
    called = []
    real = numpy.allclose

    def spy(*a, **k):
        called.append(1)
        return real(*a, **k)

    numpy.allclose = spy
    try:
        assert calc.check_state(atoms) == []
        atoms.positions[0, 0] += 0.01
        assert calc.check_state(atoms) == ["positions"]
    finally:
        numpy.allclose = real
    assert not called

def test_check_state_equal_infinities_are_equal_as_in_ase(plain_tm):
    """``np.allclose`` treats equal infinities as close (NaN never): the fast path defers to it, so the lists agree."""
    base = sample_structures()[0].copy()
    calc = TurboMACECalculator(plain_tm)
    base.positions[2, 0] = np.inf
    base.positions[3, 1] = -np.inf
    calc.atoms = base.copy()
    for edit in (lambda a: None, lambda a: a.positions.__setitem__((4, 0), a.positions[4, 0] + 0.1),
                 lambda a: a.positions.__setitem__((2, 0), -np.inf),
                 lambda a: a.positions.__setitem__((3, 1), np.nan)):
        atoms = base.copy()
        with np.errstate(all="ignore"):
            edit(atoms)
            assert sorted(calc.check_state(atoms)) == sorted(_ase_changes(calc, atoms, 1e-15))


def test_copied_calculators_keep_their_own_snapshot_and_results(tmp_path):
    """``copy.copy`` of a calculator (#980): each copy keeps its own snapshot, results and neighbour list, so
    evaluating one leaves the others' cached results valid, and ``ase.io.write`` stores them (it stored none for an
    unconstrained structure, e.g. NEB endpoints with ``copy.copy(calc)`` per image). The copy shares the model and
    keeps the results it was made with; ``FieldContributionCalculator`` copies get their own inner calculators."""
    import copy

    from ase.io import read, write

    tm = load(export_model(make_model()), radial="exact")
    a = sample_structures()[0].copy()
    assert not a.constraints
    b = a.copy()
    b.positions[:, 0] += 0.3
    calc = TurboMACECalculator(tm)
    calc.get_potential_energy(a.copy())  # the parent holds a snapshot
    held = copy.copy(calc)
    assert held.model is calc.model and held.check_state(a) == [] and "energy" in held.results
    assert held.results is not calc.results and held.atoms is not calc.atoms
    assert held.neighbors is not calc.neighbors and held.neighbors._ref is None
    a.calc, b.calc = copy.copy(calc), copy.copy(calc)
    ea, eb = a.get_potential_energy(), b.get_potential_energy()
    assert a.calc._last_snapshot is not b.calc._last_snapshot
    assert a.calc.check_state(a) == [] and b.calc.check_state(b) == []
    write(tmp_path / "a.traj", a)
    assert read(tmp_path / "a.traj").calc.results["energy"] == ea
    assert ea == pytest.approx(tm.compute(a)["energy"], abs=1e-12)
    assert eb == pytest.approx(tm.compute(b)["energy"], abs=1e-12)
    calc.get_potential_energy(b)  # the parent moves on; the copies are unaffected
    assert a.calc.check_state(a) == [] and held.check_state(a) == []


def test_copied_field_contribution_calculators_keep_their_own_inner_calculators():
    """``copy.copy`` of a ``FieldContributionCalculator`` (#980): the copy has its own field and zero-field
    calculators, so evaluating it leaves the original's cached results valid."""
    import copy

    from support.synthetic_polar import make_synthetic_polar_program, synthetic_polar_structures
    from turbomace.ase import FieldContributionCalculator

    tm = load(make_synthetic_polar_program(), radial="exact")
    a = synthetic_polar_structures()[0].copy()
    a.info["external_field"] = [0.02, -0.01, 0.03]
    b = a.copy()
    b.positions[0, 0] += 0.2
    a.calc = FieldContributionCalculator(tm)
    ea = a.get_potential_energy()
    b.calc = copy.copy(a.calc)
    assert b.calc._field is not a.calc._field and b.calc._zero is not a.calc._zero
    assert b.calc._field._last_snapshot is None and b.calc.results is not a.calc.results
    b.get_potential_energy()
    assert a.calc.check_state(a) == [] and a.calc._field.check_state(a) == []
    assert a.get_potential_energy() == ea


@pytest.mark.parametrize("use", ["calculator", "committee", "band"])
def test_unused_calculators_free_their_model(use):
    """Without a garbage collection: no cycle of references holds the model, whose memory may be a GPU's."""
    import gc
    import weakref

    from turbomace.committee import Committee, CommitteeCalculator
    from turbomace.neb import NEB

    def evaluate(model):
        images = [sample_structures()[0] for _ in range(3)]
        if use == "band":
            NEB(images, model).get_forces()
            return
        calc = TurboMACECalculator(model) if use == "calculator" else CommitteeCalculator(Committee([model, model]))
        images[0].calc = calc
        images[0].get_forces()

    model = load(export_model(make_model()), radial="exact")
    gone = weakref.ref(model)
    enabled = gc.isenabled()
    gc.disable()
    try:
        evaluate(model)
        del model
        assert gone() is None
    finally:
        if enabled:
            gc.enable()
