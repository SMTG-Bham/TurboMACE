import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace import load


def test_ase_calculator_matches_mace():
    from mace.calculators import MACECalculator
    import torch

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


@pytest.fixture(scope="module")
def embedded_tm():
    return load(export_model(make_model(embedding=True)), radial="exact")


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


def test_ase_snapshot_refreshed_in_place_equals_a_copy(monkeypatch):
    """The calculator's copy of the atoms (#104) is refreshed in place while the layout is unchanged; it holds what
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


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_ase_partial_pbc_singular_cell(precision):
    """#490: the ASE calculator takes a slab or wire whose cell is singular along its open directions (ASE's
    ``Atoms(pbc=[1, 1, 0], cell=[a, b, 0])``), through its skin list too: the results are bit for bit those of the same
    structure with the search's frame written out. The stress is not available, as for any slab."""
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
            with pytest.raises(PropertyNotImplementedError):
                at.get_stress()
        for a, b in zip(*out):
            assert np.array_equal(a, b), name
