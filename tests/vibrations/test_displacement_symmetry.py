"""Phonon displacements that crystal symmetry relates (#1061): which ones are evaluated, and the forces rebuilt from them.

Every comparison is with the same calculation over all six displacements per atom.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal

from support.vibration_helpers import MorsePairs
from turbomace import _displacement_coloring as coloring
from turbomace import load
from turbomace._displacement_symmetry import crystal_operations, displacement_symmetry, repeated_cell
from turbomace.phonons import CommensuratePhonons, Phonons


def perovskite(symbols="SrTiO3", a=3.905):
    return Atoms(symbols, scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=[a] * 3, pbc=True)


def plain(atoms):
    """``atoms`` without the spacegroup metadata and arrays that ASE's builder adds."""
    return Atoms(atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=True)


# structure type: (builder from the symbols and lattice constant, distinct displacements of the ideal crystal)
TYPES = {
    "diamond": (lambda x="Si", a=5.43: bulk(x, "diamond", a=a), 1),
    "rocksalt": (lambda x="MgO", a=4.21: bulk(x, "rocksalt", a=a), 2),
    "perovskite": (perovskite, 4),
    "rutile": (lambda x=("Ti", "O"), a=4.594: plain(crystal(x, [(0, 0, 0), (.305, .305, 0)], spacegroup=136,
                                                            cellpar=[a, a, .644 * a, 90, 90, 90])), 5),
    "wurtzite": (lambda x="ZnO", a=3.25: bulk(x, "wurtzite", a=a, c=1.6 * a, u=.382), 6),
}


def distinct(atoms, repeats=(2, 2, 2), **options):
    found = displacement_symmetry(crystal_operations(atoms, **options), *repeated_cell(len(atoms), repeats))
    return 6 * len(atoms) if found is None else len(found.computed)


@pytest.mark.parametrize("name", TYPES)
def test_distinct_displacements_of_ideal_crystals(name):
    build, expected = TYPES[name]
    atoms = build()
    assert distinct(atoms) == expected
    # a conventional or repeated input cell adds only pure translations
    assert distinct(atoms.repeat((2, 2, 2)), (1, 1, 1)) == expected
    # an operation must also map the supercell lattice onto itself
    assert distinct(atoms, (3, 2, 1)) > expected
    # in a general orientation Cartesian axes are no symmetry axes, but rotated copies of one still span space
    turned = atoms.copy()
    turned.rotate(37, (1, 2, 3), rotate_cell=True)
    assert distinct(turned) <= 2 * expected
    rattled = atoms.copy()
    rattled.rattle(1e-3, seed=1)
    left = 6 if name == "diamond" else 6 * len(atoms)  # any two atoms of one species keep an inversion centre
    assert distinct(rattled) == left and distinct(rattled, symprec=1e-2) == expected


def test_a_flat_supercell_keeps_fewer_operations():
    for build in (TYPES["diamond"][0], TYPES["rocksalt"][0], perovskite):
        cubic, flat = distinct(build()), distinct(build(), (2, 2, 1))
        assert cubic < flat < 6 * len(build())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name,symbols,a", [("diamond", "C", 3.6), ("rocksalt", "CO", 4.1), ("perovskite", "CHO3", 3.8),
                                            ("rutile", ("C", "O"), 4.4), ("wurtzite", "CO", 3.1)])
def test_engine_force_constants_match_every_displacement(variant_cases, name, symbols, a, precision):
    build, expected = TYPES[name]
    program, _ = variant_cases("residual")[0]
    model = load(program, device="cpu", precision=precision, radial="exact")
    atoms, options = build(symbols, a), dict(supercell=(2, 2, 2), max_atoms=400)
    full = Phonons(model, **options).run(atoms)
    out, stats = Phonons(model, symmetry=True, **options).run(atoms, return_stats=True)
    assert stats.evaluations == expected + 2 and stats.rebuilt == 6 * len(atoms) - expected
    ref = full.get_force_constants()
    # one operation maps each displacement of the first four; wurtzite combines rotated ones (delta^2 error)
    tolerance = {"fp64": 1e-10, "fp32": 2e-4}[precision] + (1e-3 if name == "wurtzite" else 0)
    np.testing.assert_allclose(out.get_force_constants(), ref, atol=tolerance * np.abs(ref).max(), rtol=0)
    q = np.random.default_rng(0).uniform(.1, .5, (10, 3))
    e, scale = full.band_structure(q), np.abs(full.band_structure(q)).max()
    np.testing.assert_allclose(out.band_structure(q), e, atol=max(20 * tolerance, 1e-8) * scale, rtol=0)


def test_threefold_directions_converge_like_the_finite_difference():
    atoms, model = TYPES["wurtzite"][0]("ZnO", 3.0), MorsePairs(r0=1.9, cutoff=3.4)
    q = np.array([[0, 0, .5], [.5, 0, 0], [.5, .5, .5]])  # inside the 2x2x2 supercell: no interpolation
    exact = np.array([model.energies(atoms, x) for x in q])
    error = {}
    for delta in (.04, .02):
        for symmetry in (False, True):
            out = Phonons(model, supercell=(2, 2, 2), delta=delta, method="standard", symmetrize=0, acoustic=False,
                          symmetry=symmetry).run(atoms)
            error[symmetry, delta] = np.abs(out.band_structure(q) - exact).max()
    for symmetry in (False, True):
        assert 3.5 < error[symmetry, .04] / error[symmetry, .02] < 4.5
    assert error[True, .02] < 1.5 * error[False, .02]


@pytest.mark.parametrize("name,r0,seeds", [("diamond", 2.3, (7, 15)), ("rocksalt", 2.1, (1, 10)), ("rutile", 1.9, (16, 20)),
                                           ("perovskite", 1.9, (1, 11)), ("wurtzite", 1.9, (56, 3))])
def test_cells_at_the_tolerance_use_a_partial_set_of_operations(name, r0, seeds):
    """Noise close to ``symprec`` leaves operations that need not form a group. In all but the last of these cells an
    axis then has a copy for one sign only, whose second-order response (2e-3 to 1e-2 eV/Angstrom^2 here) must not
    remain in the force constants."""
    model = MorsePairs(r0=r0, cutoff=4.1)
    options = dict(supercell=(2, 2, 2), method="standard", symmetrize=0, acoustic=False)
    for seed in seeds:
        atoms = TYPES[name][0]()
        atoms.positions += np.random.default_rng(seed).uniform(-5e-6, 5e-6, atoms.positions.shape)
        ref = Phonons(model, **options).run(atoms).get_force_constants()
        out, stats = Phonons(model, symmetry=True, **options).run(atoms, return_stats=True)
        assert stats.rebuilt > 0
        np.testing.assert_allclose(out.get_force_constants(), ref, atol=3e-4, rtol=0)


def test_without_symmetry_every_displacement_is_evaluated():
    atoms = perovskite()
    atoms.rattle(1e-3, seed=2)
    model = MorsePairs(r0=2.1, cutoff=3.8)
    full, a = Phonons(model, supercell=(2, 1, 1)).run(atoms, return_stats=True)
    out, b = Phonons(model, supercell=(2, 1, 1), symmetry=True).run(atoms, return_stats=True)
    assert a.evaluations == b.evaluations == 32 and b.rebuilt == 0
    np.testing.assert_array_equal(out.get_force_constants(), full.get_force_constants())


def test_an_external_field_evaluates_every_displacement():
    from support.synthetic_polar import make_synthetic_polar_program

    model = load(make_synthetic_polar_program(), device="cpu", precision="fp64")
    atoms = bulk("CO", "rocksalt", a=4.1)
    calc = Phonons(model, supercell=(1, 1, 1), symmetry=True)
    free, stats = calc.run(atoms, return_stats=True)
    assert stats.rebuilt == 10 and stats.evaluations == 3  # the reference cell is the supercell
    # The k vectors follow mace-torch's half-open grid, so turning a crystal already changes this model's forces by
    # about 1e-8 eV/Angstrom; divided by delta that is the difference allowed here.
    np.testing.assert_allclose(free.get_force_constants(),
                               Phonons(model, supercell=(1, 1, 1)).run(atoms).get_force_constants(), atol=2e-6)
    atoms.info["external_field"] = [0., 0., .02]
    _, stats = calc.run(atoms, return_stats=True)
    assert stats.rebuilt == 0 and stats.evaluations == 13


def test_per_atom_inputs_separate_atoms_of_one_species():
    class Weighted(MorsePairs):
        """Declares a per-atom input, which a duck-typed engine model finds in ``atoms.arrays``."""

        program = SimpleNamespace(meta={"embedding": {"features": [{"name": "weight", "per": "atom"}]}})

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.set_array("weight", np.ones(8))
    calc = Phonons(Weighted(r0=2.3, cutoff=4.), supercell=(1, 1, 1), symmetry=True)
    assert calc.run(atoms, return_stats=True)[1].rebuilt == 47
    atoms.arrays["weight"][0] = 2.  # one atom of eight: its site symmetry is all that is left
    assert 0 < calc.run(atoms, return_stats=True)[1].rebuilt < 47
    atoms.set_masses(np.linspace(28, 30, 8))  # isotopes do not enter the forces
    atoms.arrays["weight"][0] = 1.
    assert calc.run(atoms, return_stats=True)[1].rebuilt == 47
    atoms.set_array("site_energy", np.arange(8.))
    assert calc.run(atoms, return_stats=True)[1].rebuilt == 47  # the model does not read it
    # a potential that declares nothing may read any array except the masses
    unknown = Phonons(MorsePairs(r0=2.3, cutoff=4.), supercell=(1, 1, 1), symmetry=True)
    assert unknown.run(atoms, return_stats=True)[1].rebuilt == 0
    del atoms.arrays["weight"], atoms.arrays["site_energy"]
    assert unknown.run(atoms, return_stats=True)[1].rebuilt == 47


def test_a_checkpoint_serves_runs_with_and_without_symmetry(tmp_path):
    atoms, model = perovskite(), MorsePairs(r0=2.1, cutoff=3.8)
    options = dict(supercell=(2, 2, 2))
    reduced, full = Phonons(model, symmetry=True, **options), Phonons(model, **options)
    first, stats = reduced.run(atoms, checkpoint_dir=tmp_path / "a", return_stats=True)
    assert stats.evaluations == 6 and len(list((tmp_path / "a" / "forces").iterdir())) == 6
    every, stats = full.run(atoms, checkpoint_dir=tmp_path / "a", return_stats=True)
    assert stats.cached == 6 and stats.evaluations == 26 and stats.rebuilt == 0
    np.testing.assert_array_equal(every.get_force_constants(), full.run(atoms).get_force_constants())
    again, stats = reduced.run(atoms, checkpoint_dir=tmp_path / "a", return_stats=True)
    assert stats.cached == 6 and stats.evaluations == 0 and stats.rebuilt == 26
    np.testing.assert_array_equal(again.get_force_constants(), first.get_force_constants())
    with pytest.raises(ValueError, match="manifest"):  # anything physical still has to match
        Phonons(model, symmetry=True, delta=.02, **options).run(atoms, checkpoint_dir=tmp_path / "a")


@pytest.mark.parametrize("hops", [None, 2])
def test_coloring_groups_only_the_distinct_displacements(monkeypatch, hops):
    monkeypatch.setattr(coloring, "_radius", lambda model: 4)
    model = MorsePairs(r0=1.6, cutoff=6.)
    rng = np.random.default_rng(3)
    half = np.column_stack((1.5 * np.arange(34) + .75, np.zeros((34, 2)))) + rng.uniform(-.1, .1, (34, 3))
    atoms = Atoms("C68", positions=np.concatenate([half, -half]), cell=[102., 25., 25.], pbc=True)  # inversion only
    options = dict(supercell=(1, 1, 1), method="standard", symmetrize=0, acoustic=False)
    ref = Phonons(model, **options).run(atoms)
    options.update(coloring=True, coloring_hops=hops)  # two hops are exact too for a pair potential
    _, plain_colors = Phonons(model, **options).run(atoms, return_stats=True)
    out, stats = Phonons(model, symmetry=True, **options).run(atoms, return_stats=True)
    assert plain_colors.colored_columns == 204 and stats.colored_columns == 102 and stats.rebuilt == 204
    assert 0 < stats.color_groups < 102 and stats.evaluations < plain_colors.evaluations
    np.testing.assert_allclose(out.get_force_constants(), ref.get_force_constants(), atol=1e-9, rtol=0)
    assert out.coloring_error is None if hops is None else out.coloring_error < 1e-9


def test_a_failed_displacement_fails_the_crystal():
    ideal = bulk("MgO", "rocksalt", a=4.21)

    class Fails(MorsePairs):
        def evaluate(self, atoms):
            energy, forces = super().evaluate(atoms)
            moved = len(atoms) == 16 and np.abs(atoms.positions - ideal.repeat(2).positions).max() > 1e-3
            return (np.nan if moved else energy), forces

    out = Phonons(Fails(r0=2.3, cutoff=4.), supercell=(2, 2, 2), symmetry=True).run(ideal)
    assert out.failed and "for displacement" in out.error


@pytest.mark.parametrize("name", ["rocksalt", "wurtzite"])
def test_commensurate_cells_evaluate_only_the_distinct_displacements(name):
    atoms = TYPES[name][0]()
    atoms.rattle(1e-7, seed=4)
    model = MorsePairs(r0=2., cutoff=4.)
    q = [[0, 0, 0], [.5, 0, 0], [1 / 3, 1 / 3, 0], [.2, .4, .2]]
    full = CommensuratePhonons(model, delta=.005, symmetry=False).run(atoms, q, modes=True)
    out = CommensuratePhonons(model, delta=.005).run(atoms, q, modes=True)
    assert out.evaluations < full.evaluations == 6 * len(atoms) * len(full.supercells)
    np.testing.assert_allclose(out.energies, full.energies, atol=2e-6, rtol=0)
    for i in range(len(q)):
        a, b = out.dynamical_matrix(i), full.dynamical_matrix(i)
        np.testing.assert_allclose(a, b, atol=2e-4 * np.abs(b).max(), rtol=0)
