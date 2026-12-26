"""Hydrogen mass repartitioning and bonds to hydrogen: ``turbomace.md.repartition_masses`` and
``turbomace.constraints.hydrogen_bonds``.

Checks: the X-H pairs of water, methane and a periodic cell (bonds across the boundary by minimum image); H2 and
isolated hydrogens are left alone; masses move from the heavy atom to its hydrogens with the total unchanged and
existing masses (deuterium) respected; velocities of an input with momenta are kept; the vectorised pairing equals
the per-hydrogen loop and warns for a hydrogen with two heavy neighbours (hydride); a batch with a structure without
X-H bonds takes an empty per-structure list; a heavy atom left lighter than its hydrogens raises; and an NVE run with
repartitioned masses and rigid X-H bonds at 2 fs keeps the bonds and uses the new masses.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

from turbomace.constraints import FixBondLengths, hydrogen_bonds
from turbomace.md import MD, NVE, repartition_masses

torch.set_default_dtype(torch.float64)


def water_box(n=2, spacing=3.1, seed=0):
    """``n^3`` randomly rotated water molecules on a cubic lattice (about 1 g/cm^3)."""
    rng = np.random.default_rng(seed)
    out = Atoms(cell=np.eye(3) * n * spacing, pbc=True)
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                w = molecule("H2O")
                w.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COP")
                w.translate(np.array([ix, iy, iz]) * spacing + spacing / 2 - w.get_center_of_mass())
                out += w
    return out


def test_hydrogen_bonds_of_molecules():
    w = molecule("H2O")  # O first, then the two H
    assert hydrogen_bonds(w) == [(0, 1), (0, 2)]
    ch4 = molecule("CH4")
    assert hydrogen_bonds(ch4) == [(0, k) for k in range(1, 5)]
    assert hydrogen_bonds(molecule("H2")) == []  # no heavy atom
    assert hydrogen_bonds(molecule("N2")) == []
    with pytest.raises(ValueError):
        hydrogen_bonds(w, scale=0.0)


def test_hydrogen_bonds_across_the_periodic_boundary():
    w = molecule("H2O")
    w.center()
    w.positions -= w.positions[0]  # O at the origin: one H sits across the boundary
    w.cell, w.pbc = np.eye(3) * 6.0, True
    w.wrap()
    assert hydrogen_bonds(w) == [(0, 1), (0, 2)]
    box = water_box(2)
    pairs = hydrogen_bonds(box)
    assert len(pairs) == 16 and all(box.numbers[x] == 8 and box.numbers[h] == 1 for x, h in pairs)
    assert sorted(h for _, h in pairs) == [k for k in range(len(box)) if box.numbers[k] == 1]


def test_repartition_masses_moves_mass_to_the_hydrogens():
    box = water_box(2)
    m0 = box.get_masses()
    out = repartition_masses(box, hydrogen_mass=3.024)
    m = out.get_masses()
    assert np.allclose(box.get_masses(), m0)  # the input is not modified
    assert abs(m.sum() - m0.sum()) < 1e-10
    assert np.allclose(m[box.numbers == 1], 3.024)
    assert np.allclose(m[box.numbers == 8], m0[box.numbers == 8] - 2 * (3.024 - m0[box.numbers == 1][0]))
    # deuterium already set: only the difference moves
    d = molecule("H2O")
    d.set_masses([15.999, 2.014, 2.014])
    md = repartition_masses(d).get_masses()
    assert np.allclose(md, [15.999 - 2 * (3.024 - 2.014), 3.024, 3.024])
    # H2 and an isolated H keep their masses
    h2 = molecule("H2") + Atoms("H", positions=[[5.0, 5.0, 5.0]])
    assert np.allclose(repartition_masses(h2).get_masses(), h2.get_masses())


def test_repartition_masses_keeps_velocities():
    """An input with momenta (e.g. an earlier run's result) starts from the same velocities: ASE stores momenta,
    so setting the masses alone would scale every repartitioned velocity by m_old / m_new."""
    box = water_box(2)
    v = np.random.default_rng(4).normal(scale=0.01, size=(len(box), 3))
    box.set_velocities(v)
    out = repartition_masses(box)
    assert np.allclose(out.get_velocities(), v, rtol=0, atol=1e-14)
    assert np.allclose(box.get_velocities(), v, rtol=0, atol=1e-14)  # the input is not modified
    h = box.numbers == 1
    ke = 0.5 * (out.get_masses()[:, None] * v * v).sum(1)
    assert np.allclose(ke[h], 0.5 * 3.024 * (v[h] * v[h]).sum(1))
    assert not repartition_masses(water_box(2)).has("momenta")  # no momenta in, none out


def _pairs_by_loop(atoms, scale=1.2):
    """The original per-hydrogen loop (reference for the vectorised pairing)."""
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    numbers = np.asarray(atoms.numbers)
    i, j, d = neighbor_list("ijd", atoms, (scale * covalent_radii[numbers]).tolist(), self_interaction=False)
    keep = (numbers[i] == 1) & (numbers[j] != 1)
    i, j, d = i[keep], j[keep], d[keep]
    return [(int(j[i == h][np.argmin(d[i == h])]), int(h)) for h in np.unique(i)]


def test_hydrogen_bonds_vectorised_pairing_and_ambiguous_hydrogens():
    import warnings

    box = water_box(3, seed=2)
    ch = molecule("CH3CH2OH")
    ch.center(vacuum=3.0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")  # ordinary molecules: one heavy neighbour per H, no warning
        for at in (box, ch, molecule("CH4")):
            assert hydrogen_bonds(at) == _pairs_by_loop(at)
    assert not [w for w in seen if "non-hydrogen atom" in str(w.message)]
    # a hydrogen between two titanium atoms (as in a hydride): the nearer one, ties to the first listed, with a warning
    for x1 in (3.6, 3.5):
        tih = Atoms("TiTiH", positions=[[0.0, 0.0, 0.0], [x1, 0.0, 0.0], [1.8, 0.8, 0.0]], cell=[12.0, 12.0, 12.0])
        with pytest.warns(UserWarning, match="more than one non-hydrogen atom"):
            pairs = hydrogen_bonds(tih)
        assert pairs == _pairs_by_loop(tih) and len(pairs) == 1
    assert pairs == [(1, 2)]  # Ti 1 at 3.5 is the nearer


def test_default_xh_lengths_and_overrides():
    """Tabulated AMBER X-H lengths (C 1.090, N 1.010, O 0.960, S 1.336) for hydrogen_bonds(return_lengths=True);
    the default call is unchanged; per-element overrides win; elements without a length raise or take the current one."""
    from turbomace.constraints import XH_LENGTHS, hydrogen_bond_lengths

    assert XH_LENGTHS == {"C": 1.090, "N": 1.010, "O": 0.960, "S": 1.336}
    w = molecule("H2O")
    plain = hydrogen_bonds(w)
    pairs, bl = hydrogen_bonds(w, return_lengths=True)
    assert pairs == plain and np.array_equal(bl, [0.96, 0.96])
    # a molecule with C-H, N-H, O-H and S-H bonds, lengths in pair order
    mol = Atoms("CHNHOHSH", positions=[[0, 0, 0], [1.1, 0, 0], [5, 0, 0], [6.0, 0, 0],
                                      [10, 0, 0], [10.9, 0, 0], [15, 0, 0], [16.3, 0, 0]], cell=[30.0] * 3)
    pairs, bl = hydrogen_bonds(mol, return_lengths=True)
    assert pairs == [(0, 1), (2, 3), (4, 5), (6, 7)] and np.array_equal(bl, [1.090, 1.010, 0.960, 1.336])
    # explicit lengths override the table, by symbol or atomic number
    _, bl = hydrogen_bonds(mol, return_lengths=True, lengths={"O": 0.9572, 7: 1.02})
    assert np.array_equal(bl, [1.090, 1.02, 0.9572, 1.336])
    # the bound constraint uses them (d2 = length^2), not the starting geometry (1.1, 1.0, 0.9, 1.3 here)
    data = FixBondLengths(pairs, bondlengths=bl).bind(mol)
    assert np.allclose(data["d2"], np.array(bl) ** 2, rtol=1e-14)
    # no table value: error naming the element, or the current length
    nacl = Atoms("NaH", positions=[[0, 0, 0], [1.9, 0, 0]], cell=[20.0] * 3)
    nacl_pairs = [(0, 1)]
    with pytest.raises(ValueError, match="Na"):
        hydrogen_bond_lengths(nacl, nacl_pairs)
    assert np.allclose(hydrogen_bond_lengths(nacl, nacl_pairs, missing="current"), [1.9])
    assert np.allclose(hydrogen_bond_lengths(nacl, nacl_pairs, lengths={"Na": 1.5}), [1.5])
    for bad in ({"O": -1.0}, {"H": 1.0}):
        with pytest.raises(ValueError):
            hydrogen_bond_lengths(w, plain, lengths=bad)
    with pytest.raises(ValueError):
        hydrogen_bonds(w, lengths={"O": 1.0})  # needs return_lengths


def test_per_structure_rigid_bonds_with_a_structure_without_hydrogen_bonds():
    """A batch where one structure has no X-H bond: FixBondLengths needs pairs, so that structure gets an empty
    list, which the constraints argument accepts per structure."""
    from turbomace.constraints import bind_all, per_structure, removed_dof

    batch = [molecule("H2O"), molecule("N2")]
    with pytest.raises(ValueError):
        FixBondLengths(hydrogen_bonds(batch[1]))
    per = [[FixBondLengths(p)] if (p := hydrogen_bonds(a)) else [] for a in batch]
    lists = per_structure(per, batch)
    assert [len(x) for x in lists] == [1, 0]
    bound = bind_all(lists, batch, "md")
    assert [removed_dof(b, a.get_masses()) for b, a in zip(bound, batch)] == [2, 0]


def test_repartition_masses_rejects_too_light_heavy_atoms():
    with pytest.raises(ValueError, match="lighter than hydrogen_mass"):
        repartition_masses(molecule("CH4"), hydrogen_mass=4.0)  # C: 12.011 - 4 * 2.992 < 4
    with pytest.raises(ValueError):
        repartition_masses(molecule("H2O"), hydrogen_mass=-1.0)


def test_md_with_repartitioned_masses_and_rigid_hydrogen_bonds():
    """2 fs NVE with a synthetic MACE model: the X-H lengths stay at their starting values, the run uses the
    repartitioned masses (the logged kinetic energy matches 1/2 sum m v^2 with them)."""
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)))
    box = repartition_masses(water_box(2))
    pairs = hydrogen_bonds(box)
    d0 = np.array([box.get_distance(x, h, mic=True) for x, h in pairs])
    r = MD(tm, ensemble=NVE(), timestep=2.0, log_interval=10, seed=1,
           constraints=[FixBondLengths(pairs)]).run(box, temperature=300.0, steps=40)
    assert not r.failed and r.steps == 40
    d = np.array([r.atoms.get_distance(x, h, mic=True) for x, h in pairs])
    assert np.abs(d - d0).max() < 1e-8
    m = r.atoms.get_masses()
    assert np.allclose(m, box.get_masses())
    v = r.atoms.get_velocities()
    assert abs(0.5 * (m[:, None] * v * v).sum() - r.log["kinetic"][-1]) < 1e-8 * max(1.0, r.log["kinetic"][-1])


def test_stiffness_masses_equalize_frequencies_and_preserve_state():
    from ase.units import fs
    from support.vibration_helpers import HarmonicModel
    from turbomace.md import stiffness_masses

    atoms = Atoms("MgH2", masses=[24., 2., 1.], positions=[[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
    atoms.set_velocities(np.arange(9).reshape(-1, 3) * .001)
    model = HarmonicModel(stiffness=[[2.]*3, [5.]*3, [5.]*3])
    result = stiffness_masses(atoms, model, probes=4, max_batch=3, max_atoms=7, seed=4)
    np.testing.assert_allclose(result.stiffness, [2., 5., 5.], atol=1.e-11)
    np.testing.assert_allclose(result.atoms.get_masses(), np.array([2., 5., 5.])*27./12.)
    np.testing.assert_array_equal(atoms.get_masses(), [24., 2., 1.])
    np.testing.assert_array_equal(result.atoms.positions, atoms.positions)
    np.testing.assert_allclose(result.atoms.get_velocities(), atoms.get_velocities())
    assert result.old_limit_fs == pytest.approx(2 / (fs * np.sqrt(5.)), rel=1.e-10)
    assert result.new_limit_fs == pytest.approx(2 * np.sqrt(27./12.) / fs, rel=1.e-10)
    assert result.worthwhile and result.gain == pytest.approx(np.sqrt(5.*27./12.))
    assert max(result.relative_residuals) < 1.e-9
    assert result.evaluations == model.evaluations
    assert all(sum(batch) <= 7 for batch in model.calls)


def test_stiffness_masses_match_coupled_hessian():
    from ase.units import fs
    from support.vibration_helpers import BatchPotential
    from turbomace.md import stiffness_masses

    rng = np.random.default_rng(634)
    A = rng.normal(size=(15, 15))
    H = A.T @ A + np.eye(15)

    class Coupled(BatchPotential):
        def evaluate(self, atoms):
            x = atoms.positions.ravel()
            return .5 * x @ H @ x, -(H @ x).reshape(-1, 3)

    atoms = Atoms("SrTiO3", positions=rng.uniform(-1, 1, (5, 3)), pbc=True, cell=[4., 4., 4.])
    result = stiffness_masses(atoms, Coupled(), probes=16, seed=11)
    expected = H.diagonal().reshape(-1, 3).mean(1)
    expected[2:] = expected[2:].mean()
    np.testing.assert_allclose(result.stiffness, expected, rtol=1e-12)
    assert not result.atoms.has("momenta")
    assert result.atoms.get_masses().sum() == pytest.approx(atoms.get_masses().sum())
    for frame, limit in [(atoms, result.old_limit_fs), (result.atoms, result.new_limit_fs)]:
        v = np.repeat(frame.get_masses()**-.5, 3)
        w2 = np.linalg.eigvalsh(v[:, None] * H * v)[-1]
        assert limit == pytest.approx(2 / (fs * np.sqrt(w2)), rel=1e-10)


def test_stiffness_masses_limited_probes_and_no_gain():
    from support.vibration_helpers import HarmonicModel
    from turbomace.md import stiffness_masses

    atoms = Atoms("Cu64")
    small = stiffness_masses(atoms, HarmonicModel(), probes=5, lanczos_steps=4)
    assert not small.worthwhile and small.gain == pytest.approx(1.)
    assert small.evaluations <= 2 * (5 + 2 * 4)
    np.testing.assert_allclose(small.stiffness, 10./3.)


@pytest.mark.parametrize("options, match", [
    (dict(probes=2.5), "probes"), (dict(lanczos_steps=0), "lanczos_steps"),
    (dict(seed=True), "seed"), (dict(seed=-1), "seed"), (dict(delta=0.), "delta"),
    (dict(delta=np.inf), "delta"), (dict(max_batch=0), "max_batch"),
])
def test_stiffness_masses_reject_invalid_settings(options, match):
    from support.vibration_helpers import HarmonicModel
    from turbomace.md import stiffness_masses

    with pytest.raises(ValueError, match=match):
        stiffness_masses(Atoms("Si2"), HarmonicModel(), **options)


def test_stiffness_masses_reject_bad_reference_and_forces():
    from ase.constraints import FixAtoms
    from support.vibration_helpers import HarmonicModel
    from turbomace.md import stiffness_masses

    a = Atoms("Cu2")
    with pytest.raises(ValueError, match="unconstrained"):
        stiffness_masses(Atoms("Cu2", constraint=FixAtoms(indices=[0])), HarmonicModel())
    with pytest.raises(ValueError, match="nonempty"):
        stiffness_masses(Atoms(), HarmonicModel())
    with pytest.raises(ValueError, match="positive and finite"):
        stiffness_masses(Atoms("Cu2", masses=[0., 1.]), HarmonicModel())
    with pytest.raises(ValueError, match="nonpositive"):
        stiffness_masses(a, HarmonicModel(stiffness=[0.]*3))
    model = HarmonicModel()
    model.nan_element = 29
    with pytest.raises(ValueError, match="non-finite force"):
        stiffness_masses(a, model)
