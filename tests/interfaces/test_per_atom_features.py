"""Per-atom joint-embedding features from ``atoms.arrays`` (#431) through every ASE-input frontend.

A copy of the embedding test model declares ``total_spin`` per atom (the same weights; the charge stays per system).
With every atom at a structure's spin it must give the per-system model's results; with spins that vary over the
atoms, every frontend must hand each atom its own row: compute() batches, MD batches, relaxation refills, PIMD bead
expansion and microbatches, bead_energies, Vibrations' displaced copies and Phonons' supercells (``atoms.repeat``
tiles the rows). Vibrations and Phonons are checked against ASE's own classes driven through TurboMACECalculator,
which reads the same arrays one structure at a time. domains= refuses per-atom features.
"""

from copy import deepcopy

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export import export_model
from turbomace.program import Program

E_ATOM, F_TOL = 1e-10, 1e-9
CHARGE_SPIN = [(1.0, 3.0), (-2.0, 2.0), (3.0, 1.0), (0.0, 4.0)]


@pytest.fixture(scope="module")
def exported():
    return export_model(make_model(embedding=True))


@pytest.fixture(scope="module")
def graph_model(exported):
    return load(exported, radial="exact")


@pytest.fixture(scope="module")
def atom_model(exported):
    meta = deepcopy(exported.meta)
    for f in meta["embedding"]["features"]:
        if f["name"] == "total_spin":
            f["per"] = "node"
    return load(Program(meta=meta, ops=exported.ops, tensors=exported.tensors), radial="exact")


def _structures(varied=True, seed=0):
    """The sample structures with a charge each and per-atom spins (varied, or each structure's single spin)."""
    rng = np.random.default_rng(seed)
    base = sample_structures()
    out = []
    for i, (q, s) in enumerate(CHARGE_SPIN):
        a = base[i % len(base)].copy()
        a.info.update(total_charge=q, total_spin=s)
        a.arrays["total_spin"] = (1.0 + rng.integers(0, 4, len(a))).astype(float) if varied else np.full(len(a), s)
        out.append(a)
    return out


def _check(model, atoms, energy, forces):
    ref = model.compute(atoms)
    assert abs(energy - ref["energy"]) <= E_ATOM * len(atoms)
    np.testing.assert_allclose(forces, ref["forces"], atol=F_TOL, rtol=0)


def test_uniform_per_atom_spin_equals_the_per_system_model(graph_model, atom_model):
    for a in _structures(varied=False):
        ref, out = graph_model.compute(a), atom_model.compute(a)
        assert abs(out["energy"] - ref["energy"]) <= E_ATOM * len(a)
        np.testing.assert_allclose(out["forces"], ref["forces"], atol=F_TOL, rtol=0)
        np.testing.assert_allclose(out["stress"], ref["stress"], atol=1e-10, rtol=0)
    a = _structures(varied=False)[0]
    del a.arrays["total_spin"]  # missing: the default multiplicity 1 on every atom
    b = a.copy()
    b.info["total_spin"] = 1.0
    assert abs(atom_model.compute(a)["energy"] - graph_model.compute(b)["energy"]) <= E_ATOM * len(a)


def test_compute_batches_keep_each_atoms_row(atom_model):
    structures = _structures()
    batch = atom_model.compute(structures)
    off = 0
    for i, a in enumerate(structures):
        one = atom_model.compute(a)
        assert abs(batch["energy"][i] - one["energy"]) <= E_ATOM * len(a)
        np.testing.assert_allclose(batch["forces"][off:off + len(a)], one["forces"], atol=F_TOL, rtol=0)
        off += len(a)
    a = structures[0]
    b = a.copy()
    b.arrays["total_spin"] = b.arrays["total_spin"][::-1].copy()  # the rows belong to the atoms: order matters
    assert abs(atom_model.compute(b)["energy"] - atom_model.compute(a)["energy"]) > 1e-4
    from turbomace.embedding import features_from_atoms

    class Short:  # atoms-like with a spin array one row short (ase.Atoms keeps its arrays in step with its atoms)
        info = {}
        arrays = {"total_spin": np.ones(2)}

        def __len__(self):
            return 3

    with pytest.raises(ValueError, match="one row per atom"):
        features_from_atoms(atom_model.program, [Short()])


def test_md_relaxation_pimd_and_bead_energies(atom_model):
    from turbomace.md import MD, NVE
    from turbomace.pimd import pimd
    from turbomace.pimd.isotopes import bead_energies
    from turbomace.relax import NoCell, Relaxation

    structures = _structures()
    results, stats = MD(atom_model, ensemble=NVE(), max_systems=2).run(structures, steps=0, temperature=0,
                                                                       return_stats=True)
    assert stats.batches == 2
    for a, res in zip(structures, results):
        assert not res.failed
        _check(atom_model, a, res.energy, res.atoms.get_forces())
    results, stats = Relaxation(atom_model, cell=NoCell(), max_systems=2, refill="eager").run(
        structures, steps=3, fmax=1e6, return_stats=True)
    assert stats.refills >= 1
    for a, res in zip(structures, results):
        assert not res.failed
        final = res.atoms.copy()
        final.info.update(a.info)
        final.arrays["total_spin"] = a.arrays["total_spin"].copy()
        _check(atom_model, final, res.energy, res.atoms.get_forces())
    walkers = [a for a in structures if a.pbc.all() or not a.pbc.any()]
    for max_atoms in (None, 16):  # one call, and microbatches that cut through the bead systems
        res = pimd(walkers, atom_model, beads=3, steps=0, init="classical", max_atoms=max_atoms)
        for a, r in zip(walkers, res if isinstance(res, list) else [res]):
            assert abs(float(np.asarray(r.log["potential"])[0]) - atom_model.compute(a)["energy"]) <= E_ATOM * len(a)
    a = structures[2]
    rng = np.random.default_rng(1)
    beads = a.positions[None, None] + 0.02 * rng.normal(size=(2, 3, len(a), 3))
    out = bead_energies(atom_model, a, beads)
    for f in range(2):
        for p in range(3):
            b = a.copy()
            b.positions = beads[f, p]
            assert abs(out[f, p] - atom_model.compute(b)["energy"]) <= E_ATOM * len(a)


def test_vibrations_match_ase_with_per_atom_spins(atom_model, tmp_path):
    from ase.vibrations import Vibrations as AseVibrations

    from turbomace.ase import TurboMACECalculator
    from turbomace.vibrations import Vibrations

    a = _structures()[2][:3]  # the bonded part of the molecule
    a.center(vacuum=6.0)
    ours = Vibrations(atom_model).run(a)
    assert not ours.failed
    b = a.copy()
    b.calc = TurboMACECalculator(atom_model)
    ase_vib = AseVibrations(b, name=str(tmp_path / "vib"))
    ase_vib.run()
    np.testing.assert_allclose(ours.get_energies(), ase_vib.get_energies(), atol=1e-8, rtol=1e-6)
    uniform = a.copy()
    uniform.arrays["total_spin"] = np.full(len(a), 2.0)
    assert np.abs(Vibrations(atom_model).run(uniform).get_energies() - ours.get_energies()).max() > 1e-6


def test_phonons_match_ase_with_per_atom_spins(atom_model, tmp_path):
    from ase.phonons import Phonons as AsePhonons

    from turbomace.ase import TurboMACECalculator
    from turbomace.phonons import Phonons

    cell = _structures()[1]  # the small triclinic cell
    cell.info["total_charge"] = 0.0  # extensive in the supercell; 0 stays 0, as in ASE's supercell
    ours = Phonons(atom_model, supercell=(2, 2, 2), max_atoms=1000).run(cell)
    assert not ours.failed
    ase_ph = AsePhonons(cell.copy(), TurboMACECalculator(atom_model), supercell=(2, 2, 2), delta=0.01,
                        name=str(tmp_path / "ph"))
    ase_ph.run()
    ase_ph.read(method="Frederiksen", symmetrize=3)
    ref = np.asarray(ase_ph.get_force_constant())
    got = ours.get_force_constants()
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-7 * np.abs(ref).max(), rtol=0)


def test_domains_refuse_per_atom_features(atom_model):
    from turbomace.domain_decomposition.execution import _embedding_features

    with pytest.raises(NotImplementedError, match="per-atom embedding features"):
        _embedding_features(atom_model, _structures()[0])
