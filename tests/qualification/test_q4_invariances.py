"""Item 4: translation, rotation, permutation, batch splitting and large offsets (seeded)."""

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

SEEDS = (0,)


def _random_rotation(seed):
    return Rotation.random(random_state=seed).as_matrix()


def _molecule(seed):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-2.0, 2.0, size=(7, 3))
    while min(np.linalg.norm(pos[i] - pos[j]) for i in range(7) for j in range(i)) < 0.9:
        pos = rng.uniform(-2.0, 2.0, size=(7, 3))
    return Atoms(numbers=rng.choice([1, 6, 8], size=7), positions=pos, pbc=False)


def _diff(a, b):
    return max(abs(a["energy"] - b["energy"]) / 1.0, np.abs(a["forces"] - b["forces"]).max())


@pytest.mark.parametrize("seed", SEEDS)
def test_translation(seed, exact, bulk_atoms, qual):
    ref = exact.compute(bulk_atoms)
    t = np.random.default_rng(seed).normal(size=3) * 3
    moved = bulk_atoms.copy()
    moved.positions += t
    qual.check("4 translation", f"periodic seed {seed}", _diff(ref, exact.compute(moved)), 1e-11, "eV, eV/A")
    mol = _molecule(seed)
    shifted = mol.copy()
    shifted.positions += t
    qual.check("4 translation", f"molecule seed {seed}", _diff(exact.compute(mol), exact.compute(shifted)), 1e-11, "eV, eV/A")


@pytest.mark.parametrize("seed", SEEDS)
def test_rotation(seed, exact, qual):
    mol = _molecule(seed)
    R = _random_rotation(seed)
    rot = mol.copy()
    rot.positions = mol.positions @ R.T
    a, b = exact.compute(mol), exact.compute(rot)
    err = max(abs(a["energy"] - b["energy"]), np.abs(a["forces"] @ R.T - b["forces"]).max())
    qual.check("4 rotation", f"molecule seed {seed}", err, 1e-11, "eV, eV/A")


@pytest.mark.parametrize("seed", SEEDS)
def test_permutation(seed, exact, bulk_atoms, qual):
    perm = np.random.default_rng(seed).permutation(len(bulk_atoms))
    ref = exact.compute(bulk_atoms)
    p = bulk_atoms[perm]
    out = exact.compute(p)
    err = max(abs(ref["energy"] - out["energy"]), np.abs(ref["forces"][perm] - out["forces"]).max())
    qual.check("4 permutation", f"seed {seed}", err, 1e-11, "eV, eV/A")


def test_batch_splitting(exact, qual):
    from support.helpers import sample_structures

    systems = sample_structures(seed=7)
    batch = exact.compute(systems)
    off, worst = 0, 0.0
    for i, at in enumerate(systems):
        single = exact.compute(at)
        n = len(at)
        worst = max(worst, abs(single["energy"] - batch["energy"][i]),
                    np.abs(single["forces"] - batch["forces"][off:off + n]).max())
        off += n
    qual.check("4 batch split", "3 systems", worst, 1e-11, "eV, eV/A")


@pytest.mark.parametrize("offset", [1e6, 1e9])
def test_large_offsets(offset, exact, qual):
    mol = _molecule(0)
    ref = exact.compute(mol)
    far = mol.copy()
    far.positions += offset
    out = exact.compute(far)
    err = np.abs(ref["forces"] - out["forces"]).max()
    # conditioning of subtracting large coordinates: about 1e3 * offset * 2^-52 eV/A here
    qual.check("4 large offset", f"{offset:g} A forces", err, {1e6: 1e-9, 1e9: 1e-6}[offset], "eV/A")
    qual.check("4 large offset", f"{offset:g} A energy", abs(ref["energy"] - out["energy"]), 1e-6, "eV")


def test_wrapped_coordinates_with_images_match_unwrapped(exact, bulk_atoms, qual):
    ref = exact.compute(bulk_atoms)
    far = bulk_atoms.copy()
    far.positions += np.array([3.0, -2.0, 5.0]) * 1e5
    far.wrap()
    qual.check("4 wrapped offset", "wrapped after 1e5 A shift", _diff(ref, exact.compute(far)), 1e-9, "eV, eV/A")


# Metal (#486): float32 on the GPU with float64 geometry on the host. Relative vectors are formed in float64, so
# translations and offsets stay near float64 levels; rotation and permutation change the float32 summation order
# (about 1e-7 eV, eV/A for this model, measured on an M1 Max), held to 1e-6.
@pytest.mark.metal
@pytest.mark.parametrize("seed", SEEDS)
def test_metal_translation_rotation_permutation(seed, metal, bulk_atoms, qual):
    ref = metal.compute(bulk_atoms)
    t = np.random.default_rng(seed).normal(size=3) * 3
    moved = bulk_atoms.copy()
    moved.positions += t
    qual.check("4 metal translation", f"periodic seed {seed}", _diff(ref, metal.compute(moved)), 1e-9, "eV, eV/A")
    mol = _molecule(seed)
    shifted = mol.copy()
    shifted.positions += t
    qual.check("4 metal translation", f"molecule seed {seed}", _diff(metal.compute(mol), metal.compute(shifted)), 1e-9,
               "eV, eV/A")
    R = _random_rotation(seed)
    rot = mol.copy()
    rot.positions = mol.positions @ R.T
    a, b = metal.compute(mol), metal.compute(rot)
    err = max(abs(a["energy"] - b["energy"]), np.abs(a["forces"] @ R.T - b["forces"]).max())
    qual.check("4 metal rotation", f"molecule seed {seed}", err, 1e-6, "eV, eV/A")
    perm = np.random.default_rng(seed).permutation(len(bulk_atoms))
    out = metal.compute(bulk_atoms[perm])
    err = max(abs(ref["energy"] - out["energy"]), np.abs(ref["forces"][perm] - out["forces"]).max())
    qual.check("4 metal permutation", f"seed {seed}", err, 1e-6, "eV, eV/A")


@pytest.mark.metal
def test_metal_batch_splitting(metal, qual):
    from support.helpers import sample_structures

    systems = sample_structures(seed=7)
    batch = metal.compute(systems)
    off, worst = 0, 0.0
    for i, at in enumerate(systems):
        single = metal.compute(at)
        n = len(at)
        worst = max(worst, abs(single["energy"] - batch["energy"][i]),
                    np.abs(single["forces"] - batch["forces"][off:off + n]).max())
        off += n
    qual.check("4 metal batch split", "3 systems", worst, 1e-6, "eV, eV/A")


@pytest.mark.metal
@pytest.mark.parametrize("offset", [1e6, 1e9])
def test_metal_large_offsets(offset, metal, qual):
    mol = _molecule(0)
    ref = metal.compute(mol)
    far = mol.copy()
    far.positions += offset
    out = metal.compute(far)
    qual.check("4 metal large offset", f"{offset:g} A forces", np.abs(ref["forces"] - out["forces"]).max(),
               {1e6: 1e-9, 1e9: 1e-6}[offset], "eV/A")
    qual.check("4 metal large offset", f"{offset:g} A energy", abs(ref["energy"] - out["energy"]), 1e-6, "eV")
