"""D4's charge equations on CUDA without a stored matrix (TM_D4_MATRIX=0): the same charges, energies, forces and virials as with it,
to rounding, in the cells where the two agree, and the stored matrix in the others."""

import numpy as np
import pytest
import torch

from turbomace import Dispersion, _core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not getattr(_core, "has_dispersion", False) or bool(torch.version.hip) or not torch.cuda.is_available(),
    reason="needs a native CUDA dispersion build and a device")]


def _filled(cell, n, numbers, seed, least):
    """Random atoms in a periodic cell, at least ``least`` Å apart. Some are moved into other cells."""
    rng = np.random.default_rng(seed)
    cell = np.array(cell, dtype=float)
    shifts = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]) @ cell
    atoms = np.zeros((0, 3))
    while len(atoms) < n:
        x = rng.random(3) @ cell
        if not len(atoms) or (np.linalg.norm(atoms[:, None] + shifts - x, axis=-1) > least).all():
            atoms = np.vstack([atoms, x])
    return rng.choice(numbers, n).astype(np.int32), atoms + rng.integers(-2, 3, size=(n, 3)) @ cell, cell


CELLS = {
    "cubic": lambda: _filled(np.diag([13.0, 13, 13]), 200, [1, 1, 8], 1, 1.3),
    "oblong": lambda: _filled(np.diag([14.2, 11.8, 12.6]), 180, [1, 6, 8, 79], 2, 1.4),
    "triclinic": lambda: _filled([[13, 0, 0], [1.1, 12.4, 0], [-1, 0.5, 12.8]], 150, [22, 38, 8, 8, 8], 3, 1.6),
    "long": lambda: _filled([[10.8, 0, 0], [0.5, 11.2, 0], [0, 0, 20]], 180, [1, 6, 8], 5, 1.3),
    "left-handed": lambda: _filled([[0, 15, 0], [14, 0.5, 0], [0.5, 0, 16]], 300, [1, 6, 7, 8], 4, 1.3),
}


def _evaluate(monkeypatch, config, structure, matrix, pbc=(True, True, True), **options):
    monkeypatch.setenv("TM_D4_MATRIX", str(int(matrix)))
    numbers, positions, cell = structure
    context = config.create_context(numbers, device=0, **options)
    return context.evaluate(positions, cell, [bool(p) for p in pbc], True, True, True), context


def _compare(actual, expected, loose=1.0):
    assert abs(actual["energy"] - expected["energy"]) <= loose * 1e-12 * abs(expected["energy"])
    for key, least in (("forces", 1e-13), ("virial", 1e-13), ("node_energy", 1e-14), ("charges", 1e-13)):
        most = np.abs(expected[key]).max()
        assert np.abs(actual[key] - expected[key]).max() <= loose * (1e-11 * most + least), key


@pytest.mark.parametrize("charge", [0.0, -2.0])
@pytest.mark.parametrize("cell", CELLS)
def test_charges_without_a_matrix(cell, charge, monkeypatch):
    config, structure = Dispersion(model="d4", method="pbe"), CELLS[cell]()
    expected, stored = _evaluate(monkeypatch, config, structure, True, charge=charge)
    actual, waves = _evaluate(monkeypatch, config, structure, False, charge=charge)
    assert stored.stats["charge_waves"] == 0 and waves.stats["charge_waves"] == 1
    _compare(actual, expected)
    assert abs(actual["charges"].sum() - charge) < 1e-12
    again, _ = _evaluate(monkeypatch, config, structure, False, charge=charge)
    for key in ("energy", "charges"):  # (the forces of pairs and triangles add up in any order, with the matrix too)
        assert np.array_equal(actual[key], again[key]), key


def test_a_converged_sum_needs_no_matrix_in_a_long_cell(monkeypatch):
    config = Dispersion(model="d4", method="pbe", atm=False, ewald="converged")
    structure = _filled([[10.5, 0, 0], [0.5, 11, 0], [0, 0, 21]], 150, [1, 6, 8], 8, 1.3)
    expected, _ = _evaluate(monkeypatch, config, structure, True, charge=1.0)
    actual, context = _evaluate(monkeypatch, config, structure, False, charge=1.0)
    assert context.stats["charge_waves"] == 1
    _compare(actual, expected)


@pytest.mark.parametrize("vacuum", [18.0, 11.5])
@pytest.mark.parametrize("axis", [2, 0])
def test_slabs_store_no_matrix(axis, vacuum, monkeypatch):
    """The pairs have no images across the vacuum, so the near ones end before it."""
    config = Dispersion(model="d4", method="pbe")
    numbers, positions, cell = _filled([[14, 0, 0], [0.8, 13.5, 0], [0, 0, 8]], 130, [1, 6, 8], 9, 1.3)
    positions[:, 2] -= 8 * np.floor(positions[:, 2] / 8) + 30  # not inside the cell
    cell[2, 2] += vacuum
    pbc = np.roll([True, True, False], axis + 1)
    structure = numbers, np.roll(positions, axis + 1, axis=1), np.roll(cell, axis + 1, axis=(0, 1))
    expected, stored = _evaluate(monkeypatch, config, structure, True, pbc, charge=1.0)
    actual, waves = _evaluate(monkeypatch, config, structure, False, pbc, charge=1.0)
    assert stored.stats["charge_waves"] == 0 and waves.stats["charge_waves"] == 1
    _compare(actual, expected)


def test_charges_follow_the_cell_the_atoms_and_the_list(monkeypatch):
    """One context whose cell, positions and charge change, with a list that outlives small steps."""
    monkeypatch.setenv("TM_D4_MATRIX", "0")
    config = Dispersion(model="d4", method="pbe", atm=False, skin=0.6)
    numbers, positions, cell = CELLS["cubic"]()
    context = config.create_context(numbers, device=0)
    rng = np.random.default_rng(5)
    for step, strain in enumerate((0.0, 0.0, 0.01, -0.02)):
        context.set_charge(step % 2)
        grown = cell * (1 + strain)
        moved = (positions + 0.05 * step * rng.standard_normal(positions.shape)) * (1 + strain)
        actual = context.evaluate(moved, grown, [True] * 3, True, True, True)
        assert context.stats["charge_waves"] == 1
        expected, _ = _evaluate(monkeypatch, config, (numbers, moved, grown), True, charge=step % 2)
        monkeypatch.setenv("TM_D4_MATRIX", "0")
        _compare(actual, expected)


@pytest.mark.parametrize("cell, pbc", [(np.diag([30.0, 11, 11]), [True] * 3), (np.diag([14.0, 14, 14]), [True, True, False]),
                                       (np.diag([14.0, 14, 14]), [False] * 3)])
def test_other_cells_keep_the_matrix(cell, pbc, monkeypatch):
    """dftd4's own sum over images is far from converged in a long cell, and atoms without vacuum between them and without images
    have fewer pairs than the charges. A cluster has no waves."""
    numbers, positions, cell = _filled(cell, 150, [1, 6, 8], 6, 1.5)
    config, out = Dispersion(model="d4", method="pbe", atm=False), []
    if not all(pbc):
        positions = positions - np.floor(positions @ np.linalg.inv(cell)) @ cell
    for matrix in "10":
        monkeypatch.setenv("TM_D4_MATRIX", matrix)
        context = config.create_context(numbers, device=0)
        out.append(context.evaluate(positions, cell, pbc, True, True, True))
        assert context.stats["charge_waves"] == 0
    assert np.array_equal(out[0]["charges"], out[1]["charges"])
    _compare(out[1], out[0])


def test_many_atoms_store_no_matrix(monkeypatch):
    """Water of 6,591 atoms by default, whose matrix takes 166 MiB, and by its forces as derivatives of its energy."""
    monkeypatch.delenv("TM_D4_MATRIX", raising=False)
    side = 13
    at = 3.1 * np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    water = np.array([[0, 0, 0], [0.9572, 0, 0], [-0.24, 0.9266, 0]])
    rng = np.random.default_rng(7)
    turn = np.linalg.qr(rng.standard_normal((side**3, 3, 3)))[0]
    positions = (at + np.einsum("mij,kj->mki", turn, water)).reshape(-1, 3)
    numbers, cell = np.tile([8, 1, 1], side**3).astype(np.int32), np.eye(3) * 3.1 * side
    config = Dispersion(model="d4", method="pbe", atm=False)
    context = config.create_context(numbers, device=0)
    actual = context.evaluate(positions, cell, [True] * 3, True, True, True)
    assert context.stats["charge_waves"] == 1
    expected, stored = _evaluate(monkeypatch, config, (numbers, positions, cell), True)
    assert stored.stats["charge_waves"] == 0
    _compare(actual, expected)
    step = 1e-3 * rng.standard_normal(positions.shape)
    monkeypatch.delenv("TM_D4_MATRIX")
    change = [context.evaluate(positions + s * step, cell, [True] * 3, True, False, False)["energy"] for s in (1, -1)]
    # Pairs cross the cutoff between the two structures, which makes a difference of 1.4e-6 here, on the CPU too.
    assert abs((change[0] - change[1]) / 2 + (actual["forces"] * step).sum()) < 5e-6 * np.abs(actual["forces"] * step).sum()
