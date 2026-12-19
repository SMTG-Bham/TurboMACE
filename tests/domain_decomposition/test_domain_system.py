"""DistributedAtoms on the CPU: construction per rank from a unit cell, and save/load of the per-rank parts on the
same or another grid."""

import json
import os
import shutil

import numpy as np
import pytest


def _unwrapped(parts):
    """``(ids, unwrapped positions)`` of all ranks' atoms, sorted by id."""
    import torch

    ids = torch.cat([p.ids for p in parts])
    pos = torch.cat([p.positions + p.image.double() @ torch.as_tensor(p.grid.cell) for p in parts])
    o = torch.argsort(ids)
    return ids[o].numpy(), pos[o].numpy(), o


@pytest.mark.parametrize("dims,cuts", [((2, 2, 1), None), ((3, 1, 2), [[0, 0.3, 0.55, 1], [0, 1], [0, 0.6, 1]])])
def test_from_unit_cell_pieces_make_up_the_repeated_cell(dims, cuts):
    """Every rank builds only its atoms; together they are ``unit * reps`` (ASE's repeat order is the id order)."""
    import torch
    from ase.build import bulk

    from turbomace.domain_decomposition import DistributedAtoms, Grid

    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    unit.symbols[[1, 6]] = "Ge"
    reps = (4, 2, 3)
    whole = unit * reps
    grid = Grid(whole.cell.array, int(np.prod(dims)), 2.5, dims=dims, cuts=cuts)
    parts = [DistributedAtoms.from_unit_cell(unit, reps, grid, r, "cpu") for r in range(grid.P)]
    assert all(len(p) > 0 for p in parts)
    for r, p in enumerate(parts):
        assert p.positions.dtype == torch.float64 and p.velocities is None
        assert bool((grid.owner(p.frac()) == r).all())  # each atom on its owner, wrapped into the cell
    ids, pos, o = _unwrapped(parts)
    np.testing.assert_array_equal(ids, np.arange(len(whole)))
    np.testing.assert_allclose(pos, whole.positions, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(torch.cat([p.numbers for p in parts])[o].numpy(), whole.numbers)
    np.testing.assert_array_equal(torch.cat([p.masses for p in parts])[o].numpy(), whole.get_masses())


def test_from_unit_cell_rattle_does_not_depend_on_the_decomposition():
    from ase.build import bulk

    from turbomace.domain_decomposition import DistributedAtoms, Grid

    unit = bulk("Cu", "fcc", a=3.6, cubic=True)
    reps = (5, 4, 4)
    whole = unit * reps
    cell = whole.cell.array

    def build(grid, seed):
        return _unwrapped([DistributedAtoms.from_unit_cell(unit, reps, grid, r, "cpu", rattle=0.1, seed=seed)
                           for r in range(grid.P)])

    ids1, pos1, _ = build(Grid(cell, 1, 3.0), 2)
    ids8, pos8, _ = build(Grid(cell, 8, 3.0, dims=(2, 2, 2), cuts=[[0, 0.4, 1], [0, 0.5, 1], [0, 0.45, 1]]), 2)
    np.testing.assert_array_equal(ids1, np.arange(len(whole)))
    np.testing.assert_array_equal(ids8, ids1)
    np.testing.assert_allclose(pos8, pos1, rtol=0, atol=1e-12)
    disp = pos1 - whole.positions
    assert 0.08 < disp.std() < 0.12 and abs(disp.mean()) < 0.02
    _, other, _ = build(Grid(cell, 1, 3.0), 3)
    assert np.abs(other - pos1).max() > 0.05  # another seed, another rattle


def test_from_unit_cell_needs_the_repeated_cell():
    from ase.build import bulk

    from turbomace.domain_decomposition import DistributedAtoms, Grid

    unit = bulk("Cu", "fcc", a=3.6, cubic=True)
    grid = Grid(unit.cell.array * 4, 1, 3.0)
    with pytest.raises(ValueError, match="unit cell times reps"):
        DistributedAtoms.from_unit_cell(unit, (4, 4, 3), grid, 0, "cpu")


def _saved(tmp_path, dims, cuts=None):
    """A rattled, partly unwrapped structure with velocities saved from a grid of ``dims``."""
    from ase.build import bulk

    from turbomace.domain_decomposition import DistributedAtoms, Grid

    a = bulk("Cu", "fcc", a=3.6, cubic=True) * (8, 2, 2)
    a.rattle(0.05, seed=0)
    rng = np.random.default_rng(0)
    a.positions = a.positions + rng.integers(-1, 2, size=(len(a), 3)) * np.diag(a.cell.array)
    a.set_velocities(rng.normal(size=(len(a), 3)))
    grid = Grid(a.cell.array, int(np.prod(dims)), 2.0, dims=dims, cuts=cuts)
    parts = [DistributedAtoms.from_replicated(a, grid, r, "cpu") for r in range(grid.P)]
    for p in parts:
        p.save(str(tmp_path / "ck"), step=12)
    return a, parts


def _load(directory, cell, dims, cuts=None):
    from turbomace.domain_decomposition import DistributedAtoms, Grid

    grid = Grid(cell, int(np.prod(dims)), 2.0, dims=dims, cuts=cuts)
    out = [DistributedAtoms.load(directory, grid, r, "cpu") for r in range(grid.P)]
    assert all(step == 12 for _, step in out)
    return [p for p, _ in out]


@pytest.mark.parametrize("dims,cuts", [
    ((3, 1, 1), [[0, 0.3, 0.55, 1], [0, 1], [0, 1]]),
    ((2, 2, 1), [[0, 0.45, 1], [[0, 0.35, 1], [0, 0.65, 1]], [0, 1]]),
])
def test_save_with_uneven_cuts_and_load_on_the_same_or_another_grid(tmp_path, dims, cuts):
    import torch

    a, parts = _saved(tmp_path, dims, cuts)
    meta = json.loads((tmp_path / "ck" / "meta.json").read_text())
    assert meta["P"] == np.prod(dims) and meta["dims"] == list(dims) and meta["cuts"] == cuts
    # the same grid and cuts: every rank reads back exactly its own part
    same = _load(str(tmp_path / "ck"), a.cell.array, dims, cuts)
    for p, q in zip(parts, same):
        assert torch.equal(p.ids, q.ids) and torch.equal(p.positions, q.positions) and torch.equal(p.image, q.image)
        assert torch.equal(p.velocities, q.velocities) and q.restored
    # even cuts on another grid: every atom once, on its new owner, unwrapped positions kept
    other = _load(str(tmp_path / "ck"), a.cell.array, (2, 1, 1))
    ids, pos, o = _unwrapped(other)
    np.testing.assert_array_equal(ids, np.arange(len(a)))
    np.testing.assert_allclose(pos, a.positions, rtol=0, atol=1e-12)
    np.testing.assert_allclose(torch.cat([p.velocities for p in other])[o].numpy(), a.get_velocities(), atol=1e-12)
    for r, p in enumerate(other):
        assert bool((p.grid.owner(p.frac()) == r).all())


def test_load_reads_only_the_overlapping_parts(tmp_path):
    from turbomace.domain_decomposition.system import _overlap_periodic

    assert _overlap_periodic(0.9, 1.05, 0.0, 0.1)  # across the periodic boundary
    assert _overlap_periodic(-0.05, 0.1, 0.95, 1.0)
    assert not _overlap_periodic(0.6, 0.8, 0.0, 0.5)
    assert _overlap_periodic(0.6, 0.8, 0.7, 1.7)  # a range of a whole period overlaps everything
    # 8 saved slabs along x (3.6 A thick, 0.07 halo); rank 0 of a 2-rank grid owns [0, 0.5): saved slabs 5 and 6
    # ([0.625, 0.875)) are farther than the halo, so it does not open them
    a, _ = _saved(tmp_path, (8, 1, 1))
    for r in (5, 6):
        shutil.rmtree(tmp_path / "ck" / f"rank{r:06d}")
    from turbomace.domain_decomposition import DistributedAtoms, Grid

    grid = Grid(a.cell.array, 2, 2.0, dims=(2, 1, 1))
    p0, step = DistributedAtoms.load(str(tmp_path / "ck"), grid, 0, "cpu")
    mine = np.flatnonzero(np.mod(a.get_scaled_positions(wrap=False)[:, 0], 1.0) < 0.5)
    assert step == 12 and sorted(p0.ids.tolist()) == mine.tolist()
    with pytest.raises(FileNotFoundError):
        DistributedAtoms.load(str(tmp_path / "ck"), grid, 1, "cpu")


def test_load_rejects_inconsistent_parts(tmp_path):
    a, parts = _saved(tmp_path, (2, 1, 1))
    ck = tmp_path / "ck"
    with pytest.raises(ValueError, match="cell differs"):
        _load(str(ck), a.cell.array * 1.01, (1, 1, 1))

    shutil.copytree(ck, tmp_path / "steps")
    (tmp_path / "steps" / "rank000001" / "step").write_text("13")
    with pytest.raises(ValueError, match="different steps"):
        _load(str(tmp_path / "steps"), a.cell.array, (1, 1, 1))

    shutil.copytree(ck, tmp_path / "arrays")
    os.remove(tmp_path / "arrays" / "rank000000" / "velocities.npy")
    with pytest.raises(ValueError, match="same arrays"):
        _load(str(tmp_path / "arrays"), a.cell.array, (1, 1, 1))


def test_load_without_image_counters_starts_them_at_zero(tmp_path):
    """Parts without ``image.npy`` (positions taken as they are) load with zero image counters."""
    import torch

    a, parts = _saved(tmp_path, (2, 1, 1))
    for r in range(2):
        os.remove(tmp_path / "ck" / f"rank{r:06d}" / "image.npy")
    loaded = _load(str(tmp_path / "ck"), a.cell.array, (1, 1, 1))[0]
    assert not loaded.image.any()
    o = torch.argsort(loaded.ids)
    wrapped = torch.cat([p.positions for p in parts])[torch.argsort(torch.cat([p.ids for p in parts]))]
    assert torch.equal(loaded.positions[o], wrapped)
