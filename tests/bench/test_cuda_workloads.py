"""CPU-only contract checks for the single-GPU workload drivers."""
import numpy as np
import pytest

from bench.cuda_history import history
from bench.cuda_simulation import initial, workloads
from bench.cuda_workloads import Case, errors, fixture, frames, matrix, packed, selected


def test_manifest():
    counts = dict(scale=24, systems=48, motion=48, interfaces=53, models=22,
                  precision=6, public=15, smoke=13)
    for section, count in counts.items():
        assert len(set(matrix(section))) == len(matrix(section)) == count
    assert len(set(workloads())) == 35
    assert [c.system for c in history()] == list(dict.fromkeys(c.system for c in matrix("systems")))
    public = selected(["public", "public-large", "public-materials"])
    assert len({case for _, case in public}) == len(public) == 34
    assert len(selected(["public-materials"], ["Si", "sheet", "Cu", "slab", "cluster"])) == 7
    with pytest.raises(ValueError):
        selected(["scale"], ["Cu"])


def test_sizes_and_periodicity():
    for c in matrix("scale") + matrix("systems"):
        a = fixture(c)
        assert len(a) == c.n
        assert a.pbc.sum() == {"sheet": 2, "slab": 2, "cluster": 0}.get(c.system, 3)
        assert a.get_volume() > 0


def test_replay_bound_and_motion():
    a = fixture(Case("MgO", 64))
    original = a.positions.copy()
    xyz, cell = frames(a, "smooth")
    assert xyz.shape == (32, 64, 3)
    # Two atoms can each move relative to their initial positions.
    assert 0 < 2*np.linalg.norm(xyz - xyz[0], axis=-1).max() < .04
    np.testing.assert_array_equal(xyz, frames(a, "smooth")[0])
    np.testing.assert_array_equal(original, a.positions)
    assert (cell == cell[0]).all()
    assert (cell != frames(a, "strain")[1]).any()
    assert np.linalg.norm(frames(a, "jump")[0] - original, axis=-1).max() > .16


def test_comparison_normalises_virial_and_snapshots_outputs():
    c = Case("Si", 8)
    a = fixture(c)
    f = np.ones((8, 3))
    v = np.arange(1., 7.)
    efs = packed((16., f, v, None), c, a)
    ase = packed(dict(energy=16., forces=f, stress=-v[[0, 1, 2, 5, 4, 3]] / a.get_volume()), c, a)
    f[:] = 0.
    assert errors(efs, ase) == [0., 0., 0.]
    assert efs[0][0] == 2.
    assert efs[1].min() == 1.
    with pytest.raises(ValueError, match="missing forces"):
        packed(dict(energy=16.), c, a)
    with pytest.raises(ValueError, match="missing stress"):
        packed(dict(energy=16., forces=f), c, a)
    with pytest.raises(ValueError, match="shape"):
        errors(efs, ase[:2])
    with pytest.raises(ValueError, match="nonfinite"):
        errors((np.array([np.nan]),), (np.array([0.]),))


def test_simulation_uses_same_start():
    a, h, temp, dt = initial(Case("LiH", 512, api="nve"))
    b, h2, _, _ = initial(Case("LiH", 512, api="ase_nve"))
    assert (temp, dt) == (900, .25)
    assert h == h2
    np.testing.assert_array_equal(a[0].get_velocities(), b[0].get_velocities())
    np.testing.assert_allclose(a[0].get_momenta().sum(axis=0), 0., atol=1e-12)
