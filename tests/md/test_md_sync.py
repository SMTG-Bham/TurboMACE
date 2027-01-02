"""Speculative chunks without a host sync (TM_MD_SYNC, W4): the trajectories of one sync per step, bit for bit.

The chunks are on by default only on CUDA; these tests force them on the CPU with ``TM_MD_SYNC`` so the undo and
replay paths run against the Lennard-Jones stand-in (rebuilds inside a chunk, non-finite structures, callbacks,
trajectories, NpT and stateful thermostats). The golden trajectories are replayed with chunks in
tests/md/test_ensembles_golden.py.
"""

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon as argon
from turbomace.md import NPT, NVE, NVT, CRescale, Langevin, NoseHooverChain, MD

torch.set_default_dtype(torch.float64)


def _run(monkeypatch, n, *args, **kw):
    monkeypatch.setenv("TM_MD_SYNC", str(n))
    return MD._run_with_options(*args, return_stats=True, **kw)


def _same(a, b):
    for x, y in zip(a, b):
        assert x.failed == y.failed and x.steps == y.steps
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert np.array_equal(np.asarray(x.energy), np.asarray(y.energy), equal_nan=True)
        assert x.log.tobytes() == y.log.tobytes()
        if x.trajectory is None:
            assert y.trajectory is None
        else:
            assert np.array_equal(x.trajectory, y.trajectory)
            assert np.array_equal(x.trajectory_steps, y.trajectory_steps)


NPT_CR = NPT(Langevin(0.02), CRescale(pressure=0.05, compressibility=0.3, tau=200.0))


@pytest.mark.parametrize("ensemble,greedy", [pytest.param(NVT(Langevin(0.02)), True, id="greedy-langevin"),
                                             pytest.param(NVT(NoseHooverChain(50.0)), True, id="greedy-nhc"),
                                             pytest.param(NPT_CR, True, id="greedy-npt"),
                                             pytest.param(NPT_CR, False, id="planned-npt")])
def test_rebuilds_inside_chunks_are_undone_and_replayed(monkeypatch, ensemble, greedy):
    """Rebuilds inside chunks (a small skin; ``greedy``: every chunk as long as allowed, so most hold a rebuild):
    the same trajectory, rebuild steps and logs as one sync per step."""
    import turbomace.md.driver as drv

    if greedy:
        monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                            ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    structures = [argon((2, 2, 2), temperature=120, seed=s) for s in range(3)]
    kw = dict(ensemble=ensemble, timestep=4.0, steps=120, skin=0.25, log_interval=7, trajectory_interval=5, seed=2)
    a, sa = _run(monkeypatch, 1, structures, LJModel(), **kw)
    b, sb = _run(monkeypatch, 12, structures, LJModel(), **kw)
    _same(a, b)
    # One result transfer and, after CRescale, one final skin check.
    assert sa.host_syncs == sa.steps + 1 + int(ensemble is NPT_CR)
    assert sb.rebuilds == sa.rebuilds > 2 and (greedy or sb.host_syncs < sa.host_syncs)
    assert sb.steps == sa.steps and sb.atom_steps == sa.atom_steps
    if greedy:
        assert sb.replays > 0


def test_non_finite_structure_inside_a_chunk(monkeypatch):
    good = [argon(seed=1), argon(seed=2)]
    bad = argon(seed=3)
    bad.numbers[0] = 36  # the model returns NaN for systems containing Kr
    kw = dict(ensemble=NVE(), steps=30, log_interval=4)
    a, _ = _run(monkeypatch, 1, [good[0], bad, good[1]], LJModel(nan_element=36), **kw)
    b, _ = _run(monkeypatch, 9, [good[0], bad, good[1]], LJModel(nan_element=36), **kw)
    assert b[1].failed
    _same(a, b)


def test_callbacks_only_at_verified_steps(monkeypatch):
    seen = {1: [], 9: []}
    for n in seen:
        _run(monkeypatch, n, [argon(temperature=120)], LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0,
             steps=60, skin=0.08, log_interval=5,
             callback=lambda f, n=n: seen[n].append((f.step, f.energy.copy(), f.temperature.copy())))
    assert [s for s, _, _ in seen[1]] == [s for s, _, _ in seen[9]] == list(range(0, 61, 5))
    for (_, e1, t1), (_, e9, t9) in zip(seen[1], seen[9]):
        assert np.array_equal(e1, e9) and np.array_equal(t1, t9)


def test_sync_interval_must_be_positive(monkeypatch):
    monkeypatch.setenv("TM_MD_SYNC", "0")
    with pytest.raises(ValueError, match="TM_MD_SYNC"):
        MD(LJModel()).run([argon()], steps=2)


def test_large_batches_sync_every_step(monkeypatch):
    from turbomace.md import driver

    monkeypatch.delenv("TM_MD_SYNC", raising=False)
    n = driver._CHECK_ATOMS
    assert [driver._sync_interval("cuda", k) for k in (0, n - 1, n)] == [16, 16, 1]
    assert driver._sync_interval("mps", n) == 16 and driver._sync_interval("cpu", n) == 1
    monkeypatch.setenv("TM_MD_SYNC", "4")
    assert driver._sync_interval("cuda", n) == 4


def test_tiles_take_a_thin_skin(monkeypatch):
    """``skin="auto"`` of large CUDA batches in tiles: the user's ``tile_rows`` are known before the first list, the
    engine's own choice after the first evaluation."""
    from types import SimpleNamespace

    from turbomace.md import driver

    monkeypatch.delenv("TM_MD_SYNC", raising=False)
    n = driver._CHECK_ATOMS

    def width(atoms=n, tile_rows=0, active=0, first=False, skin=0.5, kind="cuda"):
        engine = SimpleNamespace(tile_rows=tile_rows, memory_report=lambda: {"tile_rows_active": active})
        run = SimpleNamespace(cfg={"skin": skin}, kind=kind, tm=SimpleNamespace(engine=engine, r_max=6.0), r_list=6.0 + skin,
                              stats=SimpleNamespace(skin=skin), evaluator=SimpleNamespace(r_list=6.0 + skin))
        driver._BatchedMDRun.thin_skin(run, SimpleNamespace(n_atoms=atoms, nl=None if first else {}, rb_cache={"nl": {1: 2}}))
        assert run.stats.skin == run.cfg["skin"] and run.r_list == run.evaluator.r_list == 6.0 + run.cfg["skin"]
        return run.cfg["skin"]

    thin = driver._TILE_SKIN
    assert width(tile_rows=32768, first=True) == width(active=32768) == thin
    assert width() == width(active=32768, first=True) == width(tile_rows=n) == width(n - 1, active=32768) == 0.5
    assert width(active=32768, skin=0.05) == 0.05 and width(active=32768, kind="hip") == 0.5
    monkeypatch.setenv("TM_MD_SYNC", "16")
    assert width(active=32768) == 0.5
