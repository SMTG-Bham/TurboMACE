"""Speculative chunks without a host sync (TM_MD_SYNC, W4): the trajectories of one sync per step, bit for bit.

The chunks are on by default only on CUDA; these tests force them on the CPU with ``TM_MD_SYNC`` so the undo and
replay paths run against the Lennard-Jones stand-in (rebuilds inside a chunk, non-finite structures, callbacks,
trajectories, NpT and stateful thermostats).
"""

import os

import numpy as np
import pytest
import torch

from support.golden_cases import MD_CASES, assert_record_matches, md_record, md_structures
from support.relax_helpers import LJModel, thermal_argon as argon
from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin, NoseHooverChain, MD

torch.set_default_dtype(torch.float64)
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "ensembles_golden")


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


def test_golden_trajectories_with_speculative_chunks(monkeypatch):
    """Every golden case of tests/md/test_ensembles_golden.py, recorded with one sync per step, with chunks."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_ensembles_golden.py")
    spec = importlib.util.spec_from_file_location("_golden", path)
    golden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden)
    _md_new = golden._md_new

    ref = np.load(os.path.join(HERE, "md.npz"))
    for name in sorted(MD_CASES):
        single, _ = _run(monkeypatch, 1, md_structures(), LJModel(), **MD_CASES[name], **_md_new()[name])
        res, st = _run(monkeypatch, 8, md_structures(), LJModel(), **MD_CASES[name], **_md_new()[name])
        assert_record_matches(md_record(name, res), ref, name)
        assert_record_matches(md_record(name, res), md_record(name, single), name, exact=True)
        _same(res, single)
        assert st.host_syncs < st.steps


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin(0.02)), NVT(Bussi(50.0)), NVT(NoseHooverChain(50.0)),
                                      NPT(Langevin(0.02), CRescale(pressure=0.05, compressibility=0.3, tau=200.0))],
                         ids=["nve", "langevin", "bussi", "nhc", "npt"])
@pytest.mark.parametrize("greedy", [False, True], ids=["planned", "greedy"])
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
    assert sa.host_syncs == sa.steps + 1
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
