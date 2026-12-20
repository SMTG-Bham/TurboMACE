"""PLUMED stop requests (#850): a ``COMMITTOR`` that reaches its basin ends that walker, the others go on.

Two hydrogen chains in a harmonic trap with passthrough inputs. Without a stop request the centroid distance 1-4
of walker 0 rises past 2.74 A first at step 8, and that of walker 1 falls below 2.44 A first at step 17 (the
reference runs below check both). A stopped walker is finished, not failed: its result is its state at the stop
step, bit for bit that of a run of that many steps, and the other walker's trajectory is unchanged.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace.pimd import PlumedBias, pimd
from turbomace.pimd.plumed import _native_context, plumed_kernel

torch.set_default_dtype(torch.float64)


def _has_plumed():
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    from pathlib import Path

    k = plumed_kernel()
    return bool(k) and Path(k).exists()


pytestmark = pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")

KW = dict(beads=4, temperature=300.0, timestep=0.5, seed=9, log_interval=1, init="free")
STEPS = 20
STOP = (8, 17)  # first step in each walker's basin
BASINS = ("BASIN_LL1=2.74 BASIN_UL1=10", "BASIN_LL1=0 BASIN_UL1=2.44")


def _backends():
    out = ["python"]
    try:
        native = _native_context("native")
    except Exception:  # noqa: BLE001 - not built with TURBOMACE_PLUMED_ROOT
        native = None
    out.append("native" if native is not None else
               pytest.param("native", marks=pytest.mark.skip(reason="the native PLUMED module is not built")))
    return out


def chains():
    a = Atoms("H4", positions=[[0, 0, 0], [1.0, 0, 0], [1.4, 0.9, 0.0], [2.3, 1.0, 0.8]])
    b = Atoms("H4", positions=[[0, 0, 0], [1.0, 0, 0], [1.4, 1.0, 0.0], [2.3, 1.0, 0.7]])
    return [a, b]


def inputs(d, committor=(True, False), nostop=False):
    """One input per walker in ``d``: the distance 1-4 printed every step, and a COMMITTOR on it where asked."""
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for w, on in enumerate(committor):
        p = d / f"walker{w}.dat"
        line = (f"COMMITTOR ARG=d STRIDE=1 {BASINS[w]} FILE={d}/committor{w}{' NOSTOP' if nostop else ''}\n"
                if on else "")
        p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,4 NOPBC\n{line}"
                     f"PRINT ARG=d STRIDE=1 FILE={d}/COLVAR{w} FMT=%.17g\n")
        out.append(p)
    return out


def bias(paths, backend, **kw):
    return PlumedBias(paths, policy="passthrough", backend=backend, **kw)


def committed_lines(path):
    return [ln for ln in path.read_text().splitlines() if "COMMITTED" in ln]


def test_the_reference_runs_reach_the_basins_at_the_stated_steps(tmp_path):
    """The basins of the stop tests: walker 0 first above 2.74 A at step 8, walker 1 first below 2.44 A at step
    17 (centroid distances printed by PLUMED in a run without a stop request)."""
    pimd(chains(), HarmonicTrap(0.2), steps=STEPS, bias=bias(inputs(tmp_path, (False, False)), "python"), **KW)
    d0 = np.loadtxt(tmp_path / "COLVAR0", comments="#")[:, 1]
    d1 = np.loadtxt(tmp_path / "COLVAR1", comments="#")[:, 1]
    assert np.flatnonzero(d0 >= 2.74)[0] == STOP[0]
    assert np.flatnonzero(d1 <= 2.44)[0] == STOP[1]


@pytest.mark.parametrize("backend", _backends())
def test_a_committor_stops_only_its_walker(tmp_path, backend):
    """Walker 0's COMMITTOR fires at step 8: it ends there as finished (not failed) with the state of an 8-step
    run, its log and COLVAR end at step 8 and its committor file has one COMMITTED line. Walker 1, which has no
    stop request, runs its 20 steps on the trajectory of a run without walker 0's stop. Before #850 the run raised
    at the stop (PLUMED's update refuses a stop request when the MD code has no stop flag)."""
    trap = HarmonicTrap(0.2)
    ref = pimd(chains(), trap, steps=STEPS, bias=bias(inputs(tmp_path / "ref", (False, False)), backend), **KW)
    short = pimd(chains(), trap, steps=STOP[0], bias=bias(inputs(tmp_path / "short", (False, False)), backend), **KW)
    d = tmp_path / "run"
    res = pimd(chains(), trap, steps=STEPS, bias=bias(inputs(d), backend), **KW)
    r0, r1 = res
    assert r0.stopped and not r0.failed and r0.steps == STOP[0]
    assert not r1.stopped and not r1.failed and r1.steps == STEPS
    np.testing.assert_array_equal(r0.beads, short[0].beads)
    np.testing.assert_array_equal(r0.bead_momenta, short[0].bead_momenta)
    np.testing.assert_array_equal(r0.atoms.positions, short[0].atoms.positions)
    assert r0.energy == short[0].energy
    np.testing.assert_array_equal(r0.log, short[0].log)
    np.testing.assert_array_equal(r1.beads, ref[1].beads)
    # Walker 1 runs alone after step 8. Only the conserved energy differed
    # on Linux, by one fp64 ULP at step 14.
    np.testing.assert_array_equal(r1.log[:STOP[0] + 1], ref[1].log[:STOP[0] + 1])
    for name in r1.log.dtype.names:
        if name == "conserved":
            np.testing.assert_array_max_ulp(r1.log[name], ref[1].log[name], maxulp=4)
        else:
            np.testing.assert_array_equal(r1.log[name], ref[1].log[name])
    assert np.loadtxt(d / "COLVAR0", comments="#")[-1, 0] == pytest.approx(STOP[0] * KW["timestep"])
    assert len(committed_lines(d / "committor0")) == 1


@pytest.mark.parametrize("backend", _backends())
def test_a_stopped_walker_survives_checkpoints(tmp_path, backend):
    """A checkpointed run resumed before the stop (with ``continuation=True``) stops walker 0 at step 8 as the
    uninterrupted run does; one resumed after it returns walker 0's stopped state from the checkpoint."""
    trap = KW | {"log_interval": 1}
    whole = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, bias=bias(inputs(tmp_path / "whole"), backend), **trap)
    paths, ck = inputs(tmp_path / "run"), tmp_path / "ck"
    pimd(chains(), HarmonicTrap(0.2), steps=5, checkpoint_dir=ck, bias=bias(paths, backend), **trap)
    resumed = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, checkpoint_dir=ck, checkpoint_interval=4,
                   bias=bias(paths, backend, continuation=True), **trap)
    again = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, checkpoint_dir=ck, checkpoint_interval=4,
                 bias=bias(paths, backend, continuation=True), **trap)
    for res in (resumed, again):
        assert [(r.stopped, r.failed, r.steps) for r in res] == [(True, False, STOP[0]), (False, False, STEPS)]
        for r, w in zip(res, whole):
            np.testing.assert_allclose(r.beads, w.beads, rtol=0, atol=1e-12)
            assert r.energy == pytest.approx(w.energy, abs=1e-12)
            np.testing.assert_allclose(r.log["bias"], w.log["bias"], rtol=0, atol=1e-12)
    assert len(committed_lines(tmp_path / "run" / "committor0")) == 1


@pytest.mark.parametrize("backend", _backends())
def test_the_run_ends_when_every_walker_has_stopped(tmp_path, backend):
    """Both walkers stop (steps 8 and 17): the run ends at step 17 of 20 with a last checkpoint, and calling it
    again on that directory returns the same results without running PLUMED."""
    paths, ck = inputs(tmp_path / "run", (True, True)), tmp_path / "ck"
    res = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, checkpoint_dir=ck, bias=bias(paths, backend), **KW)
    assert [(r.stopped, r.failed, r.steps) for r in res] == [(True, False, STOP[0]), (True, False, STOP[1])]
    again = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, checkpoint_dir=ck,
                 bias=bias(paths, backend, continuation=True), **KW)
    for a, b in zip(again, res):
        assert (a.stopped, a.steps, a.energy) == (b.stopped, b.steps, b.energy)
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.log, b.log)
    assert len(committed_lines(tmp_path / "run" / "committor1")) == 1


@pytest.mark.parametrize("backend", _backends())
def test_a_walker_that_starts_in_its_basin_stops_at_step_zero(tmp_path, backend):
    """Walker 1's centroid distance is 2.6038 A at step 0, inside a basin of [2.60, 2.61] A: it stops at its first
    update, with its starting centroid and no step taken; walker 0 runs its 20 steps as without it."""
    ref = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, bias=bias(inputs(tmp_path / "ref", (False, False)),
                                                                     backend), **KW)
    d = tmp_path / "run"
    paths = inputs(d, (False, True))
    paths[1].write_text(paths[1].read_text().replace(BASINS[1], "BASIN_LL1=2.60 BASIN_UL1=2.61"))
    res = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, bias=bias(paths, backend), **KW)
    assert [(r.stopped, r.failed, r.steps) for r in res] == [(False, False, STEPS), (True, False, 0)]
    np.testing.assert_allclose(res[1].atoms.positions, chains()[1].positions, rtol=0, atol=1e-12)
    assert res[1].log["step"].tolist() == [0]
    np.testing.assert_array_equal(res[0].beads, ref[0].beads)
    np.testing.assert_array_equal(res[0].log, ref[0].log)


def test_nostop_keeps_the_walker_running(tmp_path):
    """``COMMITTOR ... NOSTOP`` records the basin without a stop request: both walkers run every step."""
    res = pimd(chains(), HarmonicTrap(0.2), steps=STEPS, bias=bias(inputs(tmp_path, nostop=True), "python"), **KW)
    assert [(r.stopped, r.steps) for r in res] == [(False, STEPS), (False, STEPS)]
