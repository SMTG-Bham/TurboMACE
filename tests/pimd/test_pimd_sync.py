"""Fewer host syncs (#67): speculative chunks give the trajectories of single checked steps bit for bit.

``TM_PIMD_SYNC`` (read at each ``pimd`` call) forces chunks on the CPU, where they are otherwise off; the CUDA twin
(with CUDA-graph replay of the half steps) is in ``test_pimd_cuda.py``.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNBeyond
from support.relax_helpers import LJModel, thermal_argon
from turbomace.pimd import PILE, DistanceRestraint, pimd

torch.set_default_dtype(torch.float64)


def run(monkeypatch, sync, *args, **kw):
    monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
    return pimd(*args, return_stats=True, **kw)


def same(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.beads, y.beads)
        np.testing.assert_array_equal(x.bead_momenta, y.bead_momenta)
        np.testing.assert_array_equal(x.log, y.log)
        np.testing.assert_array_equal(x.trajectory, y.trajectory)
        np.testing.assert_array_equal(x.rgyr, y.rgyr)
        np.testing.assert_array_equal(x.kinetic_cv_atoms, y.kinetic_cv_atoms)
        np.testing.assert_array_equal(x.centroid_momenta, y.centroid_momenta)
        np.testing.assert_array_equal(x.centroid_forces, y.centroid_forces)
        assert x.steps == y.steps and x.failed == y.failed


def test_chunks_with_rebuilds_match_single_steps(monkeypatch):
    """A periodic LJ crystal whose neighbour list is rebuilt many times: chunks are undone and taken again where a
    step needed a rebuild, and the run is the single-step run bit for bit."""
    crystal = thermal_argon((2, 2, 2), 60.0, seed=3)
    kw = dict(beads=4, temperature=60.0, timestep=6.0, steps=150, seed=2, skin=0.3, log_interval=7,
              trajectory_interval=5, init="free")
    one, s1 = run(monkeypatch, 1, [crystal, crystal], LJModel(), **kw)
    many, sk = run(monkeypatch, 16, [crystal, crystal], LJModel(), **kw)
    same(one, many)
    assert s1.chunks == 0 and s1.host_syncs >= 2 * 120
    assert sk.chunks > 0 and sk.replays > 0 and sk.host_syncs < 0.75 * s1.host_syncs
    assert sk.rebuilds == s1.rebuilds > 3


def test_chunks_with_a_device_restraint_and_failure(monkeypatch):
    """A device-side restraint runs inside chunks; a walker that fails mid-chunk stops where single steps stop it."""
    walkers = [Atoms("H2", positions=[[0, 0, 0], [0.3, 0, 0]]), Atoms("HeH", positions=[[0, 0, 0], [0.3, 0, 0]]),
               Atoms("H2", positions=[[0, 0, 0], [0, 0.3, 0]])]
    kw = dict(beads=3, temperature=300.0, timestep=0.5, steps=40, seed=1, log_interval=3, trajectory_interval=4,
              thermostat=PILE(tau=20.0), bias=None)
    for bias in (None, DistanceRestraint(0, 1, [0.7, 0.75, 0.8], 2.0)):
        kw["bias"] = bias
        one, _ = run(monkeypatch, 1, walkers, NaNBeyond(0.25), **kw)
        many, st = run(monkeypatch, 8, walkers, NaNBeyond(0.25), **kw)
        same(one, many)
        assert [r.failed for r in many] == [False, True, False] and 5 < many[1].steps < 40 and st.chunks > 0


def test_chunked_checkpoint_restart(monkeypatch, tmp_path):
    """Chunks end on checkpoint steps; a chunked run interrupted and resumed is the single-step run."""
    walkers = [Atoms("H3", positions=[[0, 0, 0], [0.4, 0, 0], [0, 0.4, 0]])] * 2
    kw = dict(beads=4, temperature=250.0, timestep=0.5, seed=6, log_interval=5, init="free", structure_ids=[3, 9])
    ref, _ = run(monkeypatch, 1, walkers, HarmonicTrap(1.0), steps=60, **kw)
    run(monkeypatch, 8, walkers, HarmonicTrap(1.0), steps=30, checkpoint_dir=tmp_path, checkpoint_interval=10, **kw)
    assert (tmp_path / "latest").read_text().strip() == "step0000000030"
    again, _ = run(monkeypatch, 8, walkers, HarmonicTrap(1.0), steps=60, checkpoint_dir=tmp_path, **kw)
    same(ref, again)


def test_sync_interval_must_be_positive(monkeypatch):
    with pytest.raises(ValueError, match="TM_PIMD_SYNC"):
        run(monkeypatch, 0, Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]), HarmonicTrap(1.0), beads=2, steps=2)


def test_chunks_with_stress_fixed_atoms_and_pile_g(monkeypatch):
    """Speculative chunks give the single-step run bit for bit with the centroid-virial stress (#524), fixed atoms
    (#527) and PILE-G (#530), whose per-step work is on the device."""
    from ase.constraints import FixAtoms

    from support.pimd_helpers import VolumeEinstein

    g = (np.arange(2) + 0.25) * 2.5
    sites = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    crystal = Atoms("H8", positions=sites, cell=np.eye(3) * 5.0, pbc=True)
    fixed = Atoms("H4", positions=0.3 * np.arange(4)[:, None] * np.ones(3))
    fixed.set_constraint(FixAtoms([2, 3]))
    cases = [([crystal, crystal], VolumeEinstein(1.0, 1.5, sites, crystal.cell.array), dict(log_stress=True)),
             ([fixed, fixed], HarmonicTrap(1.0), {}),
             ([fixed, fixed], HarmonicTrap(1.0), dict(thermostat=PILE(tau=10.0, centroid="global")))]
    for walkers, model, extra in cases:
        kw = dict(dict(beads=4, temperature=300.0, timestep=0.5, steps=60, seed=3, log_interval=5,
                       trajectory_interval=5, init="free", thermostat=PILE(tau=20.0)), **extra)
        one, _ = run(monkeypatch, 1, [w.copy() for w in walkers], model, **kw)
        many, st = run(monkeypatch, 16, [w.copy() for w in walkers], model, **kw)
        same(one, many)
        assert st.chunks > 0
