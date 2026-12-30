"""Fewer host syncs: speculative chunks give the trajectories of single checked steps bit for bit.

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


def test_step_graph_statistics_count_recordings_and_launches(monkeypatch):
    from types import SimpleNamespace

    from turbomace.pimd import driver

    stats = driver.PIMDStats()
    graphs = driver._StepGraphs(torch.device("cpu"), stats)
    calls = []
    clock = iter(range(8))
    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(graphs, "_capture", lambda *args: SimpleNamespace(replay=lambda: calls.append("launch")))
    tensors = (torch.zeros(3),)
    extra = (torch.ones(3),)

    def direct(t):
        calls.append("direct")

    graphs.run("pre", direct, tensors)
    assert stats.step_graph_captures == stats.step_graph_replays == stats.step_graph_setup_s == 0
    graphs.enabled = True  # test the cache with host pointers and a stand-in graph
    graphs.run("pre", direct, tensors, extra)
    graphs.run("pre", direct, tensors, extra)
    graphs.run("post", direct, tensors, extra)
    graphs.run("pre", direct, tensors, (extra[0].clone(),))
    graphs.clear()
    graphs.run("post", direct, tensors, extra)
    assert calls == ["direct", "direct", "launch", "direct", "direct", "direct"]
    assert stats.step_graph_captures == 4 and stats.step_graph_replays == 1
    assert stats.step_graph_setup_s == 4 and stats.replays == 0

    def failed_capture(*args):
        raise RuntimeError("failed to record")

    monkeypatch.setattr(graphs, "_capture", failed_capture)
    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter=lambda: 42))
    with pytest.raises(RuntimeError, match="failed to record"):
        graphs.run("pre", direct, tensors)
    assert stats.step_graph_captures == 4 and stats.step_graph_setup_s == 4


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
    """Speculative chunks give the single-step run bit for bit with the centroid-virial stress, fixed atoms
    and PILE-G, whose per-step work is on the device."""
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


@pytest.mark.parametrize("order,scheme,thermostat", [
    ("obabo", "exact", PILE(tau=17.)), ("bcocb", "exact", PILE(tau=17.)),
    ("bcocb", "cayley", PILE(tau=17., centroid="global")), ("obabo", "cayley", None),
])
def test_persistent_modes_match_beads_and_restart_exactly(monkeypatch, tmp_path, order, scheme, thermostat):
    walkers = [Atoms("H3", positions=[[0, 0, 0], [.4, 0, 0], [0, .4, 0]]),
               Atoms("H2", positions=[[0., 0., 0.], [0., 0., .3]])]
    kw = dict(beads=7, temperature=[250., 340.], timestep=.4, seed=6, log_interval=5,
              init="free", structure_ids=[3, 9], thermostat=thermostat, skin=.15,
              trajectory_interval=4, beads_in_trajectory=True, sampling_masses={"H": 2.},
              splitting=order, free_ring=scheme)
    ref, _ = run(monkeypatch, 1, walkers, HarmonicTrap(1.), steps=60, **kw)
    opt = dict(kw, mode_state=True)
    modes, _ = run(monkeypatch, 1, walkers, HarmonicTrap(1.), steps=60, **opt)
    for x, y in zip(ref, modes, strict=True):
        assert not y.failed and y.config["mode_state"]
        np.testing.assert_allclose(x.beads, y.beads, atol=2.e-12, rtol=0)
        np.testing.assert_allclose(x.bead_momenta, y.bead_momenta, atol=2.e-12, rtol=0)
        for field in ("potential", "kinetic_md", "kinetic_cv", "conserved"):
            np.testing.assert_allclose(x.log[field], y.log[field], atol=1.e-11, rtol=0)
        np.testing.assert_allclose(x.centroid_momenta, y.centroid_momenta, atol=1.e-12, rtol=0)
    run(monkeypatch, 8, walkers, HarmonicTrap(1.), steps=25, checkpoint_dir=tmp_path, checkpoint_interval=9, **opt)
    with pytest.raises(ValueError, match="mode_state"):
        pimd(walkers, HarmonicTrap(1.), steps=60, checkpoint_dir=tmp_path, **kw)
    resumed, _ = run(monkeypatch, 8, walkers, HarmonicTrap(1.), steps=60, checkpoint_dir=tmp_path, **opt)
    same(modes, resumed)


@pytest.mark.parametrize("combined", [False, True])
def test_persistent_modes_keep_survivors_after_a_failed_force(monkeypatch, combined):
    atoms = [Atoms("H2", positions=[[0, 0, 0], [.3, 0, 0]]), Atoms("HeH", positions=[[0, 0, 0], [.3, 0, 0]])]
    opts = dict(beads=3, steps=40, temperature=300., timestep=.5, seed=1, log_interval=3,
                trajectory_interval=4, thermostat=PILE(tau=20.), mode_state=True, combine_thermostat=combined)
    one, _ = run(monkeypatch, 1, atoms, NaNBeyond(.25), **opts)
    chunked, st = run(monkeypatch, 8, atoms, NaNBeyond(.25), **opts)
    assert [r.failed for r in chunked] == [False, True] and st.replays > 0
    same(one, chunked)


def test_mode_state_checks_and_exchange(monkeypatch):
    from ase.constraints import FixAtoms
    from turbomace.pimd import ReplicaExchange

    a = Atoms("H2", positions=[[0., 0., 0.], [0., 0., .35]])
    opts = dict(beads=6, seed=9, temperature=[240., 290., 330.], exchange=ReplicaExchange(3), steps=36,
                log_interval=2, trajectory_interval=2, init="free", mode_state=True)
    one, _ = run(monkeypatch, 1, [a]*3, HarmonicTrap(.5), **opts)
    many, _ = run(monkeypatch, 8, [a]*3, HarmonicTrap(.5), **opts)
    assert [w.exchanges for w in one] == [w.exchanges for w in many] and sum(w.exchanges[1] for w in one)
    same(one, many)
    with pytest.raises(TypeError, match="mode_state"):
        pimd(a, HarmonicTrap(1.), beads=4, mode_state=1)
    a.set_constraint(FixAtoms([0]))
    with pytest.raises(ValueError, match="unconstrained"):
        pimd(a, HarmonicTrap(1.), beads=4, mode_state=True)


def test_mode_checkpoint_rejects_missing_and_corrupt_arrays(tmp_path):
    from turbomace.pimd.checkpoint import latest

    opts = dict(beads=4, steps=3, checkpoint_dir=tmp_path, mode_state=True)
    atom = Atoms("H")
    pimd(atom, HarmonicTrap(1.), **opts)
    path = latest(tmp_path) / "mode_p.npy"
    for data in (np.zeros((4, 1)), np.full((4, 1, 3), np.nan), None):
        if data is None:
            path.unlink()
        else:
            np.save(path, data)
        with pytest.raises(ValueError, match="mode_p"):
            pimd(atom, HarmonicTrap(1.), **opts)


@pytest.mark.parametrize("beads,tau", [(1, 2.), (7, 3.), (8, None)])
def test_joined_pile_matches_two_separate_ou_steps(monkeypatch, beads, tau):
    """Generate both independent half-step noises explicitly, including at every observation."""
    from turbomace.pimd.driver import _Run
    from turbomace.pimd.noise import THERMOSTAT, normals

    def two_halves(self, p, heat, counter):
        c, sigma = self.ocoeff
        i = int(counter)

        def noise(j):
            return normals(self.keys, self.config.seed, THERMOSTAT, j, hashed=True)

        if i == 2:
            xi = noise(i)
        elif i % 2:  # step n ends with the first of the two halves
            xi = (c * noise(i + 1) + noise(i)) / (1 + c.square()).sqrt()
        else:  # step n+1 starts with the complementary independent draw
            xi = (noise(i) - c * noise(i - 1)) / (1 + c.square()).sqrt()
        q = c * p + sigma * xi
        heat.add_((p.square() - q.square()).sum(-1).sum(0) * self.half_inv_mass)
        return q

    atoms = [Atoms("OH", positions=[[0., 0., 0.], [0., 0., .9]]), Atoms("H")]
    kw = dict(beads=beads, steps=40, log_interval=1, trajectory_interval=1, mode_state=True, init="free",
              temperature=[275., 360.], seed=221, thermostat=PILE(tau=tau), sampling_masses={"H": 3.})
    joined, _ = run(monkeypatch, 1, atoms, HarmonicTrap(.7), combine_thermostat=True, **kw)
    monkeypatch.setenv("TM_PIMD_FUSED", "0")  # the tensor operations, which call _o_modes
    monkeypatch.setattr(_Run, "_o_modes", two_halves)
    separate, _ = run(monkeypatch, 1, atoms, HarmonicTrap(.7), **kw)
    for ref, actual in zip(separate, joined, strict=True):
        np.testing.assert_allclose(actual.beads, ref.beads, atol=1.e-13, rtol=0)
        np.testing.assert_allclose(actual.bead_momenta, ref.bead_momenta, atol=1.e-13, rtol=0)
        np.testing.assert_allclose(actual.centroid_momenta, ref.centroid_momenta, atol=1.e-13, rtol=0)
        for k in ("conserved", "temperature", "kinetic_md", "potential"):
            np.testing.assert_allclose(actual.log[k], ref.log[k], atol=1.e-11, rtol=0)


def test_joined_pile_sampling_is_independent_of_output_and_restarts(monkeypatch, tmp_path):
    from turbomace.pimd.checkpoint import latest, load

    atoms = [Atoms("H2", positions=[[0., 0., 0.], [0., 0., .75]]), Atoms("O")]
    kw = dict(beads=6, seed=66, init="free", log_interval=5, trajectory_interval=8,
              mode_state=True, combine_thermostat=True, thermostat=PILE(tau=5.), skin=.12)
    runs, _ = run(monkeypatch, 1, atoms, HarmonicTrap(0.), steps=96, **kw)
    sparse, stats = run(monkeypatch, 12, atoms, HarmonicTrap(0.), steps=96,
                        **dict(kw, log_interval=100, trajectory_interval=0))
    assert stats.chunks > 0 and stats.replays > 0
    for a, b in zip(runs, sparse, strict=True):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
        np.testing.assert_array_equal(a.log[[0, -1]], b.log)
        assert np.ptp(a.log["conserved"]) < 1.e-11
    kw.update(checkpoint_interval=9, checkpoint_dir=tmp_path)
    cut, _ = run(monkeypatch, 12, atoms, HarmonicTrap(0.), steps=35, **kw)
    with pytest.raises(ValueError, match="combine_thermostat"):
        pimd(atoms, HarmonicTrap(0.), steps=96, **dict(kw, combine_thermostat=False))
    arrays, _ = load(latest(tmp_path))
    np.testing.assert_array_equal(arrays["p"], np.concatenate([r.bead_momenta for r in cut], axis=1))
    for i, result in enumerate(cut):
        end = result.log[-1]
        assert arrays["heat"][i] == pytest.approx(end["conserved"] - end["kinetic_md"] - end["spring"])
    resumed, _ = run(monkeypatch, 12, atoms, HarmonicTrap(0.), steps=96, **kw)
    same(runs, resumed)


def test_joined_pile_requires_local_obabo_without_exchange():
    from turbomace.pimd import ReplicaExchange

    args = dict(mode_state=True, combine_thermostat=True, beads=4, steps=1)
    for invalid in (dict(mode_state=False), dict(splitting="bcocb"), dict(thermostat=None),
                    dict(thermostat=PILE(centroid="global")), dict(exchange=ReplicaExchange(2))):
        with pytest.raises(ValueError, match="combine_thermostat"):
            pimd(Atoms("H"), HarmonicTrap(1.), **dict(args, **invalid))
    with pytest.raises(TypeError, match="combine_thermostat"):
        pimd(Atoms("H"), HarmonicTrap(1.), **dict(args, combine_thermostat=1))
