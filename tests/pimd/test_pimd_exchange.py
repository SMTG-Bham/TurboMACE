"""Replica exchange in path-integral runs (#526): a temperature ladder and umbrella windows.

Checks: a harmonic ladder keeps every temperature's exact finite-P averages with exchange on (Trotter and Eco springs);
the internal-mode rescaling keeps the acceptance high as the bead number grows; umbrella windows with exchange give
the same centroid PMF as without; swaps are booked into the heat; restarts, extensions and speculative chunks give the
same bits.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import (PILE, CentroidBarostat, DistanceRestraint, ReplicaExchange, mean_and_error, pimd,
                            rpmd)
from turbomace.pimd.analysis import free_energy_profile, harmonic_bias
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

MH, K, N = 1.008, 1.0, 4
LADDER = (300.0, 330.0, 363.0, 400.0)


def hydrogens(count, n=N):
    return [Atoms("H" * n, positions=0.3 * np.arange(n)[:, None] * np.ones(3)) for _ in range(count)]


def exact_potential(P, T, ratios=None):
    beta = 1.0 / (units.kB * T)
    wk = (frequencies(P) if ratios is None else ratios) * P / (beta * units.hbar)
    return 3 * N * 0.5 * K * np.sum(1.0 / (beta * MH * (K / MH + wk ** 2)))


def by_temperature(res, temps, name, skip):
    out = {}
    for T in sorted(set(temps)):
        stats = [mean_and_error(r.log[name], skip=skip) for r, t in zip(res, temps) if t == T]
        out[T] = (np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats))
    return out


@pytest.mark.parametrize("P", [8, 32])
def test_ladder_keeps_every_temperature_exact(P):
    """Trapped hydrogens on a ladder of four temperatures (two groups): with an attempt every 20 steps each
    temperature's potential and centroid-virial kinetic energy are its exact finite-P values within errors, and
    more than 60% of the swaps are accepted at P = 8 and at P = 32 (plain swaps of the same paths: 0.70 and 0.37)."""
    temps = list(LADDER) * 2
    res = pimd(hydrogens(8), HarmonicTrap(K), beads=P, temperature=temps, timestep=0.25, steps=8000, seed=4,
               init="free", thermostat=PILE(tau=20.0), log_interval=10,
               exchange=ReplicaExchange(interval=20, groups=[[0, 1, 2, 3], [4, 5, 6, 7]]))
    for name in ("potential", "kinetic_cv"):
        for T, (mean, err) in by_temperature(res, temps, name, 100).items():
            assert abs(mean - exact_potential(P, T)) < 4 * err and err < 0.03 * exact_potential(P, T), (name, T)
    tried = [r.exchanges for r in res if r.exchanges[0]]
    assert len(tried) == 6 and all(a == 200 for a, _ in tried)
    assert sum(k for _, k in tried) / sum(a for a, _ in tried) > 0.6
    assert res[0].config["exchange"] == {"interval": 20, "kind": "temperature", "groups": [[0, 1, 2, 3], [4, 5, 6, 7]]}


def test_ladder_with_eco_springs():
    """With Eco springs each temperature has its own table; the per-mode rescaling keeps the exact Eco averages."""
    P = 16
    temps = list(LADDER)
    res = pimd(hydrogens(4), HarmonicTrap(K), beads=P, temperature=temps, timestep=0.25, steps=8000, seed=5,
               init="free", thermostat=PILE(tau=20.0), log_interval=10, path_integral="eco", omega_max=4000.0,
               exchange=ReplicaExchange(interval=20))
    for T, (mean, err) in by_temperature(res, temps, "potential", 100).items():
        exact = exact_potential(P, T, eco_fit(P, reduced_cutoff(4000.0, T)).ratios)
        assert abs(mean - exact) < 4 * err, (T, mean, exact, err)
    assert sum(r.exchanges[1] for r in res) > 0.5 * sum(r.exchanges[0] for r in res)


class PairDoubleWell(HarmonicTrap):
    """``V0 ((r - r0)^2 / w^2 - 1)^2`` of the distance ``r`` between the first two atoms of every system: minima at
    ``r0 +- w``, a barrier ``V0`` at ``r0``."""

    def __init__(self, v0=0.15, r0=1.5, w=0.5):
        super().__init__(1.0)
        self.v0, self.r0, self.w = v0, r0, w

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        n = len(system)
        first = torch.full((n_systems,), n, dtype=torch.long, device=positions.device).scatter_reduce(
            0, system.long(), torch.arange(n, device=positions.device), reduce="amin")
        d = positions[first + 1] - positions[first]
        r = torch.linalg.vector_norm(d, dim=1)
        x = (r - self.r0) ** 2 / self.w ** 2 - 1.0
        de = 4.0 * self.v0 * x * (r - self.r0) / self.w ** 2  # dV/dr
        f1 = -(de / r)[:, None] * d
        f = torch.zeros_like(positions)
        f.index_add_(0, first + 1, f1)
        f.index_add_(0, first, -f1)
        out = {"energy": self.v0 * x * x, "forces": f}
        if virial:
            out["dE_dstrain"] = d[:, :, None] * (-f1)[:, None, :]
        return out


def test_umbrella_windows_with_exchange_give_the_same_pmf():
    """Eight distance windows across a double well (P = 8, 300 K): with exchange every 10 steps the MBAR centroid
    PMF agrees with the profile without exchange within errors, and swaps are accepted."""
    centres = np.linspace(0.8, 2.2, 8)
    kappa = 2.0
    pair = [Atoms("H2", positions=[[0, 0, 0], [c, 0, 0]]) for c in centres]
    kw = dict(beads=8, temperature=300.0, timestep=0.5, steps=6000, seed=2, init="classical",
              thermostat=PILE(tau=20.0), log_interval=100, trajectory_interval=5,
              bias=DistanceRestraint(0, 1, centres, kappa))
    pmfs = []
    for exchange in (None, ReplicaExchange(interval=10)):
        res = pimd([a.copy() for a in pair], PairDoubleWell(), exchange=exchange, **kw)
        x = [np.linalg.norm(r.trajectory[200:, 1] - r.trajectory[200:, 0], axis=1) for r in res]
        pmfs.append(free_energy_profile(x, harmonic_bias(centres, np.full(8, kappa)), 300.0,
                                        bins=np.linspace(0.85, 2.15, 14), n_bootstrap=50))
        if exchange is not None:
            assert res[0].config["exchange"]["kind"] == "window"
            assert sum(r.exchanges[1] for r in res) > 0.2 * sum(r.exchanges[0] for r in res)
    a, b = pmfs
    ok = np.isfinite(a.free_energy) & np.isfinite(b.free_energy)
    dev = np.abs(a.free_energy[ok] - b.free_energy[ok]) / np.hypot(a.error[ok], b.error[ok]).clip(1e-6)
    assert ok.sum() >= 10 and np.mean(dev < 4) > 0.9, dev


def test_swaps_are_booked_and_runs_repeat(tmp_path, monkeypatch):
    """Without a thermostat the logged ``conserved`` stays continuous across swaps (their jumps go into the heat); a
    crashed run restarts bit for bit, a run extended from a checkpoint equals the longer run, and speculative chunks
    give the single-step bits."""
    kw = dict(beads=8, temperature=list(LADDER), timestep=0.25, seed=6, init="free", log_interval=5,
              exchange=ReplicaExchange(interval=10))
    nve = pimd(hydrogens(4), HarmonicTrap(K), steps=400, thermostat=None, **kw)
    for r in nve:
        jumps = np.abs(np.diff(r.log["conserved"]))
        assert jumps.max() < 0.02 * np.std(r.log["potential"]), jumps.max()
    assert sum(r.exchanges[1] for r in nve) > 0
    kw["thermostat"] = PILE(tau=20.0)
    ref = pimd(hydrogens(4), HarmonicTrap(K), steps=60, **kw)
    d = tmp_path / "crash"
    with pytest.raises(Crash):
        pimd(hydrogens(4), crash_after(HarmonicTrap(K), 50), steps=60, checkpoint_dir=d, checkpoint_interval=20, **kw)
    again = pimd(hydrogens(4), HarmonicTrap(K), steps=60, checkpoint_dir=d, **kw)
    short = tmp_path / "short"
    pimd(hydrogens(4), HarmonicTrap(K), steps=30, checkpoint_dir=short, **kw)
    longer = pimd(hydrogens(4), HarmonicTrap(K), steps=60, checkpoint_dir=short, **kw)
    for a, b, c in zip(ref, again, longer):
        for x in (b, c):
            np.testing.assert_array_equal(x.beads, a.beads)
            np.testing.assert_array_equal(x.log, a.log)
            assert x.exchanges == a.exchanges
    single = None
    for sync in (1, 16):
        monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
        runs, stats = pimd(hydrogens(4), HarmonicTrap(K), steps=60, return_stats=True, **kw)
        if single is None:
            single = runs
        else:
            assert stats.chunks > 0
            for a, b in zip(single, runs):
                np.testing.assert_array_equal(b.beads, a.beads)
                np.testing.assert_array_equal(b.log, a.log)


def test_refusals():
    """Exchange needs identical walkers and something to exchange, and refuses the features it does not support."""
    h = hydrogens(2)
    with pytest.raises(ValueError, match="different temperature"):
        pimd(h, HarmonicTrap(K), beads=2, steps=1, temperature=300.0, exchange=ReplicaExchange())
    with pytest.raises(ValueError, match="same atoms"):
        pimd([h[0], hydrogens(1, 3)[0]], HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0],
             exchange=ReplicaExchange())
    with pytest.raises(ValueError, match="one temperature"):
        pimd(h, HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0], exchange=ReplicaExchange(),
             bias=DistanceRestraint(0, 1, [0.5, 0.6], 1.0))
    periodic = [Atoms("H2", positions=[[1, 1, 1], [1.5, 1, 1]], cell=np.eye(3) * 6, pbc=True) for _ in range(2)]
    with pytest.raises(ValueError, match="barostat"):
        pimd(periodic, HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0], exchange=ReplicaExchange(),
             barostat=CentroidBarostat())
    with pytest.raises(TypeError, match="ReplicaExchange"):
        pimd(h, HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0], exchange=PILE())
    with pytest.raises(ValueError, match="groups"):
        ReplicaExchange(groups=[[0]])
    with pytest.raises(ValueError, match="exchange"):
        rpmd(h[0], HarmonicTrap(K), beads=2, exchange=ReplicaExchange())
