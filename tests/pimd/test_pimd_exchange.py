"""Replica exchange in path-integral runs: a temperature ladder and umbrella windows.

Checks: a harmonic ladder keeps every temperature's exact finite-P averages with exchange on (Trotter and Eco springs);
the internal-mode rescaling keeps the acceptance high as the bead number grows, at its exact value; every attempt
replays outside the engine; umbrella windows with exchange give
the same centroid PMF as without; swaps are booked into the heat; restarts, extensions and speculative chunks give the
same bits.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, PairDoubleWell, crash_after
from turbomace import units
from turbomace.pimd import (PILE, CentroidBarostat, DistanceRestraint, ReplicaExchange, mean_and_error, pimd,
                            rpmd)
from turbomace.pimd.analysis import free_energy_profile, harmonic_bias
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.exchange import uniforms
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


# slow at P = 8 (#741): P = 32 is the harder acceptance case
@pytest.mark.parametrize("P", [pytest.param(8, marks=pytest.mark.slow), 32])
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
            assert (x.exchange_balance is None) == (a.exchange_balance is None)
            assert a.exchange_balance is None or _same_balance(x.exchange_balance, a.exchange_balance)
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
    periodic[0].cell[0, 0] += 1  # isotropic pressure cannot change the shape of a walker's cell
    with pytest.raises(ValueError, match="barostat"):
        pimd(periodic, HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0], exchange=ReplicaExchange(),
             barostat=CentroidBarostat())
    with pytest.raises(TypeError, match="ReplicaExchange"):
        pimd(h, HarmonicTrap(K), beads=2, steps=1, temperature=[300.0, 330.0], exchange=PILE())
    with pytest.raises(ValueError, match="groups"):
        ReplicaExchange(groups=[[0]])
    with pytest.raises(ValueError, match="exchange"):
        rpmd(h[0], HarmonicTrap(K), beads=2, exchange=ReplicaExchange())


def test_fixed_contracted_ladder(tmp_path):
    """Pinned coordinates and the contracted centroid force survive accepted and rejected proposals and restart."""
    from ase.constraints import FixCartesian
    from turbomace.pimd.forces import Contraction

    atoms = hydrogens(3)
    for i, at in enumerate(atoms):
        at.positions[1:, 1] += i * 0.03
        at.set_constraint(FixCartesian(0, mask=(True, False, True)))
    kw = dict(beads=4, temperature=[240, 300, 340], timestep=0.2, seed=10, init="free",
              exchange=ReplicaExchange(interval=1), log_interval=1, trajectory_interval=1,
              beads_in_trajectory=True, contraction=Contraction(HarmonicTrap(3), 1))

    def run(n, ck=None):
        return pimd(atoms, HarmonicTrap(1), steps=n, checkpoint_dir=ck, checkpoint_interval=4 if ck else 0, **kw)

    ref = run(12)
    assert sum(r.exchanges[1] for r in ref) > 0
    run(8, tmp_path)
    for a, b in zip(ref, run(12, tmp_path)):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.log, b.log)
        np.testing.assert_array_equal(a.trajectory[:, :, 0, ::2], 0.0)
        cent = a.trajectory.mean(1)
        e = 0.5 * (a.trajectory ** 2).sum((-1, -2)).mean(1) + (cent ** 2).sum((-1, -2))
        np.testing.assert_allclose(a.log["potential"], e, rtol=2e-14)
        np.testing.assert_allclose(a.centroid_forces, -3 * cent, atol=2e-14)
    atoms[0].positions[0, 0] += 0.5
    with pytest.raises(ValueError, match="fixed coordinate"):
        run(1)
    atoms[0].set_constraint(FixCartesian(0, mask=(True, True, False)))
    with pytest.raises(ValueError, match="fixed coordinate"):
        run(1)


def test_exchange_rejects_different_hamiltonians():
    from turbomace.pimd.forces import Contraction
    from types import SimpleNamespace

    h = hydrogens(2)
    kw = dict(beads=2, temperature=[240, 300], exchange=ReplicaExchange(interval=1), steps=2)
    polar = HarmonicTrap(1)
    polar.is_polar = True
    h[0].info["external_field"] = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd(h, polar, **kw)
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd(h, HarmonicTrap(1), contraction=Contraction(polar, 1), **kw)
    multi = HarmonicTrap(1)
    multi.program = SimpleNamespace(meta={"head": "a", "program_heads": ["a", "b"]})
    h[0].info["head"] = "b"
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd(h, multi, **kw)
    dispersion = HarmonicTrap(1)
    dispersion.dispersion = SimpleNamespace(charges_from_atoms=lambda ats: np.array([a.info["charge"] for a in ats]))
    h[0].info["charge"], h[1].info["charge"] = 0, 1
    with pytest.raises(ValueError, match="identical model inputs"):
        pimd(h, dispersion, **kw)


def test_ipi_remd_harmonic(tmp_path):
    """i-PI's remd changes ensemble labels. Collect each temperature's V and K_cv in chronological order."""
    import os
    import subprocess
    from pathlib import Path
    from ase.units import Bohr, Hartree

    exe = os.environ.get("TM_IPI")
    if not exe or not Path(exe).is_file():
        pytest.skip("set TM_IPI to the i-PI executable")
    temperatures = (240, 270)
    steps, n, k = 800, 12, 2
    atoms = hydrogens(1, n)[0]
    atoms.positions *= 0.01
    (tmp_path / "in.xyz").write_text(
        f"{n}\n# CELL(abcABC): 50 50 50 90 90 90 positions{{angstrom}} cell{{angstrom}}\n"
        + "".join(f"H {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in atoms.positions))
    systems = []
    for t in temperatures:
        systems.append(f"""<system prefix="s{t}"><initialize nbeads="4"><file mode="xyz" units="angstrom">in.xyz</file>
          <velocities mode="thermal" units="kelvin">{t}</velocities></initialize>
          <forces><force forcefield="trap"/></forces><ensemble><temperature units="kelvin">{t}</temperature></ensemble>
          <motion mode="dynamics"><fixcom>False</fixcom><dynamics mode="nvt"><timestep units="femtosecond">0.3</timestep>
          <thermostat mode="pile_l"><tau units="femtosecond">10</tau></thermostat></dynamics></motion></system>""")
    xml = f"""<simulation verbosity="low"><output prefix="sim"><properties stride="4" filename="out">
      [step, ensemble_temperature{{kelvin}}, potential{{electronvolt}}, kinetic_cv{{electronvolt}}]
      </properties></output><total_steps>{steps}</total_steps><prng><seed>213</seed></prng>
      <ffdirect name="trap"><pes>harmonic</pes><parameters>{{ k1: {k * Bohr**2 / Hartree} }}</parameters></ffdirect>
      {''.join(systems)}<smotion mode="remd"><remd><stride>3</stride></remd></smotion></simulation>"""
    (tmp_path / "in.xml").write_text(xml)
    proc = subprocess.run([str(Path(exe).resolve()), "in.xml"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, proc.stderr
    refs = [np.loadtxt(p)[50:] for p in sorted(tmp_path.glob("*.out"))]
    assert len(refs) == 2 and all(len(np.unique(a[:, 1].round())) == 2 for a in refs)
    merged = np.concatenate(refs)
    runs = pimd([atoms.copy(), atoms.copy()], HarmonicTrap(k), beads=4, temperature=temperatures, steps=steps,
                timestep=0.3, log_interval=4, thermostat=PILE(tau=10), seed=42, exchange=ReplicaExchange(3))
    assert runs[0].exchanges[1] > 0
    for t, run in zip(temperatures, runs):
        row = merged[np.isclose(merged[:, 1], t)]
        row = row[np.argsort(row[:, 0])]
        assert len(np.unique(row[:, 0])) == len(row) == len(refs[0])
        for j, field in enumerate(("potential", "kinetic_cv"), 2):
            ref, err, _ = mean_and_error(row[:, j])
            v, se, _ = mean_and_error(run.log[field][50:])
            assert abs(v - ref) < 4 * np.hypot(se, err), (t, field, v, se, ref, err)


def test_each_window_uses_its_own_force_constant(monkeypatch):
    """The same proposed swap has opposite decisions for these two choices of stiffness."""
    from turbomace.pimd import exchange

    monkeypatch.setattr(exchange, "uniforms", lambda keys, *unused: torch.full_like(keys, 0.5, dtype=torch.float64))
    atoms = [Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]) for r in [0.2, 0.3]]
    for kappa, accepted in [(1.0, 0), ([10, 1], 1)]:
        r = pimd(atoms, HarmonicTrap(1), beads=1, steps=1, temperature=300, timestep=1e-4,
                 bias=DistanceRestraint(0, 1, [1.0, 2.0], kappa), exchange=ReplicaExchange(1))
        assert r[0].exchanges == (1, accepted)


@pytest.mark.parametrize("freeze", [True, False])
def test_exchange_stays_on_shared_centroid_surface(freeze):
    from turbomace.pimd.cv import DistanceCV

    atoms = hydrogens(2, 2)
    atoms[1].positions[1] *= -1
    kw = dict(beads=4, temperature=[240, 255], timestep=0.2, seed=2, steps=16, log_interval=1,
              init="free", trajectory_interval=1, exchange=ReplicaExchange(interval=1))
    masks = [np.array([[True, False, True], [False, False, False]]) for _ in atoms]
    cv = DistanceCV([(0, 1)])
    opt = dict(freeze_centroid=masks) if freeze else dict(constrain_centroid=(cv, [0.6, 0.6]))
    out = pimd(atoms, HarmonicTrap(1), **kw, **opt)
    assert out[0].exchanges[1] > 0
    for a in out:
        if freeze:
            np.testing.assert_allclose(a.trajectory[:, 0, ::2], 0.0, atol=1e-12)
            np.testing.assert_allclose(a.centroid_momenta[:, 0, ::2], 0.0, atol=1e-12)
        else:
            np.testing.assert_allclose(cv.value(a.trajectory), 0.6, atol=1e-11)
            np.testing.assert_allclose((a.centroid_momenta * cv.gradient(a.trajectory)).sum((-1, -2)), 0, atol=1e-12)
    if freeze:
        atoms[1].positions[0, 0] = 0.1
    else:
        opt["constrain_centroid"] = (cv, [0.6, 0.8])
    with pytest.raises(ValueError, match="same .*centroid"):
        pimd(atoms, HarmonicTrap(1), **kw, **opt)


@pytest.mark.parametrize("swap", [False, True])
def test_npt_exchange_uses_pv_and_moves_the_cell(swap, tmp_path):
    """An ideal gas has no potential-energy difference; only P0*(V_b-V_a) decides these proposals."""
    atoms = [Atoms("H2", positions=[[1, 1, 1], [2, 1, 1]], cell=np.eye(3) * edge, pbc=True)
             for edge in ([5, 3] if swap else [3, 5])]
    kw = dict(beads=4, temperature=[200, 450], timestep=0.1, seed=2, log_interval=1,
              init="free", trajectory_interval=1, barostat=CentroidBarostat(pressure=1, compressibility=0.02))
    ctrl = pimd(atoms, HarmonicTrap(0), steps=1, **kw)
    ex = ReplicaExchange(interval=1)
    actual = pimd(atoms, HarmonicTrap(0), steps=1, exchange=ex, **kw)
    assert actual[0].exchanges == (1, int(swap))
    for a, source in zip(actual, ctrl[::-1] if swap else ctrl):
        np.testing.assert_array_equal(a.trajectory_cells[-1], source.trajectory_cells[-1])
        np.testing.assert_allclose(a.trajectory[-1], source.trajectory[-1], atol=1e-12)
        assert a.log["volume"][-1] == pytest.approx(np.linalg.det(a.trajectory_cells[-1]))
    full = pimd(atoms, HarmonicTrap(0), steps=10, exchange=ex, **kw)
    pimd(atoms, HarmonicTrap(0), steps=4, exchange=ex, checkpoint_dir=tmp_path, **kw)
    resumed = pimd(atoms, HarmonicTrap(0), steps=10, exchange=ex, checkpoint_dir=tmp_path, **kw)
    for r, f in zip(resumed, full):
        np.testing.assert_array_equal(r.beads, f.beads)
        np.testing.assert_array_equal(r.trajectory_cells, f.trajectory_cells)
        np.testing.assert_array_equal(r.log, f.log)


@pytest.mark.parametrize("skew", [False, True])
def test_npt_umbrella_carries_the_cell_for_minimum_images(skew):
    """A restraint across a box boundary uses the incoming cell for the accepted window's force and virial."""
    from itertools import product

    atoms = [Atoms("H2", positions=[[0.2, 0, 0], [edge - r + 0.2, 0, 0]], cell=np.eye(3) * edge, pbc=True)
             for edge, r in [(5.0, 1.5), (3.0, 0.5)]]
    if skew:
        for at in atoms:
            at.set_cell(at.cell[0, 0] * np.array([[1., 0., 0.], [.85, .35, 0.], [0., 0., 1.]]))
            at.set_scaled_positions([[0., 0., 0.], [.45, .45, 0.]])
    kw = dict(beads=2, temperature=250, timestep=0.05, seed=11, log_interval=1, trajectory_interval=1,
              barostat=CentroidBarostat(pressure=0.5, compressibility=0.03))
    centres, k = [0.5, 1.5], [3, 6]
    ctrl = pimd(atoms, HarmonicTrap(0), steps=1, bias=DistanceRestraint(0, 1, centres, k, pbc=True), **kw)
    res = pimd(atoms, HarmonicTrap(0), steps=3, bias=DistanceRestraint(0, 1, centres, k, pbc=True),
               exchange=ReplicaExchange(1), **kw)
    assert res[0].exchanges == (2, 1)
    for i, r in enumerate(res):
        np.testing.assert_array_equal(r.trajectory_cells[1], ctrl[1 - i].trajectory_cells[-1])
        d = r.trajectory[:, 1] - r.trajectory[:, 0]
        shifts = np.array(list(product(range(-2, 3), repeat=3)))
        images = d[:, None] + shifts @ r.trajectory_cells
        distances = np.linalg.norm(images, axis=2).min(1)
        bias = 0.5 * k[i] * (distances - centres[i]) ** 2
        np.testing.assert_allclose(r.log["bias"], bias, atol=2e-14)


def test_npt_ladder_ideal_gas_volumes():
    """At each temperature a finite ideal gas has V ~ Gamma(N+1, kBT/p0); groups are independent replicates."""
    rng = np.random.default_rng(52)
    n, pairs, p0 = 3, 16, 0.1
    temps = [240, 360] * pairs
    atoms = []
    for t in temps:
        edge = rng.gamma(n + 1, units.kB * t / (p0 * units.GPa)) ** (1 / 3)
        atoms.append(Atoms("H" * n, positions=rng.random((n, 3)) * edge, cell=np.eye(3) * edge, pbc=True))
    groups = [[i, i + 1] for i in range(0, len(atoms), 2)]
    run = pimd(atoms, HarmonicTrap(0), beads=2, temperature=temps, steps=600, timestep=0.4, log_interval=2,
               exchange=ReplicaExchange(2, groups), barostat=CentroidBarostat(p0, compressibility=1 / p0, tau=10),
               init="free", seed=64)
    assert 0 < sum(r.exchanges[1] for r in run) < sum(r.exchanges[0] for r in run)
    for i, t in enumerate(temps[:2]):
        scale = units.kB * t / (p0 * units.GPa)
        vol = np.stack([r.log["volume"] for r in run[i::2]])
        for samples, exact in [(vol, (n + 1) * scale), ((vol - (n + 1) * scale) ** 2, (n + 1) * scale ** 2)]:
            means = samples.mean(axis=1)
            se = np.std(means, ddof=1) / np.sqrt(pairs)
            assert abs(means.mean() - exact) < 4 * se, (t, means.mean(), exact, se)


def test_failed_ladder_keeps_exchange_counts_after_restart(tmp_path):
    from support.pimd_helpers import NaNLater

    atoms = [Atoms(z, positions=[[.1, 0., 0.]]) for z in ("H", "H", "He", "He")]
    opts = dict(beads=2, temperature=[290, 300]*2, structure_ids=[3, 101, 17, 4],
                timestep=.1, steps=12, seed=21, checkpoint_interval=4,
                exchange=ReplicaExchange(interval=1, groups=[[0, 1], [2, 3]]))
    first = pimd(atoms, NaNLater(after=10), checkpoint_dir=tmp_path, **opts)
    assert [r.failed for r in first] == [False, False, True, True]
    assert first[2].exchanges[0] > 0
    resumed = pimd(atoms, NaNLater(after=10), checkpoint_dir=tmp_path, **opts)
    assert [r.exchanges for r in resumed] == [r.exchanges for r in first]
    for a, b in zip(first, resumed):
        assert (a.exchange_balance is None) == (b.exchange_balance is None)
        assert a.exchange_balance is None or _same_balance(a.exchange_balance, b.exchange_balance)
    assert first[2].exchange_balance["downhill"] + first[2].exchange_balance["uphill_acceptance"] > 0


def _same_balance(a, b):
    """Two exchange-balance dicts with the same values (a ``nan`` z-score equals ``nan``)."""
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def exact_acceptance(Ti, Tj, P, n=200_000, seed=0):
    """The exact acceptance ``E[min(1, exp(D))]`` of a swap with mode rescaling between the trap's finite-P paths at
    ``Ti`` and ``Tj``, with its Monte Carlo error: ``n`` pairs of paths drawn from the exact Gaussian normal modes.

    In an orthonormal bead basis (``z_0`` = sqrt(P) times the centroid) the bead sum of the trap energy is
    ``K/2 sum_k |z_k|^2``; a path moving from ``T_old`` to ``T_new`` keeps ``z_0`` and scales the others by
    ``s^2 = beta_new / beta_old`` (Trotter springs), and ``D`` is the module docstring's of
    :mod:`turbomace.pimd.exchange`. The balance ``P(D > 0) = E[exp(D); D < 0]`` holds for these samples to their
    error (checked at P = 8 and 32)."""
    rng = np.random.default_rng(seed)
    bi, bj = 1.0 / (units.kB * Ti), 1.0 / (units.kB * Tj)

    def paths(beta):  # (|z_0|^2, sum_k>0 |z_k|^2) over the 3N coordinates
        wk = frequencies(P) * P / (beta * units.hbar)
        z2 = rng.standard_normal((n, 3 * N, P)) ** 2 * (P / (beta * (K + MH * wk ** 2)))
        return z2[..., 0].sum(1), z2[..., 1:].sum((1, 2))

    (ca, ia), (cb, ib) = paths(bi), paths(bj)
    d = bi / P * 0.5 * K * (ca + ia - cb - bi / bj * ib) + bj / P * 0.5 * K * (cb + ib - ca - bj / bi * ia)
    acc = np.minimum(1.0, np.exp(d))
    return acc.mean(), acc.std() / np.sqrt(n)


def _equilibrium_hydrogens(temps, seed):
    """Walkers of N hydrogens whose centroids are drawn from their exact distribution in the trap at each walker's
    temperature (variance kB T / K per coordinate): the ladder starts at equilibrium, so its swap statistics have no
    start-up transient (from the chain of ``hydrogens``, 0.9 A from the centre, the acceptance per attempt came out
    up to 4 standard errors low over 500 attempts per pair)."""
    rng = np.random.default_rng(1000 + seed)
    return [Atoms("H" * N, positions=rng.normal(0.0, np.sqrt(units.kB * T / K), (N, 3))) for T in temps]


def _ladder_balance(G=8, steps=4000, seed=1):
    """``G`` groups of the four-temperature harmonic ladder at P = 8 with an attempt every 4 steps (500 per pair),
    started at equilibrium: per ladder pair, the mean over groups of (downhill - uphill acceptance) per attempt over
    its standard error; every walker's own z-score; and per group and pair the mean acceptance probability per
    attempt, (downhill + uphill acceptance) / attempts (the attempts' min(1, exp(D)))."""
    groups = [list(range(4 * g, 4 * g + 4)) for g in range(G)]
    temps = list(LADDER) * G
    res = pimd(_equilibrium_hydrogens(temps, seed), HarmonicTrap(K), beads=8, temperature=temps, timestep=0.25,
               steps=steps, seed=seed, init="free", thermostat=PILE(tau=20.0), log_interval=10,
               exchange=ReplicaExchange(interval=4, groups=groups))
    bal = [[res[w].exchange_balance for w in g[:-1]] for g in groups]
    assert all(res[g[-1]].exchange_balance is None for g in groups)
    x = np.array([[(b["downhill"] - b["uphill_acceptance"]) / res[w].exchanges[0] for b, w in zip(row, g)]
                  for row, g in zip(bal, groups)])
    acc = np.array([[(b["downhill"] + b["uphill_acceptance"]) / res[w].exchanges[0] for b, w in zip(row, g)]
                    for row, g in zip(bal, groups)])
    return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(G)), np.array([[b["balance_z"] for b in row] for row in bal]), acc


def test_ladder_exchange_balance(recwarn):
    """The exchange balance of turbomace.md.exchange holds for the path swaps with mode rescaling (a deterministic
    involution with acceptance min(1, exp(D))): on eight groups of the harmonic ladder, P = 8, 500 attempts per pair,
    started at equilibrium, the pooled balance per ladder pair is zero within 5 standard errors (largest |z| over
    three seed sets 1.8; from the earlier chain start 3.4, and 3.1 over six seed sets with two groups of 400 attempts
    at P = 8 and 32), the walkers' own z-scores have a mean square near one (0.74-1.52), and no balance warning is
    raised. The mean acceptance probability per attempt equals the exact value (exact_acceptance: 0.860, 0.863 and
    0.863 for the three pairs) within 5 standard errors (largest |z| over the three seed sets 1.9). Without the mode
    rescaling in D it would be 0.875-0.877, with the scaling inverted 0.870-0.872."""
    pooled, own, acc = _ladder_balance()
    print("pooled", pooled, "mean square of the walkers' z", float((own ** 2).mean()))
    assert np.all(np.abs(pooled) < 5.0), pooled
    assert np.isfinite(own).all() and 0.4 < float((own ** 2).mean()) < 2.5
    exact = np.array([exact_acceptance(a, b, 8) for a, b in zip(LADDER, LADDER[1:])])
    z = (acc.mean(0) - exact[:, 0]) / np.hypot(acc.std(0, ddof=1) / np.sqrt(len(acc)), exact[:, 1])
    print("acceptance", acc.mean(0), "exact", exact[:, 0], "z", z)
    assert np.all(np.abs(z) < 5.0), (acc.mean(0), exact[:, 0], z)
    assert not [w for w in recwarn if "replica exchange walker" in str(w.message)]


def test_ladder_with_a_wrong_rule_fails_the_balance(monkeypatch):
    """The same ladder with swaps accepted at min(1, exp(2 D)): some ladder pair's pooled balance is off by more than
    7 standard errors (smallest largest-|z| over three seed sets 9.0)."""
    import turbomace.md.exchange as rex

    right = rex.metropolis
    monkeypatch.setattr(rex, "metropolis", lambda delta, u: right(2.0 * delta, u))
    pooled, _, _ = _ladder_balance()
    print("pooled", pooled)
    assert np.abs(pooled).max() > 7.0, pooled


def test_ladder_bookkeeping_replays(monkeypatch):
    """Every attempt of a harmonic ladder replayed outside the engine (#736): the paths and momenta just before each
    attempt are recorded and, from them alone, the replay forms the pairs (alternating, as the module docstring
    says), maps each path onto its new temperature (the centroid kept and the deviations from it scaled by
    sqrt(T_old/T_new), the Trotter springs' s^2 = beta_new/beta_old), takes D from the trap's energy and decides
    with the public hash of :func:`turbomace.pimd.exchange.uniforms`. The engine made the same decisions, left the
    paths after the attempt equal to the replayed ones (accepted: the mapped path and the momenta scaled by
    sqrt(T_new/T_old); rejected or unpaired: the same bits), and booked the same attempts, acceptances and exchange
    balance. Accepting at min(1, exp(2 D)), or deciding with the next attempt's draw, fails it."""
    from turbomace.pimd import driver

    P, interval, steps, seed = 4, 5, 1000, 9
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    temps = list(LADDER) * 2
    seen = {}
    original = driver._Run._exchange

    def spy(self, n):
        st = self.state
        assert list(st.walker_ids) == list(range(8)) and np.array_equal(st.offsets, np.arange(9) * N)
        before = st.q.detach().cpu().numpy().copy(), st.p.detach().cpu().numpy().copy()
        original(self, n)
        seen[n] = before + (st.q.detach().cpu().numpy().copy(), st.p.detach().cpu().numpy().copy())

    monkeypatch.setattr(driver._Run, "_exchange", spy)
    res = pimd(hydrogens(8), HarmonicTrap(K), beads=P, temperature=temps, timestep=0.25, steps=steps, seed=seed,
               init="free", thermostat=PILE(tau=20.0), log_interval=interval,
               exchange=ReplicaExchange(interval=interval, groups=groups))
    assert sorted(seen) == list(range(interval, steps + 1, interval))
    beta = 1.0 / (units.kB * np.array(temps))
    atoms = [slice(N * w, N * (w + 1)) for w in range(8)]

    def potential(q):  # the bead sum of the trap's energy
        return 0.5 * K * float((q * q).sum())

    def mapped(q, t_old, t_new):
        c = q.mean(0, keepdims=True)
        return c + np.sqrt(t_old / t_new) * (q - c)

    counts = {g[m]: [0, 0, 0, 0.0] for g in groups for m in range(3)}  # attempts, accepted, downhill, uphill
    margin = np.inf
    for n, (q0, p0, q1, p1) in sorted(seen.items()):
        attempt = n // interval
        moved = set()
        for g, ids in enumerate(groups):
            for m in range((attempt - 1) % 2, len(ids) - 1, 2):
                a, b = ids[m], ids[m + 1]
                qa, qb = q0[:, atoms[a]], q0[:, atoms[b]]
                qa_new, qb_new = mapped(qb, temps[b], temps[a]), mapped(qa, temps[a], temps[b])
                d = (beta[a] / P * (potential(qa) - potential(qa_new))
                     + beta[b] / P * (potential(qb) - potential(qb_new)))
                u = float(uniforms(torch.tensor([(g << 32) + m]), attempt, seed)[0])
                margin = min(margin, abs(u - np.exp(min(d, 0.0))))
                accept = u < np.exp(min(d, 0.0))
                row = counts[a]
                row[0] += 1
                row[1] += accept
                row[2] += d > 0
                row[3] += np.exp(d) if d < 0 else 0.0
                for w, src, t_src, q_new in ((a, b, temps[b], qa_new), (b, a, temps[a], qb_new)):
                    if accept:
                        np.testing.assert_allclose(q1[:, atoms[w]], q_new, rtol=0, atol=1e-12)
                        np.testing.assert_allclose(p1[:, atoms[w]], p0[:, atoms[src]] * np.sqrt(temps[w] / t_src),
                                                   rtol=1e-13, atol=0)
                    else:
                        assert np.array_equal(q1[:, atoms[w]], q0[:, atoms[w]])
                        assert np.array_equal(p1[:, atoms[w]], p0[:, atoms[w]])
                    moved.add(w)
        for w in set(range(8)) - moved:
            assert np.array_equal(q1[:, atoms[w]], q0[:, atoms[w]]) and np.array_equal(p1[:, atoms[w]], p0[:, atoms[w]])
    assert margin > 1e-9, margin  # no decision this close to its threshold, where rounding could flip it
    for w, (tried, accepted, down, up) in counts.items():
        assert res[w].exchanges == (tried, accepted), (w, res[w].exchanges, tried, accepted)
        bal = res[w].exchange_balance
        assert bal["downhill"] == down and bal["uphill_acceptance"] == pytest.approx(up, rel=1e-10), (w, bal, down, up)
    assert 0.3 < sum(c[1] for c in counts.values()) / sum(c[0] for c in counts.values()) < 1.0
