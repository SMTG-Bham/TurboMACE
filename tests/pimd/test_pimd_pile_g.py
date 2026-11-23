"""PILE-G: global stochastic velocity rescaling of the centroid (#530).

``PILE(tau, centroid="global")`` keeps PILE's Langevin thermostats on the internal modes and rescales each walker's
centroid momenta together (Bussi, Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007); Ceriotti et al.,
J. Chem. Phys. 133, 124104 (2010)). The centroid kinetic energy of ``N_f`` free centroid coordinates is then
canonical, a gamma distribution with mean ``N_f kB T/2`` and variance ``N_f (kB T)^2/2``, and the static averages
are PILE-L's, while each atom's centroid velocity is disturbed far less than by a local Langevin thermostat.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import PILE, DistanceCV, mean_and_error, pimd
from turbomace.pimd.normal_modes import frequencies
from turbomace.pimd.thermostats import thermostat_from_dict

torch.set_default_dtype(torch.float64)

K, MH = 1.0, 1.008


def hydrogens(n_walkers, n_atoms, spacing=0.3):
    return [Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)) + spacing * np.arange(n_atoms)[:, None])
            for _ in range(n_walkers)]


def centroid_kinetic(r):
    """Kinetic energy of the centroid momenta at every frame (eV)."""
    m = r.atoms.get_masses()
    return (r.centroid_momenta ** 2 / (2 * m[None, :, None])).sum((1, 2))


def component(P, T, m=MH, k=K):
    beta = 1.0 / (units.kB * T)
    wk = frequencies(P) * P / (beta * units.hbar)
    return 0.5 * k * np.sum(1.0 / (beta * m * (k / m + wk ** 2)))


def walker_mean(series, skip=0):
    stats = [mean_and_error(s, skip=skip) for s in series]
    return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)


def test_centroid_kinetic_energy_is_canonical_and_statics_are_pile_l():
    """Trapped hydrogens (P = 8, 300 K, tau = 10 fs): the centroid kinetic energy has the canonical mean and
    variance of its 24 coordinates, and the kinetic and potential energies match the exact finite-P values, as with
    PILE-L."""
    P, T, n, W = 8, 300.0, 8, 8
    res = pimd(hydrogens(W, n), HarmonicTrap(K), beads=P, temperature=T, timestep=0.5, steps=8000, seed=9,
               thermostat=PILE(tau=10.0, centroid="global"), init="free", log_interval=10, trajectory_interval=5)
    kt, nf = units.kB * T, 3 * n
    kc = [centroid_kinetic(r) for r in res]
    mean, err = walker_mean(kc, skip=200)
    assert abs(mean - 0.5 * nf * kt) < 4 * err and err < 0.02 * 0.5 * nf * kt
    var, verr = walker_mean([(x - 0.5 * nf * kt) ** 2 for x in kc], skip=200)
    assert abs(var - 0.5 * nf * kt * kt) < 4 * verr and verr < 0.1 * 0.5 * nf * kt * kt
    e1 = component(P, T)
    for name in ("kinetic_cv", "potential"):
        m, e = walker_mean([r.log[name] for r in res], skip=100)
        assert abs(m - 3 * n * e1) < 4 * e and e < 0.02 * 3 * n * e1, name


def test_centroid_velocities_are_disturbed_less_than_by_pile_l():
    """Free hydrogens (no forces; the centroid moves ballistically without a thermostat): at a lag of two
    relaxation times the centroid velocity autocorrelation keeps most of its value under PILE-G and drops to about
    exp(-2) under PILE-L."""
    tau, lag = 20.0, 80  # steps of 0.5 fs: 2 tau
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=600, seed=3, init="free", log_interval=100,
              trajectory_interval=1)

    def vacf(thermostat):
        res = pimd(hydrogens(4, 32), HarmonicTrap(0.0), thermostat=thermostat, **kw)
        v = np.concatenate([r.centroid_momenta / MH for r in res], axis=1)  # [frames, atoms, 3]
        c0 = np.mean(np.sum(v[:-lag] * v[:-lag], -1))
        return np.mean(np.sum(v[:-lag] * v[lag:], -1)) / c0

    assert vacf(PILE(tau=None)) == pytest.approx(1.0, abs=1e-9)
    assert vacf(PILE(tau=tau, centroid="global")) > 0.8
    assert vacf(PILE(tau=tau)) < 0.3


def test_limits_batching_and_restarts(tmp_path):
    """``tau=None`` is PILE(tau=None) bit for bit and a huge ``tau`` follows it closely; a walker gives the same bits
    alone and in a batch (the noise is keyed by walker and atom); a crashed run restarts bit for bit."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=100, seed=4, init="free", log_interval=10)
    walkers = hydrogens(3, 4)
    none = pimd(walkers, HarmonicTrap(K), thermostat=PILE(tau=None), **kw)
    glob = pimd(walkers, HarmonicTrap(K), thermostat=PILE(tau=None, centroid="global"), **kw)
    huge = pimd(walkers, HarmonicTrap(K), thermostat=PILE(tau=1e15, centroid="global"), **kw)
    for a, b, c in zip(none, glob, huge):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_allclose(c.beads, a.beads, rtol=0, atol=1e-6)
    therm = PILE(tau=10.0, centroid="global")
    batch = pimd(walkers, HarmonicTrap(K), thermostat=therm, **kw)
    alone = pimd(walkers[2], HarmonicTrap(K), thermostat=therm, structure_ids=[2], **kw)
    np.testing.assert_array_equal(alone.beads, batch[2].beads)
    assert np.abs(batch[2].beads - none[2].beads).max() > 1e-3
    d = tmp_path / "run"
    with pytest.raises(Crash):
        pimd(walkers, crash_after(HarmonicTrap(K), 70), thermostat=therm, checkpoint_dir=d, checkpoint_interval=20,
             **kw)
    again = pimd(walkers, HarmonicTrap(K), thermostat=therm, checkpoint_dir=d, **kw)
    for a, b in zip(batch, again):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.log["conserved"], a.log["conserved"])
    with pytest.raises(ValueError, match="thermostat"):
        pimd(walkers, HarmonicTrap(K), thermostat=PILE(tau=10.0), checkpoint_dir=d, **dict(kw, steps=120))


def test_conserved_quantity_counts_the_rescaling_heat():
    """The rescaling's energy goes into ``heat``, so the logged ``conserved`` fluctuates far less than the kinetic
    energy it exchanges, as with PILE-L."""
    kw = dict(beads=8, temperature=300.0, timestep=0.25, steps=800, seed=2, init="free", log_interval=5)
    for therm in (PILE(tau=10.0, centroid="global"), PILE(tau=10.0)):
        r = pimd(hydrogens(1, 8)[0], HarmonicTrap(K), thermostat=therm, **kw)
        heat = r.log["conserved"] - r.log["kinetic_md"] - r.log["spring"] - 8 * r.log["potential"]
        assert np.std(r.log["conserved"]) < 0.02 * np.std(heat), therm


def test_fixed_and_frozen_coordinates_are_not_counted():
    """With fixed atoms and a frozen centroid coordinate the rescaled kinetic energy has the canonical mean of the
    remaining centroid coordinates, and the fixed atoms stay in place."""
    T, n, W = 300.0, 6, 8
    walkers = hydrogens(W, n)
    for w in walkers:
        w.set_constraint(FixAtoms([4, 5]))
    frozen = np.zeros((n, 3), dtype=bool)
    frozen[0, 2] = True
    res = pimd(walkers, HarmonicTrap(K), beads=4, temperature=T, timestep=0.5, steps=4000, seed=5,
               thermostat=PILE(tau=10.0, centroid="global"), init="free", log_interval=50, trajectory_interval=5,
               freeze_centroid=[frozen] * W)
    nf = 3 * 4 - 1
    mean, err = walker_mean([centroid_kinetic(r) for r in res], skip=100)
    assert abs(mean - 0.5 * nf * units.kB * T) < 4 * err and err < 0.03 * 0.5 * nf * units.kB * T
    for w, r in zip(walkers, res):
        np.testing.assert_array_equal(r.beads[:, 4:], np.broadcast_to(w.positions[4:], (4, 2, 3)))


def test_configuration_and_refusals():
    """``centroid`` is checked and round-trips through the configuration; a PILE-L record is unchanged (no
    ``centroid`` key, so older checkpoints restart); ``constrain_centroid`` is refused with PILE-G."""
    g = PILE(tau=10.0, centroid="global")
    assert thermostat_from_dict(g.to_dict()) == g and g.to_dict()["centroid"] == "global"
    assert "centroid" not in PILE(tau=10.0).to_dict()
    assert thermostat_from_dict({"type": "PILE", "tau": 10.0, "pile_lambda": 1.0}) == PILE(tau=10.0)
    with pytest.raises(ValueError, match="centroid"):
        PILE(tau=10.0, centroid="sideways")
    with pytest.raises(ValueError, match="global"):
        pimd(hydrogens(1, 2)[0], HarmonicTrap(K), beads=2, steps=1, thermostat=g,
             constrain_centroid=(DistanceCV([(0, 1)]), 0.3))


@pytest.mark.slow
def test_liquid_diffusion_is_closer_to_the_unthermostatted_value():
    """LJ liquid argon (108 atoms, 110 K, P = 4): with tau = 50 fs the centroid diffusion coefficient under PILE-G stays
    within errors of the one without a centroid thermostat, while PILE-L lowers it several-fold."""
    from ase.build import bulk

    from support.relax_helpers import LJModel

    liq = bulk("Ar", "fcc", a=5.9, cubic=True) * (3, 3, 3)
    liq.rattle(0.05, seed=1)
    kw = dict(beads=4, temperature=110.0, timestep=4.0)
    eq = pimd([liq.copy() for _ in range(4)], LJModel(), steps=1500, seed=1, thermostat=PILE(tau=100.0),
              log_interval=100, init="free", **kw)
    starts = [r.beads for r in eq]

    def diffusion(thermostat):
        res = pimd([liq.copy() for _ in range(4)], LJModel(), steps=2500, seed=2, thermostat=thermostat,
                   initial_beads=starts, trajectory_interval=5, log_interval=100, **kw)
        lags = np.arange(25, 201, 25)
        ds = []
        for r in res:
            x = r.trajectory
            msd = [np.mean(np.sum((x[k:] - x[:-k]) ** 2, -1)) for k in lags]
            ds.append(np.polyfit(lags * 20.0, msd, 1)[0] / 6)
        return np.mean(ds), np.std(ds, ddof=1) / np.sqrt(len(ds))

    free, e0 = diffusion(PILE(tau=None))
    glob, eg = diffusion(PILE(tau=50.0, centroid="global"))
    local, el = diffusion(PILE(tau=50.0))
    assert abs(glob - free) < 4 * np.hypot(eg, e0), (glob, free)
    assert local < 0.3 * free
