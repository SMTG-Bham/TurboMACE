"""A fixed centroid centre of mass (ASE's ``FixCom``) in path-integral runs.

A pair of atoms joined by a harmonic spring separates into a free centre of mass and a relative oscillator of the
reduced mass, whose finite-P averages are exact. With ``FixCom`` the centroid centre of mass stays put, the kinetic
estimators give the relative motion's kinetic energy (without the centre of mass's ``(3/2) kB T``), each atom gets the
share ``m_j/M`` of it, the temperature counts three fewer bead momenta, and a molecule alone in a box has no
centroid-virial pressure.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixCom

from support.exact_refs import trap_potential, walker_mean
from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from support.tolerances import assert_batch_equal
from turbomace import units
from turbomace.pimd import (PILE, CentroidBarostat, DistanceCV, DistanceRestraint, ReplicaExchange, isotope_fep,
                            isotope_free_energy, pimd, quantum_excess_free_energy, rpmd, rpmd_rate)
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.forces import Contraction

torch.set_default_dtype(torch.float64)

K, MH, MD = 1.0, 1.008, 2.01410178
MASSES = np.array([MH, MD])
T = 300.0


class PairSpring(HarmonicTrap):
    """``k/2 |r_2 - r_1|^2`` between the first two atoms of every system (no other terms): translation invariant.
    Without minimum images: periodic only while the pair stays clear of the cell's faces (as with ``FixCom``)."""

    def __init__(self, k=K):
        super().__init__(1.0)
        self.kp = k

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        n = len(system)
        first = torch.full((n_systems,), n, dtype=torch.long, device=positions.device).scatter_reduce(
            0, system.long(), torch.arange(n, device=positions.device), reduce="amin")
        d = positions[first + 1] - positions[first]
        f2 = -self.kp * d  # the force on the second atom
        f = torch.zeros_like(positions)
        f.index_add_(0, first + 1, f2)
        f.index_add_(0, first, -f2)
        out = {"energy": 0.5 * self.kp * (d * d).sum(1), "forces": f}
        if virial:
            out["dE_dstrain"] = d[:, :, None] * (-f2)[:, None, :]
        return out


def pairs(count, fix=True, cell=None):
    out = []
    for i in range(count):
        a = Atoms("H2", positions=[[0.1 * i, 0.0, 0.0], [0.1 * i + 0.7, 0.2, 0.0]])
        if cell is not None:
            a.positions += 0.5 * cell
            a.cell, a.pbc = np.eye(3) * cell, True
        if fix:
            a.set_constraint(FixCom())
        out.append(a)
    return out


def relative_potential(P, ratios=None):
    """The relative oscillator's exact finite-P potential, equal to its centroid-virial kinetic energy: Trotter
    springs, or the frequency ratios of Eco springs."""
    return 3 * trap_potential(P, MH * MD / (MH + MD), K, T, ratios)


def centroid_com(r):
    return (MASSES[:, None] * r.trajectory).sum(1) / MASSES.sum()


def pooled(res, name, skip):
    return walker_mean([r.log[name] for r in res], skip=skip)


# slow with Eco springs (#741): the FixCom projection does not depend on the springs, and the Eco averages are
# checked in test_pimd_eco.py. PILE-G with other masses of the momenta is slow too: PILE-L covers the projection.
@pytest.mark.parametrize("centroid, splitting, scheme, moving", [
    ("local", "obabo", "trotter", None), ("global", "bcocb", "trotter", None),
    ("local", "bcocb", "trotter", np.array([5.0, 3.0])),
    pytest.param("global", "obabo", "trotter", np.array([5.0, 3.0]), marks=pytest.mark.slow),
    pytest.param("local", "obabo", "eco", None, marks=pytest.mark.slow)])
def test_relative_motion_is_exact(centroid, splitting, scheme, moving):
    """H-D pairs (P = 8, 300 K) with PILE-L or PILE-G, Trotter or Eco springs: the potential, both kinetic
    estimators and the temperature are the relative oscillator's exact values within errors, each atom's kinetic
    energy is its share ``m_j/M`` of the relative one (and the trace of its tensor), and the centroid centre of mass
    does not move. Other masses ``moving`` of the momenta change none of this: the centre and the shares are those of
    the physical masses."""
    P = 8
    eco = dict(path_integral="eco", omega_max=4000.0) if scheme == "eco" else {}
    # The slow PILE-G case with heavier momenta has a long potential-energy correlation time. Eight pairs
    # give a 2.28% standard error after including the vibrational tail. Keep the 2% limit and sample more pairs.
    walkers = 24 if centroid == "global" and moving is not None else 8
    res = pimd(pairs(walkers), PairSpring(), beads=P, temperature=T, timestep=0.5, steps=12000, seed=3, init="free",
               masses=[MASSES] * walkers, thermostat=PILE(tau=50.0, centroid=centroid), splitting=splitting,
               log_interval=5, trajectory_interval=5, kinetic_cv_tensors=True, sampling_masses=moving, **eco)
    exact = relative_potential(P, eco_fit(P, reduced_cutoff(4000.0, T)).ratios if eco else None)
    for name, bound in (("potential", 0.02), ("kinetic_cv", 0.02), ("kinetic_prim", 0.05)):  # prim: noisier
        mean, err = pooled(res, name, 200)
        assert abs(mean - exact) < 4 * err and err < bound * exact, (name, mean, exact, err)
    mean, err = pooled(res, "temperature", 200)
    assert abs(mean - T) < 4 * err and err < 0.01 * T, (mean, err)
    k_atoms = np.concatenate([r.kinetic_cv_atoms[200:] for r in res])
    share = np.array([MD, MH]) / (MH + MD)
    np.testing.assert_allclose(k_atoms.mean(0), share * exact, rtol=0.03)
    for r in res:
        np.testing.assert_allclose(np.trace(r.kinetic_cv_tensors, axis1=2, axis2=3), r.kinetic_cv_atoms, rtol=1e-12,
                                   atol=1e-15)
    assert len(res) == walkers
    for r, a in zip(res, pairs(walkers)):
        com = centroid_com(r)
        start = (MASSES[:, None] * a.positions).sum(0) / MASSES.sum()
        np.testing.assert_allclose(com, np.broadcast_to(start, com.shape), atol=1e-12)
        drift = r.centroid_momenta if moving is None else r.centroid_momenta * (MASSES / moving)[:, None]
        np.testing.assert_allclose(drift.sum(1), 0.0, atol=1e-12)
    assert res[0].config["fix_com"] == list(range(walkers))


def test_without_fix_com_the_centre_of_mass_counts():
    """The same pairs without ``FixCom``: the kinetic estimators add the free centre of mass's ``(3/2) kB T``."""
    P = 8
    res = pimd(pairs(8, fix=False), PairSpring(), beads=P, temperature=T, timestep=0.5, steps=6000, seed=3,
               init="free", masses=[MASSES] * 8, thermostat=PILE(tau=50.0), log_interval=5)
    exact = relative_potential(P) + 1.5 * units.kB * T
    mean, err = pooled(res, "kinetic_cv", 200)
    assert abs(mean - exact) < 4 * err, (mean, exact, err)
    assert res[0].config["fix_com"] is None


def test_no_pressure_from_a_fixed_molecule():
    """One pair alone in a periodic box with ``FixCom`` and ``log_stress``: its relative motion's kinetic and virial
    terms cancel, so the centroid-virial pressure vanishes within errors (the centre of mass's share, which
    ``FixCom`` removes, would add the ideal gas's ``kB T / V`` of one molecule, about twenty times the error)."""
    cell = 10.0
    res = pimd(pairs(8, cell=cell), PairSpring(), beads=8, temperature=T, timestep=0.5, steps=6000, seed=8,
               init="free", masses=[MASSES] * 8, thermostat=PILE(tau=50.0), log_interval=5, log_stress=True)
    mean, err = pooled(res, "pressure_cv", 100)
    ideal = units.kB * T / cell ** 3 / units.GPa
    assert abs(mean) < 4 * err and err < 0.07 * ideal, (mean, err, ideal)


def test_dynamics_conserve_and_repeat(tmp_path, monkeypatch):
    """Without a thermostat the conserved quantity stays flat and the centroid centre of mass still; a walker
    without ``FixCom`` run beside one with it gives its bits alone (on macOS to rounding); a crashed run
    restarts bit for bit, and speculative chunks give the single-step bits."""
    nve = pimd(pairs(2), PairSpring(), beads=8, temperature=T, timestep=0.25, steps=2000, seed=5, init="free",
               masses=[MASSES] * 2, thermostat=None, log_interval=5, trajectory_interval=50)
    for r in nve:
        drift = np.ptp(r.log["conserved"])
        assert drift < 0.02 * np.std(r.log["potential"]), drift
        np.testing.assert_allclose(np.ptp(centroid_com(r), axis=0), 0.0, atol=1e-12)
    mixed = pairs(1) + pairs(1, fix=False)
    kw = dict(beads=4, temperature=T, timestep=0.5, steps=60, seed=6, init="free", thermostat=PILE(tau=20.0),
              log_interval=5)
    both = pimd(mixed, PairSpring(), masses=[MASSES] * 2, **kw)
    alone = pimd(mixed[1:], PairSpring(), masses=[MASSES], structure_ids=[1], **kw)
    assert_batch_equal(both[1].beads, alone[0].beads)
    assert_batch_equal(both[1].log, alone[0].log)
    assert both[0].config["fix_com"] == [0]
    ref = pimd(pairs(2), PairSpring(), masses=[MASSES] * 2, **kw)
    d = tmp_path / "crash"
    with pytest.raises(Crash):
        pimd(pairs(2), crash_after(PairSpring(), 50), masses=[MASSES] * 2, checkpoint_dir=d, checkpoint_interval=20,
             **kw)
    again = pimd(pairs(2), PairSpring(), masses=[MASSES] * 2, checkpoint_dir=d, **kw)
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.log, a.log)
    with pytest.raises(ValueError, match="fix_com"):
        pimd(pairs(2, fix=False), PairSpring(), masses=[MASSES] * 2, checkpoint_dir=d, **kw)
    single = None
    for sync in (1, 16):
        monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
        runs, stats = pimd(pairs(2), PairSpring(), masses=[MASSES] * 2, return_stats=True, **kw)
        if single is None:
            single = runs
        else:
            assert stats.chunks > 0
            for a, b in zip(single, runs):
                np.testing.assert_array_equal(b.beads, a.beads)
                np.testing.assert_array_equal(b.log, a.log)


def test_rpmd_and_exchange_keep_the_centre_of_mass():
    """``rpmd`` trajectories and a temperature ladder with replica exchange (every walker with ``FixCom``) keep each
    walker's centroid centre of mass and total centroid momentum."""
    hd = pairs(1)[0]
    hd.set_masses(MASSES)
    corr = rpmd(hd, PairSpring(), beads=4, trajectories=2, steps=40, equilibration=40, max_lag=5)
    start = (MASSES[:, None] * pairs(1)[0].positions).sum(0) / MASSES.sum()
    for run in corr.runs:
        np.testing.assert_allclose((MASSES[:, None] * run.beads.mean(0)).sum(0) / MASSES.sum(), start, atol=1e-12)
        np.testing.assert_allclose(run.bead_momenta.mean(0).sum(0), 0.0, atol=1e-12)
    same = [pairs(1)[0] for _ in range(4)]  # the walkers swap paths, each keeping its centre of mass
    res = pimd(same, PairSpring(), beads=4, temperature=[300.0, 330.0, 363.0, 400.0], timestep=0.5, steps=200,
               seed=2, init="free", masses=[MASSES] * 4, thermostat=PILE(tau=20.0), log_interval=10,
               trajectory_interval=10, exchange=ReplicaExchange(interval=10))
    assert sum(r.exchanges[1] for r in res) > 0
    for r in res:
        com = centroid_com(r)
        np.testing.assert_allclose(com, np.broadcast_to(start, com.shape), atol=1e-12)
        np.testing.assert_allclose(r.bead_momenta.mean(0).sum(0), 0.0, atol=1e-12)


def test_bias_and_contraction_keep_the_centre_of_mass():
    """With a distance restraint between the pair (a centroid bias) or a contracted correction, the centroid centre
    of mass stays put and the total centroid momentum stays zero."""
    kw = dict(beads=4, temperature=T, timestep=0.5, steps=100, seed=4, init="free", masses=[MASSES] * 2,
              thermostat=PILE(tau=20.0), log_interval=10, trajectory_interval=10)
    starts = [(MASSES[:, None] * a.positions).sum(0) / MASSES.sum() for a in pairs(2)]
    for extra in (dict(bias=DistanceRestraint(0, 1, [0.6, 0.8], 2.0)),
                  dict(contraction=Contraction(PairSpring(1.5), beads=2))):
        res = pimd(pairs(2), PairSpring(), **kw, **extra)
        for r, start in zip(res, starts):
            com = centroid_com(r)
            np.testing.assert_allclose(com, np.broadcast_to(start, com.shape), atol=1e-12)
            np.testing.assert_allclose(r.bead_momenta.mean(0).sum(0), 0.0, atol=1e-12)
            assert np.isfinite(r.log["kinetic_cv"]).all()


def test_refusals():
    """``FixCom`` on a single atom, or with a barostat, ``freeze_centroid``, ``constrain_centroid`` or mixed replica
    exchange is refused, as are the isotope drivers, ``rpmd_rate`` and Takahashi-Imada reweighting."""
    one = Atoms("H", positions=[[0, 0, 0]])
    one.set_constraint(FixCom())
    with pytest.raises(ValueError, match="single atom"):
        pimd(one, PairSpring(), beads=2, steps=1)
    with pytest.raises(ValueError, match="barostat"):
        pimd(pairs(1, cell=8.0), PairSpring(), beads=2, steps=1, barostat=CentroidBarostat())
    with pytest.raises(ValueError, match="freeze_centroid"):
        pimd(pairs(1), PairSpring(), beads=2, steps=1, freeze_centroid=[np.zeros((2, 3), dtype=bool)])
    with pytest.raises(ValueError, match="constrain_centroid"):
        pimd(pairs(1), PairSpring(), beads=2, steps=1, constrain_centroid=(DistanceCV([(0, 1)]), 0.7))
    with pytest.raises(ValueError, match="every structure or on none"):
        pimd(pairs(1) + pairs(1, fix=False), PairSpring(), beads=2, steps=1, temperature=[300.0, 330.0],
             exchange=ReplicaExchange())
    a = pairs(1)[0]
    with pytest.raises(ValueError, match="FixCom"):
        isotope_fep(a, PairSpring(), {"H": MD}, beads=2, steps=10)
    with pytest.raises(ValueError, match="FixCom"):
        isotope_free_energy(a, PairSpring(), {"H": MD}, beads=2, steps=10)
    with pytest.raises(ValueError, match="FixCom"):
        quantum_excess_free_energy(a, PairSpring(), beads=2, steps=10)
    with pytest.raises(ValueError, match="constraints"):
        rpmd_rate(a, PairSpring(), atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=2)
    r = pimd(a, PairSpring(), beads=2, steps=20, log_interval=5)
    with pytest.raises(ValueError, match="FixCom"):
        r.mean("potential", reweight="ti")
