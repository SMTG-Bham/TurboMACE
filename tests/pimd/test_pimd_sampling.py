"""Stage 1 of the path-integral code: PILE-L sampling, estimators, isotopes, restarts.

The harmonic trap has exact finite-P answers. With ``omega^2 = k/m`` and ``omega_k = 2 omega_P sin(pi k/P)``, each
Cartesian component of a bead has ``<q^2> = sum_k 1/(beta m (omega^2 + omega_k^2))``; the potential and the
centroid-virial (and primitive) kinetic energies are both ``m omega^2 <q^2>/2`` per component; the centroid has the
classical variance ``1/(beta m omega^2)`` at any P; and the squared radius of gyration is the internal-mode part
``sum_{k>0}`` of ``<q^2>`` per component. As P grows ``<q^2>`` tends to ``hbar/(2 m omega) coth(beta hbar omega/2)``.
"""

import json
import warnings

import numpy as np
import pytest
import torch
from ase import Atoms

from support.exact_refs import quantum_q2, trap_q2, walker_mean
from support.pimd_helpers import Crash, HarmonicTrap, NaNLater, RunawayLater, crash_after, hydrogens
from support.relax_helpers import LJCalculator, LJModel, argon_cluster
from turbomace import TurboMACEWarning, units
from turbomace.pimd import PILE, checkpoint, mean_and_error, pimd, pooled_mean, read_log
from turbomace.pimd.rpmd import C_CM_PER_FS

torch.set_default_dtype(torch.float64)

K_TRAP = 1.0  # eV/A^2: beta hbar omega = 2.5 for H at 300 K


def test_exact_finite_p_values_converge_to_quantum():
    m, T = 1.008, 300.0
    q2 = [trap_q2(P, m, K_TRAP, T)[0] for P in (1, 8, 32, 128, 512)]
    assert q2[0] == pytest.approx(units.kB * T / K_TRAP, rel=1e-12)  # classical
    assert all(a < b for a, b in zip(q2, q2[1:]))  # quantum spread grows with P
    assert q2[-1] == pytest.approx(quantum_q2(m, K_TRAP, T), rel=2e-5)


def test_harmonic_trap_matches_exact_finite_p():
    """Bead variance, potential, both kinetic estimators, total energy, centroid variance and radius of gyration of
    128 independent hydrogens in a harmonic trap match their exact finite-P values (P = 16; P = 1 is sampled by
    test_classical_langevin_kinetic_energy and integrated by test_classical_limit_is_velocity_verlet)."""
    T, m, P = 300.0, 1.008, 16
    W, n = 16, 8
    steps, discard = 12000, 1000
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=steps,
               thermostat=PILE(tau=20.0), seed=11, init="free", log_interval=5, trajectory_interval=20)
    q2, c2, i2 = trap_q2(P, m, K_TRAP, T)
    per_atom_v = 3 * 0.5 * K_TRAP * q2
    d = discard // 5
    pot = np.mean([r.log["potential"][d:] for r in res]) / n
    kcv = np.mean([r.log["kinetic_cv"][d:] for r in res]) / n
    kpr = np.mean([r.log["kinetic_prim"][d:] for r in res]) / n
    tot = np.mean([r.log["energy"][d:] for r in res]) / n
    tmp = np.mean([r.log["temperature"][d:] for r in res])
    assert pot == pytest.approx(per_atom_v, rel=0.025)
    assert kcv == pytest.approx(per_atom_v, rel=0.025)
    assert kpr == pytest.approx(per_atom_v, rel=0.04)
    assert tot == pytest.approx(2 * per_atom_v, rel=0.025)
    assert tmp == pytest.approx(T, rel=0.02)
    f = discard // 20
    cent = np.concatenate([r.trajectory[f:] for r in res])
    assert np.mean(cent ** 2) == pytest.approx(c2, rel=0.03)
    rg2 = np.concatenate([r.rgyr[f:] ** 2 for r in res])
    assert np.mean(rg2) == pytest.approx(3 * i2, rel=0.025)


def test_isotope_masses():
    """Deuterium set by element symbol keeps the atomic numbers; masses by array and by atomic number give the same
    run (the sampled energies of isotopes are checked below and in test_pimd_isotopes.py)."""
    P, n = 8, 8
    md = 2.01410178
    res = pimd(hydrogens(2, n), HarmonicTrap(K_TRAP), beads=P, steps=20, seed=3, masses={"H": md})
    assert np.allclose(res[0].atoms.get_masses(), md) and (res[0].atoms.numbers == 1).all()
    by_array = pimd(hydrogens(1, n)[0], HarmonicTrap(K_TRAP), beads=P, steps=20, seed=3, masses=[np.full(n, md)])
    by_dict = pimd(hydrogens(1, n)[0], HarmonicTrap(K_TRAP), beads=P, steps=20, seed=3, masses={1: md})
    np.testing.assert_array_equal(by_array.beads, by_dict.beads)


def test_per_atom_kinetic_energy_of_mixed_isotopes():
    """The per-atom centroid-virial kinetic energy at the trajectory frames separates H from D in the same walker
    (each at its exact finite-P value), and every frame's atoms sum to the logged ``kinetic_cv`` of that step."""
    T, P, W, n = 300.0, 8, 16, 8
    md = 2.01410178
    masses = np.where(np.arange(n) % 2 == 0, 1.008, md)  # H, D, H, D, ...
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=10000,
               thermostat=PILE(tau=20.0), seed=5, init="free", masses=[masses] * W, log_interval=10,
               trajectory_interval=10)
    for r in res:
        assert r.kinetic_cv_atoms.shape == (len(r.trajectory_steps), n)
        log = r.log[np.isin(r.log["step"], r.trajectory_steps)]
        np.testing.assert_allclose(r.kinetic_cv_atoms.sum(1), log["kinetic_cv"], rtol=1e-12, atol=1e-12)
    k = np.concatenate([r.kinetic_cv_atoms[100:] for r in res])
    for m, cols in ((1.008, k[:, 0::2]), (md, k[:, 1::2])):
        assert cols.mean() == pytest.approx(1.5 * K_TRAP * trap_q2(P, m, K_TRAP, T)[0], rel=0.025)
    assert k[:, 0::2].mean() > 1.1 * k[:, 1::2].mean()  # the lighter isotope has the larger kinetic energy


def test_initial_beads_and_centroid_momenta():
    """``initial_beads`` starts every walker on the given paths (frame 0 is their centroid, bead for bead with
    ``beads_in_trajectory``) with fresh momenta: the centroid momenta at step 0 have the classical variance ``m kB T``
    per component. Wrong shapes are rejected."""
    T, P, W, n = 300.0, 8, 32, 8
    prep = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=200,
                thermostat=PILE(tau=20.0), seed=1, init="free")
    starts = [r.beads for r in prep]
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=4, seed=2,
               thermostat=None, initial_beads=starts, trajectory_interval=1, beads_in_trajectory=True)
    for r, q0 in zip(res, starts):
        np.testing.assert_array_equal(r.trajectory[0], q0)
        assert r.centroid_momenta.shape == (5, n, 3)
        np.testing.assert_allclose(r.centroid_momenta[-1], r.bead_momenta.mean(0), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(r.atoms.get_momenta(), r.centroid_momenta[-1], rtol=1e-13, atol=1e-13)
    p0 = np.concatenate([r.centroid_momenta[0] for r in res])
    assert np.mean(p0 ** 2) == pytest.approx(1.008 * units.kB * T, rel=0.1)
    with pytest.raises(ValueError, match="initial_beads"):
        pimd(hydrogens(2, n), HarmonicTrap(K_TRAP), beads=P, steps=1, initial_beads=starts[:1])
    with pytest.raises(ValueError, match="shape"):
        pimd(hydrogens(1, n), HarmonicTrap(K_TRAP), beads=P, steps=1, initial_beads=[starts[0][:4]])


def test_frozen_centroid_coordinates(tmp_path):
    """``freeze_centroid`` keeps the frozen centroid coordinates fixed while the internal modes and the other
    coordinates are sampled; in a harmonic trap the bead-averaged force along a frozen coordinate is exactly
    ``-k x0`` at every frame (the centroid free-energy gradient), and the free components keep the classical centroid
    variance."""
    T, P, W, n, x0 = 300.0, 8, 16, 4, 0.3
    starts = []
    for w in range(W):
        q = np.repeat(hydrogens(1, n)[0].positions[None], P, 0)  # distinct atoms (no coincident pairs)
        q[:, :, 0] = x0
        starts.append(q)
    mask = np.zeros((n, 3), dtype=bool)
    mask[:, 0] = True
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=4000,
               thermostat=PILE(tau=20.0), seed=6, initial_beads=starts, freeze_centroid=[mask] * W,
               trajectory_interval=10)
    for r in res:
        np.testing.assert_allclose(r.trajectory[:, :, 0], x0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(r.centroid_momenta[:, :, 0], 0.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(r.centroid_forces[:, :, 0], -K_TRAP * x0, rtol=0, atol=1e-10)
        assert r.beads[:, :, 0].std() > 0.01  # the internal modes along x still move
    yz = np.concatenate([r.trajectory[50:, :, 1:] for r in res])
    assert np.mean(yz ** 2) == pytest.approx(units.kB * T / K_TRAP, rel=0.06)
    pimd(hydrogens(1, n)[0], HarmonicTrap(K_TRAP), beads=P, steps=2, freeze_centroid=[mask], checkpoint_dir=tmp_path)
    other = mask.copy()
    other[0, 1] = True
    with pytest.raises(ValueError, match="freeze_centroid"):  # the masks are part of the configuration
        pimd(hydrogens(1, n)[0], HarmonicTrap(K_TRAP), beads=P, steps=4, freeze_centroid=[other],
             checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="shape"):
        pimd(hydrogens(1, n), HarmonicTrap(K_TRAP), beads=P, steps=1, freeze_centroid=[mask[:2]])


def test_classical_limit_is_velocity_verlet():
    """P = 1 without a thermostat is velocity Verlet: it follows ASE's VelocityVerlet to 1e-10."""
    from ase.md.verlet import VelocityVerlet

    at = argon_cluster()
    start = pimd(at, LJModel(), beads=1, thermostat=None, temperature=40.0, steps=0)
    res = pimd(at, LJModel(), beads=1, thermostat=None, temperature=40.0, steps=200, timestep=4.0)
    ref = at.copy()
    ref.set_momenta(start.bead_momenta[0])
    ref.calc = LJCalculator()
    VelocityVerlet(ref, timestep=4.0 * units.fs).run(200)
    np.testing.assert_allclose(res.beads[0], ref.positions, rtol=0, atol=1e-10)
    np.testing.assert_allclose(res.bead_momenta[0], ref.get_momenta(), rtol=0, atol=1e-10)


def test_pile_without_centroid_thermostat():
    """``PILE(tau=None)`` thermostats the internal modes only: free particles keep their centroid momenta (to
    rounding) while each internal mode reaches its kinetic energy ``3 P kB T / 2`` per atom."""
    from turbomace.pimd.normal_modes import transform

    T, P, W, n = 300.0, 8, 16, 8
    kw = dict(beads=P, temperature=T, timestep=0.5, seed=7, init="free", thermostat=PILE(tau=None))
    start = pimd(hydrogens(W, n), HarmonicTrap(0.0), steps=0, **kw)
    end = pimd(hydrogens(W, n), HarmonicTrap(0.0), steps=3000, **kw)
    C = transform(P)
    p0 = np.stack([r.bead_momenta for r in start])  # [W, P, n, 3]
    p1 = np.stack([r.bead_momenta for r in end])
    np.testing.assert_allclose(p1.sum(1), p0.sum(1), rtol=0, atol=1e-11)  # centroid momenta untouched
    modes = np.einsum("sk,wsni->wkni", C, p1)[:, 1:]  # internal-mode momenta
    kinetic = 0.5 * (modes ** 2).sum(-1) / 1.008  # per (walker, mode, atom)
    assert kinetic.mean() == pytest.approx(1.5 * P * units.kB * T, rel=0.03)


def test_classical_langevin_kinetic_energy():
    """P = 1 with PILE is classical Langevin dynamics: the kinetic energy averages 3N kT/2."""
    T, W, n = 300.0, 16, 8
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=1, temperature=T, timestep=1.0, steps=6000,
               thermostat=PILE(tau=20.0), seed=5, log_interval=5)
    k = np.concatenate([r.log["kinetic_md"][100:] for r in res])
    assert np.mean(k) == pytest.approx(1.5 * n * units.kB * T, rel=0.02)


def test_constant_hp_error_scales_with_timestep_squared():
    """Without a thermostat the fluctuation of H_P shrinks four-fold when the timestep halves."""
    def spread(dt):
        res = pimd(hydrogens(2, 4), HarmonicTrap(K_TRAP), beads=8, temperature=300.0, timestep=dt,
                   steps=int(400 / dt), thermostat=None, init="free", seed=2, log_interval=1)
        return np.mean([np.std(r.log["conserved"]) for r in res])

    ratio = spread(0.5) / spread(0.25)
    assert 3.0 < ratio < 5.0


def test_walkers_and_microbatches_do_not_change_a_trajectory():
    """A walker's trajectory depends on its id only: not on the walkers beside it (the noise is the same; the
    normal-mode products over a different number of columns may round differently) or on the force batching."""
    walkers = hydrogens(3, 4, spacing=0.3)
    kw = dict(beads=4, temperature=200.0, timestep=0.5, steps=60, seed=9, log_interval=10)
    all3 = pimd(walkers, HarmonicTrap(K_TRAP), **kw)
    alone = pimd(walkers[1], HarmonicTrap(K_TRAP), structure_ids=[1], **kw)
    split = pimd(walkers, HarmonicTrap(K_TRAP), max_atoms=4, **kw)
    np.testing.assert_allclose(all3[1].beads, alone.beads, rtol=0, atol=1e-13)
    for name in ("potential", "kinetic_cv", "conserved"):
        np.testing.assert_allclose(all3[1].log[name], alone.log[name], rtol=1e-12)
    for a, b in zip(all3, split):
        np.testing.assert_array_equal(a.beads, b.beads)


def test_restart_continues_bit_for_bit(tmp_path):
    walkers = hydrogens(2, 3, spacing=0.4)
    kw = dict(beads=4, temperature=250.0, timestep=0.5, seed=4, log_interval=5, init="free")
    ref = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, **kw)
    d = tmp_path / "run"
    first = pimd(walkers, HarmonicTrap(K_TRAP), steps=25, checkpoint_dir=d, checkpoint_interval=10, **kw)
    assert first[0].steps == 25 and (d / "latest").read_text().strip() == "step0000000025"
    # a crash after the checkpoint leaves extra log rows; the restart cuts them
    with open(d / "walker_0" / "log.csv", "a") as f:
        f.write("999 1 2 3 4 5 6 7 8 9 10 11 12\n")
    again, stats = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, checkpoint_dir=d, return_stats=True, **kw)
    assert stats.restarted_from == 25
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
        np.testing.assert_array_equal(a.log, b.log)
    np.testing.assert_array_equal(read_log(d, 1), ref[1].log)
    with pytest.raises(ValueError, match="different temperature"):
        pimd(walkers, HarmonicTrap(K_TRAP), steps=50, checkpoint_dir=d, **dict(kw, temperature=300.0))
    with pytest.raises(ValueError, match="different thermostat"):
        pimd(walkers, HarmonicTrap(K_TRAP), steps=50, checkpoint_dir=d, thermostat=PILE(tau=50), **kw)


def test_periodic_restart_agrees(tmp_path):
    """A periodic LJ crystal with neighbour-list rebuilds restarts to the uninterrupted run within rounding."""
    from support.relax_helpers import thermal_argon

    crystal = thermal_argon((2, 2, 2), 60.0, seed=2)
    kw = dict(beads=4, temperature=60.0, timestep=4.0, seed=1, log_interval=5, skin=0.3)
    ref = pimd(crystal, LJModel(), steps=60, **kw)
    pimd(crystal, LJModel(), steps=30, checkpoint_dir=tmp_path, **kw)
    again = pimd(crystal, LJModel(), steps=60, checkpoint_dir=tmp_path, **kw)
    np.testing.assert_allclose(again.beads, ref.beads, rtol=0, atol=1e-9)
    np.testing.assert_allclose(again.log["conserved"], ref.log["conserved"], rtol=1e-11)


@pytest.mark.parametrize("splitting, free_ring", [("obabo", "exact"), ("bcocb", "cayley")])
def test_sampling_masses_set_the_motion_of_the_beads(splitting, free_ring):
    """``sampling_masses`` ``m'`` replace the mass of the momenta and leave the springs alone: without a thermostat the
    beads follow ``dq/dt = p/m'`` and ``dp/dt = -m omega_P^2 (2 q_s - q_{s-1} - q_{s+1}) - k q_s``, as the matrix
    exponential of these equations gives them, and the conserved energy is that of ``m'`` and these springs (#1067)."""
    from scipy.linalg import expm

    T, P, m, moving = 300.0, 4, 1.008, np.array([4.0, 1.008, 0.5])
    atoms = hydrogens(1, 3)[0]
    kw = dict(beads=P, temperature=T, timestep=0.02, seed=5, init="free", thermostat=None, splitting=splitting,
              free_ring=free_ring, sampling_masses=moving)
    start = pimd(atoms, HarmonicTrap(K_TRAP), steps=0, **kw)
    end = pimd(atoms, HarmonicTrap(K_TRAP), steps=500, **kw)
    eye = np.eye(P)
    ring = 2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0)
    stiff = m * (P * units.kB * T / units.hbar) ** 2 * ring + K_TRAP * eye
    energy = 0.0
    for i, mass in enumerate(moving):
        q, p = start.beads[:, i], start.bead_momenta[:, i]
        path = expm(np.block([[0 * eye, eye / mass], [-stiff, 0 * eye]]) * 10.0 * units.fs) @ np.concatenate([q, p])
        np.testing.assert_allclose(end.beads[:, i], path[:P], rtol=0, atol=1e-5)
        np.testing.assert_allclose(end.bead_momenta[:, i], path[P:], rtol=0, atol=1e-5)
        energy += 0.5 * np.sum(p * p) / mass + 0.5 * np.sum(q * (stiff @ q))
    assert start.log["conserved"][0] == pytest.approx(energy, rel=1e-12)
    assert np.ptp(end.log["conserved"]) < 1e-5


@pytest.mark.parametrize("options", [
    dict(timestep=4.0, splitting="bcocb", free_ring="cayley", thermostat=PILE(tau=20.0)),
    dict(timestep=1.0, thermostat=PILE(tau=20.0, centroid="global"))])
def test_sampling_masses_keep_the_averages(options):
    """Hydrogens whose momenta have 1 to 16 times their mass sample the exact finite-P averages of the physical mass:
    potential, both kinetic energies, each atom's own, and the radius of gyration. The momenta have the temperature of
    their own masses, and the heat of the thermostat balances the energy."""
    T, m, P, W, moving = 300.0, 1.008, 16, 8, np.array([1.008, 4.0, 16.0] * 2)
    res = pimd(hydrogens(W, 6), HarmonicTrap(K_TRAP), beads=P, temperature=T, steps=2000, seed=3, init="free",
               log_interval=2, trajectory_interval=2, sampling_masses=moving, **options)
    q2, _, spread = trap_q2(P, m, K_TRAP, T)
    exact, skip = 1.5 * K_TRAP * q2, 100
    for name, want, bound in (("potential", 6 * exact, 0.02), ("kinetic_cv", 6 * exact, 0.02),
                              ("kinetic_prim", 6 * exact, 0.03), ("temperature", T, 0.01)):
        mean, err = walker_mean([r.log[name] for r in res], skip=skip)
        allowed = 0.02 * want if name == "temperature" else 0.0  # the timestep error of the momenta
        assert abs(mean - want) < 4 * err + allowed and err < bound * want, (name, mean, want, err)
    for i in range(3):  # atoms i and i + 3 have the same masses
        mean, err = walker_mean([r.kinetic_cv_atoms[:, [i, i + 3]].mean(1) for r in res], skip=skip)
        assert abs(mean - exact) < 4 * err and err < 0.02 * exact, (i, mean, exact, err)
        square, err = walker_mean([(r.rgyr[:, [i, i + 3]] ** 2).mean(1) for r in res], skip=skip)
        assert abs(square - 3 * spread) < 4 * err and err < 0.02 * 3 * spread, (i, square, 3 * spread, err)
    for r in res:  # against the spread of the ring polymer's energy, which the heat balances
        ring = r.log["kinetic_md"] + r.log["spring"] + P * r.log["potential"]
        assert abs(r.log["conserved"][-1] - r.log["conserved"][0]) < 0.1 * np.std(ring)


def test_sampling_masses_in_results_restarts_and_batches(tmp_path):
    """The result has the physical masses and centroid momenta scaled to them, a restart continues bit for bit and
    refuses other sampling masses, a walker keeps its own when another one stops, the physical masses given as
    ``sampling_masses`` change nothing, and atoms that a dict leaves out keep their isotope's mass."""
    walkers = hydrogens(2, 3, spacing=0.4)
    kw = dict(beads=4, temperature=250.0, seed=4, log_interval=5)
    heavy = dict(sampling_masses={"H": 4.0})
    ref = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, **heavy, **kw)
    np.testing.assert_array_equal(ref[1].atoms.get_masses(), 1.008)
    np.testing.assert_allclose(ref[1].atoms.get_momenta(), ref[1].bead_momenta.mean(0) * np.sqrt(1.008 / 4.0),
                               rtol=1e-14)
    pimd(walkers, HarmonicTrap(K_TRAP), steps=25, checkpoint_dir=tmp_path, **heavy, **kw)
    for other in ({}, dict(sampling_masses={"H": 3.0})):
        with pytest.raises(ValueError, match="different sampling_masses"):
            pimd(walkers, HarmonicTrap(K_TRAP), steps=40, checkpoint_dir=tmp_path, **other, **kw)
    again = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, checkpoint_dir=tmp_path,
                 sampling_masses=[np.full(3, 4.0)] * 2, **kw)
    plain = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, **kw)
    same = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, sampling_masses=np.full(3, 1.008), **kw)
    for a, b in ((ref, again), (plain, same)):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.beads, y.beads)
            np.testing.assert_array_equal(x.log, y.log)
    assert plain[0].config["sampling_masses"] is None and np.abs(ref[0].beads - plain[0].beads).max() > 1e-3
    begin = [pimd(walkers, HarmonicTrap(K_TRAP), steps=0, **extra, **kw)[0].bead_momenta for extra in ({}, heavy)]
    np.testing.assert_allclose(begin[1], begin[0] * np.sqrt(4.0 / 1.008), rtol=1e-13)
    masses = [np.array([2.0, 3.0]), np.array([4.0, 5.0]), np.array([6.0, 7.0])]
    kw = dict(beads=3, steps=30, seed=1, log_interval=5)
    res = pimd(_failing_walkers(), NaNLater(after=10), sampling_masses=masses, **kw)
    assert [r.failed for r in res] == [False, True, False]
    alone = pimd(_failing_walkers()[2], HarmonicTrap(1.0), structure_ids=[2], sampling_masses=masses[2], **kw)
    np.testing.assert_allclose(res[2].beads, alone.beads, rtol=0, atol=1e-13)
    a, b = (pimd(_failing_walkers()[1], HarmonicTrap(1.0), masses={"H": 2.014}, sampling_masses=given, **kw)
            for given in ({"He": 8.0}, [8.0, 2.014]))
    np.testing.assert_array_equal(a.beads, b.beads)
    np.testing.assert_array_equal(a.atoms.get_masses(), [4.002602, 2.014])


def test_non_finite_walker_stops_alone():
    walkers = [Atoms("H2", positions=[[0, 0, 0], [0.5, 0, 0]]), Atoms("HeH", positions=[[0, 0, 0], [0.5, 0, 0]]),
               Atoms("H2", positions=[[0, 0, 0], [0, 0.5, 0]])]
    res = pimd(walkers, NaNLater(after=10), beads=3, steps=30, seed=1, log_interval=5)
    assert [r.failed for r in res] == [False, True, False]
    assert res[1].steps == 9 and res[0].steps == res[2].steps == 30
    assert np.isfinite(res[1].beads).all()
    # MDResult conventions: input geometry and NaN energy for the failed walker, the potential for the others
    np.testing.assert_array_equal(res[1].atoms.positions, walkers[1].positions)
    assert np.isnan(res[1].energy) and res[1].atoms.calc is None
    for r in (res[0], res[2]):
        assert r.energy == pytest.approx(r.log["potential"][-1], rel=1e-14) and r.log["step"][-1] == 30
        assert r.trajectory is None and r.trajectory_steps is None and r.centroid_forces is None
    ok = pimd([walkers[0], walkers[2]], HarmonicTrap(K_TRAP), beads=3, steps=30, seed=1, log_interval=5,
              structure_ids=[0, 2])
    np.testing.assert_array_equal(res[2].beads, ok[1].beads)


def _failing_walkers():
    return [Atoms("H2", positions=[[0, 0, 0], [0.5, 0, 0]]), Atoms("HeH", positions=[[0, 0, 0], [0.5, 0, 0]]),
            Atoms("H2", positions=[[0, 0, 0], [0, 0.5, 0]])]


def test_restart_after_a_failed_walker(tmp_path):
    """A walker that failed before a checkpoint stays failed with its failure paths after a restart, and a
    per-walker bias keeps its values on the surviving walkers: the run then follows the uninterrupted one."""
    from turbomace.pimd import DistanceRestraint

    walkers = _failing_walkers()
    kw = dict(beads=3, seed=1, log_interval=5)

    def bias():
        return DistanceRestraint(0, 1, at=[0.5, 0.6, 0.7], kappa=1.0)

    ref = pimd(walkers, NaNLater(after=10), steps=40, bias=bias(), **kw)
    first = pimd(walkers, NaNLater(after=10), steps=30, bias=bias(), checkpoint_dir=tmp_path, checkpoint_interval=10,
                 **kw)
    assert [r.failed for r in first] == [False, True, False]
    again = pimd(walkers, NaNLater(after=10 ** 9), steps=40, bias=bias(), checkpoint_dir=tmp_path, **kw)
    assert [r.failed for r in again] == [False, True, False] and again[1].steps == 9
    np.testing.assert_array_equal(again[1].beads, ref[1].beads)  # the failure paths, not the input positions
    np.testing.assert_array_equal(again[1].bead_momenta, ref[1].bead_momenta)
    np.testing.assert_array_equal(again[1].atoms.get_masses(), walkers[1].get_masses())
    for w in (0, 2):
        np.testing.assert_array_equal(again[w].beads, ref[w].beads)


def test_runaway_walker_is_marked_failed():
    """A walker whose forces run away while staying finite (here 1e6 eV/A after 10 calls) stops as failed, like a
    non-finite one, and the others continue unchanged; at the first evaluation it is a clear error instead."""
    walkers = _failing_walkers()
    kw = dict(beads=3, seed=1, log_interval=5, steps=40)
    res = pimd(walkers, RunawayLater(after=10), **kw)
    assert [r.failed for r in res] == [False, True, False] and res[1].steps < 40
    ok = pimd([walkers[0], walkers[2]], HarmonicTrap(1.0), structure_ids=[0, 2], **kw)
    np.testing.assert_array_equal(res[2].beads, ok[1].beads)
    with pytest.raises(ValueError, match="bead force above"):
        pimd(walkers, RunawayLater(after=0), **kw)


def test_argument_checks():
    at = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=np.eye(3) * 5, pbc=[True, True, False])
    with pytest.raises(ValueError, match="some directions"):
        pimd(at, HarmonicTrap(1.0), beads=2, steps=1)
    at.pbc = False
    with pytest.raises(ValueError, match="beads"):
        pimd(at, HarmonicTrap(1.0), beads=0, steps=1)
    with pytest.raises(TypeError, match="PILE"):
        pimd(at, HarmonicTrap(1.0), beads=2, steps=1, thermostat="pile")
    with pytest.raises(ValueError, match="init"):
        pimd(at, HarmonicTrap(1.0), beads=2, steps=1, init="ring")
    with pytest.raises(ValueError, match="distinct"):
        pimd([at, at], HarmonicTrap(1.0), beads=2, steps=1, structure_ids=[3, 3])
    with pytest.raises(ValueError, match="log_interval"):  # as turbomace.md.md
        pimd(at, HarmonicTrap(1.0), beads=2, steps=1, log_interval=0)
    with pytest.raises(TypeError):
        pimd(at, HarmonicTrap(1.0), beads=2, steps=1, walker_ids=[0])


def test_argument_checks_for_masses_temperatures_and_options(tmp_path):
    """Masses, temperatures, batch limits, checkpoint options and flags are checked before a run."""
    from turbomace.pimd import DistanceRestraint

    at = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    model = HarmonicTrap(1.0)
    one = pimd(at, model, beads=2, steps=2, masses=np.array([2.0, 2.0]))  # one array for one structure
    np.testing.assert_array_equal(one.atoms.get_masses(), [2.0, 2.0])
    bad = [(dict(masses=[np.array([2.0, 2.0])]), "one array"), (dict(masses={"D": 2.014}), "element symbols"),
           (dict(masses={"O": 17.0}), "no structure contains"), (dict(temperature=[300, 310, 320]), "one per"),
           (dict(sampling_masses={"O": 17.0}), "sampling_masses has an entry for 'O'"),
           (dict(sampling_masses=[2.0]), "sampling_masses must be None"),
           (dict(sampling_masses={"H": 0.0}), "sampling_masses must be positive"),
           (dict(max_atoms=-5), "max_atoms"), (dict(max_atoms=2.7), "max_atoms"), (dict(max_atoms=0), "max_atoms"),
           (dict(checkpoint_interval=10), "checkpoint_dir"), (dict(keep=3), "checkpoint_dir")]
    for kw, match in bad:
        with pytest.raises(ValueError, match=match):
            pimd([at, at], model, beads=2, steps=1, **kw)
    for kw in (dict(beads_in_trajectory=1), dict(return_stats="yes")):
        with pytest.raises(TypeError):
            pimd(at, model, beads=2, steps=1, **kw)
    pimd([at, at], model, beads=2, steps=20, checkpoint_dir=tmp_path, checkpoint_interval=10)
    with pytest.raises(ValueError, match="beyond steps"):
        pimd([at, at], model, beads=2, steps=5, checkpoint_dir=tmp_path)
    for args in ((1.5, 0, 1.0, 1.0), (0, 1, -1.0, 1.0), (0, 1, [1.0, np.nan], 1.0), (True, 1, 1.0, 1.0)):
        with pytest.raises(ValueError):
            DistanceRestraint(*args)


def test_constraints_raise_and_input_momenta_warn():
    """Path-integral runs refuse ASE constraints other than FixAtoms and FixCartesian, naming the structure
    and the constraint, and warn that input momenta are not used."""
    from ase.constraints import FixBondLengths

    from turbomace import TurboMACEWarning

    at = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    bonded = at.copy()
    bonded.set_constraint(FixBondLengths([(0, 1)]))
    with pytest.raises(NotImplementedError,
                       match="structure 1 has ASE constraints \\(FixBondLengths\\).*set_constraint"):
        pimd([at, bonded], HarmonicTrap(1.0), beads=2, steps=1)
    moving = at.copy()
    moving.set_momenta([[0.1, 0, 0], [0, 0, 0]])
    with pytest.warns(TurboMACEWarning, match="ignores the input momenta"):
        res = pimd(moving, HarmonicTrap(1.0), beads=2, steps=0, seed=4)
    ref = pimd(at, HarmonicTrap(1.0), beads=2, steps=0, seed=4)
    np.testing.assert_array_equal(res.bead_momenta, ref.bead_momenta)  # drawn from the seed either way
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        zero = at.copy()
        zero.set_momenta(np.zeros((2, 3)))
        pimd(zero, HarmonicTrap(1.0), beads=2, steps=0)  # zero momenta are no information: no warning
    assert repr(PILE(tau=50)) == "PILE(tau=50.0, pile_lambda=1.0)"


def test_mean_discards_by_time_and_stage_seeds_differ():
    """``PIMDResult.mean(field, discard)`` drops the rows before ``discard`` fs; the stage seeds of the
    multi-stage drivers are hashed, so neighbouring seeds share no stream."""
    from turbomace.pimd.noise import stage_seed
    from turbomace.pimd.statistics import mean_and_error

    res = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=2, steps=40, timestep=0.5, log_interval=5, seed=3)
    keep = res.log["time"] >= 10.0
    assert keep.sum() == 5  # steps 20, 25, .. 40
    assert res.mean("potential", 10.0) == mean_and_error(res.log["potential"], skip=4)
    seeds = {stage_seed(s, k) for s in range(4) for k in range(3)}
    assert len(seeds) == 12 and stage_seed(5, 0) == 5 and all(0 <= x < 2 ** 63 for x in seeds)


def test_pooled_mean_takes_the_larger_error_and_warns():
    """The walkers' own errors in quadrature or the scatter of their means, whichever is larger. A warning needs a
    scatter that chance hardly gives: more than 3.3 times the own errors for two walkers, twice for eight."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pooled_mean([(1.0, 0.3), (1.2, 0.4)]) == pytest.approx((1.1, 0.25))  # scatter 0.1
        assert pooled_mean([(1.0, 0.1, 5.0), (1.4, 0.1, 7.0)]) == pytest.approx((1.2, 0.2))  # 2.8 times 0.0707
        assert pooled_mean([(2.0, 0.5)]) == (2.0, 0.5)  # no scatter from one walker
        eight = [(1.0 + s * 0.1, 0.1) for s in (-1, 1) for _ in range(4)]  # own errors 0.1 / sqrt(8)
        assert pooled_mean(eight)[1] == pytest.approx(0.1 / np.sqrt(7))
        assert pooled_mean([(1.0, np.nan), (1.4, np.nan)]) == pytest.approx((1.2, 0.2))  # one sample per walker
        assert pooled_mean([(1.0, 0.0), (1.0, 0.0)]) == (1.0, 0.0)
    with pytest.warns(TurboMACEWarning, match="kinetic_cv: the means of 2 replicas scatter 4.2 times more"):
        assert pooled_mean([(1.0, 0.1), (1.6, 0.1)], "kinetic_cv") == pytest.approx((1.3, 0.3))
    with pytest.warns(TurboMACEWarning, match="8 replicas scatter 2.1 times more"):
        pooled_mean([(1.0 + s * 0.2, 0.1) for s in (-1, 1) for _ in range(4)])
    with pytest.raises(ValueError, match="no replicas"):
        pooled_mean([])


def test_error_bars_of_walkers_a_few_correlation_times_long():
    """200 sets of eight autoregressive series with mean zero: for walkers two correlation times long their own errors
    are half the true one, and :func:`pooled_mean` gives it to 15%. It stays right for long walkers."""
    rng = np.random.default_rng(5)
    tau, sets, walkers = 20, 200, 8
    for length, worst in ((2, 2.0), (100, 0.85)):
        x = rng.normal(size=(length * tau, sets * walkers))
        for t in range(1, len(x)):
            x[t] = np.exp(-1 / tau) * x[t - 1] + np.sqrt(-np.expm1(-2 / tau)) * x[t]
        stats = np.array([mean_and_error(s) for s in x.T]).reshape(sets, walkers, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TurboMACEWarning)
            means, errors = np.array([pooled_mean(s) for s in stats]).T
        true = np.sqrt(np.mean(means ** 2))
        assert true > worst * np.sqrt(np.mean(np.sum(stats[:, :, 1] ** 2, 1))) / walkers
        assert 0.8 < true / np.sqrt(np.mean(errors ** 2)) < 1.15


def test_trajectories_survive_restarts_on_disk(tmp_path):
    """With a checkpoint directory the frames go to per-walker files, cut back to the checkpoint on restart, so the
    result holds the whole run's frames as the uninterrupted run does."""
    from turbomace.pimd import read_trajectory

    walkers = hydrogens(2, 3, spacing=0.4)
    kw = dict(beads=4, temperature=250.0, timestep=0.5, seed=4, log_interval=5, init="free", trajectory_interval=5)
    ref = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, **kw)
    first = pimd(walkers, HarmonicTrap(K_TRAP), steps=25, checkpoint_dir=tmp_path, checkpoint_interval=10, **kw)
    assert first[0].trajectory_steps.tolist() == [0, 5, 10, 15, 20, 25]
    again = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, checkpoint_dir=tmp_path, **kw)  # resumes at 25
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(b.trajectory_steps, np.arange(0, 41, 5))
        for name in ("trajectory", "rgyr", "kinetic_cv_atoms", "centroid_momenta", "centroid_forces"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    disk = read_trajectory(tmp_path, 1)
    np.testing.assert_array_equal(disk["positions"], ref[1].trajectory)
    mapped = read_trajectory(tmp_path, 1, mmap=True)
    assert isinstance(mapped["positions"], np.memmap)
    np.testing.assert_array_equal(mapped["centroid_forces"], ref[1].centroid_forces)
    assert read_trajectory(tmp_path, 7) is None
    with pytest.raises(ValueError, match="beads_in_trajectory"):
        pimd(walkers, HarmonicTrap(K_TRAP), steps=50, checkpoint_dir=tmp_path, beads_in_trajectory=True, **kw)


def test_callback_at_log_steps_and_replica_mean():
    """The callback gets every log step in order with the walkers' log rows and centroids; ``replica_mean``
    averages walkers with the larger of their own errors and their scatter."""
    from turbomace.pimd import replica_mean

    frames = []
    res = pimd(hydrogens(3, 2), HarmonicTrap(K_TRAP), beads=2, steps=23, log_interval=5, seed=2, callback=frames.append)
    assert [f.step for f in frames] == [0, 5, 10, 15, 20, 23]
    assert frames[0].indices == [0, 1, 2] and frames[0].structure_ids == [0, 1, 2]
    for w, r in enumerate(res):
        np.testing.assert_array_equal(np.array([f.log[w] for f in frames]), r.log)
    np.testing.assert_allclose(frames[-1].centroids[1], res[1].atoms.positions, rtol=0, atol=1e-13)
    mean, err = replica_mean(res, "potential", 2.5)
    stats = [r.mean("potential", 2.5) for r in res]
    assert mean == pytest.approx(np.mean([s[0] for s in stats]), rel=1e-14)
    scatter = np.std([s[0] for s in stats], ddof=1) / np.sqrt(3)
    assert err == pytest.approx(max(np.sqrt(sum(s[1] ** 2 for s in stats)) / 3, scatter), rel=1e-14)


def test_crash_before_the_first_checkpoint_starts_anew(tmp_path):
    """Logs and frames left by a run that died before its first checkpoint are not appended to."""
    walkers = hydrogens(2, 3, spacing=0.4)
    kw = dict(beads=3, temperature=250.0, steps=20, seed=4, log_interval=2, trajectory_interval=2,
              checkpoint_interval=15)
    ref = pimd(walkers, HarmonicTrap(K_TRAP), checkpoint_dir=tmp_path / "ref", **kw)
    with pytest.raises(Crash):
        pimd(walkers, crash_after(HarmonicTrap(K_TRAP), 9), checkpoint_dir=tmp_path / "run", **kw)
    again = pimd(walkers, HarmonicTrap(K_TRAP), checkpoint_dir=tmp_path / "run", **kw)
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(b.log, a.log)
        np.testing.assert_array_equal(b.trajectory, a.trajectory)


def test_bcocb_splitting(tmp_path):
    """``splitting="bcocb"``: with the Cayley step it samples the exact finite-P energies of the harmonic trap
    at 2 fs; without a thermostat it is the same velocity Verlet as OBABO, to rounding, with both ring steps;
    centroid constraints hold through its two half drifts; a restart refuses the other splitting."""
    from turbomace.pimd import DistanceCV

    T, m, P, W, n = 300.0, 1.008, 32, 8, 8
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=2.0, steps=2000, seed=3,
               init="free", thermostat=PILE(tau=20.0), log_interval=5, free_ring="cayley", splitting="bcocb")
    per_atom_v = 3 * 0.5 * K_TRAP * trap_q2(P, m, K_TRAP, T)[0]
    d = 100
    assert np.mean([r.log["kinetic_cv"][d:] for r in res]) / n == pytest.approx(per_atom_v, rel=0.025)
    assert np.mean([r.log["potential"][d:] for r in res]) / n == pytest.approx(per_atom_v, rel=0.025)
    assert res[0].config["splitting"] == "bcocb"
    for ring in ("exact", "cayley"):
        kw = dict(beads=4, temperature=T, timestep=0.5, steps=40, seed=1, thermostat=None, init="free", free_ring=ring)
        a = pimd(hydrogens(2, 3), HarmonicTrap(K_TRAP), splitting="obabo", **kw)
        b = pimd(hydrogens(2, 3), HarmonicTrap(K_TRAP), splitting="bcocb", **kw)
        np.testing.assert_allclose(a[1].beads, b[1].beads, atol=1e-12)  # two half drifts round differently
    cv = DistanceCV([(0, 1)])
    h = hydrogens(1, 2)[0]
    c = pimd(h, HarmonicTrap(K_TRAP), beads=4, temperature=T, timestep=0.5, steps=100, seed=2, trajectory_interval=1,
             splitting="bcocb", constrain_centroid=(cv, 0.4))
    np.testing.assert_allclose(cv.value(c.trajectory), 0.4, atol=1e-9)
    pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=2, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="splitting"):
        pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=4, checkpoint_dir=tmp_path, splitting="bcocb")
    with pytest.raises(ValueError, match="splitting"):
        pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=2, splitting="baoab")


def test_cayley_bcocb_is_stable_for_many_beads():
    """Harmonic atoms at 3700 cm^-1 with 64 beads at 1 fs, where the exact step would turn the fastest ring mode by
    5 radians: the sampled energies are the exact finite-P ones, and the conserved quantity drifts by about 2 eV per
    atom. With Cayley steps over ``dt/2`` as the half steps one mode was unstable, and it gained 260 eV (#1065)."""
    T, m, P, W, n = 300.0, 1.008, 64, 8, 8
    k = m * (2 * np.pi * C_CM_PER_FS / units.fs * 3700.0) ** 2
    res = pimd(hydrogens(W, n, spacing=0.02), HarmonicTrap(k), beads=P, temperature=T, timestep=1.0, steps=600,
               seed=3, init="free", thermostat=PILE(tau=20.0), log_interval=5, free_ring="cayley", splitting="bcocb")
    exact = 3 * 0.5 * k * trap_q2(P, m, k, T)[0]
    for name in ("potential", "kinetic_cv"):
        assert np.mean([r.log[name][20:] for r in res]) / n == pytest.approx(exact, rel=0.01), name
    gain = [(r.log["conserved"][-1] - r.log["conserved"][0]) / n for r in res]
    assert np.abs(gain).max() < 5.0


@pytest.mark.parametrize("beads, timestep, options, turns", [
    (80, 0.5, {}, "1.00"), (39, 1.0, dict(splitting="bcocb"), "0.97"), (64, 0.5, {}, None), (1, 5.0, {}, None),
    (80, 0.5, dict(free_ring="cayley"), None), (64, 0.5, dict(temperature=400.0), "1.07"),
    (80, 0.5, dict(sampling_masses={"H": 4.032}), None), (80, 1.0, dict(sampling_masses={"H": 4.032}), "1.00")])
def test_exact_ring_step_warns_near_its_resonance(beads, timestep, options, turns):
    """The fastest of ``P`` ring modes turns half a circle per step at ``P T dt`` of about 12,000 K fs. The exact step is
    unstable there, whatever the splitting and the friction; the Cayley step is not (#1066). Momenta with four times
    the mass turn it at half the speed."""
    kw = dict(dict(beads=beads, temperature=300.0, timestep=timestep, steps=1), **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", TurboMACEWarning)
        pimd(hydrogens(1, 1), HarmonicTrap(K_TRAP), **kw)
    found = [str(w.message) for w in caught if "half circles" in str(w.message)]
    assert len(found) == (turns is not None)
    if turns:
        assert f"turns {turns} half circles per step" in found[0] and "free_ring='cayley'" in found[0]


def test_cayley_step_configuration(tmp_path):
    """The Cayley free ring step is recorded in the configuration and a restart refuses the other step (its
    sampling of the harmonic trap is checked with the BCOCB splitting above)."""
    res = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, steps=2, free_ring="cayley")
    assert res.config["free_ring"] == "cayley"
    pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=2, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="free_ring"):
        pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=4, checkpoint_dir=tmp_path, free_ring="cayley")
    with pytest.raises(ValueError, match="free_ring"):
        pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), beads=4, steps=1, free_ring="trotter")


@pytest.mark.parametrize("ring, order, resumes", [("cayley", "bcocb", False), ("cayley", "obabo", True),
                                                  ("exact", "bcocb", True)])
def test_restart_from_the_earlier_cayley_half_step(tmp_path, ring, order, resumes):
    """Checkpoints written before #1065 do not name the half step. A BCOCB run with the Cayley step took other half
    steps then, so it does not continue; every other run does."""
    kw = dict(beads=4, checkpoint_dir=tmp_path, free_ring=ring, splitting=order)
    pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), steps=2, **kw)
    path = checkpoint.latest(tmp_path) / "meta.json"
    meta = json.loads(path.read_text())
    assert (meta["config"].pop("cayley_half_step") is None) == resumes
    path.write_text(json.dumps(meta))
    if resumes:
        assert pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), steps=4, **kw)[0].steps == 4
    else:
        with pytest.raises(ValueError, match="cayley_half_step .the half steps of earlier versions were unstable"):
            pimd(hydrogens(1, 2), HarmonicTrap(K_TRAP), steps=4, **kw)

