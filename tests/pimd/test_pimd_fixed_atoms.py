"""Fixed atoms in path-integral runs (#527): ``FixAtoms`` and ``FixCartesian`` read from ``atoms.constraints``.

A fixed atom (or Cartesian component) is classical and immobile: every bead stays at the input position. In a
harmonic trap the atoms move independently, so the free components give the exact finite-P values of the free
subsystem: ``<x^2> = sum_k 1/(beta m (omega^2 + omega_k^2))`` per component, with kinetic and potential energy
``k <x^2>/2`` each, and a fixed atom adds its constant potential energy and nothing else.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths, FixCartesian, FixCom

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import PILE, DistanceCV, DistanceRestraint, mean_and_error, pimd, rpmd, rpmd_rate
from turbomace.pimd.forces import Contraction
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

K, MH = 1.0, 1.008
FIXED_AT = np.array([[0.5, 0.2, -0.3], [-0.4, 0.6, 0.1]])  # FixAtoms atoms, off the trap centre
Z_FIXED = 0.25  # the z of the FixCartesian atom


def component(P, T, m=MH, k=K):
    """Exact finite-P (Trotter) kinetic (= potential) energy of one free Cartesian component in the trap (eV)."""
    beta = 1.0 / (units.kB * T)
    wk = frequencies(P) * P / (beta * units.hbar)
    return 0.5 * k * np.sum(1.0 / (beta * m * (k / m + wk ** 2)))


def slab_like(n_free=3):
    """``n_free`` free hydrogens, then one with z fixed (``FixCartesian``) and two fixed (``FixAtoms``)."""
    pos = np.zeros((n_free + 3, 3))
    pos[:n_free] = 0.3 * np.arange(n_free)[:, None]
    pos[n_free] = (0.1, -0.2, Z_FIXED)
    pos[n_free + 1:] = FIXED_AT
    a = Atoms("H" * (n_free + 3), positions=pos)
    a.set_constraint([FixCartesian(n_free, mask=(False, False, True)), FixAtoms([n_free + 1, n_free + 2])])
    return a


def free_mask(n_free=3):
    m = np.ones((n_free + 3, 3), dtype=bool)
    m[n_free, 2] = False
    m[n_free + 1:] = False
    return m


def test_fixed_coordinates_never_move():
    """Every bead of a fixed atom (or component) stays at the input position bit for bit, with zero momenta, for
    both splittings and free-ring steps, ``init="free"``, Eco springs and without a thermostat; the free
    coordinates move."""
    free = free_mask()
    x0 = slab_like().positions
    for kw in (dict(), dict(splitting="bcocb", free_ring="cayley"), dict(thermostat=None),
               dict(path_integral="eco", omega_max=4000.0)):
        kw = dict(dict(beads=4, temperature=300.0, timestep=0.5, steps=30, seed=2, init="free",
                       thermostat=PILE(tau=20.0)), **kw)
        r = pimd(slab_like(), HarmonicTrap(K), **kw)
        np.testing.assert_array_equal(r.beads[:, ~free], np.broadcast_to(x0, r.beads.shape)[:, ~free])
        assert (r.bead_momenta[:, ~free] == 0).all()
        assert np.abs(r.beads[:, free] - x0[free]).min(0).max() > 0
        assert (np.ptp(r.beads[:, free], axis=0) > 0).all()


def test_harmonic_trap_gives_the_free_subsystem():
    """Trapped hydrogens with one atom's z and two whole atoms fixed (P = 8, 300 K): the logged kinetic energies,
    potential (less the fixed atoms' constant energy) and temperature are those of the 11 free components; per atom
    the kinetic energy is 3, 2 and 0 components' worth, and fixed atoms have no bead spread."""
    P, T, W = 8, 300.0, 8
    steps, discard = 8000, 1000
    res = pimd([slab_like() for _ in range(W)], HarmonicTrap(K), beads=P, temperature=T, timestep=0.5, steps=steps,
               seed=4, thermostat=PILE(tau=20.0), init="free", log_interval=10, trajectory_interval=10)
    e1 = component(P, T)
    const = 0.5 * K * (Z_FIXED ** 2 + (FIXED_AT ** 2).sum())
    skip = discard // 10

    def walker_mean(series):
        stats = [mean_and_error(s, skip=skip) for s in series]
        return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)

    for name, target, offset in (("kinetic_cv", 11 * e1, 0.0), ("potential", 11 * e1, const),
                                 ("kinetic_prim", 11 * e1, 0.0)):
        mean, err = walker_mean([r.log[name] - offset for r in res])
        assert abs(mean - target) < 4 * err and err < 0.02 * target, (name, mean, target, err)
    mean, err = walker_mean([r.log["temperature"] for r in res])
    assert abs(mean - T) < 4 * err and err < 0.01 * T
    for atom, n_comp in ((0, 3), (2, 3), (3, 2)):
        mean, err = walker_mean([r.kinetic_cv_atoms[:, atom] for r in res])
        assert abs(mean - n_comp * e1) < 4 * err, (atom, mean, n_comp * e1, err)
    for r in res:
        assert (r.kinetic_cv_atoms[:, 4:] == 0).all() and (r.rgyr[:, 4:] == 0).all()
        np.testing.assert_allclose(r.kinetic_cv_atoms.sum(1), r.log["kinetic_cv"][::1][np.isin(r.log["step"],
                                   r.trajectory_steps)], rtol=1e-12)


def test_free_atoms_do_not_depend_on_the_fixed_ones():
    """The free atoms of a structure follow the same trajectory whether fixed atoms are appended to it or not, to
    rounding (the normal-mode transforms of the two structures are matrices of different sizes), and the
    thermostat heat is the same: the noise is keyed by atom, and the fixed atoms' noise is drawn and discarded."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=40, seed=6, init="free", thermostat=PILE(tau=20.0),
              log_interval=5)
    free = slab_like().positions[:3]
    appended = Atoms("H5", positions=np.concatenate([free, FIXED_AT]))
    appended.set_constraint(FixAtoms([3, 4]))
    with_fixed = pimd(appended, HarmonicTrap(K), **kw)
    alone = pimd(Atoms("H3", positions=free), HarmonicTrap(K), **kw)
    np.testing.assert_allclose(with_fixed.beads[:, :3], alone.beads, rtol=0, atol=1e-13)
    np.testing.assert_allclose(with_fixed.bead_momenta[:, :3], alone.bead_momenta, rtol=0, atol=1e-13)
    heat = with_fixed.log["conserved"] - with_fixed.log["kinetic_md"] - with_fixed.log["spring"] - \
        4 * with_fixed.log["potential"]
    heat_alone = alone.log["conserved"] - alone.log["kinetic_md"] - alone.log["spring"] - 4 * alone.log["potential"]
    np.testing.assert_allclose(heat, heat_alone, rtol=0, atol=1e-12)


def test_conserved_quantity_without_a_thermostat():
    """Constant ``H_P`` with fixed atoms: the logged ``conserved`` fluctuates four times less when the timestep
    halves (the fixed atoms carry no kinetic or spring energy and add a constant potential)."""
    def spread(dt):
        r = pimd([slab_like() for _ in range(2)], HarmonicTrap(K), beads=8, temperature=300.0, timestep=dt,
                 steps=int(400 / dt), thermostat=None, init="free", seed=2, log_interval=1)
        return np.mean([np.std(x.log["conserved"]) for x in r])

    assert 3.0 < spread(0.5) / spread(0.25) < 5.0


def test_restarts_and_the_configuration(tmp_path):
    """A crashed run restarts bit for bit; the configuration records the fixed coordinates, so a restart with others
    is refused, and a run without fixed atoms records none."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=5, init="free", thermostat=PILE(tau=20.0),
              log_interval=5, trajectory_interval=5)
    ref = pimd([slab_like(), slab_like()], HarmonicTrap(K), steps=40, **kw)
    d = tmp_path / "run"
    with pytest.raises(Crash):
        pimd([slab_like(), slab_like()], crash_after(HarmonicTrap(K), 30), steps=40, checkpoint_dir=d,
             checkpoint_interval=10, **kw)
    again = pimd([slab_like(), slab_like()], HarmonicTrap(K), steps=40, checkpoint_dir=d, **kw)
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.kinetic_cv_atoms, a.kinetic_cv_atoms)
    other = slab_like()
    other.set_constraint(FixAtoms([3, 4, 5]))
    with pytest.raises(ValueError, match="fixed"):
        pimd([other, slab_like()], HarmonicTrap(K), steps=50, checkpoint_dir=d, **kw)
    assert ref[0].config["fixed"] is not None
    assert pimd(Atoms("H2", positions=[[0, 0, 0], [0.3, 0, 0]]), HarmonicTrap(K), beads=2,
                steps=1).config["fixed"] is None


def test_kinetic_tensors_of_fixed_coordinates():
    """With ``kinetic_cv_tensors`` the rows and columns of fixed components are zero and the traces are still the
    per-atom kinetic energies."""
    r = pimd(slab_like(), HarmonicTrap(K), beads=4, temperature=300.0, timestep=0.5, steps=20, seed=1, init="free",
             trajectory_interval=5, kinetic_cv_tensors=True)
    t = r.kinetic_cv_tensors
    assert (t[:, 4:] == 0).all() and (t[:, 3, 2, :] == 0).all() and (t[:, 3, :, 2] == 0).all()
    assert (t[:, 3, :2, :2] != 0).all()
    np.testing.assert_allclose(np.trace(t, axis1=2, axis2=3), r.kinetic_cv_atoms, rtol=1e-12, atol=1e-15)


def test_combinations_and_refusals():
    """``freeze_centroid`` combines with fixed atoms; ``constrain_centroid``, ``rpmd_rate`` and ``FixCom`` are
    refused with them, and constraints other than ``FixAtoms``, ``FixCartesian`` and ``FixCom`` always; ``rpmd`` keeps
    fixed atoms at rest."""
    frozen = np.zeros((6, 3), dtype=bool)
    frozen[0, 0] = True
    r = pimd(slab_like(), HarmonicTrap(K), beads=4, temperature=300.0, timestep=0.5, steps=20, seed=1, init="free",
             freeze_centroid=[frozen])
    np.testing.assert_allclose(r.beads[:, 0, 0].mean(), 0.0, atol=1e-14)
    np.testing.assert_array_equal(r.beads[:, 4:], np.broadcast_to(FIXED_AT, (4, 2, 3)))
    with pytest.raises(ValueError, match="fixed atoms"):
        pimd(slab_like(), HarmonicTrap(K), beads=4, steps=1, constrain_centroid=(DistanceCV([(0, 1)]), 0.3))
    with pytest.raises(ValueError, match="fixed atoms"):
        rpmd_rate(slab_like(), HarmonicTrap(K), atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=4)
    a = slab_like()
    a.set_constraint(FixBondLengths([(0, 1)]))
    with pytest.raises(NotImplementedError, match="FixAtoms, FixCartesian and FixCom only"):
        pimd(a, HarmonicTrap(K), beads=4, steps=1)
    a = slab_like()
    a.set_constraint([FixAtoms(indices=[4, 5]), FixCom()])
    with pytest.raises(ValueError, match="FixCom with fixed atoms"):
        pimd(a, HarmonicTrap(K), beads=4, steps=1)
    corr = rpmd(slab_like(), HarmonicTrap(K), beads=4, trajectories=2, steps=20, equilibration=20, max_lag=5,
                select=[4, 5])
    for run in corr.runs:
        np.testing.assert_array_equal(run.beads[:, 4:], np.broadcast_to(FIXED_AT, (4, 2, 3)))
    assert (corr.velocity == 0).all() and np.abs(corr.position).max() < 1e-28  # rounding of the centroid mean


def _delta_f(P, T, m0, m1):
    """Exact finite-P (Trotter) substitution free energy of one free Cartesian component in the trap (eV); the
    Trotter frequencies do not depend on the mass."""
    beta = 1.0 / (units.kB * T)
    wk2 = (frequencies(P) * P / (beta * units.hbar)) ** 2
    return 0.5 * units.kB * T * np.sum(np.log((K / m1 + wk2) / (K / m0 + wk2)))


def test_isotope_drivers_count_the_free_components():
    """Mass TI and FEP of the structure with fixed atoms, every H -> D, give the exact substitution free energy of
    its 11 free components, and the classical part counts ``kB T/2`` per free component: the fixed atoms' masses
    do not matter."""
    from turbomace.pimd import isotope_fep, isotope_free_energy

    T, P, MD = 300.0, 8, 2.01410178
    exact = 11 * _delta_f(P, T, MH, MD)
    classical = -5.5 * units.kB * T * np.log(MD / MH)
    ti = isotope_free_energy(slab_like(), HarmonicTrap(K), {"H": MD}, beads=P, temperature=T, points=3, replicas=6,
                             steps=8000, discard=500.0, timestep=0.5, thermostat=PILE(tau=20.0), seed=4)
    assert abs(ti.delta_f - exact) < 4 * ti.error and ti.error < 0.02 * abs(exact)
    assert ti.delta_f_classical == pytest.approx(classical, rel=1e-12)
    fep = isotope_fep(slab_like(), HarmonicTrap(K), {"H": MD}, beads=P, temperature=T, replicas=8, steps=4000,
                      discard=200.0, trajectory_interval=5, timestep=0.5, seed=1, per_atom=True)
    assert abs(fep.delta_f - exact) < 4 * fep.error and fep.error < 0.01 * abs(fep.quantum_excess)
    assert fep.delta_f_classical == pytest.approx(classical, rel=1e-12)
    np.testing.assert_allclose(fep.delta_f_atoms[4:], 0.0, atol=1e-12)


def test_bias_contraction_and_reweighting_with_fixed_atoms():
    """A centroid restraint between a fixed and a free atom and a contraction to all beads (the full model, to
    rounding) run with the fixed atoms in place; Takahashi-Imada reweighting is refused."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=40, seed=1, init="free", log_interval=10,
              thermostat=PILE(tau=20.0))
    biased = pimd(slab_like(), HarmonicTrap(K), bias=DistanceRestraint(0, 4, 0.8, 2.0), **kw)
    np.testing.assert_array_equal(biased.beads[:, 4:], np.broadcast_to(FIXED_AT, (4, 2, 3)))
    assert np.isfinite(biased.log["bias"]).all() and biased.log["bias"].max() > 0
    full = pimd(slab_like(), HarmonicTrap(1.5), **kw)
    contracted = pimd(slab_like(), HarmonicTrap(1.0), contraction=Contraction(HarmonicTrap(1.5), beads=4), **kw)
    np.testing.assert_allclose(contracted.beads, full.beads, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(contracted.beads[:, 4:], np.broadcast_to(FIXED_AT, (4, 2, 3)))
    with pytest.raises(ValueError, match="fixed atoms"):
        full.mean("potential", reweight="ti")
