"""Kinetic isotope effects by path-integral free-energy perturbation.

Benchmark: hydrogen and deuterium on the symmetric Eckart barrier of ``tests/pimd/test_pimd_rates.py`` (a reactant
free along the coordinate), whose exact quantum rates follow from the transmission probability. Along a collective
variable (``cv=``): a distance (constant blue-moon metric), and a bond-distance difference with an exact Gaussian
centroid density or a proton-transfer double well.
"""

import json

import numpy as np
import pytest
import torch
from ase import Atoms

from support.eckart import A, MH, Eckart, exact_rate, hydrogen
from support.pimd_helpers import C3, K3, HarmonicTrap, ohn, ohn_centroids, xi3
from turbomace import units
from turbomace.pimd import PILE, CartesianCV, DistanceCV, kinetic_isotope_effect, rpmd_rate

torch.set_default_dtype(torch.float64)

MD = 2.01410178
KW = dict(timestep=0.25, steps=6000, discard=250.0, trajectory_interval=10, thermostat=PILE(tau=50.0), seed=1)


def test_eckart_kie_is_close_to_the_exact_ratio():
    """H against D at 600 K (P = 16): the centroid QTST kinetic isotope effect is within 5% of the exact quantum
    ratio of the rates (1.73), well above the classical ``sqrt(m_D/m_H)`` (1.41); the reactant point, where the
    potential vanishes, perturbs nothing."""
    r = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, beads=16, x_reactant=-6 * A, x_barrier=0.0, atom=0,
                               axis=0, temperature=600.0, replicas=8, **KW)
    exact = exact_rate(600.0) / exact_rate(600.0, MD)
    assert r.ratio == pytest.approx(exact, rel=0.05) and r.error < 0.01 * r.ratio
    assert r.prefactor == pytest.approx(np.sqrt(MD / MH)) and r.ratio > 1.15 * r.prefactor
    assert abs(r.delta_f_reactant) < 1e-4 and r.delta_f_barrier > 0
    assert len(r.results) == 16 and all(x.config["freeze_centroid"] is not None for x in r.results)


def test_one_bead_is_the_classical_ratio():
    """At P = 1 there are no internal modes to scale: the kinetic isotope effect is the prefactor exactly."""
    r = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, beads=1, x_reactant=-6 * A, x_barrier=0.0, atom=0,
                               axis=0, temperature=600.0, replicas=2, **dict(KW, steps=400, discard=10.0))
    assert r.ratio == pytest.approx(np.sqrt(MD / MH), rel=1e-12) and r.error == 0.0


@pytest.mark.slow
def test_eckart_kie_matches_two_rpmd_rate_calculations():
    """The PI-FEP kinetic isotope effect agrees with the ratio of the centroid QTST rates of two independent
    ``rpmd_rate`` calculations (H and D) within their combined errors."""
    T, P = 600.0, 16
    r = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, beads=P, x_reactant=-6 * A, x_barrier=0.0, atom=0,
                               axis=0, temperature=T, replicas=8, **KW)
    rate = dict(atom=0, axis=0, x_reactant=-6 * A, x_barrier=0.0, beads=P, temperature=T, points=12, replicas=4,
                sampling_steps=3000, discard=250.0, shooting=8, shooting_steps=20, seed=2)
    h = rpmd_rate(hydrogen(), Eckart(), **rate)
    d = rpmd_rate(hydrogen(), Eckart(), masses={"H": MD}, **rate)
    ratio = h.k_qtst / d.k_qtst
    err = ratio * np.hypot(h.k_qtst_error / h.k_qtst, d.k_qtst_error / d.k_qtst)
    assert abs(r.ratio - ratio) < 4 * np.hypot(err, r.error), (r.ratio, ratio, err, r.error)


def test_restart_and_argument_checks(tmp_path):
    """A run directory resumes the sampling (the same result again); refused arguments raise."""
    kw = dict(beads=4, x_reactant=-6 * A, x_barrier=0.0, atom=0, axis=0, temperature=600.0, replicas=2,
              **dict(KW, steps=400, discard=10.0))
    a = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, run_dir=tmp_path / "kie", **kw)
    b = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, run_dir=tmp_path / "kie", **kw)
    assert a.ratio == b.ratio and a.delta_f_barrier == b.delta_f_barrier
    for bad, match in ((dict(bias=None), "bias"), (dict(freeze_centroid=None), "freeze_centroid"),
                       (dict(x_barrier=-6 * A), "differ"), (dict(axis=3), "axis"), (dict(replicas=0), "replicas")):
        with pytest.raises(ValueError, match=match):
            kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, **dict(kw, **bad))
    periodic = hydrogen()
    periodic.cell, periodic.pbc = np.eye(3) * 10.0, True
    with pytest.raises(ValueError, match="isolated"):
        kinetic_isotope_effect(periodic, HarmonicTrap(1.0), {"H": MD}, **kw)


class DoubleWell(HarmonicTrap):
    """``0.25 ((x/0.5)^2 - 1)^2`` along x and a weak trap ``(y^2 + z^2)/2`` across: a bound reactant at
    ``x = -0.5``, the barrier at 0 (the model of the bound-reactant tests of ``rpmd_rate``)."""

    def __init__(self):
        super().__init__(1.0)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        x = positions[:, 0] / 0.5
        e = 0.25 * (x * x - 1) ** 2 + 0.5 * (positions[:, 1:] ** 2).sum(1)
        f = -positions.clone()
        f[:, 0] = -4 * 0.25 / 0.5 * x * (x * x - 1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


BOUND = dict(x_reactant=-1.0, x_barrier=0.0, atom=0, axis=0, reactant="bound")


def test_bound_reactant_classical_and_quantum():
    """A bound reactant (the double well): at one bead the ratio is the prefactor exactly (the classical profiles
    are the same); at P = 8 and 300 K tunnelling and zero-point energy raise it above the prefactor, and the profiles
    are returned on the grid."""
    one = kinetic_isotope_effect(hydrogen(), DoubleWell(), {"H": MD}, beads=1, temperature=300.0, replicas=1,
                                 points=11, **BOUND, **dict(KW, steps=200, discard=10.0))
    assert one.ratio == pytest.approx(np.sqrt(MD / MH), rel=1e-12) and np.isnan(one.error)
    q = kinetic_isotope_effect(hydrogen(), DoubleWell(), {"H": MD}, beads=8, temperature=300.0, replicas=2,
                               points=11, **BOUND, **dict(KW, steps=3000))
    assert q.ratio > 1.2 * q.prefactor and q.error < 0.2 * q.ratio
    assert q.nodes.shape == (11,) and q.profile[-1] == 0.0 and q.delta_f_profile[-1] == 0.0
    assert q.profile.min() < -0.1  # the reactant well lies below the barrier


@pytest.mark.slow
def test_bound_kie_matches_two_rpmd_rate_calculations():
    """For the bound double well at 300 K (P = 16) the PI-FEP kinetic isotope effect agrees with the ratio of the
    centroid QTST rates of two ``rpmd_rate(reactant="bound")`` calculations within their combined errors."""
    T, P = 300.0, 16
    r = kinetic_isotope_effect(hydrogen(), DoubleWell(), {"H": MD}, beads=P, temperature=T, replicas=4, points=21,
                               **BOUND, **dict(KW, steps=4000))
    rate = dict(atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=P, temperature=T, points=21, replicas=4,
                sampling_steps=4000, discard=250.0, shooting=8, shooting_steps=20, seed=2, reactant="bound")
    h = rpmd_rate(hydrogen(), DoubleWell(), **rate)
    d = rpmd_rate(hydrogen(), DoubleWell(), masses={"H": MD}, **rate)
    ratio = h.k_qtst / d.k_qtst
    err = ratio * np.hypot(h.k_qtst_error / h.k_qtst, d.k_qtst_error / d.k_qtst)
    assert abs(r.ratio - ratio) < 4 * np.hypot(err, r.error), (r.ratio, ratio, err, r.error)


# ---------------------------------------------------------------- a collective variable (cv=)

XI3 = xi3()  # r_OH - r_HN (support.pimd_helpers: K3, C3 and ohn() as in test_pimd_cv.py)


class TransferWell(HarmonicTrap):
    """O, H and N in their own traps ``k[Z]/2 |r - centre[Z]|^2`` plus a double well ``v0 ((xi/b)^2 - 1)^2`` in
    ``xi = r_OH - r_HN`` (minima at ``xi = +-b``, the barrier at 0; ``v0 = 0``: the traps alone, whose centroid
    density is Gaussian at any P)."""

    def __init__(self, v0=0.15, b=0.6):
        super().__init__(K3)
        self.v0, self.b = v0, b

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        table = torch.zeros((int(species.max()) + 1, 3), dtype=torch.float64, device=positions.device)
        for z, c in C3.items():
            if z < len(table):
                table[z] = torch.as_tensor(c)
        k = self._k(species)
        d = positions - table[species.long()]
        e = positions.new_zeros(n_systems).index_add(0, system.long(), 0.5 * k * (d * d).sum(1))
        f = -k[:, None] * d
        if self.v0:  # the double well needs three atoms per system
            e, f = self._well(positions, system, n_systems, e, f)
        out = {"energy": e, "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out

    def _well(self, positions, system, n_systems, e, f):
        n = len(system)
        first = torch.full((n_systems,), n, dtype=torch.long, device=positions.device).scatter_reduce(
            0, system.long(), torch.arange(n, device=positions.device), reduce="amin")
        d1 = positions[first + 1] - positions[first]
        d2 = positions[first + 2] - positions[first + 1]
        r1, r2 = torch.linalg.vector_norm(d1, dim=1), torch.linalg.vector_norm(d2, dim=1)
        xi = r1 - r2
        u = (xi / self.b) ** 2 - 1.0
        e = e + self.v0 * u * u
        de = (4.0 * self.v0 * u * xi / self.b ** 2)[:, None]  # dV/dxi
        u1, u2 = d1 / r1[:, None], d2 / r2[:, None]
        f.index_add_(0, first, de * u1)  # -dV/dxi * dxi/dr_O, dxi/dr_O = -u1
        f.index_add_(0, first + 1, -de * (u1 + u2))
        f.index_add_(0, first + 2, de * u2)
        return e, f


def test_replica_bootstrap_uses_the_sample_variance():
    """For two independent means the variance of their difference is the sum of their variances.
    Average squared errors over 32 seeds (6,400 draws) so a 6% margin separates the R=2, 4 biases.
    """
    from turbomace.pimd.kie import _replica_errors

    for replicas in (2, 4):
        values = np.array([np.arange(replicas), 2 * np.arange(replicas)], dtype=float)

        def estimate(pick):
            df = values[np.arange(2)[:, None], pick].mean(axis=1)
            return df[0] - df[1], 1., df, None

        expected = values.var(axis=1, ddof=1) / replicas
        errors = np.array([_replica_errors(estimate, 2, replicas, seed) for seed in range(32)])
        np.testing.assert_allclose((errors ** 2).mean(axis=0), [expected.sum(), *expected], rtol=0.06)


@pytest.mark.parametrize("replicas", [1, 2])
def test_one_distance_is_the_reduced_mass_ratio(replicas):
    """Along one distance ``Z = 1/m_i + 1/m_j`` is constant: at one bead the kinetic isotope effect is the flux
    factors' ratio ``sqrt(mu_D / mu_H)`` of the reduced masses exactly."""
    pair = Atoms("HO", positions=[[0.0, 0.4, 0.0], [-0.6, 0.0, 0.0]])
    r = kinetic_isotope_effect(pair, TransferWell(v0=0.0), {"H": MD}, beads=1, x_reactant=0.5, x_barrier=0.8,
                               cv=DistanceCV([(0, 1)]), temperature=300.0, replicas=replicas,
                               **dict(KW, steps=400, discard=10.0))
    mo = pair.get_masses()[1]
    exact = np.sqrt((1 / MH + 1 / mo) / (1 / MD + 1 / mo))
    assert r.ratio == pytest.approx(exact, rel=1e-12) and r.prefactor == pytest.approx(exact, rel=1e-12)
    assert r.delta_f_barrier == 0.0
    errors = [r.error, r.delta_f_reactant_error, r.delta_f_barrier_error]
    if replicas == 1:
        assert np.isnan(errors).all()
    else:
        np.testing.assert_allclose(errors, 0., atol=1e-12)
    assert all(x.config["constrain_centroid"] is not None for x in r.results)


def test_blue_moon_reweighting_of_the_flux_factor():
    """Along ``r_OH - r_HN`` with H off the O-N axis ``Z`` varies with the geometry: at one bead the kinetic isotope
    effect is ``<Z_H^(1/2)> / <Z_D^(1/2)>`` over the exact (Gaussian) centroid density at ``xi = x_b`` (Monte Carlo
    to 3e-5), which the ``Z^(-1/2)``-reweighted constrained runs reproduce within errors of 0.05%. (Unweighted the
    ratio is 0.2% higher, a quarter of the spread of single frames at any trap geometry; H's 115 fs period needs the
    long discard.)"""
    T, xb = 300.0, 0.2
    r = kinetic_isotope_effect(ohn(), TransferWell(v0=0.0), {"H": MD}, beads=1, x_reactant=-0.3, x_barrier=xb,
                               cv=XI3, temperature=T, replicas=16, **dict(KW, steps=8000, discard=500.0))
    kt = units.kB * T
    rng = np.random.default_rng(0)
    num = den = 0.0
    for _ in range(20):
        x = ohn_centroids(500000, rng, kt)
        x = x[np.abs(XI3.value(x) - xb) < 0.01]
        m = ohn().get_masses()
        num += np.sqrt(XI3.metric(x, m)).sum()
        den += np.sqrt(XI3.metric(x, np.array([m[0], MD, m[2]]))).sum()
    exact = num / den
    assert abs(r.ratio - exact) < 4 * r.error and r.error < 0.001 * exact, (r.ratio, exact, r.error)
    assert r.ratio == r.prefactor  # one bead: no internal modes to perturb


def test_cartesian_cv_is_atom_and_axis():
    """``cv=CartesianCV(atom, axis)`` is ``atom=atom, axis=axis`` bit for bit; ``cv`` with ``atom``, neither of
    them, or another type is refused."""
    kw = dict(beads=4, x_reactant=-6 * A, x_barrier=0.0, temperature=600.0, replicas=2,
              **dict(KW, steps=200, discard=10.0))
    a = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, atom=0, axis=0, **kw)
    b = kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, cv=CartesianCV(0, 0), **kw)
    assert (a.ratio, a.error, a.delta_f_barrier) == (b.ratio, b.error, b.delta_f_barrier)
    with pytest.raises(ValueError, match="not both"):
        kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, atom=0, axis=0, cv=CartesianCV(0, 0), **kw)
    with pytest.raises(ValueError, match="atom and axis, or cv"):
        kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, **kw)
    with pytest.raises(TypeError, match="cv must be"):
        kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, cv=object(), **kw)
    with pytest.raises(ValueError, match="needs atom 2"):
        kinetic_isotope_effect(hydrogen(), Eckart(), {"H": MD}, cv=DistanceCV([(0, 2)]), **kw)


def test_transfer_kie_bound_reactant():
    """A proton transfer along ``r_OH - r_HN`` (a bound reactant, P = 8, 300 K): zero-point energy and tunnelling
    raise the kinetic isotope effect above the flux factors' ratio, and the profiles come back on the grid."""
    r = kinetic_isotope_effect(ohn(), TransferWell(), {"H": MD}, beads=8, x_reactant=-1.2, x_barrier=0.0, cv=XI3,
                               temperature=300.0, replicas=2, points=13, reactant="bound", **dict(KW, steps=2000))
    assert r.ratio > 1.2 * r.prefactor and r.error < 0.2 * r.ratio
    assert r.nodes.shape == (13,) and r.profile[-1] == 0.0 and r.delta_f_profile[-1] == 0.0
    assert r.profile.min() < -0.05


@pytest.mark.slow
def test_transfer_kie_matches_two_rpmd_rate_calculations():
    """For the proton transfer (bound, P = 16, 300 K) the PI-FEP kinetic isotope effect along ``r_OH - r_HN``
    agrees with the ratio of the centroid QTST rates of two ``rpmd_rate(cv=...)`` calculations within their
    combined errors."""
    T, P = 300.0, 16
    r = kinetic_isotope_effect(ohn(), TransferWell(), {"H": MD}, beads=P, x_reactant=-1.2, x_barrier=0.0, cv=XI3,
                               temperature=T, replicas=4, points=21, reactant="bound", **dict(KW, steps=4000))
    rate = dict(cv=XI3, x_reactant=-1.2, x_barrier=0.0, beads=P, temperature=T, points=21, replicas=4,
                sampling_steps=4000, discard=250.0, shooting=8, shooting_steps=20, seed=2, reactant="bound")
    h = rpmd_rate(ohn(), TransferWell(), **rate)
    d = rpmd_rate(ohn(), TransferWell(), masses={"H": MD}, **rate)
    ratio = h.k_qtst / d.k_qtst
    err = ratio * np.hypot(h.k_qtst_error / h.k_qtst, d.k_qtst_error / d.k_qtst)
    assert abs(r.ratio - ratio) < 4 * np.hypot(err, r.error), (r.ratio, ratio, err, r.error)


def test_paired_rpmd_shooting_uses_the_barrier_frames_and_restarts(tmp_path):
    args = dict(beads=4, x_reactant=-4 * A, x_barrier=0., atom=0, axis=0, temperature=400.,
                replicas=12, steps=7, discard=0., trajectory_interval=3, timestep=.05, seed=9, shooting_steps=4)
    a = hydrogen()
    equal = kinetic_isotope_effect(a, Eckart(), a.get_masses(), run_dir=tmp_path, **args)
    np.testing.assert_array_equal(equal.transmission.light, equal.transmission.heavy)
    np.testing.assert_allclose(equal.rpmd_ratio, 1., rtol=0, atol=2e-14)
    np.testing.assert_allclose(equal.transmission.ratio_error, 0., atol=1e-14)
    assert equal.transmission.heavy_effective_samples == pytest.approx(args["replicas"])
    again = kinetic_isotope_effect(a, Eckart(), a.get_masses(), run_dir=tmp_path, **args)
    np.testing.assert_array_equal(again.rpmd_ratio, equal.rpmd_ratio)
    heavier = kinetic_isotope_effect(a, Eckart(), {"H": MD}, **args)
    assert 1 <= heavier.transmission.heavy_effective_samples <= args["replicas"]
    np.testing.assert_allclose(heavier.transmission.ratio, 1., atol=1e-14)  # before any recrossing


def test_weights_after_sampling_with_other_masses(tmp_path):
    """``sampling_masses`` act on the sampling alone: the weights ``Z^(-1/2)`` of the flux factors and of the shooting
    trajectories undo the surface that these masses sampled, and the shooting itself has the physical masses."""
    moving = np.array([3.0, 8.0, 5.0])
    r = kinetic_isotope_effect(ohn(), TransferWell(v0=0.0), {"H": MD}, beads=1, x_reactant=-0.3, x_barrier=0.2, cv=XI3,
                               temperature=300.0, replicas=6, shooting_steps=2, sampling_masses=moving,
                               run_dir=tmp_path, **dict(KW, steps=100, discard=5.0, trajectory_interval=20))
    surface = r.results[-6:]
    w = np.array([XI3.metric(x.trajectory[-1], moving)[0] ** -0.5 for x in surface])
    assert np.ptp(w) > 0.01 * w.mean()
    assert r.transmission.heavy_effective_samples == pytest.approx(w.sum() ** 2 / (w @ w), rel=1e-12)
    frames = np.concatenate([x.trajectory[x.trajectory_steps * KW["timestep"] >= 5.0] for x in surface])
    light = ohn().get_masses()
    w, z0, z1 = (XI3.metric(frames, m) for m in (moving, light, np.where(light < 2, MD, light)))
    assert r.prefactor == pytest.approx(np.sum((z0 / w) ** 0.5) / np.sum((z1 / w) ** 0.5), rel=1e-12)
    used = {f.relative_to(tmp_path).parts[0]: json.loads(f.read_text())["config"]["sampling_masses"]
            for f in tmp_path.rglob("meta.json")}
    assert used.pop("shooting_light") is None and used.pop("shooting_heavy") is None
    assert len(used) == 1 and used.popitem()[1] is not None
