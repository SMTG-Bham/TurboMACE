"""Kinetic isotope effects by path-integral free-energy perturbation (#536).

Benchmark: hydrogen and deuterium on the symmetric Eckart barrier of ``tests/pimd/test_pimd_rates.py`` (a reactant
free along the coordinate), whose exact quantum rates follow from the transmission probability.
"""

import numpy as np
import pytest
import torch

from support.eckart import A, MH, Eckart, exact_rate, hydrogen
from support.pimd_helpers import HarmonicTrap
from turbomace.pimd import PILE, kinetic_isotope_effect, rpmd_rate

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
    assert one.ratio == pytest.approx(np.sqrt(MD / MH), rel=1e-12) and one.error < 1e-12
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
