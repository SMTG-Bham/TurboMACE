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
