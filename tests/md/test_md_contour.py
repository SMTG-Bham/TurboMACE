"""Energy contour exploration (#45, item 8): Waters and Rondinelli, arXiv:2103.08054, Algorithm 1.

* Harmonic springs, whose contours are hyperspheres ``|x - x0| = sqrt(2 U/k)`` of curvature ``1/r``: the walk stays on
  the sphere, each step is the arc chord of the angle limit (``s = sqrt(2 - 2 cos phi) r``) or ``maxstep``, and the
  structure travels far along the contour.
* Lennard-Jones argon: the potential energy stays at the target (the starting energy, or a given one reached by the
  potentiostat) while the atoms move.
* Validation, ``repr`` and dict round trips, batching invariance (``noise="hash"``).
"""

import math

import numpy as np
import pytest
import torch

from support.relax_helpers import LJCalculator, LJModel
from support.md_helpers import HarmonicModel, argon
from turbomace.md import Contour, ContourExploration, Ensemble, ensemble_from_dict, MD

torch.set_default_dtype(torch.float64)


def test_round_trip_and_validation():
    ens = Contour(ContourExploration(energy_target=-1.5, maxstep=0.3, angle_limit=15.0, parallel_drift=0.2,
                                     potentiostat_step_scale=1.2))
    assert ensemble_from_dict(ens.to_dict()) == ens and Ensemble.from_dict(ens.to_dict()) == ens
    assert eval(repr(ens)) == ens
    assert ContourExploration().alpha == pytest.approx(1.1 + 0.6 * 0.1)
    for kw in (dict(maxstep=0), dict(angle_limit=0), dict(angle_limit=180), dict(parallel_drift=1.0),
               dict(parallel_drift=-0.1), dict(initialization_step_scale=0), dict(initialization_step_scale=1.1),
               dict(potentiostat_step_scale=0), dict(energy_target=float("nan"))):
        with pytest.raises(ValueError):
            ContourExploration(**kw)
    with pytest.raises(ValueError):
        Contour("x")


def _displaced(seed, amp=0.4):
    at = argon(cells=(1, 1, 1), temperature=50.0, seed=seed, a=8.0)
    ref = at.copy()
    at.positions += np.random.default_rng(seed).normal(0, amp, at.positions.shape)
    return at, ref


def test_harmonic_contour_is_a_hypersphere():
    k, angle = 0.7, 30.0
    at, ref = _displaced(1)
    model = HarmonicModel([ref], k)
    d0 = at.positions - ref.positions
    r0 = float(np.sqrt((d0 * d0).sum()))
    chord = math.sqrt(2 - 2 * math.cos(math.radians(angle))) * r0
    res = MD(model, ensemble=Contour(ContourExploration(angle_limit=angle, maxstep=1.5 * chord,
                                                              parallel_drift=0.0)), trajectory_interval=1, log_interval=1, fix_com=False, skin=0.0).run([at], steps=40)[0]
    frames = np.array(res.trajectory)
    rad = np.sqrt(((frames - ref.positions) ** 2).sum((1, 2)))[3:]
    assert np.abs(rad / r0 - 1).max() < 0.01, np.abs(rad / r0 - 1).max()
    assert np.allclose(res.log["energy"][3:], 0.5 * k * r0 ** 2, rtol=0.02)
    steps = np.sqrt(((frames[1:] - frames[:-1]) ** 2).sum((1, 2)))[2:]  # after the curvature is known
    print(f"angle {angle}: radius drift {np.abs(rad / r0 - 1).max():.2e}, step/chord {steps.mean() / chord:.4f}")
    assert np.abs(steps / chord - 1).max() < 0.05
    # it travels around the sphere, not back and forth
    far = np.sqrt(((frames - at.positions) ** 2).sum((1, 2))).max()
    assert far > 1.5 * r0


def test_maxstep_bounds_the_step():
    at, ref = _displaced(2)
    res = MD(HarmonicModel([ref], 0.5), ensemble=Contour(ContourExploration(maxstep=0.05, parallel_drift=0.0)), trajectory_interval=1, fix_com=False, skin=0.0).run([at], steps=20)[0]
    frames = np.array(res.trajectory)
    steps = np.sqrt(((frames[1:] - frames[:-1]) ** 2).sum((1, 2)))
    assert steps.max() < 0.05 * 1.01


def test_lennard_jones_energy_stays_on_the_contour():
    at = argon(cells=(2, 2, 2), temperature=40.0, seed=3)
    at.rattle(0.1, seed=3)
    res = MD(LJModel(), ensemble=Contour(ContourExploration(maxstep=0.3, parallel_drift=0.15)), log_interval=1, trajectory_interval=50, seed=4).run([at], steps=300)[0]
    e = res.log["energy"]
    print(f"LJ contour: energy spread {np.ptp(e):.2e} eV, travelled {np.abs(res.atoms.positions - at.positions).max():.3f} A")
    assert np.abs(e[5:] - e[0]).max() < 5e-3  # 32 atoms: 1.5e-4 eV/atom
    assert np.abs(res.atoms.positions - at.positions).max() > 0.3
    # without the centre-of-mass drift (fix_com)
    com = (res.atoms.positions - at.positions).mean(0)
    assert np.abs(com).max() < 1e-8


def test_potentiostat_reaches_a_new_target():
    at = argon(cells=(2, 2, 2), temperature=40.0, seed=5)
    at.rattle(0.05, seed=5)
    e0 = MD(LJModel(), ensemble=Contour(ContourExploration(parallel_drift=0.0)), log_interval=1).run([at], steps=1)[0]
    target = float(e0.log["energy"][0]) + 0.05
    res = MD(LJModel(), ensemble=Contour(ContourExploration(energy_target=target, maxstep=0.3)), log_interval=1).run([at], steps=200)[0]
    late = res.log["energy"][res.log["step"] >= 100]
    assert np.abs(late - target).max() < 5e-3 and abs(late.mean() - target) < 2e-3, np.abs(late - target).max()


def test_batching_invariance():
    kw = dict(ensemble=Contour(ContourExploration(maxstep=0.2, parallel_drift=0.2)), steps=30, seed=7, noise="hash")
    a, b = argon(seed=1), argon(seed=2, cells=(3, 2, 2))
    a.rattle(0.05, seed=1)
    b.rattle(0.05, seed=2)
    alone = MD._run_with_options([a], LJModel(), **kw)[0]
    both = MD._run_with_options([b, a], LJModel(), structure_ids=[1, 0], **kw)[1]
    assert np.abs(alone.atoms.positions - both.atoms.positions).max() < 1e-10


@pytest.mark.parametrize("scale", [0.01, 0.25])
def test_initial_contour_displacement_matches_ase(scale):
    from ase import Atoms
    from ase.md.contour_exploration import ContourExploration as ASEContour

    atoms = Atoms("Ar3", positions=[[0, 0, 0], [3.8, 0, 0], [2.1, 3.5, 0]])
    atoms.set_velocities([[0, 0, 0.1], [0, 0, -0.2], [0, 0, 0.1]])
    ref = atoms.copy()
    ref.calc = LJCalculator()
    options = dict(maxstep=0.4, initialization_step_scale=scale, parallel_drift=0.0)
    ASEContour(ref, **options, logfile=None).run(1)
    ensemble = Contour(ContourExploration(**options))
    assert ensemble_from_dict(ensemble.to_dict()) == ensemble
    out = MD(LJModel(), ensemble=ensemble, fix_com=False).run([atoms], steps=1)[0]
    np.testing.assert_allclose(out.atoms.positions, ref.positions, atol=1e-12, rtol=0)
    assert np.linalg.norm(out.atoms.positions - atoms.positions) == pytest.approx(scale * options["maxstep"])
