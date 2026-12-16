"""Safety and integration contracts for opt-in quartic MD."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.constraints import FixAtoms

from turbomace.md import MDResult, QuarticNVE
from turbomace.md.quartic import _check_atoms, _initial_velocity, _reference


def _ideal():
    return bulk("Si", "diamond", a=5.43, cubic=True) * 8


@pytest.mark.parametrize("change", ["size", "species", "mass", "cell", "pbc", "constraint", "order", "position"])
def test_reference_guards(change):
    a = _ideal()
    if change == "size":
        a = a[:-1]
    elif change == "species":
        a.numbers[-1] = 32
    elif change == "mass":
        a.set_masses(np.full(len(a), 28.))
    elif change == "cell":
        a.cell[1, 0] += .0001
    elif change == "pbc":
        a.pbc[2] = False
    elif change == "constraint":
        a.set_constraint(FixAtoms(indices=[0]))
    elif change == "order":
        a.positions[[0, 1]] = a.positions[[1, 0]]
    else:
        a.positions[-1, 0] += 1e-5
    with pytest.raises(ValueError):
        _reference(a)


def test_potential_contract_before_gpu_work():
    model = SimpleNamespace(is_cuda=True, precision="fp64", r_max=6., dispersion=None,
                            radial="spline", spline_tol=1.e-7,
                            program=SimpleNamespace(tensors={}, ops=[], meta={"atomic_numbers": [14]}))
    for attr, value in [("precision", "fp64"), ("precision", "mixed"), ("is_cuda", False)]:
        setattr(model, attr, value)
        with pytest.raises(ValueError, match="MPA-0"):
            QuarticNVE(model, _ideal())


def test_velocity_and_initial_coverage_guards():
    a = _ideal()
    with pytest.raises(ValueError, match="velocities"):
        _initial_velocity(a)
    v = np.zeros_like(a.positions)
    for speed in (0., np.nan, np.inf, 20.):
        v[:2, 1] = [speed, -speed]
        a.set_velocities(v)
        with pytest.raises(ValueError):
            _initial_velocity(a)
    a.set_velocities(np.ones_like(v) * .01)
    with pytest.raises(ValueError, match="centre-of-mass"):
        _initial_velocity(a)
    for shift in (.999, 1., np.nan):
        a.positions[0, 0] = shift
        if shift < 1:
            _check_atoms(a, _ideal())
        else:
            with pytest.raises(ValueError, match="fixed list"):
                _check_atoms(a, _ideal())


def test_runtime_stops_on_nonfinite_output_excursion_or_drift():
    d = QuarticNVE.__new__(QuarticNVE)
    a = _ideal()
    d._mass = a.get_masses()[:, None]
    d._advance = lambda q, v: (q, v)
    for case, message in [("force", "forces"), ("energy", "excursion"), ("spike", "excursion"),
                          ("stress", "stress"), ("drift", "drift")]:
        step = iter(range(376))

        def full(x, *, virial):
            i = next(step)
            e = dict(force=0., energy=np.nan, spike=float(i == 10), stress=0., drift=i*.0005)
            return dict(energy=np.array(e[case]), forces=np.full_like(x, np.nan if case == "force" else 0.),
                        dE_dstrain=np.full((1, 3, 3), np.nan if case == "stress" else 0.))

        d._full = full
        with pytest.raises(FloatingPointError, match=message):
            d._integrate(a.copy(), np.zeros_like(a.positions), 375, None)


@pytest.mark.cuda
@pytest.mark.skipif(not os.getenv("TM_TEST_QUARTIC_MODEL"), reason="requires MPA-0 medium export")
def test_real_split_restart_observer_and_reversal(cuda_device):
    from turbomace import load

    model = load(os.environ["TM_TEST_QUARTIC_MODEL"], device="cuda", precision="fp64")
    a = _ideal()
    driver = QuarticNVE(model, a)
    assert driver.outer_fs == 8 and driver.inner_fs == 1
    v = np.random.default_rng(78).normal(0, .013, a.positions.shape)
    v -= v.mean(0)
    a.set_velocities(v)
    original = a.copy()
    for steps in (-1, 0, 1.5, True, 2**64):
        with pytest.raises(ValueError, match="steps"):
            driver.run(a, steps=steps)

    def interrupt(i, x, v):
        with pytest.raises(RuntimeError, match="concurrently"):
            driver.run(a, steps=1)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        driver.run(a, steps=1, observe=interrupt)
    snapshots = []

    def observe(i, x, v):
        snapshots.append(i)
        x.fill(np.nan)
        v.fill(np.nan)

    r = driver.run(a, steps=12, observe=observe)
    assert isinstance(r, MDResult) and not r.failed
    np.testing.assert_array_equal(a.positions, original.positions)
    np.testing.assert_array_equal(a.get_velocities(), original.get_velocities())
    np.testing.assert_array_equal(r.log["step"], snapshots)
    assert len(snapshots) == 13 and r.energy == r.atoms.get_potential_energy()
    ref = model.compute(r.atoms, skin=0.)
    np.testing.assert_allclose(r.atoms.get_forces(), ref["forces"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(r.atoms.get_stress(voigt=False), ref["stress"], atol=1e-10, rtol=0)
    part = driver.run(a, steps=5)
    rest = driver.run(part.atoms, steps=7)
    np.testing.assert_allclose(rest.atoms.positions, r.atoms.positions, atol=1e-10, rtol=0)
    np.testing.assert_allclose(rest.atoms.get_velocities(), r.atoms.get_velocities(), atol=1e-10, rtol=0)
    r.atoms.set_velocities(-r.atoms.get_velocities())
    back = driver.run(r.atoms, steps=12)
    np.testing.assert_allclose(back.atoms.positions, a.positions, atol=1e-10, rtol=0)
    np.testing.assert_allclose(back.atoms.get_velocities(), -a.get_velocities(), atol=1e-10, rtol=0)
