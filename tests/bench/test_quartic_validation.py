"""Numerical checks for the velocity and conserved-energy diagnostics."""
import numpy as np
import pytest
from ase.build import bulk
from bench.quartic_validation import _LIMITS, _Samples, _compare


def _metrics(dt, *, offset=0.0):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    sample = _Samples(atoms, dt)
    times = np.arange(0., 256 + dt, dt)
    for i, time in enumerate(times):
        sample.observe(i, atoms.positions + .02,
                       np.full_like(atoms.positions, np.sin(2 * np.pi * time / 32) + offset))
    # A slope of 0.002 meV/atom/ps.
    total = times * .001 * .002 * len(atoms) / 1000
    return sample.diagnostics(total, dt, 256)


def test_common_time_grid():
    ref, spectrum = _metrics(1.)
    q, other = _metrics(8.)
    _compare(q, ref, other, spectrum)
    assert not q["failed"]
    assert q["tv"] < 1.e-12
    assert q["rms"] == pytest.approx(.02)
    assert q["peak_displacement"] == pytest.approx(.02 * 3**.5)
    assert q["excursion"] == pytest.approx(.002 * .256)
    assert q["drift"] == pytest.approx(.002)
    np.testing.assert_allclose(spectrum.sum(), 1.)
    assert np.argmax(spectrum) == 8


def test_mismatch_and_invalid_grid():
    ref, spectrum = _metrics(1.)
    q, other = _metrics(8., offset=1.)
    q["excursion"] = _LIMITS["excursion"]
    q["drift"] = -_LIMITS["drift"]
    _compare(q, ref, other[::-1], spectrum)
    assert set(q["failed"]) == {"excursion", "drift", "tv", "temperature_fraction"}
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    with pytest.raises(ValueError, match="must divide"):
        _Samples(atoms, 3.)
    with pytest.raises(ValueError, match="incomplete"):
        _Samples(atoms, 2.).diagnostics([], 2., 128)
