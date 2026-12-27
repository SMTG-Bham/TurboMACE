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


@pytest.mark.parametrize("repeat", [3, 4])
def test_harmonic_response_uses_all_cells_and_rejects_broken_periodicity(repeat):
    from types import SimpleNamespace

    from bench.quartic_validation import _response

    reference = bulk("Si", "diamond", a=5.43, cubic=True) * repeat

    class Potential:
        r_max = 6.
        defect = False

        @staticmethod
        def species_of(z):
            return np.zeros_like(z, dtype=np.int32)

        @staticmethod
        def device_graph(host, *, repeated):
            return SimpleNamespace(positions=None)

        def compute_graph(self, graph, *, forces, virial):
            u = (graph.positions - reference.positions).reshape(repeat, repeat, repeat, 24)
            f = (np.roll(u, 1, 1) + np.roll(u, -1, 1) - 3 * u).reshape(-1, 3)
            if self.defect:
                f[-1] *= 2
            f += np.array([.04, -.01, .02])
            return {"forces": f}

    model = Potential()
    row = _response(model, reference, repeat, seed=17)
    assert row["failed"] == []
    assert row["harmonic_residual_rms_eV_A"] < 1.e-10
    assert max(r["relative_l2"] for r in row["checks"].values()) < 1.e-9
    model.defect = True
    assert _response(model, reference, repeat, seed=17)["failed"] == ["last_site", "collective"]


def test_response_cli_keeps_production_settings_separate(capsys):
    from bench.quartic_validation import main

    common = ["--model", "unused", "--element", "Si", "--seed", "6"]
    for args, message in [(["--repeat", "2"], "at least 3"),
                          (["--cpu-response", "--ps", "1"], "do not apply"),
                          (["--cpu-response", "--temperature", "300"], "do not apply"),
                          (["--temperature", "300", "--repeat", "4"], "require --repeat 8"),
                          ([], "must be positive")]:
        with pytest.raises(SystemExit) as exc:
            main(common + args)
        assert exc.value.code == 2 and message in capsys.readouterr().err
