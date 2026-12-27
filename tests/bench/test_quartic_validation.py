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


def _local_model():
    from types import SimpleNamespace

    meta = dict(model_class="ScaleShiftMACE", heads=["default"], num_interactions=2,
                embedding=None, atomic_numbers=[14, 32])
    return SimpleNamespace(is_cuda=True, precision="fp64", r_max=6., radial="spline", spline_tol=1.e-7,
                           dispersion=None, takes_system_inputs=False, program=SimpleNamespace(
                               meta=meta, tensors={}, ops=[]))


@pytest.mark.parametrize("repeat,cutoff", [(3, 5.), (4, 6.), (5, 6.)])
def test_trial_only_changes_the_benchmark_geometry_and_model(monkeypatch, repeat, cutoff):
    from bench import quartic_validation as study
    from turbomace.md import QuarticNVE

    model = _local_model()
    model.r_max = cutoff
    unit = bulk("Ge", "diamond", a=5.658, cubic=True)
    reference = unit * repeat
    with pytest.raises(ValueError, match="4096 atoms"):
        QuarticNVE(model, reference)
    with pytest.raises(ValueError, match="qualified"):
        QuarticNVE(model, unit * 8)
    calls = []

    def prepare(self, received, cell, ideal, count):
        assert received is model and count == repeat
        assert cell == unit and ideal == reference
        calls.append(count)

    monkeypatch.setattr(QuarticNVE, "_prepare", prepare)
    split = study._Trial(model, "Ge", repeat)
    assert calls == [repeat]
    assert split.outer_fs == 8. and split.inner_fs == 1.
    assert split.run.__func__ is QuarticNVE.run


@pytest.mark.parametrize("key,value", [("is_cuda", False), ("precision", "fp32"), ("radial", "exact"),
                                       ("r_max", 9.), ("dispersion", "d3"), ("takes_system_inputs", True),
                                       ("heads", ["a", "b"]), ("embedding", {"custom": 2}),
                                       ("num_interactions", 3), ("model_class", "MACELES")])
def test_trial_rejects_unsupported_models_before_equilibration(key, value):
    from types import SimpleNamespace

    from bench import quartic_validation as study

    model = _local_model()
    if key in model.program.meta:
        model.program.meta[key] = value
    else:
        setattr(model, key, value)
    with pytest.raises(ValueError, match="experimental runs need"):
        study.compare(model, SimpleNamespace(experimental=True))


@pytest.mark.parametrize("experimental", [False, True])
def test_benchmark_records_qualification_and_rejects_radial_fallback(tmp_path, monkeypatch, experimental):
    import json

    from bench import quartic_validation as study

    model = _local_model()
    path, output = tmp_path / "trial.tmace", tmp_path / "results.json"
    path.write_bytes(b"test")
    args = ["--element", "Si", "--model", str(path), "--output", str(output), "--seed", "1",
            "--temperature", "300"]
    if experimental:
        args.extend(["--experimental", "--repeat", "5"])
    else:
        with pytest.raises(ValueError, match="qualified MPA-0"):
            study.compare(model, study.argparse.Namespace(experimental=False))
    monkeypatch.setattr(study, "load", lambda *a, **kw: model)
    monkeypatch.setattr(study, "_runtime_metadata", lambda *a: {})

    def trip_guard(model, args):
        raise FloatingPointError("excursion at step 977")

    monkeypatch.setattr(study, "compare", trip_guard)
    with pytest.raises(FloatingPointError, match="excursion"):
        study.main(args)
    stopped = json.loads(output.read_text())
    assert not stopped["passed"] and "977" in stopped["error"] and "results" not in stopped

    monkeypatch.setattr(study, "compare", lambda m, args: {"reference": {"failed": []}, "quartic": {"failed": []}})
    monkeypatch.setattr(study, "_radial_path", lambda *a: {"passed": False})
    with pytest.raises(SystemExit, match="verify spline"):
        study.main(args)
    failed = json.loads(output.read_text())
    assert not failed["passed"] and not failed["radial_check"]["passed"]
    monkeypatch.setattr(study, "_radial_path", lambda *a: {"passed": True})
    study.main(args)
    report = json.loads(output.read_text())
    assert report["passed"] and report["atoms"] == (1000 if experimental else 4096)
    assert report["mode"] == ("experimental" if experimental else "qualified")
    assert report["fit_repeat"] == 4 and report["limits"] == study._LIMITS
    assert report["ps"] == 48 and report["fit_seed"] != report["seed"]


@pytest.mark.parametrize("element,lattice,cutoff", [("Si", 5.43, 5.), ("Ge", 5.658, 6.)])
def test_same_quartic_fit_on_different_cell_sizes(monkeypatch, element, lattice, cutoff):
    """Transfer fixed local and radial coefficients from a four-cell fit to odd repeats."""
    import torch
    from turbomace.md import _quartic as fit

    monkeypatch.setattr(fit, "tensor", torch.from_numpy)
    model = _local_model()
    model.r_max = cutoff
    model.species_of = lambda z: np.zeros_like(z, dtype=np.int32)
    unit = bulk(element, "diamond", a=lattice, cubic=True)
    rng = np.random.default_rng(714)
    mats = {}
    for degree in (3, 4):
        terms = fit.derivatives(degree)
        weights = torch.from_numpy(rng.normal(0, .0001, len(terms[0][0])))
        mats[degree] = fit.coefficients(weights, terms)
    shells = len(fit.Radial(model, unit * 4).counts)
    radial = torch.from_numpy(rng.normal(0, .001, (shells, fit.DEGREES)))
    pattern = rng.normal(0, .02, (8, 3))
    original = None
    for repeat in (4, 3, 5):
        atoms = unit * repeat
        potential = fit.correction(fit.Tetrahedra(model, atoms), fit.Radial(model, atoms), (mats, radial))
        u = torch.from_numpy(np.tile(pattern, (repeat**3, 1))).requires_grad_()
        force, energy = potential(u, energy=True)
        # Check the hand-coded forces against a derivative of the scalar polynomial and pair energies.
        derivative, = torch.autograd.grad(energy, u)
        torch.testing.assert_close(force, -derivative, rtol=1.e-10, atol=1.e-12)
        torch.testing.assert_close(force.sum(0), torch.zeros(3, dtype=u.dtype), rtol=0., atol=1.e-11)
        if original is None:
            original = force[:8].detach(), energy.item() / repeat**3
        expected, value = original
        torch.testing.assert_close(force, expected.repeat(repeat**3, 1), rtol=1.e-10, atol=1.e-12)
        assert energy.item() / repeat**3 == pytest.approx(value, abs=1.e-12, rel=1.e-10)
