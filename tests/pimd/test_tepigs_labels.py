"""The water example checks the fitted correction on held-out centroid trajectories."""
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import write


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import tepigs_water

    return tepigs_water


class Predictor:
    device = "cpu"

    def __init__(self, scale):
        self.scale = scale

    def compute(self, frames, *, forces, stress):
        assert forces and not stress
        return {"forces": np.concatenate([a.positions for a in frames]) * self.scale}


def _water(copies, offset):
    x = np.arange(copies * 9, dtype=float).reshape(-1, 3) + offset
    a = Atoms("OH2" * copies, positions=x)
    a.new_array("centroid_forces", 3*x)
    a.new_array("REF_forces", 2*x)
    return a


@pytest.mark.parametrize("chunk", [1, 2, 32])
def test_held_out_forces_are_component_weighted(example, chunk):
    frames = [_water(1, 0.), _water(2, 2.), _water(1, 7.)]
    count, mismatch, errors = example.force_errors(iter(frames), Predictor(1.), Predictor(1.5), chunk=chunk)
    assert count == len(frames) and mismatch == 0.
    numbers = np.concatenate([a.numbers for a in frames])
    positions = np.concatenate([a.positions for a in frames])
    for key, mask in (("all", slice(None)), ("H", numbers == 1), ("O", numbers == 8)):
        rms = np.sqrt(np.mean(positions[mask]**2))
        np.testing.assert_allclose(errors[key], [2*rms, .5*rms])


def test_residual_check_is_independent_of_total_error(example):
    a = _water(1, 2.)
    a.arrays["REF_forces"][0, 2] += 3.
    _, difference, errors = example.force_errors([a], Predictor(1.), Predictor(2.))
    assert difference == 3.
    assert all(err[1] == 0. for err in errors.values())


def test_rejects_incomplete_predictions_and_labels(example):
    class Short(Predictor):
        def compute(self, *args, **kwargs):
            return {"forces": np.zeros((1, 3))}

    m = Predictor(1.)
    a = _water(1, 1.)
    for bad in (Short(1.), Predictor(np.inf)):
        with pytest.raises(ValueError, match="predictions"):
            example.force_errors([a], m, bad)
    with pytest.raises(ValueError, match="no centroid"):
        example.force_errors([], m, m)
    with pytest.raises(ValueError, match="water frames"):
        example.force_errors([Atoms("He")], m, m)
    with pytest.raises(ValueError, match="chunk"):
        example.force_errors([a], m, m, chunk=0)
    a.arrays["REF_forces"][0, 0] = np.nan
    with pytest.raises(ValueError, match="REF_forces"):
        example.force_errors([a], m, m)
    del a.arrays["centroid_forces"]
    with pytest.raises(ValueError, match="centroid_forces"):
        example.force_errors([a], m, m)


def test_check_labels_mode_does_not_simulate(example, tmp_path, monkeypatch, capsys):
    labels = [str(tmp_path / f"{tag}.xyz") for tag in ("valid", "test")]
    for i, path in enumerate(labels):
        write(path, _water(1, float(i)), format="extxyz")
    monkeypatch.setattr(example, "load_model", lambda args: Predictor(1.))
    monkeypatch.setattr(example.turbomace, "load", lambda *a, **kw: Predictor(2.))
    monkeypatch.setattr(example, "water_box", lambda *a, **kw: pytest.fail("unexpected simulation"))
    args = ["tepigs_water.py", "--check-labels", *labels]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        example.main()
    monkeypatch.setattr(sys, "argv", args + ["--correction", "correction.tmace", "--compare-trpmd"])
    with pytest.raises(SystemExit):
        example.main()
    monkeypatch.setattr(sys, "argv", args + ["--correction", "correction.tmace"])
    example.main()
    output = capsys.readouterr().out
    assert all(f"{path} (1 frame)" in output for path in labels)
    assert output.count("corrected 0.000") == 6
