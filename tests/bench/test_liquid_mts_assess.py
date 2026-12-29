"""The short liquid NVE screen compares identical physical times and independent starts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from bench import liquid_mts_assess as screen


def _write_grid(root, *, water=True, legacy=False, identical=False):
    numbers = [8, 1, 1] if water else [13, 13, 13]
    plan = json.dumps(dict(full_ratios=[1, 2], ratios=[2, 4], duration_fs=80., inner_fs=1.,
                           test_sha256=["a", "b"]))
    t = np.arange(81)[:, None, None]
    for k in range(2):
        phase = 0 if identical else k
        x = np.random.default_rng(phase).uniform(1., 5., (3, 3)) + .05 * np.sin(t + phase)
        v = .02 * np.cos(t + phase) * np.arange(9).reshape(1, 3, 3)
        for mode, q in (("full", 1), ("full", 2), ("split", 2), ("split", 4)):
            stride = q if mode == "full" else 1
            meta = {} if legacy else dict(study_json=plan, mode=mode, start=k, ratio=q)
            np.savez(root / f"{mode}-{k}-{q}.npz", numbers=numbers, positions=x[::stride], velocities=v[::q],
                     total_ev=np.full(len(v[::q]), -3.), cell=np.diag([9.] * 3), mass=np.array(numbers, dtype=float),
                     m=q // stride, inner_fs=float(stride), **meta)
    return plan


def _change(path, **kwargs):
    with np.load(path) as data:
        trial = dict(data)
    for key, fn in kwargs.items():
        trial[key] = fn(trial[key]) if callable(fn) else fn
    np.savez(path, **trial)


@pytest.mark.parametrize("water,legacy", [(True, False), (False, True)])
def test_matched_starts_and_times(tmp_path, water, legacy, capsys):
    from turbomace_doctor import benchmarks

    root = Path(__file__).resolve().parents[2]
    assert benchmarks.resolve("liquid-mts", ["--assess", "--help"], root) == ("bench.liquid_mts_assess", ["--help"])
    plan = _write_grid(tmp_path, water=water, legacy=legacy)
    out = tmp_path / "screen.json"
    args = [str(tmp_path), "--duration-fs", "80", "--starts", "2", "--output", str(out)]
    assert screen.main(args) == 0
    assert ("Legacy" in capsys.readouterr().out) is legacy
    report = json.loads(out.read_text())
    assert report["system"] == ("water" if water else "aluminium")
    assert report["study_sha256"] == (None if legacy else hashlib.sha256(plan.encode()).hexdigest())
    assert report["largest_passing_fs"] == {"full": 2., "split": 4.}
    assert len(report["rows"]) == 8
    for row in report["rows"]:
        assert row["passed"] and row["failures"] == []
        assert row["distance_ks"] == row["temperature_relative"] == row["endpoint_tv"] == 0
        assert row["heavy_msd_A2"] == row["reference_msd_A2"]
        if row["mode"] == "split":
            assert row["inner_tv"] == 0.
    # One rejected start removes the candidate from the common set.
    f = tmp_path / "split-1-4.npz"
    _change(f, total_ev=lambda e: e + np.linspace(0., .0002, len(e)))
    result = screen.assess(tmp_path, 2, 80.)
    assert result["rows"][-1]["failures"] == ["drift"]
    assert result["largest_passing_fs"]["split"] == 2.
    _change(tmp_path / "split-0-2.npz", total_ev=lambda e: e + np.linspace(0., .1, len(e)))
    assert screen.main(args) == 1
    assert json.loads(out.read_text())["largest_passing_fs"]["split"] is None
    with pytest.raises(SystemExit):
        screen.main([*args[:-1], str(f)])


def test_energy_guard_and_control_failure(tmp_path):
    _write_grid(tmp_path)
    _change(tmp_path / "split-0-2.npz", positions=lambda x: x[:5], velocities=lambda v: v[:3],
            total_ev=[-3., -3., -2.9])
    result = screen.assess(tmp_path, 2, 80.)
    assert result["rows"][2]["failures"] == ["aborted"]
    _change(tmp_path / "full-1-1.npz", total_ev=lambda e: e + np.linspace(0., .01, len(e)))
    result = screen.assess(tmp_path, 2, 80.)
    assert not result["valid_control"] and result["passing_ratios"] == {"full": [], "split": []}
    assert "excursion" in result["rows"][4]["failures"]


def test_rejected_water_geometry_preserves_the_trial_grid(tmp_path):
    plan = json.loads(_write_grid(tmp_path))
    for path in tmp_path.glob("*.npz"):
        _change(path, study_json=json.dumps(dict(plan, water=True)))
    path = tmp_path / "split-0-4.npz"
    _change(path, positions=lambda x: x[:1], velocities=lambda v: v[:1],
            total_ev=lambda e: e[:1], unsafe_water_step=3)
    result = screen.assess(tmp_path, 2, 80.)
    failed = next(r for r in result["rows"] if not r["passed"])
    assert failed["failures"] == ["water geometry"] and failed["unsafe_water_step"] == 3
    assert result["passing_ratios"]["split"] == [2]
    _change(path, unsafe_water_step=5)
    with pytest.raises(ValueError, match="water guard"):
        screen.assess(tmp_path, 2, 80.)


def test_inner_spectrum_can_reject_matching_outer_samples(tmp_path):
    _write_grid(tmp_path)
    path = tmp_path / "split-0-2.npz"
    _change(path, positions=lambda x: x + np.arange(len(x))[:, None, None] % 2)
    row = screen.assess(tmp_path, 2, 80.)["rows"][2]
    assert row["endpoint_tv"] == 0. and row["inner_tv"] > .15
    assert row["failures"] == ["spectrum"]


def test_mean_temperature_distances_and_displacement(tmp_path):
    _write_grid(tmp_path)
    path = tmp_path / "split-1-4.npz"

    def move(x):
        x[1:, 0, 0] += 4.
        return x

    _change(path, positions=move, velocities=lambda v: np.concatenate((v[:1], v[1:] * 1.1)))
    row = screen.assess(tmp_path, 2, 80.)["rows"][-1]
    assert {"distances", "msd", "temperature"} <= set(row["failures"])


def test_wrong_study_and_missing_trials(tmp_path):
    _write_grid(tmp_path, identical=True)
    with pytest.raises(ValueError, match="duplicate starting"):
        screen.assess(tmp_path, 2, 80.)
    _write_grid(tmp_path)
    with pytest.raises(ValueError, match="trial grid"):
        screen.assess(tmp_path, 3, 80.)
    with pytest.raises(ValueError, match="at least two"):
        screen.assess(tmp_path, 1, 80.)
    bad = tmp_path / "full-01-1.npz"
    bad.touch()
    with pytest.raises(ValueError, match="unexpected trial"):
        screen.assess(tmp_path, 2, 80.)
    bad.rename(tmp_path / "outside.npz")
    for k in range(2):
        (tmp_path / f"split-{k}-4.npz").rename(tmp_path / f"held-{k}.npz")
    with pytest.raises(ValueError, match="saved plan"):
        screen.assess(tmp_path, 2, 80.)



@pytest.mark.parametrize("change,reason", [
    (dict(m=2), "timestep or ratio"), (dict(ratio=3), "trial label"),
    (dict(study_json="unrelated"), "mixed study"), (dict(inner_fs=.3), "integral step"),
    (dict(inner_fs=.5), "timestep does not match"), (dict(inner_fs=np.nan), "invalid timestep"),
    (dict(cell=np.ones((3, 3))), "diagonal cell"), (dict(positions=lambda x: x[:-1]), "samples"),
    (dict(velocities=lambda v: v * np.nan), "finite real"), (dict(mass=[1., 1., 1.]), "masses"),
    (dict(velocities=lambda v: v + 1.), "different initial"), (dict(total_ev=lambda e: e - .01), "different initial"),
])
def test_mismatched_trial_is_never_used(tmp_path, change, reason):
    _write_grid(tmp_path)
    _change(tmp_path / "split-0-4.npz", **change)
    with pytest.raises(ValueError, match=reason):
        screen.assess(tmp_path, 2, 80.)


def test_spectral_limits_and_minimum_images():
    with pytest.raises(ValueError, match="water and aluminium"):
        screen._protocol(np.array([1, 8]))
    with pytest.raises(ValueError, match="spectrum"):
        screen._spectrum(np.ones((28, 3, 3)), .5, .025)
    y = np.zeros((3, 2, 3))
    y[:, 1, 0] = [8.9, -.1, 18.1]
    np.testing.assert_allclose(screen._distance_cdf_samples(y, np.ones(3) * 9.), .1)


def test_controls_and_protocol_must_be_usable(tmp_path):
    with pytest.raises(ValueError, match="need full"):
        screen.assess(tmp_path, 2, 80.)
    _write_grid(tmp_path)
    path = tmp_path / "full-0-1.npz"
    _change(path, study_json=0)
    with pytest.raises(ValueError, match="invalid study"):
        screen.assess(tmp_path, 2, 80.)
    _write_grid(tmp_path)
    _change(path, velocities=lambda v: v * 0)
    with pytest.raises(ValueError, match="kinetic energy"):
        screen.assess(tmp_path, 2, 80.)
    _write_grid(tmp_path)
    _change(path, positions=lambda x: x[:-1], total_ev=lambda e: e[:-1], velocities=lambda v: v[:-1])
    with pytest.raises(ValueError, match="complete direct"):
        screen.assess(tmp_path, 2, 80.)
