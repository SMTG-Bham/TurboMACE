"""Noise over independent paths and targets, including the exact harmonic limit."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from support.pimd_helpers import HarmonicTrap

import turbomace
from bench import conditional_force as study


class Trap(HarmonicTrap):
    def compute(self, frames, forces, stress):
        q = np.stack([frame.positions for frame in frames])
        return {"energy": .5 * self.k0 * np.sum(q**2, axis=(1, 2)), "forces": -self.k0 * q.reshape(-1, 3)}


@pytest.fixture
def argv(monkeypatch, tmp_path):
    model = tmp_path / "trap.tmace"
    starts = tmp_path / "starts.xyz"
    model.write_bytes(b"harmonic")
    write(starts, [Atoms("H", positions=[[x, .2, -.05]]) for x in (0., .1)], format="extxyz")
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: Trap(1.))
    return ["--model", str(model), "--starts", str(starts), "--steps", "48", "--equilibration", "12",
            "--discard", "8", "--beads", "4", "--fit-walkers", "2", "--walkers", "4"]


def test_disjoint_pairs_and_target_errors():
    x = np.zeros((4, 10, 1, 3))
    x[2] = 1
    x[3] = 3
    estimates = study.noise(x)
    assert estimates == {"pair_variance": [.5, 4.5], "variance": 2.5, "pair_sem": 2.}
    rows = [{"estimates": {"A": estimates}}, {"estimates": {"A": study.noise(x * 2)}}]
    assert study.aggregate(rows[:1])["A"]["target_sem"] is None
    assert study.aggregate(rows)["A"] == pytest.approx({"mean_variance": 6.25, "target_sem": 3.75})
    for bad in (x[:3], x[:2], x[..., 0], x + np.nan, x[:, :0], x[:, :, :0]):
        with pytest.raises(ValueError, match="independent pairs"):
            study.noise(bad)


def test_harmonic_cli_and_seed_domains(tmp_path, argv):
    path = tmp_path / "first.json"
    study.main(argv + ["--output", str(path)])
    report = json.loads(path.read_text())
    assert report["complete"] and len(report["targets"]) == 2
    assert report["model_sha256"] == hashlib.sha256(b"harmonic").hexdigest()
    seeds = set()
    for row in report["targets"]:
        seeds.add(row["seed"])
        assert not np.allclose(row["centroid"], row["bead"])
        for stage in ("centroid", "bead", "fit"):
            seeds.add(row["sampling"][stage]["seed"])
            assert min(row["sampling"][stage]["moves"]) > 0
        estimates = row["estimates"]
        for name in ("centroid", "harmonic"):
            assert estimates[name]["variance"] < 1.e-22
        assert estimates["average"]["variance"] > 0 and estimates["bead"]["variance"] > 0
        assert len(estimates["fitted"]["pair_variance"]) == 2
        assert np.shape(estimates["harmonic"]["difference_sem"]) == (1, 3)
        assert row["fitted_weights"][0] == 1.
    assert len(seeds) == 8
    second = tmp_path / "second.json"
    study.main(argv + ["--output", str(second)])
    assert json.loads(second.read_text())["summary"] == report["summary"]
    with pytest.raises(SystemExit):
        study.main(argv + ["--output", str(path)])
    assert json.loads(path.read_text()) == report
    repeat = tmp_path / "repeat.json"
    study.main(argv + ["--sampling-seed", "535", "--output", str(repeat)])
    other = json.loads(repeat.read_text())
    for a, b in zip(report["targets"], other["targets"], strict=True):
        assert a["seed"] == b["seed"] and a["centroid"] == b["centroid"] and a["bead"] == b["bead"]
        assert not seeds.intersection(s["seed"] for s in b["sampling"].values())
        assert a["estimates"]["average"] != b["estimates"]["average"]


def test_failed_or_stationary_run_is_incomplete(tmp_path, monkeypatch, argv):
    import turbomace.pimd as pimd
    from turbomace.pimd import coarse_graining

    path = tmp_path / "failure.json"
    with monkeypatch.context() as mp:
        mp.setattr(pimd, "pimd", lambda *a, **kw: [SimpleNamespace(failed=True)])
        with pytest.raises(RuntimeError, match="equilibration"):
            study.main(argv + ["--output", str(path)])
    assert json.loads(path.read_text())["complete"] is False

    def stationary(atoms, model, beads, t, *, walkers, steps, **kw):
        q = np.broadcast_to(atoms.positions, (walkers, steps, beads, len(atoms), 3))
        return q, -q, np.zeros(walkers)

    monkeypatch.setattr(coarse_graining, "conditional_paths", stationary)
    with pytest.raises(RuntimeError, match="stationary"):
        study.main(argv + ["--output", str(tmp_path / "stuck.json")])


@pytest.mark.parametrize("option,value", [("--walkers", "5"), ("--steps", "8"), ("--temperature", "nan"),
                                          ("--centroid-refresh", "1.1"), ("--max-atoms", "0"), ("--beads", "1")])
def test_invalid_options(tmp_path, argv, option, value):
    with pytest.raises(SystemExit, match="2"):
        study.main(argv + [option, value, "--output", str(tmp_path / "bad.json")])
