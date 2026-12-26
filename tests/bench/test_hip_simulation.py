"""Exercise complete driver timings and accuracy checks without an AMD card."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from bench import hip_simulation as bench

MODEL = Path(__file__).resolve().parents[2] / "python/turbomace_doctor/data/doctor.tmace"


def initial(case):
    atoms = Atoms("HOH", positions=[[1., 1., 1.], [1.9, 1.2, 1.], [2.3, 2., 1.2]],
                  cell=[5.4, 5.7, 6.], pbc=True)
    atoms.set_velocities(np.arange(9).reshape(-1, 3) * .002)
    return [atoms.copy() for _ in range(case.batch)], "fixture", 200., .1


@pytest.mark.parametrize("policy", bench.POLICIES)
def test_driver_smoke(monkeypatch, policy):
    monkeypatch.setattr(bench, "initial", initial)
    monkeypatch.setenv("TM_MD_SYNC", "1")
    args = SimpleNamespace(device="cpu", policy=policy, model=MODEL, system="Si", batch=2, atoms=3, steps=3,
                           samples=2, max_atoms=3, precision="fp64", radial="exact")
    report = bench.measure(args)
    json.dumps(report, allow_nan=False)
    assert report["accuracy"]["passed"]
    assert report["repeat_final_energy_equal"]
    assert len(report["counters_including_cold"]) == len(report["final_eV_per_atom"]) == 3
    assert len(report["timing"]["samples_seconds"]) == 2
    assert report["timing"]["atom_steps_per_second"] == pytest.approx(18 / report["timing"]["median_seconds"])
    assert report["source"]["simulation_switches"]["TM_MD_SYNC"] == "1"
    assert report["case"]["fixture_sha256"] == "fixture"
    assert ("mean_temperature_K" in report) == (policy in bench.DYNAMICS)
    assert ("max_energy_excursion_eV_per_atom" in report) == (policy == "nve")


@pytest.mark.parametrize("options", [["--steps", "0"], ["--samples", "0"], ["--max-atoms", "-1"],
                                     ["--device", "cuda:0"], ["--atoms", "13825"]])
def test_reject_bad_request_before_loading(monkeypatch, options, tmp_path):
    monkeypatch.setattr(sys, "argv", ["hip_simulation", "--model", "missing", "--policy", "nve",
                                     "--output", str(tmp_path / "out.json"), *options])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2
