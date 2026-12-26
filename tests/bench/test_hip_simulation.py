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
                           samples=2, max_atoms=3, precision="fp64", radial="exact", fix_com=True, noise="torch")
    report = bench.measure(args)
    json.dumps(report, allow_nan=False)
    assert report["accuracy"]["passed"]
    assert report["repeat_final_energy_equal"]
    assert len(report["counters_including_cold"]) == len(report["final_eV_per_atom"]) == 3
    assert len(report["timing"]["samples_seconds"]) == 2
    assert report["timing"]["atom_steps_per_second"] == pytest.approx(18 / report["timing"]["median_seconds"])
    assert report["source"]["simulation_switches"]["TM_MD_SYNC"] == "1"
    assert report["case"]["fixture_sha256"] == "fixture"
    if policy in bench.DYNAMICS:
        assert not report["step_graph"]["replayed_every_run"]
        assert not report["step_graph"]["fused_every_replay"]
        assert report["case"]["noise"] == "torch" and report["case"]["fix_com"]
    assert ("mean_temperature_K" in report) == (policy in bench.DYNAMICS)
    assert ("max_energy_excursion_eV_per_atom" in report) == (policy == "nve")


def test_graph_report_checks_every_sample_including_warmup():
    row = dict(graph_captures=1, graph_steps=12, graph_post_steps=11, graph_fallbacks=0, graph_chunks=3,
               graph_undone_steps=2, fused_pre_steps=12, fused_post_steps=11)
    usage = bench.graph_usage([row, row])
    assert usage == dict(replayed_every_run=True, chunks_every_run=True, discarded_steps=4, fused_every_replay=True)
    for key in ("fused_pre_steps", "fused_post_steps", "graph_post_steps"):
        assert not bench.graph_usage([{**row, key: 0}, row])["fused_every_replay"]
    for key, value in [("graph_steps", 0), ("graph_fallbacks", 1), ("graph_captures", 0)]:
        assert not bench.graph_usage([{**row, key: value}, row])["replayed_every_run"]


@pytest.mark.parametrize("options", [["--steps", "0"], ["--samples", "0"], ["--max-atoms", "-1"],
                                     ["--device", "cuda:0"], ["--atoms", "13825"],
                                     ["--device", "cpu", "--require-fused"],
                                     ["--policy", "nvt_langevin", "--require-fused"],
                                     ["--rebuild-mode", "overlap", "--device", "cpu"],
                                     ["--rebuild-mode", "sync", "--require-graph"],
                                     ["--rebuild-mode", "serial", "--skin", "0"],
                                     ["--prefetch-after", "0"], ["--skin", "nan"], ["--require-prefetch"]])
def test_reject_bad_request_before_loading(monkeypatch, options, tmp_path):
    monkeypatch.setattr(sys, "argv", ["hip_simulation", "--model", "missing", "--policy", "nve",
                                     "--output", str(tmp_path / "out.json"), *options])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("mode", ["sync", "serial"])
def test_rebuild_trial_records_all_runs(monkeypatch, mode):
    monkeypatch.setattr(bench, "initial", initial)
    args = SimpleNamespace(device="cpu", policy="nve", model=MODEL, system="Si", batch=2, atoms=3, steps=8,
                           samples=1, max_atoms=None, precision="fp64", radial="exact", fix_com=True, noise="torch",
                           skin=.01, prefetch_after=1, rebuild_mode=mode)
    report = bench.measure(args)
    json.dumps(report, allow_nan=False)
    assert report["case"]["requested_skin"] == .01
    assert len(report["rebuilds_including_cold"]) == 2 and report["repeat_final_state_equal"]
    assert len(report["final_state_sha256"][0]) == 64 and report["accuracy"]["passed"]
    assert report["source"]["rebuild_switches"]["TM_HIP_EXPERIMENTAL_GRAPH"] == "0"
    for row in report["rebuilds_including_cold"]:
        assert row["mode"] == mode
        assert row["host_seconds"]["initial"] > 0
        assert (row["peak_spare_bytes"] > 0) == (mode == "serial")
