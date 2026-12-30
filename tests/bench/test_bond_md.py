"""Controls for the single-device fixed-bond benchmark."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from support.hip_drivers import CHECKPOINT

from bench import bond_md as bench


@pytest.mark.parametrize("case,count", [("water", 81), ("solute", 6), ("solution", 63)])
def test_box(case, count):
    atoms, pairs, params = bench.system(case, 3)
    assert len(atoms) == (81 if case == "water" else 66)
    assert pairs.shape == (count, 2)
    assert len(set(map(tuple, pairs))) == count
    assert params["timestep"] == (2. if case == "water" else 1.)
    if case != "water":
        assert atoms.has("momenta")
        np.testing.assert_allclose(atoms.get_momenta().sum(0), 0., atol=1.e-14)


def test_compare_final_observables(tmp_path, monkeypatch):
    from turbomace.constraints import bonds

    monkeypatch.setenv("TM_BONDS_FUSED", "1")
    limit = bonds._DIRECT_LIMIT
    frame, output = tmp_path / "ref.npz", tmp_path / "test.json"
    args = ["--model", str(CHECKPOINT), "--device", "cpu", "--steps", "2", "--warmup", "1",
            "--reps", "2", "--repeat", "2"]
    bench.main([*args, "--mode", "sweep", "--frame", str(frame)])
    bench.main([*args, "--mode", "tensor", "--reference", str(frame)])
    bench.main([*args, "--mode", "default", "--reference", str(frame), "--output", str(output)])
    row = json.loads(output.read_text())
    assert len(row["samples"]) == 2
    assert row["n_atoms"] == row["n_bonds"] == 24
    assert row["ms_per_step"] == 500 * row["median_wall_s"]
    assert row["atom_steps_per_s"] == 48 / row["median_wall_s"]
    assert row["peak_torch_bytes"] is None
    assert row["max_bond_error_A"] < 1.e-10
    diff = row["max_abs_difference"]
    assert set(diff) == {"positions_A", "velocities", "forces_eV_A", "energy_eV", "stress_eV_A3"}
    assert max(diff.values()) < 1.e-8
    assert bonds._DIRECT_LIMIT == limit and os.environ["TM_BONDS_FUSED"] == "1"
    with pytest.raises(SystemExit):
        bench.main([*args, "--mode", "default", "--case", "water", "--steps", "1", "--reference", str(frame)])


def test_no_silent_fallback():
    stats = SimpleNamespace(graph_steps=2, graph_fallbacks=0, oom_retries=0)
    result = SimpleNamespace(steps=2, failed=False)
    bench._validate(result, stats, 2, True)
    for attr, value in (("graph_steps", 0), ("graph_fallbacks", 1), ("oom_retries", 1)):
        with pytest.raises(RuntimeError, match="fallback"):
            bench._validate(result, SimpleNamespace(**{**vars(stats), attr: value}), 2, True)
    with pytest.raises(RuntimeError, match="fallback"):
        bench._validate(result, stats, 2, False)
    with pytest.raises(RuntimeError, match="failed"):
        bench._validate(result, stats, 3, True)


@pytest.mark.parametrize("args", [["--case", "solute", "--reps", "2"], ["--repeat", "0"], ["--mode", "graph"]])
def test_arguments(args):
    with pytest.raises(SystemExit):
        bench.main(["--model", "unused", "--mode", "default", "--device", "cpu", *args])
