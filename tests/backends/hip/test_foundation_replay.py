"""Replay host graphs from the foundation runner. All model calls in this file use CPU."""
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from support.hip_drivers import CHECKPOINT, structures
from turbomace import load


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts" / "hip"))
    import replay_foundation
    return replay_foundation


@pytest.fixture
def saved(tmp_path, replay):
    q = replay.qualification
    model = load(CHECKPOINT, device="cpu", precision="fp32", radial="exact")
    ref = load(CHECKPOINT, device="cpu", precision="fp64", radial="exact")
    cases = [("crystal", structures()[0]), ("atom", Atoms("O"))]
    oracle = {name: ref.compute([atoms], stress=bool(atoms.pbc.all()), node_energy=True) for name, atoms in cases}
    program = dict(head="test", sha256=q.sha256(CHECKPOINT),
                   oracle={k: q.save_arrays(tmp_path, k, a) for k, a in oracle.items()})
    (tmp_path / "head-0.tmace").write_bytes(CHECKPOINT.read_bytes())
    rows = q.fixed_graph_controls(model, cases, oracle, tmp_path, "f32", "CPU")
    mode = dict(head="test", precision="fp32", radial="exact", limits=q.LIMITS["fp32", "exact"].copy(),
                fixed_graphs=rows)
    return dict(schema_version=1, diagnostics=True, purpose="cpu_control", backend="CPU", finished="done", status="failed",
                checkpoint={"sha256": "0"*64}, modes=[mode], programs=[program],
                coverage=dict(heads=["test"], elements=[1, 6, 8],
                              geometries=[q.geometry_record(name, atoms) for name, atoms in cases]))


def test_replay_uses_saved_graphs_and_keeps_original_status(tmp_path, replay, saved, monkeypatch):
    from turbomace import neighbors

    monkeypatch.setattr(neighbors, "build_graph", lambda *args: pytest.fail("unexpected neighbour rebuild"))
    source = tmp_path / "cpu-control.json"
    source.write_text(json.dumps(saved))
    output = tmp_path / "replay.json"
    args = [str(source), "--output", str(output)]
    assert replay.main(args) == 0
    result = json.loads(output.read_text())
    assert result["source_status"] == "failed" and result["purpose"] == "cpu_graph_replay"
    assert result["source_sha256"] == replay.qualification.sha256(source)
    graphs = result["heads"][0]["graphs"]
    assert len(graphs) == 6 and all(row["identical"] for row in graphs)
    assert graphs[2]["n_edges"] == 0
    for row in graphs:
        for case in row["cases"]:
            assert ("S" in case["cpu_vs_recorded"]) == (case["name"] == "crystal")
            assert all(delta == 0 for delta in case["cpu_vs_recorded"].values())
            assert case["recorded_vs_oracle"] == case["cpu_vs_oracle"]
    with pytest.raises(SystemExit):
        replay.main(args)


def test_graph_delta_keeps_atom_and_stress_units(tmp_path, replay, saved):
    q = replay.qualification
    row = saved["modes"][0]["fixed_graphs"][-1]
    values = q.load_arrays(tmp_path, row["outputs"])
    values["energy"][0] += 0.75
    values["dE_dstrain"][0, 1, 1] += structures()[0].get_volume() / 2
    row["outputs"] = q.save_arrays(tmp_path, "changed", values)
    ref = q.load_arrays(tmp_path, saved["programs"][0]["oracle"]["crystal"])
    actual = next(q.graph_cases([("crystal", structures()[0]), ("atom", Atoms("O"))], values))[2]
    row["cases"][0]["errors"] = q.absolute_errors(ref, actual, 3, True, "CPU")
    path = tmp_path / "example.json"
    path.write_text(json.dumps(saved))
    last = replay.replay(path)["heads"][0]["graphs"][-1]
    assert not last["identical"]
    assert {"E", "S"} <= set(last["cases"][0]["recorded_over_limit"])
    assert not set(last["cases"][0]["cpu_over_limit"]) & {"E", "S"}
    assert last["cases"][0]["cpu_vs_recorded"] == pytest.approx({"E": 0.25, "S": 0.5, "F": 0., "NE": 0.})
    assert last["cases"][1]["cpu_vs_recorded"] == {"E": 0., "F": 0., "NE": 0.}


def test_replay_rejects_incomplete_or_unmatched_evidence(tmp_path, replay, saved):
    path = tmp_path / "damaged.json"

    def reject(record, key, value, message):
        previous, record[key] = record[key], value
        path.write_text(json.dumps(saved))
        with pytest.raises(ValueError, match=message):
            replay.replay(path)
        record[key] = previous

    reject(saved, "diagnostics", False, "completed foundation")
    reject(saved, "purpose", "hip_qualification", "completed foundation")
    reject(saved["coverage"]["geometries"][0], "sha256", "0"*64, "geometry")
    reject(saved["programs"][0], "sha256", "0"*64, "program")
    mode = saved["modes"][0]
    reject(mode["limits"], "E", 1., "limits")
    rows = mode["fixed_graphs"]
    reject(mode, "fixed_graphs", rows[1:], "two orders")
    reject(rows[0]["cases"][0]["errors"], "S", 1., "recorded errors")
    reject(rows[0]["identical_repeat"], "forces", False, "non-repeating")
    reject(rows[1], "graph", rows[0]["graph"], "permutation")
    reject(rows[0], "group", ["atom"], "native graph")
    reject(rows[0], "n_edges", rows[0]["n_edges"] + 1, "layout")
    q = replay.qualification
    arrays = q.load_arrays(tmp_path, rows[0]["graph"])
    for name, change, reason in (("species", 1, "geometry"), ("sender", -1000, "atom index")):
        bad = dict(arrays)
        bad[name] = arrays[name] + change
        reject(rows[0], "graph", q.save_arrays(tmp_path, name, bad), reason)
