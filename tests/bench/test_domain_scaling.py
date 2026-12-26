"""Exercise strong and weak scaling tables with measured records and explicit negative controls."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.domain import scaling

SULIS = Path(__file__).resolve().parents[1] / "fixtures/benchmarks/sulis-dd-2026-11/records.jsonl"


def _row(gpus, tag="trial-1", *, reps=32, rate=None):
    atoms = 5 * reps ** 3
    rate = rate or 1_000_000 * gpus
    return dict(gpus=gpus, tag=tag, steps=10, prof=False, atoms=atoms, reps=reps, grid=[1, 1, gpus],
                nodes=1, ms_per_step=round(1000 * atoms / rate, 2), atom_steps_per_s=rate,
                engine=dict(mode="auto"), energy=[[10, -atoms], [20, -0.9 * atoms]])


def _records(tmp_path, rows):
    path = tmp_path / "measurements.jsonl"
    path.write_text("".join(json.dumps(dict(data=d, job="12340", log="run.log", kind="DD")) + "\n" for d in rows))
    return path


def test_recorded_job_precedes_numeric_log_suffix(tmp_path):
    path = _records(tmp_path, [dict(_row(gpus), job="33344") for gpus in (1, 2)])
    actual = scaling.summarise([path], "*", (1, 2), 1, jobs=["33344"])
    assert actual["rows"][0]["sources"] == ["run.log (job 33344)"]


def test_sulis_replay(tmp_path, capsys):
    out = tmp_path / "strong.json"
    flags = [str(SULIS), "--tag", "s2M-tiled", "--gpus", "9,6,1,3", "--repeats", "1", "--output", str(out)]
    assert scaling.main([*flags, "--target", "97"]) == 0
    result = json.loads(out.read_text())
    assert result["meets_target"] and [r["gpus"] for r in result["rows"]] == [1, 3, 6, 9]
    row = result["rows"][-1]
    assert row["per_gpu"] == pytest.approx(2_483_596 / 9)
    assert row["efficiency_pct"] == pytest.approx(97.66, abs=0.01)
    assert 0 < row["max_delta_ev_per_atom"] < 1e-8
    assert "Historical records" in capsys.readouterr().out
    assert scaling.main([*flags, "--target", "98"]) == 1
    assert not json.loads(out.read_text())["meets_target"]
    assert scaling.main(flags + ["--repeats", "2"]) == 1


def test_weak_cubic_repeat_and_selection(tmp_path):
    rows = [_row(1, "other"), _row(3), _row(3, "extra")]
    for i in (1, 2):
        rows.extend([_row(1, f"trial-{i}"), _row(2, f"trial-{i}", reps=41, rate=1_700_000 + i * 100_000)])
    path = _records(tmp_path, rows)
    result = scaling.summarise([path], "trial-*", (1, 2), 2, weak_atoms=170000, jobs=["12340"])
    assert result["kind"] == "weak" and result["meets_target"] is None
    row = result["rows"][1]
    assert row["atom_steps_per_s"] == 1_850_000 and row["efficiency_pct"] == 92.5
    assert row["spread_pct"] == pytest.approx(1e7 / 1_850_000)
    assert row["max_delta_ev_per_atom"] == 0
    with pytest.raises(ValueError, match="fixed cell size"):
        scaling.summarise([path], "trial-*", (1, 2), 2)
    with pytest.raises(ValueError, match="cubic repeat"):
        scaling.summarise([path], "trial-*", (1, 2), 2, weak_atoms=1000000)
    with pytest.raises(ValueError, match="have 0 runs"):
        scaling.summarise([path], "trial-*", (1, 2), 2, jobs=["54321"])
    with pytest.raises(ValueError, match="repeats a run"):
        scaling.summarise([path, path], "trial-*", (1, 2), 2)
    with pytest.raises(ValueError, match="one GPU"):
        scaling.summarise([path], "trial-*", (2, 3), 2)
    rows[-1]["energy"][-1][1] += 1
    with pytest.raises(ValueError, match="energy limit"):
        scaling.summarise([_records(tmp_path, rows)], "trial-*", (1, 2), 2, weak_atoms=170000)


@pytest.mark.parametrize("change,reason", [
    (dict(prof=True), "unprofiled"), (dict(steps=20), "all energy samples"),
    (dict(steps=20, energy=[[10, 1], [20, 1], [30, 1]]), "mixed timed"),
    (dict(reps=33), "SrTiO3"), (dict(nodes=3), "node count"), (dict(grid=[1, 1, 1]), "domain grid"),
    (dict(atom_steps_per_s=-1), "positive"), (dict(ms_per_step=float("nan")), "finite"),
    (dict(ms_per_step=2), "inconsistent throughput"), (dict(engine={}), "engine mode"),
    (dict(engine={"mode": "tiled"}), "mixed engine"), (dict(protocol={"cuda": "12.9"}), "protocols"),
    (dict(energy=[[10, 1], [20, 1]]), "energy limit"),
])
def test_reject_invalid_or_mixed_series(tmp_path, change, reason):
    with pytest.raises(ValueError, match=reason):
        scaling.summarise([_records(tmp_path, [_row(1), {**_row(2), **change}])], "trial-1", (1, 2), 1)


def test_one_incomplete_protocol_is_not_a_historical_series(tmp_path):
    rows = [dict(_row(g), protocol={}) for g in (1, 2)]
    with pytest.raises(ValueError, match="incomplete timing"):
        scaling.summarise([_records(tmp_path, rows)], "*", (1, 2), 1)


def test_job_logs_and_model_build_provenance(tmp_path, monkeypatch, capsys):
    args = SimpleNamespace(model=__file__, set="regen_edges=0", tile_rows=32768)
    hardware = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda device: "B200"), __version__="2.8",
                               version=SimpleNamespace(cuda="12.9"), distributed=SimpleNamespace(get_backend=lambda: "nccl"))
    monkeypatch.setenv("TM_HALO_OVERLAP", "0")
    protocol = scaling.protocol(args, hardware, SimpleNamespace(__file__=__file__), "cuda:0")
    assert protocol["settings"]["TM_HALO_OVERLAP"] == "0"
    assert protocol["backend"] == "nccl" and len(protocol["model_sha256"]) == 64
    log = tmp_path / "scale-12345.log"
    rows = [dict(_row(g), protocol=protocol, peak_rss_bytes_max=100 * g) for g in (1, 2)]
    log.write_text("".join("DD " + json.dumps(row) + "\n" for row in rows))
    report = scaling.summarise([log], "*", (1, 2), 1)
    assert report["rows"][1]["peak_rss_bytes_max"] == 200
    assert scaling.main([str(log), "--tag", "trial-1", "--gpus", "1,2", "--repeats", "1", "--jobs", "12345"]) == 0
    assert "Historical" not in capsys.readouterr().out
    assert scaling.main([str(log), "--tag", "*", "--target", "nan"]) == 1
