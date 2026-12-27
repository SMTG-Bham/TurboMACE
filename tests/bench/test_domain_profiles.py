"""Domain profiling keeps one unambiguous row per rank, even with only rank zero's log."""
import json

import pytest

from bench.domain import collect, profiles


def _profile(i, prof=True, clocks=False):
    acc = {k: .01 for k in profiles.TIMES}
    acc.update(n_build=2, n_compute=10, halo_bytes=1234567 + i, halo_rounds=20,
               halo_wait=.002 + i * .001, halo_xfer=.005 * i)
    gpu = dict(zip(profiles.HALO_KEYS, [2500., 3200., 900., 15, 10, 5])) if clocks else {}
    values = list(map(float, profiles.pack(acc, gpu, 26 - i)))
    return dict(profiles.rank_records(values, rank=i, gpus=2, tag="small", job="1003954", step_ms=2.01 + i,
                                      owned=7 + i, ghosts=11 - i, atoms=15, steps=10, prof=prof))


def test_gathered_row_uses_independent_gpu_counters():
    assert _profile(0, prof=False) == {}
    assert set(_profile(0, prof=False, clocks=True)) == {"HALO"}
    assert set(_profile(0)) == {"DDPROF"}
    p = _profile(1, clocks=True)
    d, h = p["DDPROF"], p["HALO"]
    assert (d["n_compute"], d["n_build"], d["halo_rounds"]) == (10, 2, 20)
    assert (d["owned"], d["ghosts"], d["edges"]) == (8, 10, 25)
    assert (d["compute"], d["halo_wait"], d["halo_xfer"]) == (1., .3, .5)
    assert d["halo_bytes"] == 1234568 and d["halo_gbps"] == .25
    assert _profile(0)["DDPROF"]["halo_gbps"] is None
    assert h["gap_ms"] == .57 and h["rounds_per_step"] == 1.5 and h["overlapped"] == [10, 5]
    assert h["step_ms"] == d["step_ms"] == 3.01


def test_streaming_collection(tmp_path):
    log = tmp_path / "profile-175021.log"
    log.write_text("OPS time\nnoise\nrank: DDPROF " + json.dumps(_profile(1)["DDPROF"]) + "\n")
    records = list(collect.records(log))
    assert [r["kind"] for r in records] == ["OPS", "DDPROF"]
    assert records[0]["data"]["raw"] == "time" and records[1]["job"] == "175021"
    target = tmp_path / "records.jsonl"
    collect.main(target, [log, log])
    assert list(collect.records(target)) == records
    with pytest.raises(ValueError, match="distinct"):
        collect.main(log, [log])
    assert list(collect.records(log)) == records
    # Only DD has the historical log truncation workaround.
    log.write_text('DDPROF {"rank": 1\nDD {"atoms": 40\n')
    prof, run = collect.records(log)
    assert "raw" in prof["data"] and run["data"] == {"atoms": 40}
    target.write_text("[]\n")
    with pytest.raises(ValueError, match="object"):
        list(collect.records(target))



def _run():
    header = dict(gpus=2, prof=True, atoms=15, steps=10, ms_per_step=3.01,
                  protocol={"timer": "max rank"}, job="1003954", tag="small")
    return [header, _profile(1)["DDPROF"], _profile(0)["DDPROF"]]


def _log(tmp_path, rows):
    log = tmp_path / "profile-175021.log"
    log.write_text("DD {}\nDDPROF {}\n" + "".join(
        ("DD " if "prof" in r else "DDPROF ") + json.dumps(r) + "\n" for r in rows))
    return log


def test_rank_summary_from_unordered_logs(tmp_path, capsys):
    from pathlib import Path

    from turbomace_doctor import benchmarks

    root = Path(__file__).resolve().parents[2]
    assert benchmarks.resolve("domain", ["--rank-summary", "--help"], root) == ("bench.domain.profiles", ["--help"])
    log = _log(tmp_path, _run())
    out = tmp_path / "summary.json"
    args = [str(log), "--tag", "small", "--gpus", "2", "--output"]
    assert profiles.main([*args, str(out)]) == 0
    assert "halo_wait" in capsys.readouterr().out
    result = json.loads(out.read_text())
    assert [r["rank"] for r in result["ranks"]] == [0, 1]
    assert result["job"] == "1003954"
    assert result["ranges"]["ghosts"] == dict(min=10, median=10.5, max=11, max_ranks=[0])
    assert result["ranges"]["halo_wait"]["max_ranks"] == [1]
    assert result["ranges"]["engine"]["max_ranks"] == [0, 1]
    before = log.read_bytes()
    with pytest.raises(SystemExit):
        profiles.main([*args, str(log)])
    assert before == log.read_bytes()
    record = tmp_path / "records.jsonl"
    collect.main(record, [log])
    assert profiles.summarise(record, "small", 2) == result


def test_legacy_counters_and_per_rank_files(tmp_path):
    header, *rows = _run()
    del header["protocol"]
    for row in rows:
        for key in ("job", "owned", "ghosts", "edges", "halo_wait", "halo_xfer", "halo_bytes", "halo_rounds"):
            del row[key]
    result = profiles.summarise(_log(tmp_path, [header, *rows]), "small", 2)
    assert result["job"] == "1003954"
    assert "ghosts" not in result["ranges"] and "halo_wait" not in result["ranges"]
    rec = tmp_path / "records.jsonl"
    data = [dict(kind="DD" if not i else "DDPROF", log=f"log{i}", job="1003954", data=d)
            for i, d in enumerate([header, *rows])]
    rec.write_text("".join(json.dumps(x) + "\n" for x in data))
    assert profiles.summarise(rec, "small", 2) == result
    del data[1]["job"]
    rec.write_text("".join(json.dumps(x) + "\n" for x in data))
    with pytest.raises(ValueError, match="without job ids"):
        profiles.summarise(rec, "small", 2)


@pytest.mark.parametrize("index,change,reason", [
    (0, {"prof": False}, "one profiled"), (0, {"steps": 0}, "step count"),
    (0, {"ms_per_step": 2.01}, "maximum rank time"), (0, {"protocol": "x"}, "protocol"),
    (1, {"gpus": 2.}, "GPU count"), (1, {"rank": -1}, "invalid or duplicate"),
    (1, {"rank": 0}, "duplicate rank"), (1, {"rank": True}, "duplicate rank"),
    (1, {"tag": "other"}, "missing ranks"), (1, {"atoms": 12}, "atom or compute count"),
    (1, {"n_compute": 11}, "compute count"), (1, {"n_build": 11}, "build count"),
    (1, {"job": "unrelated"}, "different jobs"), (1, {"owned": 10}, "do not cover"),
    (1, {"halo_wait": float("nan")}, "finite"), (1, {"halo_xfer": -1}, "finite"),
    (1, {"halo_bytes": 0.5}, "integer"), (1, {"halo_rounds": 21}, "halo round counts"),
    (1, {"step_ms": 0.}, "rank step"), (2, {"n_build": 1}, "build or halo"),
    (2, {"raw": "truncated"}, "unreadable"),
])
def test_invalid_profiles_are_rejected(tmp_path, index, change, reason):
    rows = _run()
    rows[index].update(change)
    with pytest.raises(ValueError, match=reason):
        profiles.summarise(_log(tmp_path, rows), "small", 2)


def test_missing_or_mixed_profiles(tmp_path):
    with pytest.raises(ValueError, match="positive GPU"):
        profiles.summarise("missing", "small", 0)
    records = _run()
    with pytest.raises(ValueError, match="exactly one"):
        profiles.summarise(_log(tmp_path, records * 2), "small", 2)
    with pytest.raises(ValueError, match="missing ranks"):
        profiles.summarise(_log(tmp_path, [dict(records[0], gpus=1024)]), "small", 1024)
    del records[1]["halo_wait"]
    with pytest.raises(ValueError, match="halo_wait"):
        profiles.summarise(_log(tmp_path, records), "small", 2)
    del records[1]["ghosts"]
    with pytest.raises(ValueError, match="ghosts"):
        profiles.summarise(_log(tmp_path, records), "small", 2)
