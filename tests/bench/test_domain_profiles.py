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


def _events(*, legacy=False, change=None, job="1003954"):
    rows = [_profile(i, prof=False, clocks=True)["HALO"] for i in [1, 0]]
    header = dict(_run()[0], prof=False)
    if legacy:
        header.pop("protocol")
        header["ms_per_step"] = 2.01
        for row in rows:
            for k in ("job", "gpus", "atoms", "steps", "rounds"):
                row.pop(k, None)
    if change:
        change(header, rows)
    return [dict(kind="DD", log="job.log", job=job, data=header),
            *(dict(kind="HALO", log="job.log", job=job, data=r) for r in rows)]


def _archive(tmp_path, records):
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_partial_clocks_are_not_measured_zeros():
    acc = dict.fromkeys(profiles.TIMES + profiles.COUNTS, 0)
    packed = profiles.pack(acc, {"halo_overlap_fwd": 10, "halo_rounds": 10}, 25)
    assert not list(profiles.rank_records(packed, prof=False, rank=0, gpus=2, atoms=15, steps=10,
                                         tag="t", job="1", step_ms=2, owned=7, ghosts=11))


def test_exposed_gap_is_measured_on_each_rank(tmp_path, capsys):
    def skew(_, rows):
        rows[0].update(gap_fwd_ms=.11, gap_bwd_ms=.32, gap_ms=.43)
        rows[1].update(gap_fwd_ms=.25, gap_bwd_ms=.10, gap_ms=.350001)  # rounded separately
    records = _events(change=skew)
    path = _archive(tmp_path, records)
    out = tmp_path / "summary.json"
    assert profiles.main([str(path), "--events", "--tag", "small", "--gpus", "2",
                          "--output", str(out)]) == 0
    assert "gap_ms" in capsys.readouterr().out
    result = json.loads(out.read_text())
    assert result["job"] == "1003954"
    assert [r["rank"] for r in result["ranks"]] == [0, 1]
    assert result["ranges"]["gap_ms"]["max"] == .43
    assert result["ranges"]["gap_ms"]["max_ranks"] == [1]
    assert result["ranges"]["gap_fwd_ms"]["max_ranks"] == [0]
    assert result["ranges"]["gap_bwd_ms"]["max_ranks"] == [1]
    assert result["ranges"]["cb_ms"]["max"] == .09
    assert result["step_ms"] == 3.01


def test_legacy_event_rows_require_one_identifiable_launch(tmp_path):
    a = _events(legacy=True)
    a[1]["data"]["gap_ms"] += .01  # independently rounded to hundredths in old logs
    b = _events(legacy=True, job="1003955")
    b[0]["data"]["job"] = "1003955"
    path = _archive(tmp_path, a + b)
    with pytest.raises(ValueError, match="exactly one"):
        profiles.halo_summary(path, "small", 2)
    result = profiles.halo_summary(path, "small", 2, job="1003954")
    assert result["step_ms"] == 2.01 and result["protocol"] is None
    # One archived job has only a stray row, with the same tag and log name as eight complete jobs.
    orphan = dict(a[1], job="1003956")
    assert profiles.halo_summary(_archive(tmp_path, a + [orphan]), "small", 2, job="1003954") == result
    with pytest.raises(ValueError, match="missing"):
        profiles.halo_summary(_archive(tmp_path, a[:2] + [orphan]), "small", 2, job="1003954")
    # Old rows omitted GPU count. Do not assign them to one of two launches by matching times.
    more = [dict(a[0], data=dict(a[0]["data"], gpus=3))]
    with pytest.raises(ValueError, match="ambiguous"):
        profiles.halo_summary(_archive(tmp_path, a + more), "small", 2)
    for rec in a[1:]:
        rec["data"]["gpus"] = 2
    assert profiles.halo_summary(_archive(tmp_path, more + a), "small", 2)["gpus"] == 2


@pytest.mark.parametrize("change, message", [
    (lambda h, rows: rows.pop(), "missing"),
    (lambda h, rows: rows.append(rows[1]), "duplicate"),
    (lambda h, rows: rows[0].update(rank=True), "rank"),
    (lambda h, rows: rows[0].update(job="200001"), "job"),
    (lambda h, rows: h.update(prof=True), "profile"),
    (lambda h, rows: rows[0].update(atoms=17), "atoms"),
    (lambda h, rows: rows[0].update(steps=20), "steps"),
    (lambda h, rows: rows[0].update(gap_ms=.99), "sum"),
    (lambda h, rows: rows[0].update(gap_ms=3.5, gap_fwd_ms=3.18), "step"),
    (lambda h, rows: rows[0].update(gap_bwd_ms=float("inf")), "gap_bwd_ms"),
    (lambda h, rows: rows[0].update(cb_ms=-1), "cb_ms"),
    (lambda h, rows: rows[0].update(rounds_per_step=0), "round"),
    (lambda h, rows: rows[0].update(rounds=14), "round"),
    (lambda h, rows: rows[0].update(overlapped=[20, 10]), "overlap"),
    (lambda h, rows: rows[0].update(overlapped=[True, 1]), "overlap"),
    (lambda h, rows: h.update(ms_per_step=2.01), "maximum"),
])
def test_bad_event_rows(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        profiles.halo_summary(_archive(tmp_path, _events(change=change)), "small", 2)


def test_short_intervals_survive_the_gather():
    acc = dict.fromkeys(profiles.TIMES + profiles.COUNTS, 0)
    clocks = dict(zip(profiles.HALO_KEYS, [12, 4, 800, 200, 100, 100]))
    packed = profiles.pack(acc, clocks, 25)
    records = dict(profiles.rank_records(packed, prof=False, rank=0, gpus=2, atoms=15, steps=100,
                                         tag="t", job="1", step_ms=2, owned=7, ghosts=11))
    h = records["HALO"]
    assert h["rounds"] == 200 and h["rounds_per_step"] == 2
    assert h["gap_fwd_ms"] == .00012 and h["gap_bwd_ms"] == .00004 and h["gap_ms"] == .00016


def test_raw_event_log_and_separate_rank_files(tmp_path):
    log = tmp_path / "events-100001.log"
    records = _events(legacy=True)
    log.write_text("".join(f"{r['kind']} {json.dumps(r['data'])}\n" for r in records))
    result = profiles.halo_summary(log, "small", 2)
    assert result["job"] == "1003954"  # the header wins over the filename
    records[1]["log"] = "rank-1.log"
    assert profiles.halo_summary(_archive(tmp_path, records), "small", 2) == result
    del records[1]["job"]
    with pytest.raises(ValueError, match="separate logs"):
        profiles.halo_summary(_archive(tmp_path, records), "small", 2)
    with pytest.raises(SystemExit):
        profiles.main([str(log), "--job", "1003954", "--tag", "small", "--gpus", "2"])
