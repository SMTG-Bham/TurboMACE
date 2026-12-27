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
    target.write_text("[]\n")
    with pytest.raises(ValueError, match="object"):
        list(collect.records(target))
