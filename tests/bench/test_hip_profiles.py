"""The profiled HIP process cannot contribute to the suite's timing or memory samples."""
from copy import deepcopy
import json

import pytest

from bench import hip, suite


RECORD = """hip bwd conv                     1.250 ms  (2 x)
hip   conv send pass             0.375 ms
hip TOTAL               1.625 ms  (device sum; host graph build 0.460 ms)
hip host: graph 0.200 choose 0.010 tiles 0.150 plan 0.100 ms
"""


def _sample(index, repeats=1):
    return f"TM_HIP_EVENT_BEGIN {index}\n" + RECORD * repeats + f"TM_HIP_EVENT_END {index}\n"


def test_event_parser_keeps_nested_parts_and_multiple_engine_calls_separate():
    profile = hip._event_table(RECORD + _sample(0, 2) + _sample(1), 2)
    a, b = profile["samples"]
    assert a["engine_calls"] == 2
    assert a["ops_ms"] == {"bwd conv": 2.5}
    assert a["parts_ms"] == {"conv send pass": .75}
    assert b["engine_calls"] == 1 and b["host_ms"]["tiles"] == .15


@pytest.mark.parametrize("bad", [RECORD, _sample(1), _sample(0, 0), _sample(0) * 2,
                                 _sample(0).split("hip host:")[0],
                                 _sample(0).replace("1.250", "NaN"),
                                 _sample(0).replace("hip host:", "hip unknown:")])
def test_missing_truncated_or_modified_event_output_is_an_error(bad):
    with pytest.raises(ValueError):
        hip._event_table(bad, 1)


@pytest.mark.parametrize("mismatch", [False, True])
def test_bench_hip_profiles_only_after_timing(monkeypatch, tmp_path, mismatch):
    report = tmp_path / "hip.json"
    runs = []

    def worker(case, env, timeout, *, hip_events=0, **kwargs):
        runs.append((hip_events, env.get("TM_PROFILE")))
        assert env["TM_HIP_SENDER"] == "wave" and env["TM_BENCH_HIP_CHUNK_ROWS"] == "7"
        assert env["TM_HIP_RTC_SYMCON"] == "1" and env["TM_HIP_SYMCON_NODES"] == "2"
        assert env["TM_HIP_RTC_CONV_FWD"] == env["TM_HIP_RTC_CONV_RECV"] == "1"
        assert env["TM_HIP_CONV_TERMS"] == "56" and env["TM_HIP_CONV_GHBUF"] == "0"
        assert env["TM_HIP_EXPERIMENTAL_GRAPH"] == "0" and env["TM_SYMCON_DFS"] == "1"
        p = {"runtime": {"hip_extension_sha256": "v1", "environment": {"TM_PROFILE": env.get("TM_PROFILE")}}}
        row = dict(status="success", provenance=p)
        if hip_events:
            if mismatch:
                p["runtime"]["hip_extension_sha256"] = "other"
            return dict(deepcopy(row), stderr_tail=_sample(0), timing={"median_seconds": 99})
        return dict(row, timing={"median_seconds": .25})

    monkeypatch.delenv("TM_PROFILE", raising=False)
    monkeypatch.setattr(suite, "run_worker", worker)
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})
    status = hip.main(["--precisions", "fp64", "--radials", "exact", "--repeats", "1", "--event-calls", "1",
                       "--sender", "wave", "--sender-chunk-rows", "7", "--symcon", "pair",
                       "--conv", "both", "--output", str(report)])
    assert runs == [(0, None), (1, "1")]
    row, = json.loads(report.read_text())["results"]
    assert row["timing"]["median_seconds"] == .25
    if mismatch:
        assert status == 1 and "provenance changed" in row["error"] and "hip_event_profile" not in row
    else:
        assert status == 0 and row["hip_event_profile"]["calls"] == 1
