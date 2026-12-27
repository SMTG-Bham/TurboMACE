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
@pytest.mark.parametrize("idle", [False, True])
def test_bench_hip_profiles_only_after_timing(monkeypatch, tmp_path, mismatch, idle):
    report = tmp_path / "hip.json"
    runs = []

    def worker(case, env, timeout, *, hip_events=0, **kwargs):
        runs.append((hip_events, env.get("TM_PROFILE")))
        assert env["TM_BENCH_HIP_LINEAR"] == "1" and env["TM_HIP_LINEAR_ROWS"] == "32"
        assert env["TM_HIP_SENDER"] == "wave" and env["TM_BENCH_HIP_CHUNK_ROWS"] == "7"
        assert env["TM_HIP_RTC_SYMCON"] == "1" and env["TM_HIP_SYMCON_NODES"] == "2"
        assert env["TM_HIP_RTC_CONV_FWD"] == env["TM_HIP_RTC_CONV_RECV"] == "1"
        assert env["TM_HIP_CONV_TERMS"] == "56" and env["TM_HIP_CONV_GHBUF"] == "0"
        assert env["TM_HIP_EXPERIMENTAL_GRAPH"] == "0" and env["TM_SYMCON_DFS"] == "1"
        p = {"runtime": {"hip_extension_sha256": "v1", "environment": {"TM_PROFILE": env.get("TM_PROFILE")}}}
        row = dict(status="success", provenance=p)
        if idle:
            assert env[suite.hip_idle.MARKER] == "1"
            row["hip_idle_samples"] = dict(index=0, pci_bus_id="0000:aa:00.0", source="amdgpu/gpu_busy_percent",
                                           interval_s=.25, before=[0]*4, after=[0]*4)
        if hip_events:
            if mismatch:
                p["runtime"]["hip_extension_sha256"] = "other"
            return dict(deepcopy(row), stderr_tail=_sample(0), timing={"median_seconds": 99},
                        hip_radial_layout={"n_edges": 11, "radial 3 exact": 0},
                        hip_linear_shapes=[{"kind": "gemm", "calls": 4}])
        return dict(row, timing={"median_seconds": .25})

    monkeypatch.delenv("TM_PROFILE", raising=False)
    monkeypatch.setattr(suite, "run_worker", worker)
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})
    status = hip.main(["--precisions", "fp64", "--radials", "exact", "--repeats", "1", "--event-calls", "1",
                       "--sender", "wave", "--sender-chunk-rows", "7", "--symcon", "pair",
                       "--conv", "both", "--linear-rows", "32", "--output", str(report)]
                      + (["--require-idle-samples"] if idle else []))
    assert runs == [(0, None), (1, "1")]
    row, = json.loads(report.read_text())["results"]
    assert row["timing"]["median_seconds"] == .25
    if mismatch:
        assert status == 1 and "provenance changed" in row["error"] and "hip_event_profile" not in row
    else:
        assert status == 0 and row["hip_event_profile"]["calls"] == 1
        if idle:
            assert row["hip_event_profile"]["hip_idle_samples"] == row["hip_idle_samples"]
        assert row["hip_event_profile"]["linear_shapes"] == [{"kind": "gemm", "calls": 4}]
        assert row["hip_event_profile"]["radial_layout"] == {"n_edges": 11, "radial 3 exact": 0}


@pytest.mark.parametrize("mode", ["separate", "reverse"])
def test_conv_reverse_requires_cached_host_splines(mode, capsys):
    args = ["--conv", mode, "--list"]
    for flags in ([], ["--radials", "exact"], ["--radials", "spline", "--no-cache"],
                  ["--radials", "spline", "--scopes", "resident"], ["--radials", "spline", "--sender-chunk-rows", "1"]):
        with pytest.raises(SystemExit):
            hip.main([*args, *flags])
        assert f"--conv {mode} needs" in capsys.readouterr().err
    assert hip.main([*args, "--radials", "spline", "--scopes", "graph"]) == 0
    assert "spline" in capsys.readouterr().out


def test_conv_location_scope_and_radial(capsys):
    for flags in ([], ["--radials", "exact"], ["--radials", "spline", "--scopes", "ase"]):
        with pytest.raises(SystemExit):
            hip.main(["--conv", "locations", "--list", *flags])
        assert "--conv locations needs" in capsys.readouterr().err
    assert hip.main(["--conv", "locations", "--radials", "spline", "--scopes", "graph", "resident", "--list"]) == 0
    assert "spline" in capsys.readouterr().out


def test_linear_shapes_exclude_warmup_and_omit_unavailable_counts():
    a = "hip_linear_shape/0/1/0/1/3/5/2/2/2/5/1"
    b = "hip_linear_shape/1/0/0/0/1/5/0/0/0/5/1"
    old = dict(hip_linear_dropped=0, unrelated=0)
    assert suite._hip_linear_shapes({}, {}) is None
    assert suite._hip_linear_shapes(old, old) == []
    rows = suite._hip_linear_shapes({**old, a: 2}, {**old, a: 6, b: 2})
    assert rows == [
        dict(kind="gemm", calls=4, element=True, transpose_a=False, transpose_b=True, m=3, n=5,
             k=2, lda=2, ldb=2, ldc=5, accumulate=True),
        dict(kind="bias", calls=2, element=False, m=1, n=5, ldc=5),
    ]
    with pytest.raises(ValueError, match="reset"):
        suite._hip_linear_shapes({**old, a: 2}, old)
    with pytest.raises(ValueError, match="too many"):
        suite._hip_linear_shapes(old, {**old, "hip_linear_dropped": 1})


def test_estimate_hip_radial_bytes_on_cpu(tmp_path):
    from bench import hip_radial
    from turbomace import load
    from turbomace._testing import make_model
    from turbomace.export import export_model

    program = export_model(make_model())
    source, output = tmp_path / "r.tmace", tmp_path / "estimate.json"
    program.save(str(source))
    args = ["--estimate", str(source), "--repeats", "1", "2", "--batch", "2", "--output", str(output)]
    assert hip_radial.main(args) == 0
    result = json.loads(output.read_text())
    assert result["batch"] == 2
    width = sum(op.attrs["n_out"] for op in program.ops if op.op == "radial")
    assert sum(result["widths"].values()) == width > 0
    model = load(program, radial="exact")
    for repeat, item in zip((1, 2), result["estimates"], strict=True):
        atoms = suite._structures({"structure": {"kind": "bulk", "repeat": repeat, "seed": 1}, "batch": 2},
                                  program.meta["atomic_numbers"])
        model.compute(atoms)
        edges = model.engine.memory_report()["n_edges"]
        assert item["edges"] == edges > 0
        assert item["atoms"] == 16 * repeat**3
        assert item["fp32_weight_and_derivative_bytes"] == edges * width * 8
        assert item["fp64_weight_and_derivative_bytes"] == edges * width * 16
    with pytest.raises(ValueError, match="positive"):
        hip_radial.estimate(source, [0], 1)
    with pytest.raises(SystemExit):
        hip_radial.main([str(output), "--repeats", "1", "--output", str(tmp_path / "wrong")])
    program.meta["embedding"] = {"extra": 1}
    program.save(str(source))
    with pytest.raises(ValueError, match="graph inputs"):
        hip_radial.estimate(source, [1], 1)
