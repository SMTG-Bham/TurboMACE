"""Exercise the sender benchmark, including wrong-path and stale-device failures, without a GPU."""
from copy import deepcopy
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from bench import cuda_sender as study


def counts(mode, replay, calls):
    d = dict.fromkeys(study.FIELDS, 0)
    path = "rows" if mode == "fp64" else mode
    d["cuda_sender_" + path] = 2 if replay else calls
    d["conv_gh_edge"] = 1024 if path == "rows" else 0
    d["conv_gx"] = 256 if path == "fixed" else 0
    if replay:
        d.update(cuda_graph_captures=1, cuda_graph_replays=calls - 2)
    return d


def engine(mode, replay, change=None):
    calls = 0

    def compute_graph(graph, forces, virial):
        nonlocal calls
        assert forces and virial
        calls += 1
        out = dict(energy=np.array([8.]), forces=np.zeros((8, 3)), dE_dstrain=np.ones((1, 3, 3)))
        if change is not None:
            change(out, calls)
        return out

    return SimpleNamespace(r_max=4., species_of=lambda z: np.zeros_like(z),
                           device_graph=lambda g, repeated: g if not repeated else pytest.fail(),
                           compute_graph=compute_graph,
                           engine=SimpleNamespace(memory_report=lambda: counts(mode, replay, calls)))


@pytest.mark.parametrize("field", study.FIELDS)
@pytest.mark.parametrize("replay", [False, True])
def test_reject_wrong_dispatch_after_warmup(field, replay):
    pre = counts("fixed", replay, 4)
    post = counts("fixed", replay, 14)
    def check():
        return study._check_path("fixed", replay, 4, 10, pre, post)

    assert not check()
    post[field] = 0 if post[field] else 1
    assert check(), field


def test_check_first_timed_call_and_raw_bits(tmp_path):
    path = tmp_path / "ref.npz"

    def run(mode, update=None):
        spec = dict(atoms=8, mode=mode, replay=False, warmup=3, repeats=2)
        return study._run(engine(mode, False, update), None, 4., spec, path)

    run("fp64")

    def negative_zero(out, calls):
        if calls == 4:
            out["forces"][3, 2] = -0.

    signed = run("fixed", negative_zero)
    assert signed["failures"] and signed["distinct_outputs"] == 2
    assert not any(signed["max_abs_error"].values())

    def drift(out, calls):
        if calls == 4:
            out["energy"] += 4.
            out["forces"][0, 1] = -3.
            out["dE_dstrain"][0, 0, 0] += 1.

    atomic = run("atomic", drift)
    assert not atomic["failures"] and atomic["distinct_outputs"] == 2
    assert atomic["max_abs_error"] == dict(energy_ev_atom=.5, force_ev_a=3., stress_ev_a3=.25)
    for value in (np.array([np.inf]), np.zeros(2), np.zeros(1, np.float32)):
        with pytest.raises(ValueError, match="call 3"):
            run("fixed", lambda out, calls: out.update(energy=value) if calls == 3 else None)
    np.savez(path, **dict.fromkeys(study.OBSERVABLES, np.zeros(1)))
    with pytest.raises(ValueError, match="invalid fp64 reference"):
        run("rows")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    model = tmp_path / "Si.tmace"
    model.write_bytes(b"fixture")
    out = tmp_path / "sub" / "report.json"
    uuid = "GPU-11111111-1111-1111-1111-111111111111"
    sampler = SimpleNamespace(name="mock", uuid=uuid, method="test", samples=[(time.time(), 5)], stopped=False)
    sampler.stop = lambda: setattr(sampler, "stopped", True)
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study, "time", SimpleNamespace(time=time.time, perf_counter=time.perf_counter,
                                                       sleep=lambda _: None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(uuid=uuid))
    monkeypatch.setattr(torch.version, "cuda", "test")
    return model, out, sampler, ["--model", str(model), "--output", str(out), "--sizes", "8"]


def test_study_runs_controls_and_rejects_incomparable_rows(setup, monkeypatch):
    import turbomace

    model, out, sampler, args = setup
    monkeypatch.setenv("TM_GRAPH_MAX", "1")
    monkeypatch.setenv("TM_RECV_SPILL_OK", "1")
    monkeypatch.setenv("TM_KERNEL_CACHE", "/example")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")

    def run(cmd, env, **kwargs):
        assert env["TM_KERNEL_CACHE"] == "/example" and env["CUDA_VISIBLE_DEVICES"] == "4"
        assert "TM_GRAPH_MAX" not in env and "TM_RECV_SPILL_OK" not in env
        spec = json.loads(cmd[-1])
        mode = spec["mode"]
        assert env["TM_CONV_FIXED"] == str(int(mode == "fixed"))
        assert env["TM_GRAPH"] == str(int(spec["replay"]))
        assert (env["TM_CONV_ATOMIC"], env["TM_DETERMINISTIC"]) == (
            ("1", "0") if mode == "atomic" else ("0", "1"))

        def load(path, device, precision, radial):
            assert path == str(model) and device == "cuda:0" and radial == "exact"
            assert precision == ("fp64" if mode == "fp64" else "fp32")
            return engine(mode, spec["replay"])

        monkeypatch.setattr(turbomace, "load", load)
        result = study._child(spec)
        sampler.samples.append((result["retained"], 12 if mode == "fixed" else 20))
        return SimpleNamespace(returncode=0, stdout="log\n" + json.dumps(result))

    monkeypatch.setattr(study, "subprocess", SimpleNamespace(run=run))
    assert study.main(args + ["--scale", ".74", "--radial", "exact"]) == 0
    report = json.loads(out.read_text())
    assert sampler.stopped and report["complete"] and report["baseline_mib"] == 5
    rows = report["rows"]
    assert len(rows) == 7 and rows[0]["mode"] == "fp64"
    assert all(r["edges"] > 0 and len(r["wall_s"]) == 20 and r["atom_steps_s"] > 0 for r in rows)
    comparisons = report["summary"][0]["comparisons"]
    assert [c["rows_minus_fixed_mib"] for c in comparisons] == [8, 8]
    for row in rows:
        row["median_s"] = 1 if row["mode"] == "fixed" else 2
    assert study._compare(rows)["fixed_faster"]
    rows[2]["median_s"] = 2
    assert study._compare(rows)["fixed_faster"] is False
    for key in ("graph_sha256", "core_sha256", "first_output_sha256", "failures", *study.OBSERVABLES):
        broken = deepcopy(rows)
        if key in study.OBSERVABLES:
            broken[2]["max_abs_error"][key] = 1e-15
        else:
            broken[2][key] = ["unexpected"] if key == "failures" else "other"
        result = study._compare(broken)
        assert result["failures"] and not result["comparisons"] and result["fixed_faster"] is None, key


def test_missing_device_or_sample_and_invalid_arguments(setup, monkeypatch):
    import torch

    model, out, sampler, args = setup
    for extra in (["--warmup", "2"], ["--repeats", "1"], ["--scale", "nan"], ["--model", str(out)]):
        with pytest.raises(SystemExit):
            study.main(args + extra)
    with pytest.raises(RuntimeError, match="device or model"):
        study._child({"uuid": "other"})
    with pytest.raises(RuntimeError, match="device or model"):
        study._child({"uuid": sampler.uuid, "model": model, "sha256": "other"})
    sampler.samples.clear()
    with pytest.raises(RuntimeError, match="no GPU memory"):
        study.main(args)
    assert sampler.stopped
    sampler.samples.append((time.time() - 10., 1))
    process = SimpleNamespace(returncode=1, stderr="worker exception")
    monkeypatch.setattr(study, "subprocess", SimpleNamespace(run=lambda *a, **kw: process))
    with pytest.raises(RuntimeError, match="worker exception"):
        study.main(args)
    process.returncode, process.stdout = 0, '{"retained": 0, "end": 0}'
    with pytest.raises(RuntimeError, match="missing memory samples"):
        study.main(args)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        study.main(args)
    assert not out.exists()
    out.write_text("original")
    with pytest.raises(SystemExit):
        study.main(args)
    assert out.read_text() == "original"


def test_incomplete_study_keeps_finished_workers(setup, monkeypatch):
    _, out, sampler, args = setup

    def measure(spec, _sampler):
        if spec["mode"] == "rows":
            raise RuntimeError("injected worker failure")
        return dict(mode=spec["mode"])

    monkeypatch.setattr(study, "_measure", measure)
    with pytest.raises(RuntimeError, match="injected worker failure"):
        study.main(args)
    assert sampler.stopped
    report = json.loads(out.read_text())
    assert not report["complete"] and report["rows"] == [{"mode": "fp64"}]
