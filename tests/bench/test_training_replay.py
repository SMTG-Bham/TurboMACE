"""Exercise the paired training protocol and its host-only shape check."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bench import training_replay as replay
from turbomace_doctor import benchmarks


def test_cli_and_plan(tmp_path, monkeypatch):
    from support.model_cases import variant_export
    from turbomace import Program

    program = variant_export("residual")
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "check.json"
    cli = ["test", "--cases", "ethanol", "--steps", "3", "--json", str(path), "--plan-only"]
    assert benchmarks.resolve("training-changing", ["--paired", *cli], root) == ("bench.training_replay", cli)
    monkeypatch.setattr(Program, "load", lambda name: program)
    monkeypatch.setattr(replay, "_measure", lambda *_: pytest.fail("plan-only invoked training"))
    replay.main(cli)
    result = json.loads(path.read_text())
    assert result["plan_only"] and result["device"] == "cpu"
    shape, = result["rows"]
    assert shape["atoms"] == 9 and len(shape["edges"]) == 5 and "runs" not in shape


def test_padded_periodic_cases_match_training_changing():
    from bench.structures import perovskite

    model = SimpleNamespace(r_max=6., species_of=lambda numbers: numbers)
    shape, batches = replay._inputs(model, "2", 4, torch.float64)
    assert shape["added_edges"] > 0 and shape["atoms"] == 40
    for i, (edges, batch) in enumerate(zip(shape["edges"], batches)):
        at = perovskite(2, seed=2000 + i, rattle=.05)
        np.testing.assert_array_equal(batch["positions"], at.positions)
        assert len(batch["sender"]) == shape["padded_to"]
        assert batch["shifts"].shape == (max(shape["edges"]), 3)
        # Padding cannot acquire a force during the second OneShift pass.
        assert torch.equal(batch["sender"][edges:], batch["receiver"][edges:])
        assert torch.all(batch["shifts"][edges:].norm(dim=1) > model.r_max)


def test_eager_same_start_and_signs(tmp_path, monkeypatch):
    from support.model_cases import variant_export
    from turbomace import Program
    from turbomace.training import OneShift
    from turbomace.training_graph import GraphedStep

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda name: program)
    monkeypatch.setattr(GraphedStep, "__init__", lambda *_: pytest.fail("CPU requested a CUDA graph"))
    path = tmp_path / "run.json"
    args = ["test", "--device", "cpu", "--cases", "ethanol", "--steps", "2", "--dtype", "float64",
            "--seed", "1074", "--json", str(path)]

    signs = []
    draw = OneShift._signs
    reference = OneShift(None, generator=torch.Generator().manual_seed(1074))
    expected = [reference._signs(1, torch.empty((), dtype=torch.float64)).item() for _ in range(4)]

    def record(self, n, like):
        result = draw(self, n, like)
        signs.append(result.item())
        return result

    monkeypatch.setattr(OneShift, "_signs", record)

    def one_run():
        signs.clear()
        state = torch.random.get_rng_state()
        # The scripted spherical harmonics can switch to an optimised backward
        # graph between runs. Compare the same graph even on a cold worker (#1197).
        with torch.jit.optimized_execution(False):
            replay.main(args)
        assert torch.equal(state, torch.random.get_rng_state())
        assert signs == expected
        exact, shifted = json.loads(path.read_text())["rows"][0]["runs"]
        for run in (exact, shifted):
            assert run["mode"] == "eager" and run["status"] == "ok"
            assert run["median_ms"] == pytest.approx(1000 * np.median(run["update_s"][2:]))
            assert len(run["loss"]) == 4 and run["record_s"] is None
            assert "peak_reserved_bytes" not in run
        assert exact["gradient"] == "exact" and shifted["gradient"] == "one-shift"
        assert exact["limited"] is None and 0 <= shifted["limited"] <= 4
        assert exact["loss"][0] == pytest.approx(shifted["loss"][0], abs=1e-12)
        return exact["loss"], shifted["loss"]

    losses = one_run()
    torch.rand(30)
    assert one_run() == losses


def test_memory_failure_does_not_hide_other_errors(monkeypatch):
    def trial(*args):
        if not args[-2]:
            raise torch.OutOfMemoryError("allocation")
        return {"limited": 0}, {}

    monkeypatch.setattr(replay, "_trial", trial)
    args = SimpleNamespace(device="cpu")
    exact, shifted = replay._measure(None, None, args)
    assert exact == {"mode": "eager", "gradient": "exact", "status": "oom"}
    assert shifted["status"] == "ok"
    monkeypatch.setattr(replay, "_trial", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        replay._measure(None, None, args)


@pytest.mark.parametrize("words", ["--cases 0", "--cases 1 1", "--cases water", "--steps -1", "--seed -1"])
def test_refuse_invalid_options(words):
    with pytest.raises(SystemExit):
        replay.main(["test", *words.split()])
