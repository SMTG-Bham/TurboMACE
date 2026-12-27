"""Compare the exact and OneShift training protocols using a small disjoint H2 dataset."""

import json

import numpy as np
import pytest


def _data(folder):
    for k, split in enumerate(("train", "test")):
        x = np.zeros((610, 2, 3))
        x[:, 1, 0] = np.linspace(.7, .9, len(x)) + .01 * k
        np.savez(folder / f"rmd17_h2_{split}_01.npz", coords=x, nuclear_charges=[1, 1],
                 energies=x[:, 1, 0] ** 2, forces=-2 * x, old_indices=np.arange(len(x)) + k * 1000)


def test_order_and_random_streams(tmp_path, monkeypatch):
    import torch

    from bench import hybrid_muon as h
    from support.model_cases import variant_export
    from turbomace.program import Program
    from turbomace.training import OneShift

    program = variant_export("residual")
    monkeypatch.setattr(Program, "load", lambda path: program)
    _data(tmp_path)
    output = tmp_path / "report.json"
    args = ["case", str(tmp_path), "--device", "cpu", "--molecules", "h2", "--arms", "adam",
            "--seeds", "31", "--checkpoints", "1", "3", "--dtype", "float64", "--json", str(output)]
    traces = []
    backward = h._backward

    def trace(net, shift, batch, *targets):
        if shift is not None:
            assert isinstance(shift, OneShift) and shift.step == .005
        traces.append((shift is not None, batch[0].clone()))
        backward(net, shift, batch, *targets)

    monkeypatch.setattr(h, "_backward", trace)
    h.main(args + ["--shift-step", ".005", "--rates", "1e-5", "3e-5", "--gradients", "exact", "one-shift"])
    row, = json.loads(output.read_text())["rows"]
    exact, = row["adam"]
    shifted, = row["adam_one_shift"]
    assert len(traces) == 12
    for i, (estimated, x) in enumerate(traces):
        assert estimated == (i >= 6)
        assert torch.equal(x, traces[i % 3][1])
    for case, method in [(exact, "exact"), (shifted, "one-shift")]:
        assert case["gradient"] == method
        assert case["validation_score"] == min(c["score"] for c in case["curve"])
        assert case["steps"] in (1, 3) and case["updates"] == 3
        for point in case["curve"]:
            if method == "exact":
                assert "limited" not in point
            else:
                assert 0 <= point["limited"] <= point["step"] * 8
    assert shifted["curve"][0]["score"] != exact["curve"][0]["score"]

    # Test-only labels may change test errors but never the chosen rate or training curve.
    path = tmp_path / "rmd17_h2_test_01.npz"
    with np.load(path) as d:
        data = dict(d)
    data["forces"] += 1.e3
    np.savez(path, **data)
    torch.rand(100)
    h.main(args + ["--rates", "3e-5", "1e-5", "--gradients", "one-shift", "--shift-step", ".005"])
    other, = json.loads(output.read_text())["rows"][0]["adam_one_shift"]

    def scores(case):
        return {(r["rate"], r["step"]): (r["score"], r["limited"]) for r in case["curve"]}

    assert scores(other) == scores(shifted)
    assert (other["steps"], other["rate"]) == (shifted["steps"], shifted["rate"])
    assert other["force_mae"] > shifted["force_mae"] + 1000


@pytest.mark.parametrize("flag", ["--shift-step 0", "--shift-step nan", "--shift-step inf",
                                  "--gradients one-shift one-shift"])
def test_refuse_invalid_estimator_settings(flag):
    from bench import hybrid_muon

    with pytest.raises(SystemExit):
        hybrid_muon.main(["model", "data", *flag.split()])
