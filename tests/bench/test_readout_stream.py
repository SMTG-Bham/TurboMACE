"""Stream feature blocks through the real QR solver with a deterministic, small design."""

import json
import weakref

import numpy as np
import pytest

from bench import readout_stream as study


def _data(root, *, duplicate=False, overlap=False, nonfinite=False):
    rng = np.random.default_rng(52)
    for part, rows in (("train", 1000), ("test", 96)):
        ids = np.arange(rows)
        if part == "train":
            if duplicate:
                ids[2] = ids[1]
            if overlap:
                ids[1] = 957
        else:
            ids += 1000
        x = rng.normal(size=(rows, 2, 3))
        if nonfinite:
            x[0, 0, 0] = np.nan
        np.savez(root / f"rmd17_sample_{part}_01.npz", nuclear_charges=[1, 8], coords=x,
                 energies=rng.normal(size=rows), forces=rng.normal(size=x.shape), old_indices=ids)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from turbomace import readout_fit
    from turbomace.program import Program

    model = tmp_path / "fixture.tmace"
    model.write_bytes(b"example")
    _data(tmp_path)
    monkeypatch.setattr(Program, "load", lambda path: object())
    calls = []

    def fake_features(program, atoms, **options):
        n = len(atoms)
        x = np.stack([a.positions for a in atoms])
        phi = np.column_stack([x.sum((1, 2)), (x ** 2).sum((1, 2)), (x ** 3).sum((1, 2))])
        jac = np.column_stack([np.ones(x.size), 2 * x.ravel(), 3 * x.ravel() ** 2])
        f = readout_fit.ReadoutFeatures(["w"], [(3,)], np.zeros(n), np.zeros((2 * n, 3)), phi, jac,
                                         [a.numbers for a in atoms], orientation={"coordinates": 1},
                                         sweep_timings=[{"frames": n}], record_seconds=.125)
        live = sum(previous() is not None for _, _, _, previous in calls)
        calls.append((n, options, live, weakref.ref(f)))
        return f

    monkeypatch.setattr(readout_fit, "readout_features", fake_features)
    output = tmp_path / "out.json"

    def run(*args):
        study.main([str(model), str(tmp_path), "--molecules", "sample", "--frames", "19", "--block", "8",
                    "--batch-size", "5", "--seed-block", "3", "--orientation", "timed",
                    "--json", str(output), *args])
        return json.loads(output.read_text())

    return run, calls


def test_design_lifetime_parity_and_fixed_target(setup):
    run, calls = setup
    direct, = run()["rows"]
    assert max(v["forces_mev_a"] for v in direct["fit_differences"]) < 1e-10
    assert max(v["energy_mev"] for v in direct["fit_differences"]) < 1e-10
    assert direct["retained_training_feature_bytes"] == direct["in_memory_feature_bytes"] == 19 * 7 * 3 * 8
    assert max(n for n, *_ in calls) == 96

    calls.clear()
    report = run("--stream-only", "--target-score", "1.0")
    streamed, = report["rows"]
    assert max(n for n, *_ in calls) == 8
    assert all(not live and ref() is None for _, _, live, ref in calls)
    assert all(kw["seed_block"] == 3 and kw["orientation"] == "timed" and kw["batch_size"] == 5
               for _, kw, _, _ in calls)
    assert "fit_differences" not in streamed and "solve_in_memory_s" not in streamed
    assert streamed["retained_training_feature_bytes"] == 0
    assert streamed["max_block_feature_bytes"] == 8 * 7 * 3 * 8
    assert streamed["in_memory_feature_bytes"] == direct["in_memory_feature_bytes"]
    assert streamed["accumulator_bytes"] == direct["accumulator_bytes"] < streamed["in_memory_feature_bytes"]
    assert streamed["held_out_bytes"] == direct["held_out_bytes"]
    assert streamed["time_to_target"]["frames"] == 8
    assert streamed["time_to_target"]["wall_s"] >= streamed["held_out_setup_s"]
    assert len(report["model_sha256"]) == len(streamed["test_sha256"]) == len(streamed["train_sha256"]) == 64
    assert [row["frames"] for row in streamed["curve"]] == [8, 16, 19]
    for a, b in zip(streamed["curve"], direct["curve"], strict=True):
        assert a["lam"] == b["lam"]
        assert a["score"] == pytest.approx(b["score"], rel=1e-12)
        assert a["valid_rmse"] == pytest.approx(b["valid_rmse"], rel=1e-12)
        assert a["test_rmse"] == pytest.approx(b["test_rmse"], rel=1e-12)
        assert a["wall_s"] >= a["seconds"] > 0
        assert a["directions"] == {"coordinates": 1} and a["record_s"] == .125
    assert streamed["curve"][-1]["pilots"] == [{"frames": 3}]
    assert run("--stream-only", "--target-score", "0")["rows"][0]["time_to_target"] is None


def test_capture_applies_to_all_blocks_on_requested_device(setup, monkeypatch):
    import torch

    run, calls = setup
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", seen.append)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", seen.append)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: seen.append(device) or 8192)
    row, = run("--stream-only", "--device", "cuda:1", "--capture", "--dtype", "float32")["rows"]
    assert row["torch_peak_bytes"] == 8192 and set(seen) == {"cuda:1"}
    for n, kw, live, _ in calls:
        assert kw["device"] == "cuda:1" and kw["capture"] and kw["dtype"] == torch.float32


@pytest.mark.parametrize("kind", ["duplicate", "overlap", "nonfinite"])
def test_bad_split_fails_before_extracting_features(tmp_path, setup, kind):
    _data(tmp_path, **{kind: True})
    run, calls = setup
    with pytest.raises((ValueError, RuntimeError), match="MD17 frame ids|non-finite"):
        run("--stream-only")
    if kind != "nonfinite":
        assert not calls


@pytest.mark.parametrize("option", [["--capture"], ["--seed-block", "0"], ["--block", "-1"], ["--frames", "0"],
                                    ["--frames", "951"], ["--target-score", "-1"], ["--target-score", "nan"]])
def test_invalid_controls_before_loading(option):
    with pytest.raises(SystemExit) as exc:
        study.main(["missing", "missing", *option])
    assert exc.value.code == 2
