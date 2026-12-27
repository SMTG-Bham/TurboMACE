"""Check PIMD timing, parity and device accounting with no CUDA hardware."""

from contextlib import nullcontext
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bench import pimd_multi_gpu as bench


def _result(i, steps, attempts):
    log = np.array([(s, 2., 3.) for s in range(steps)] + [(steps, 4., 1.)],
                   dtype=[("step", int), ("kinetic_cv", float), ("potential", float)])
    return SimpleNamespace(structure_id=i, steps=steps, failed=False, exchanges=(attempts, 0),
                           beads=np.zeros((5, 3, 3)), bead_momenta=np.zeros((5, 3, 3)), log=log)


def test_pooled_repeats_use_fastest_control_and_report_a_bad_first_repeat(monkeypatch, tmp_path, capsys):
    import torch
    from ase.build import molecule
    from turbomace import pimd
    from turbomace.multi_gpu import MultiGPU

    model = tmp_path / "model.tmace"
    model.write_bytes(b"model")
    output = tmp_path / "run" / "pool.json"
    devices = ["cuda:1", "cuda:0"]
    calls, released = [], []
    engine = SimpleNamespace(release_workspace=lambda: released.append(True))
    models = [SimpleNamespace(device=d, is_cuda=True, engine=engine) for d in devices]
    pool = MultiGPU(models)

    def simulate(boxes, model, steps, **kwargs):
        assert model is (pool if kwargs["split_beads"] else models[0])
        assert kwargs["structure_ids"] == [0, 1, 2] and len(boxes) == 3
        calls.append((steps, kwargs["split_beads"]))
        results = [_result(i, steps, n) for i, n in enumerate((2, 1, 0) if steps == 6 else (1, 0, 0))]
        if len(calls) == 2:  # slower single-device run, compared with the next run
            results[0].beads += 0.5
        if len(calls) == 5:  # fastest pooled run, last repeat agrees
            results[1].beads += 0.125
            results[2].bead_momenta[0] -= 0.25
            results[1].log["kinetic_cv"][:2] += [1., -1.]
            results[2].log["potential"] += 1.25
            results[0].exchanges = (2, 1)
        return results

    monkeypatch.setattr(pimd, "pimd", simulate)
    monkeypatch.setattr(MultiGPU, "load", lambda *a, **k: pool)
    monkeypatch.setattr(engine, "memory_report", lambda: {"cell_list": 32 if released else 64}, raising=False)
    monkeypatch.setattr(bench, "usable_boxes", lambda *a: [molecule("H2O") for _ in range(3)])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "stand-in")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(uuid="uuid-" + d))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 21)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ticks = iter([0., 3., 4., 6., 10., 11., 12., 16.])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))

    report = bench.main(["--model", str(model), "--devices", *devices, "--molecules", "1", "--split-beads",
                         "--beads", "5", "--walkers", "3", "--exchange-interval", "2", "--steps", "6",
                         "--warmup", "2", "--repeat", "2", "--output", str(output)])
    assert "exchange counts differ" in capsys.readouterr().err
    assert json.loads(output.read_text()) == report
    assert report["model_sha256"] == hashlib.sha256(b"model").hexdigest()
    assert report["device_ids"] == devices and report["device_uuids"] == ["uuid-" + d for d in devices]
    assert calls == [(steps, shared) for shared in (False, True) for steps in (2, 6, 6)]
    case, = report["cases"]
    assert case["scheduled_devices"] == 2 and case["beads_per_device"] == [3, 2]
    assert case["speedup"] == 2 and case["efficiency"] == 1
    assert case["one_device"]["engine_device_bytes"] == 64 and len(released) == 3
    assert case["pool"]["engine_device_bytes"] == dict.fromkeys(devices, 32)
    assert case["one_device"]["samples"][1]["max_bead_error_angstrom"] == 0.5
    assert [s["seconds"] for s in case["pool"]["samples"]] == [1., 4.]
    assert case["max_bead_error_angstrom"] == 0.125 and not case["exchange_counts_match"]
    assert case["kinetic_cv_max_rel_diff"] == 0 and case["max_logged_kinetic_cv_error_ev"] == 1.
    assert case["max_logged_potential_error_ev"] == 1.25
    assert case["max_bead_momentum_error"] == .25
    assert [s["max_bead_momentum_error"] for s in case["pool"]["samples"]] == [.25, 0.]
    assert case["pool"]["samples"][0]["exchanges"][0] == [2, 1]
    assert case["pool"]["samples"][1]["exchange_counts_match"]


@pytest.mark.parametrize("options, message", [
    ("--exchange-interval 2 --walkers 2", "--split-beads"),
    ("--split-beads --exchange-interval 101 --walkers 2", "within --steps"),
    ("--split-beads --exchange-interval 2 --walkers 1", "at least two walkers"),
    ("--split-beads --beads 1", "two beads"),
    ("--skin nan", "skin"),
    ("--repeat 0", "positive"),
    ("--devices cuda:0 cuda:0", "distinct visible"),
    ("--devices cuda:1 cuda:3", "distinct visible"),
])
def test_reject_invalid_benchmarks_before_loading_a_model(monkeypatch, capsys, options, message):
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(SystemExit):
        bench.main(["--model", "unused.tmace", *options.split()])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["cadence", "shape", "nonfinite"])
def test_all_layouts_must_return_the_requested_beads_and_frames(monkeypatch, fault):
    import torch
    from ase.build import molecule
    from support.pimd_helpers import HarmonicTrap
    from turbomace import pimd
    from turbomace.multi_gpu import MultiGPU

    # Agreement between the two paths is insufficient if both omit the same work.
    models = [HarmonicTrap(.5), HarmonicTrap(.5)]
    devices = ["cuda:0", "cuda:1"]
    for device, model in zip(devices, models):
        model.device = device
    monkeypatch.setattr(bench, "_sync_all", lambda devices: None)
    monkeypatch.setattr(bench, "usable_boxes", lambda *a: [molecule("H2O")])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 21)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    original = pimd.pimd

    def run(*args, **kwargs):
        results = original(*args, **kwargs)
        for r in results:
            if fault == "cadence":
                r.log = r.log[-1:]
            elif fault == "shape":
                r.beads = r.beads[:1]
            else:
                r.bead_momenta[0, 1, 1] = np.nan
        return results

    monkeypatch.setattr(pimd, "pimd", run)
    with pytest.raises(RuntimeError, match="PIMD"):
        bench.run_case(HarmonicTrap(.5), MultiGPU(models), devices, 1, 5, 1, 6, 2, 2, 1., split_beads=True)


def test_incomplete_or_nonfinite_run_cannot_supply_a_time():
    result = _result(0, 2, 0)
    with pytest.raises(RuntimeError, match="incomplete PIMD"):
        bench._check_run([result], 2, 2, 0, (5, 3, 3), 1)
    with pytest.raises(RuntimeError, match="exchange counts"):
        bench._check_run([result, _result(1, 2, 0)], 2, 2, 2, (5, 3, 3), 1)
    result.beads[0, 1, 2] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        bench._check_run([result], 1, 2, 0, (5, 3, 3), 1)


def test_only_compare_matching_frames_with_defined_kinetic_differences():
    ref = _result(0, 2, 0)
    with pytest.raises(RuntimeError, match="different frames"):
        bench._compare([ref], [_result(0, 3, 0)])
    ref.log["kinetic_cv"] = 0.
    assert bench._compare([ref], [ref])["kinetic_cv_max_rel_diff"] == 0.
    with pytest.raises(RuntimeError, match="zero mean kinetic"):
        bench._compare([ref], [_result(0, 2, 0)])


def test_screening_replaces_bad_box_without_changing_other_noise_streams(monkeypatch):
    from turbomace import pimd
    from bench import pimd as fixtures

    calls = []

    def screen(boxes, model, steps, structure_ids):
        calls.append((boxes, structure_ids))
        return [SimpleNamespace(failed=seed == 1, steps=steps) for seed in boxes]

    monkeypatch.setattr(fixtures, "water_box", lambda n, seed: seed)
    monkeypatch.setattr(pimd, "pimd", screen)
    assert bench.usable_boxes(None, 32, 3, {}, 20) == [0, 3, 2]
    assert calls == [([0, 1, 2], [0, 1, 2]), ([3], [1])]
    monkeypatch.setattr(fixtures, "water_box", lambda n, seed: 1)
    with pytest.raises(RuntimeError, match="fewer than"):
        bench.usable_boxes(None, 32, 3, {}, 20)


def test_no_pool_is_reported_without_two_devices(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SystemExit, match="two CUDA devices"):
        bench.main(["--model", "unused.tmace"])
