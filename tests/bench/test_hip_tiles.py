from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bench import hip_tiles as tiles
from support.hip_drivers import CHECKPOINT


@pytest.fixture
def options():
    return SimpleNamespace(samples=2, device=0, reps=2, tile_rows=8, precision="fp64", model=CHECKPOINT,
                           columns=16, mode="stored")


def _measurement(args, policy):
    n = 8 * args.reps**3
    keep = policy == "keep"
    narrow = "narrow" in policy
    system = policy == "system"
    engine = dict(n_nodes=n, n_edges=160, geometry_tiled=1, tile_rows_active=args.tile_rows, tile_keep_fallbacks=0,
                  tile_lists_lazy=0, tile_host_keep_tiles=0, tile_keep_mask=0xffffffff if keep else 0,
                  tile_virial_per_system=int(system), tile_virial_bytes=72 * (args.tile_rows + 1 if system else n),
                  node_arena_used=1024, node_values=2048, tile_arena=8192, tile_layer_count=2,
                  tile_input_replay_ops=2 if "inputs" in policy else 0,
                  tile_kept_value_bytes=(1 << 20) if narrow or keep else 0, tile_replay_ops=0 if keep else 4 if narrow else 8)
    engine.update({"radial 4 cubic": 256, "spline_tables": 256})
    radial = {key: dict(methods={"radial 4 cubic": 256}, table_bytes=256) for key in ("cpu", "hip")}
    memory = dict(engine=engine, owned=dict(peak_bytes=8000 if system else 12000, current_bytes=6000),
                  torch_allocated=1, torch_peak=2)
    row = dict(radial=radial, policy=policy, settings=tiles._settings(policy, args.columns), atoms=n, edges=160, tile_rows=args.tile_rows,
               model_sha256="a" * 64, precision=args.precision, mode=args.mode, runtime={}, torch_hip="test", device="test",
               through_first_call=deepcopy(memory), steady=memory, rebuild=deepcopy(memory),
               timing=tiles.suite.timing_stats([.25, .75], n, 1))
    values = dict(energy=np.ones(1), node_energy=np.ones(n), forces=np.ones((n, 3)),
                  dE_dstrain=np.ones((1, 3, 3)) + (1.e-12 if system else 0))
    return row, values


def test_driver_uses_fresh_options_and_reports_deltas(monkeypatch, tmp_path):
    observed = []

    def measure(args, *, configure, outputs):
        engine = SimpleNamespace()
        configure(engine)
        policy = next(p for p in tiles.POLICIES if tiles._settings(p, args.columns) == vars(engine))
        observed.append(policy)
        row, values = _measurement(args, policy)
        outputs.update(values)
        return row

    monkeypatch.setattr(tiles, "_isolated", tiles._worker)
    monkeypatch.setattr(tiles.hip_regen, "measure", measure)
    monkeypatch.setattr(tiles.suite, "_runtime_metadata", lambda *args: {"test": True})
    output = tmp_path / "result.json"
    tiles.main(["--model", str(CHECKPOINT), "--samples", "2", "--output", str(output)])
    report = json.loads(output.read_text())
    assert observed == list(tiles.POLICIES)
    assert all(row["model_sha256"] == tiles.suite._file_hash(CHECKPOINT) for row in report["rows"])
    deltas = {row["policy"]: row["vs_replay"] for row in report["rows"]}
    assert deltas["replay"]["median_time_ratio"] == 1
    assert deltas["system"]["virial_bytes_saved"] == 72 * (512 - 65)
    assert deltas["system"]["owned_peak_delta_bytes"] == -4000
    assert deltas["narrow"]["replay_ops_saved_per_tile_per_mib"] == 4
    assert deltas["inputs"]["replay_ops_saved_per_tile_per_mib"] is None
    assert deltas["narrow-inputs"]["graph_input_ops"] == 2
    assert deltas["keep"]["replay_ops_saved_per_tile"] == 8


@pytest.mark.parametrize("field", ["tile_keep_fallbacks", "tile_keep_mask", "n_edges", "tile_layer_count",
                                   "tile_virial_per_system", "tile_virial_bytes", "tile_rows_active", "geometry_tiled",
                                   "tile_host_keep_tiles", "node_values", "tile_arena", "tile_kept_value_bytes",
                                   "tile_input_replay_ops", "tile_lists_lazy", "radial 4 cubic", "spline_tables"])
@pytest.mark.parametrize("phase", ["through_first_call", "steady", "rebuild"])
def test_require_scheduled_work(options, phase, field):
    row, _ = _measurement(options, "replay")
    engine = row[phase]["engine"]
    engine[field] = int(not engine[field])
    with pytest.raises(ValueError, match=phase):
        tiles._validate(row, options, "replay")


@pytest.mark.parametrize("failure", ["model_sha256", "runtime", "device", "edges", "rank", "nan", "scalar",
                                     "stress", "keep", "memory", "timing", "calls", "cpu", "hip", "layout"])
def test_failed_run_invalidates_sweep(monkeypatch, options, failure):
    def fail(args, policy):
        row, values = _measurement(args, policy)
        if policy == "keep":
            if failure in ("cpu", "hip"):
                row["radial"][failure] = dict(methods={"radial 4 exact": 0}, table_bytes=0)
            elif failure == "layout":
                row["radial"]["cpu"] = dict(methods={"radial 4 quintic": 128}, table_bytes=128)
            elif failure == "rank":
                values["forces"] = values["forces"].T
            elif failure == "nan":
                values["node_energy"][-1] = np.nan
            elif failure == "scalar":
                values["energy"] = values["energy"][0]
            elif failure == "stress":
                values["dE_dstrain"][0, -1, -1] += 1.e-12
            elif failure == "keep":
                row["steady"]["engine"]["tile_replay_ops"] = 1
            elif failure == "memory":
                row["rebuild"]["owned"]["peak_bytes"] = 0
            elif failure == "timing":
                row["timing"]["samples_seconds"][0] = float("nan")
            elif failure == "calls":
                row["timing"]["samples_seconds"].pop()
            else:
                row[failure] = 999
        return row, values

    monkeypatch.setattr(tiles, "_isolated", fail)
    with pytest.raises((AssertionError, ValueError)):
        tiles.sweep(options)


@pytest.mark.parametrize("args", [("--reps", "1"), ("--samples", "0"), ("--columns", "0"), ("--model", "absent.tmace")])
def test_reject_invalid_inputs(args, tmp_path):
    with pytest.raises(SystemExit):
        tiles.main(["--model", str(CHECKPOINT), "--output", str(tmp_path / "output"), *args])


def test_no_hip_fails_before_timing(options, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        tiles._worker(options, "replay")


@pytest.mark.hip
def test_tile_study_on_amd(options):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD device")
    options.device = torch.cuda.current_device()
    result = tiles.sweep(options)
    assert len(result["rows"]) == 6
    assert result["rows"][1]["vs_replay"]["virial_bytes_saved"] > 0
