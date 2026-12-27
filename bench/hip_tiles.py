"""Measure HIP tile choices on the same stored graph, each in a fresh process."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from bench import hip_regen, suite


POLICIES = ("replay", "system", "narrow", "inputs", "narrow-inputs", "keep")


def _settings(policy, columns):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    return dict(checkpointing=True, auto_checkpoint=0, lazy_tile_lists=0, tile_host_keep=0, host_offload=0,
                keep_tiles=int(policy == "keep"), keep_narrow=columns if "narrow" in policy else 0,
                recompute_inputs="inputs" in policy, node_virial=int(policy != "system"))


def _worker(args, policy):
    import torch
    from turbomace import _core

    def configure(engine):
        for key, value in settings.items():
            setattr(engine, key, value)
            if getattr(engine, key) != value:
                raise RuntimeError(f"cannot set {key} to {value}")

    settings = _settings(policy, args.columns)
    digest = suite._file_hash(args.model)
    outputs = {}
    row = hip_regen.measure(args, configure=configure, outputs=outputs)
    if digest != suite._file_hash(args.model):
        raise ValueError("model changed while timing")
    runtime = suite._runtime_metadata(torch, _core, f"hip:{args.device}")
    row.update(policy=policy, settings=settings, model_sha256=digest, runtime=runtime)
    return row, outputs


def _isolated(args, policy):
    # A new interpreter per policy also discards any allocator headroom from a previous run.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(_worker, args, policy).result()


def _validate(row, args, policy):
    if (row["policy"] != policy or row["settings"] != _settings(policy, args.columns)
            or row["precision"] != args.precision or row["mode"] != "stored" or not row["torch_hip"]
            or row["tile_rows"] != args.tile_rows or row["atoms"] != 8 * args.reps**3 or row["edges"] <= 0
            or len(row["timing"]["samples_seconds"]) != args.samples):
        raise ValueError(f"unexpected {policy} run")
    timing = suite.timing_stats(row["timing"]["samples_seconds"], row["atoms"], 1)
    if any(v != row["timing"][k] for k, v in timing.items()):
        raise ValueError("invalid timing summary")
    for target in ("cpu", "hip"):
        state = row["radial"][target]
        methods = state["methods"]
        if (not methods or sum(methods.values()) != state["table_bytes"]
                or any(k.split()[-1] not in ("cubic", "xtable", "quintic") or v <= 0 for k, v in methods.items())):
            raise ValueError(f"expected spline tables for {target}")
    for phase in ("through_first_call", "steady", "rebuild"):
        memory = row[phase]
        report = memory["engine"]
        owned = memory["owned"]
        radial = {k: v for k, v in report.items() if k.startswith("radial ")}
        if (radial != row["radial"]["hip"]["methods"] or sum(radial.values()) != report["spline_tables"]
                or not 0 < owned["current_bytes"] <= owned["peak_bytes"]
                or not 0 < memory["torch_allocated"] <= memory["torch_peak"]
                or report["n_nodes"] != row["atoms"] or report["n_edges"] != row["edges"]
                or report["geometry_tiled"] != 1 or report["tile_rows_active"] != args.tile_rows
                or report["tile_keep_fallbacks"] or report["tile_lists_lazy"] or report["tile_host_keep_tiles"]
                or report["tile_keep_mask"] != (0xffffffff if policy == "keep" else 0)
                or report["tile_virial_per_system"] != int(policy == "system")
                or report["tile_virial_bytes"] < 72 * (args.tile_rows + 1 if policy == "system" else row["atoms"])
                or not 0 < report["node_arena_used"] <= report["node_values"]
                or not report["tile_arena"] or not report["tile_layer_count"]
                or ("inputs" not in policy and report["tile_input_replay_ops"])
                or (policy in ("replay", "system", "inputs") and report["tile_kept_value_bytes"])
                or (policy == "keep" and report["tile_replay_ops"])):
            raise ValueError(f"unexpected {policy} counters after {phase}")


def _compare(row, values, ref, expected):
    policy = row["policy"]
    for name in ("model_sha256", "runtime", "device", "torch_hip", "atoms", "edges"):
        if row[name] != ref[name]:
            raise ValueError(f"{name} changed during the sweep")
    for target in ("cpu", "hip"):
        if row["radial"][target]["methods"] != ref["radial"][target]["methods"]:
            raise ValueError(f"{target} radial layout changed during the sweep")
    for key, value in expected.items():
        current = values[key]
        if value.shape != current.shape or not np.isfinite(current).all():
            raise ValueError(f"invalid {key} output")
        if key == "dE_dstrain" and policy == "system":
            tol = 1.e-11 if row["precision"] == "fp64" else 1.e-6
            np.testing.assert_allclose(current, value, rtol=tol, atol=tol, equal_nan=False)
        else:
            np.testing.assert_array_equal(current, value)
    current = row["steady"]["engine"]
    baseline = ref["steady"]["engine"]
    saved = baseline["tile_replay_ops"] - current["tile_replay_ops"]
    if saved < 0 or current["tile_layer_count"] != baseline["tile_layer_count"]:
        raise ValueError("replay workload changed unexpectedly")
    kept = current["tile_kept_value_bytes"]
    return dict(replay_ops_saved_per_tile=saved, graph_input_ops=current["tile_input_replay_ops"],
                logical_kept_bytes=kept, replay_ops_saved_per_tile_per_mib=saved * (1 << 20) / kept if kept else None,
                node_arena_delta_bytes=current["node_arena_used"] - baseline["node_arena_used"],
                virial_bytes_saved=baseline["tile_virial_bytes"] - current["tile_virial_bytes"],
                owned_peak_delta_bytes=row["steady"]["owned"]["peak_bytes"] - ref["steady"]["owned"]["peak_bytes"],
                median_time_ratio=row["timing"]["median_seconds"] / ref["timing"]["median_seconds"],
                max_virial_difference=float(np.max(np.abs(values["dE_dstrain"] - expected["dE_dstrain"]))))


def sweep(args):
    rows = []
    for policy in POLICIES:
        row, values = _isolated(args, policy)
        _validate(row, args, policy)
        if policy == "replay":
            expected = values
            ref = row
        row["vs_replay"] = _compare(row, values, ref, expected)
        rows.append(row)
    return dict(source=suite._source_metadata(), device_index=args.device, columns=args.columns, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local short-range .tmace supporting H, C and O")
    parser.add_argument("--precision", default="fp64", choices=("fp32", "fp64"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--columns", type=int, default=16)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(mode="stored")
    args = parser.parse_args(argv)
    if min(args.reps, args.tile_rows, args.samples, args.columns) < 1 or args.device < 0:
        parser.error("use positive sizes and counts and a nonnegative device")
    if args.tile_rows >= 8 * args.reps**3:
        parser.error("use fewer tile rows than atoms")
    if not args.model.is_file() or args.model.suffix != ".tmace" or args.model.resolve() == args.output.resolve():
        parser.error("use a local .tmace file and a separate output path")
    result = sweep(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["rows"]:
        delta = row["vs_replay"]
        print(f"{row['policy']:>13}  {delta['median_time_ratio']:.4f}x replay time, "
              f"{delta['owned_peak_delta_bytes']:+} B in peak owned memory")


if __name__ == "__main__":
    main()
