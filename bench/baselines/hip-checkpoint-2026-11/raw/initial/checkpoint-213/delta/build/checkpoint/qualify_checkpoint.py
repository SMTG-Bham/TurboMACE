#!/usr/bin/env python3
"""Exclusive-GPU checkpoint timing, memory, automatic-selection and real OOM checks.

Uses the already reviewed #219 external-allocation helper unchanged. Copy this
file into build/checkpoint of the checkout being qualified, which must also have
scripts/hip/qualify_batching.py and qualify_foundation.py. No model download.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback


SELF = Path(__file__).resolve()
ROOT = next(path for path in SELF.parents if (path / "bench/suite.py").is_file())
sys.path.insert(0, str(ROOT))


def load_helpers(directory):
    path = directory / "qualify_batching.py"
    spec = importlib.util.spec_from_file_location("checkpoint_pressure_helpers", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def measure(model, graph, hip, index, checkpoint, auto, baseline, helpers):
    from bench.suite import _peak_rss_bytes, timing_stats

    model.engine.release_workspace()
    model.engine.checkpointing = checkpoint
    model.engine.auto_checkpoint = auto
    hip.reset_peak_memory_stats(index)
    reference = model.compute_graph(graph, node_energy=True)
    if baseline is not None:
        helpers.outputs(baseline, reference, model.precision, exact=True)
    for _ in range(3):
        model.compute_graph(graph, node_energy=True)
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(5):
            model.compute_graph(graph, node_energy=True)
        samples.append((time.perf_counter_ns()-start)*1e-9/5)
    memory = helpers.snapshot(hip, index)
    report = dict(checkpointing=checkpoint, auto_checkpoint=auto,
                  checkpoint_active=model.engine.checkpoint_active,
                  timing=timing_stats(samples, len(graph.positions), graph.n_systems),
                  memory=memory, engine_memory=model.engine.memory_report(),
                  process_peak_rss_bytes=_peak_rss_bytes())
    model.engine.release_workspace()
    report["released_memory"] = helpers.snapshot(hip, index)
    report["releasable_owned_bytes"] = (memory["native_owned"]["current_bytes"]
                                        - report["released_memory"]["native_owned"]["current_bytes"])
    return reference, report


def qualify_mode(args, program, atoms, hip, index, runtime, helpers, mode):
    from turbomace import load
    from turbomace.neighbors import build_graph

    model = load(program, device=args.device, precision=mode["precision"], radial=mode["radial"], spline_tol=1e-10)
    graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
    graph.version = 71
    reference, off = measure(model, graph, hip, index, False, 0, None, helpers)
    _, on = measure(model, graph, hip, index, True, 0, reference, helpers)
    _, forced = measure(model, graph, hip, index, False, 1, reference, helpers)
    _, automatic = measure(model, graph, hip, index, False, -1, reference, helpers)
    mode["measurements"] = dict(off=off, explicit=on, forced_auto=forced, automatic_roomy=automatic)
    assert not off["checkpoint_active"] and on["checkpoint_active"] and forced["checkpoint_active"]
    assert not automatic["checkpoint_active"], "small unpressured case unexpectedly needs checkpointing"
    assert on["engine_memory"]["node_arena_used"] < off["engine_memory"]["node_arena_used"]
    assert on["engine_memory"]["node_values"] < off["engine_memory"]["node_values"]
    mode["recomputation_cost_fraction"] = on["timing"]["median_seconds"]/off["timing"]["median_seconds"]-1
    base_need, checkpoint_need = off["releasable_owned_bytes"], on["releasable_owned_bytes"]
    if not base_need > checkpoint_need > 2*args.minimum_free_mib*helpers.MIB:
        raise RuntimeError("increase --atoms/--channels to expose a pressure window above the safety floor")
    model.engine.checkpointing = False
    model.engine.auto_checkpoint = 0
    pressure = helpers.Pressure(runtime, minimum_free=args.minimum_free_mib*helpers.MIB, maximum_fraction=.9999)
    mode["pressure_events"] = pressure.events
    mode["off_pressure_attempts"] = []
    try:
        forced_oom = False
        for target in sorted({int(base_need*.95), (base_need+checkpoint_need)//2, int(checkpoint_need*1.05)}, reverse=True):
            pressure.hold_free(target)
            entry = dict(target_free_bytes=target)
            mode["off_pressure_attempts"].append(entry)
            try:
                model.compute_graph(graph, node_energy=True)
            except hip.OutOfMemoryError as error:
                entry.update(status="oom", error_type=type(error).__name__, error=str(error))
                forced_oom = True
            else:
                entry["status"] = "did_not_oom"
            finally:
                model.engine.release_workspace()
            if forced_oom:
                break
        assert forced_oom, "uncheckpointed execution did not trigger a real typed OOM"
        model.engine.auto_checkpoint = -1
        actual = model.compute_graph(graph, node_energy=True)
        assert model.engine.checkpoint_active, "automatic mode did not choose replay under pressure"
        mode["automatic_pressure_outputs"] = helpers.outputs(reference, actual, model.precision, exact=True)
        mode["automatic_pressure_memory"] = helpers.snapshot(hip, index)
        model.engine.release_workspace()
        helpers.outputs(reference, model.compute_graph(graph, node_energy=True), model.precision, exact=True)
        assert model.engine.checkpoint_active
        model.engine.release_workspace()
    finally:
        pressure.close()
        mode["automatic_external_owned_after_cleanup"] = pressure.owned

    # Stay in automatic mode: its setter also clears the cached choice, so
    # assigning -1 again would not test release_workspace's invalidation.
    model.engine.release_workspace()
    mode["automatic_recovery"] = helpers.outputs(reference, model.compute_graph(graph, node_energy=True),
                                                 model.precision, exact=True)
    assert not model.engine.checkpoint_active, "automatic mode retained its pressured decision after release"

    # A native OOM discards prepared tables as well as workspace. Its cleanup
    # can increase free memory beyond the first Pressure instance's fixed cap.
    # Re-query only after closing that instance; retain one unchanged external
    # allocation across the off-failure / automatic-success comparison above.
    model.engine.release_workspace()
    pressure = helpers.Pressure(runtime, minimum_free=args.minimum_free_mib*helpers.MIB, maximum_fraction=.9999)
    mode["checkpoint_pressure_events"] = pressure.events
    try:
        model.engine.checkpointing = True
        model.engine.auto_checkpoint = 0
        pressure.hold_free(checkpoint_need//8)
        try:
            model.compute_graph(graph, node_energy=True)
        except hip.OutOfMemoryError as error:
            mode["checkpoint_oom"] = dict(error_type=type(error).__name__, error=str(error))
        else:
            raise AssertionError("forced checkpoint mode did not trigger a typed OOM at the tighter pressure level")
    finally:
        pressure.close()
        mode["external_owned_after_cleanup"] = pressure.owned
    model.engine.release_workspace()
    mode["checkpoint_recovery"] = helpers.outputs(reference, model.compute_graph(graph, node_energy=True),
                                                    model.precision, exact=True)
    helpers.qualification.record_radial_status(model, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, default=ROOT / "scripts/hip")
    parser.add_argument("--atoms", type=int, default=16384)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--minimum-free-mib", type=int, default=64)
    args = parser.parse_args()
    if min(args.atoms, args.channels, args.minimum_free_mib) < 1:
        parser.error("workload and free-memory floor must be positive")
    if args.minimum_free_mib < 64:
        parser.error("leave at least 64 MiB free for HIP/HSA runtime queues")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if os.environ.get("TM_PROFILE"):
        parser.error("unset TM_PROFILE for acceptance timing; collect profiles separately")
    args.output.mkdir(parents=True, exist_ok=False)
    helper = load_helpers(args.helpers)
    q = helper.qualification
    path = args.output / "checkpoint.json"
    report = dict(status="running", helper_sha256=q.sha256(SELF), pressure_helper_sha256=q.sha256(args.helpers / "qualify_batching.py"),
                  started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), modes=[])
    q.write_report(path, report)
    try:
        import torch
        from turbomace._testing import make_model, bulk_structures
        from turbomace.export import export_model
        hip, index = q.preflight(args.device)
        report.update(q.provenance(hip, index))
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        program = export_model(make_model(seed=53, hidden=f"{args.channels}x0e+{args.channels}x1o", num_interactions=3))
        program.save(str(args.output / "checkpoint.tmace"))
        report["program_sha256"] = q.sha256(args.output / "checkpoint.tmace")
        atoms = bulk_structures(args.atoms, 1, [1, 6, 8], seed=71)
        report["geometry"] = q.geometry_record("checkpoint-memory", atoms[0])
        runtime = helper.HipRuntime(index)
        try:
            for precision in ("fp64", "fp32"):
                for radial in ("exact", "spline"):
                    mode = dict(precision=precision, radial=radial, status="running")
                    report["modes"].append(mode)
                    print(f"Checkpoint qualification {precision}/{radial}", flush=True)
                    try:
                        qualify_mode(args, program, atoms, hip, index, runtime, helper, mode)
                        mode["status"] = "passed"
                    except Exception as error:
                        mode.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
                    q.write_report(path, report)
        finally:
            runtime.restore()
        report["status"] = "passed" if all(mode["status"] == "passed" for mode in report["modes"]) else "failed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    q.write_report(path, report)
    print(report["status"], path, flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
