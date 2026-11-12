#!/usr/bin/env python3
"""Exclusive-GPU checkpoint timing, memory, automatic-selection and real OOM checks.

Uses the already reviewed #219 external-allocation helper unchanged. Copy this
file into build/checkpoint of the checkout being qualified, which must also have
scripts/hip/qualify_batching.py and qualify_foundation.py. No model download.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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


class Journal:
    """Durable pre-call evidence, including when HIP aborts the process."""

    def __init__(self, path, report, hip, index, helpers):
        self.path, self.report = path, report
        self.hip, self.index, self.helpers = hip, index, helpers

    def record(self, mode, stage, pressure=None):
        event = dict(stage=stage, time_ns=time.time_ns(),
                     memory=self.helpers.snapshot(self.hip, self.index))
        if pressure is not None:
            event["pressure_events"] = pressure.events
            event["external_owned_bytes"] = pressure.owned
        mode["in_progress"] = event
        # Serialize now: later mutations of pressure.events must not alter history.
        mode.setdefault("journal", []).append(json.loads(json.dumps(event)))
        temporary = self.path.with_suffix(".journal.tmp")
        with temporary.open("w") as stream:
            json.dump(self.report, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)


def measure(model, graph, hip, index, checkpoint, auto, baseline, helpers, journal=None, mode=None, label="measure"):
    from bench.suite import _peak_rss_bytes, timing_stats

    model.engine.release_workspace()
    model.engine.checkpointing = checkpoint
    model.engine.auto_checkpoint = auto
    hip.reset_peak_memory_stats(index)
    def before(stage):
        if journal is not None:
            journal.record(mode, f"{label}/{stage}")

    before("cold-compute")
    reference = model.compute_graph(graph, node_energy=True)
    if baseline is not None:
        helpers.outputs(baseline, reference, model.precision, exact=True)
    for warmup in range(3):
        before(f"warmup-{warmup}")
        model.compute_graph(graph, node_energy=True)
    samples = []
    for sample in range(7):
        before(f"sample-{sample}/begin")
        start = time.perf_counter_ns()
        for _ in range(5):
            model.compute_graph(graph, node_energy=True)
        samples.append((time.perf_counter_ns()-start)*1e-9/5)
        before(f"sample-{sample}/complete")
    memory = helpers.snapshot(hip, index)
    report = dict(checkpointing=checkpoint, auto_checkpoint=auto,
                  checkpoint_active=model.engine.checkpoint_active,
                  timing_protocol="7 samples of 5 consecutive synchronous computes; journal outside each timed block",
                  timing=timing_stats(samples, len(graph.positions), graph.n_systems),
                  memory=memory, engine_memory=model.engine.memory_report(),
                  process_peak_rss_bytes=_peak_rss_bytes())
    model.engine.release_workspace()
    report["released_memory"] = helpers.snapshot(hip, index)
    report["releasable_owned_bytes"] = (memory["native_owned"]["current_bytes"]
                                        - report["released_memory"]["native_owned"]["current_bytes"])
    return reference, report


def qualify_mode(args, program, atoms, hip, index, runtime, helpers, mode, journal=None):
    from turbomace import load
    from turbomace.neighbors import build_graph

    pressure = None

    def before(stage):
        if journal is not None:
            journal.record(mode, stage, pressure)

    before("load")
    model = load(program, device=args.device, precision=mode["precision"], radial=mode["radial"], spline_tol=1e-10)
    graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
    graph.version = 71
    reference, off = measure(model, graph, hip, index, False, 0, None, helpers, journal, mode, "off")
    _, on = measure(model, graph, hip, index, True, 0, reference, helpers, journal, mode, "explicit")
    _, forced = measure(model, graph, hip, index, False, 1, reference, helpers, journal, mode, "forced-auto")
    _, automatic = measure(model, graph, hip, index, False, -1, reference, helpers, journal, mode, "automatic-roomy")
    mode["measurements"] = dict(off=off, explicit=on, forced_auto=forced, automatic_roomy=automatic)
    assert not off["checkpoint_active"] and on["checkpoint_active"] and forced["checkpoint_active"]
    assert not automatic["checkpoint_active"], "small unpressured case unexpectedly needs checkpointing"
    assert on["engine_memory"]["node_arena_used"] < off["engine_memory"]["node_arena_used"]
    assert on["engine_memory"]["node_values"] < off["engine_memory"]["node_values"]
    mode["recomputation_cost_fraction"] = on["timing"]["median_seconds"]/off["timing"]["median_seconds"]-1
    base_need, checkpoint_need = off["releasable_owned_bytes"], on["releasable_owned_bytes"]
    if not base_need > checkpoint_need > 2*args.minimum_free_mib*helpers.MIB:
        raise RuntimeError("increase --atoms/--channels to expose a pressure window above the safety floor")
    # Each measurement starts with release_workspace: plan() therefore
    # allocates a fresh exact-size arena (no existing-arena growth margin).
    # End-live bytes alone cannot bound temporary allocations freed before
    # the snapshot. Require the separate roomy allocation trace's prefix.
    arena = on["engine_memory"]["node_arena_used"]
    live_prefix = max(item["releasable_owned_bytes"] - item["engine_memory"]["node_arena_used"]
                      for item in (off, on, forced, automatic))
    verified_prefix = getattr(args, "verified_prefix_bytes", None)
    assert verified_prefix is not None and verified_prefix >= live_prefix >= 0, (
        "supply a trace-verified pre-arena peak covering temporary allocations and live non-arena bytes")
    prefix = verified_prefix
    reserve, slack = args.minimum_free_mib*helpers.MIB, 32*helpers.MIB
    forced_target = prefix + reserve + slack
    tolerance = max(4*helpers.MIB, forced_target//20)
    mode["forced_oom_window"] = dict(arena_bytes=arena, verified_prefix_bytes=prefix,
                                     end_live_non_arena_bytes=live_prefix,
                                     runtime_reserve_bytes=reserve, allocator_slack_bytes=slack,
                                     target_free_bytes=forced_target, target_tolerance_bytes=tolerance)
    assert prefix >= 0 and forced_target + tolerance < arena, (
        "no safe prefix/headroom window below the arena allocation; increase workload")
    off_prefix = getattr(args, "verified_off_prefix_bytes", None)
    recovery_peak = getattr(args, "verified_recovery_peak_bytes", None)
    assert off_prefix is not None and recovery_peak is not None, (
        "supply traced off-mode pre-arena peak and post-OOM checkpoint full peak")
    assert off_prefix >= off["releasable_owned_bytes"] - off["engine_memory"]["node_arena_used"] >= 0
    assert recovery_peak >= checkpoint_need, "recovery bound must include all checkpoint allocations"
    off_arena = off["engine_memory"]["node_arena_used"]
    comparison_target = max(off_prefix, recovery_peak) + reserve + slack
    comparison_tolerance = max(4*helpers.MIB, comparison_target//20)
    mode["comparison_window"] = dict(off_arena_bytes=off_arena, verified_off_prefix_bytes=off_prefix,
                                      verified_post_oom_checkpoint_peak_bytes=recovery_peak,
                                      runtime_reserve_bytes=reserve, allocator_slack_bytes=slack,
                                      target_free_bytes=comparison_target,
                                      target_tolerance_bytes=comparison_tolerance)
    assert comparison_target + comparison_tolerance < off_arena, (
        "no safe same-allocation off-OOM/checkpoint-fit window; increase workload")
    model.engine.checkpointing = False
    model.engine.auto_checkpoint = 0
    pressure = helpers.Pressure(runtime, minimum_free=args.minimum_free_mib*helpers.MIB, maximum_fraction=.9999)
    mode["pressure_events"] = pressure.events
    mode["off_pressure_attempts"] = []
    try:
        forced_oom = False
        for target in (comparison_target,):
            before(f"off-pressure/hold-free-{target}")
            pressure.hold_free(target)
            free, _ = runtime.memory()
            assert max(off_prefix, recovery_peak) + reserve <= free < off_arena, (
                "pressure missed the calibrated off-failure/checkpoint-fit window")
            entry = dict(target_free_bytes=target)
            mode["off_pressure_attempts"].append(entry)
            try:
                before("off-pressure/compute")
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
        free, _ = runtime.memory()
        assert free >= recovery_peak + reserve, "post-OOM checkpoint rebuild lacks traced physical headroom"
        before("automatic-pressure/compute")
        actual = model.compute_graph(graph, node_energy=True)
        assert model.engine.checkpoint_active, "automatic mode did not choose replay under pressure"
        mode["automatic_pressure_outputs"] = helpers.outputs(reference, actual, model.precision, exact=True)
        mode["automatic_pressure_memory"] = helpers.snapshot(hip, index)
        model.engine.release_workspace()
        free, _ = runtime.memory()
        assert free >= recovery_peak + reserve, "checkpoint recompute lacks traced physical headroom"
        before("automatic-pressure/recompute-after-release")
        helpers.outputs(reference, model.compute_graph(graph, node_energy=True), model.precision, exact=True)
        assert model.engine.checkpoint_active
        model.engine.release_workspace()
    finally:
        pressure.close()
        mode["automatic_external_owned_after_cleanup"] = pressure.owned

    # Stay in automatic mode: its setter also clears the cached choice, so
    # assigning -1 again would not test release_workspace's invalidation.
    model.engine.release_workspace()
    before("automatic-roomy/recovery-without-setter")
    mode["automatic_recovery"] = helpers.outputs(reference, model.compute_graph(graph, node_energy=True),
                                                 model.precision, exact=True)
    assert not model.engine.checkpoint_active, "automatic mode retained its pressured decision after release"

    # A native OOM invalidates the graph and preparation state. Re-preparation
    # may change retained allocations beyond the first Pressure's fixed cap.
    # Re-query only after closing that instance; retain one unchanged external
    # allocation across the off-failure / automatic-success comparison above.
    model.engine.release_workspace()
    pressure = helpers.Pressure(runtime, minimum_free=args.minimum_free_mib*helpers.MIB, maximum_fraction=.9999)
    mode["checkpoint_pressure_events"] = pressure.events
    try:
        model.engine.checkpointing = True
        model.engine.auto_checkpoint = 0
        before("forced-checkpoint-pressure/hold-free")
        pressure.hold_free(forced_target)
        free, _ = runtime.memory()
        assert prefix + reserve <= free < arena, "pressure did not reach the calibrated safe OOM window"
        try:
            before("forced-checkpoint-pressure/compute")
            model.compute_graph(graph, node_energy=True)
        except hip.OutOfMemoryError as error:
            mode["checkpoint_oom"] = dict(error_type=type(error).__name__, error=str(error))
        else:
            raise AssertionError("forced checkpoint mode did not trigger a typed OOM at the tighter pressure level")
    finally:
        pressure.close()
        mode["external_owned_after_cleanup"] = pressure.owned
    model.engine.release_workspace()
    before("forced-checkpoint-roomy/recovery")
    mode["checkpoint_recovery"] = helpers.outputs(reference, model.compute_graph(graph, node_energy=True),
                                                    model.precision, exact=True)
    helpers.qualification.record_radial_status(model, mode)
    before("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, default=ROOT / "scripts/hip")
    parser.add_argument("--atoms", type=int, default=16384)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--minimum-free-mib", type=int, default=64)
    parser.add_argument("--precision", choices=("fp64", "fp32"), help="qualify only this precision")
    parser.add_argument("--radial", choices=("exact", "spline"), help="qualify only this radial mode")
    parser.add_argument("--verified-prefix-bytes", type=int,
                        help="roomy HIP allocation-trace pre-arena peak bound, including temporary allocations")
    parser.add_argument("--verified-off-prefix-bytes", type=int,
                        help="traced uncheckpointed pre-arena peak, including temporary allocations")
    parser.add_argument("--verified-recovery-peak-bytes", type=int,
                        help="traced checkpoint full allocation peak from post-OOM-equivalent state, including graph/table rebuild")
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
    precisions = [args.precision] if args.precision else ["fp64", "fp32"]
    radials = [args.radial] if args.radial else ["exact", "spline"]
    report = dict(status="running", selected_scope=dict(precisions=precisions, radials=radials,
                  case_count=len(precisions)*len(radials), full_matrix=len(precisions)*len(radials) == 4),
                  helper_sha256=q.sha256(SELF), pressure_helper_sha256=q.sha256(args.helpers / "qualify_batching.py"),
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
            journal = Journal(path, report, hip, index, helper)
            for precision in precisions:
                for radial in radials:
                    mode = dict(precision=precision, radial=radial, status="running")
                    report["modes"].append(mode)
                    print(f"Checkpoint qualification {precision}/{radial}", flush=True)
                    try:
                        qualify_mode(args, program, atoms, hip, index, runtime, helper, mode, journal)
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
