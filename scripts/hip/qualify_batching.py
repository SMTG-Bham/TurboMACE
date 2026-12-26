#!/usr/bin/env python3
"""Exercise real HIP batch allocation failure and recovery on an exclusive GPU.

Run this separately from timing jobs. External hipMalloc allocations deliberately
consume most free device memory, never host memory or PyTorch allocator storage.
The worker attempts cleanup in a finally block. The supervisor treats a
runtime abort, timeout or missing allocation error as a failed qualification.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import gc
import importlib.util
import json
import multiprocessing
import os
import signal
from pathlib import Path
import sys
import traceback


MIB = 1024**2
SPEC = importlib.util.spec_from_file_location(
    "_hip_foundation_qualification", Path(__file__).with_name("qualify_foundation.py"))
qualification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualification)


class HipAllocationOutOfMemoryError(RuntimeError):
    """HIP error 2 from the external allocator, distinct from native engine OOM."""


class HipRuntime:
    """Only public HIP allocation/device APIs; owns no model allocations."""

    def __init__(self, device):
        self.lib = ctypes.CDLL("libamdhip64.so")
        signatures = {
            "hipGetDevice": [ctypes.POINTER(ctypes.c_int)],
            "hipSetDevice": [ctypes.c_int],
            "hipMemGetInfo": [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
            "hipMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
            "hipFree": [ctypes.c_void_p],
            "hipDeviceSynchronize": [], "hipGetLastError": [],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, ctypes.c_int
        self.lib.hipGetErrorString.argtypes = [ctypes.c_int]
        self.lib.hipGetErrorString.restype = ctypes.c_char_p
        old = ctypes.c_int()
        self.check(self.lib.hipGetDevice(ctypes.byref(old)), "hipGetDevice")
        self.previous, self.device = old.value, device
        self.check(self.lib.hipSetDevice(device), "hipSetDevice")

    def check(self, result, operation):
        if result:
            self.lib.hipGetLastError()
            message = self.lib.hipGetErrorString(result).decode(errors="replace")
            error = HipAllocationOutOfMemoryError if result == 2 and operation == "hipMalloc" else RuntimeError
            raise error(f"external pressure {operation}: HIP {result}: {message}")

    def memory(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check(self.lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)), "hipMemGetInfo")
        return free.value, total.value

    def malloc(self, count):
        pointer = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(pointer), count), "hipMalloc")
        if not pointer.value:
            raise RuntimeError("external hipMalloc returned a null pointer")
        return pointer

    def free(self, pointer):
        self.check(self.lib.hipFree(pointer), "hipFree")

    def synchronize(self):
        self.check(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")

    def restore(self):
        self.check(self.lib.hipSetDevice(self.previous), "hipSetDevice restore")


class Pressure:
    """Bounded external allocations, with progress checks and unconditional cleanup."""

    def __init__(self, runtime, *, minimum_free, maximum_fraction, block_bytes=512*MIB):
        if minimum_free <= 0 or not 0 < maximum_fraction < 1 or block_bytes <= 0:
            raise ValueError("pressure bounds must leave positive free memory")
        self.runtime, self.minimum_free, self.block_bytes = runtime, minimum_free, block_bytes
        free, total = runtime.memory()
        self.limit = min(int(total * maximum_fraction), max(0, free-minimum_free))
        self.allocations, self.events = [], []
        self.owned = 0

    def hold_free(self, requested):
        # MI210 allocator/runtime accounting can consume more than the requested
        # final block. Keep 32 MiB above the runtime reserve; a smaller allowance
        # can cross the floor. The floor is not an exact target.
        target = max(self.minimum_free + 32*MIB, int(requested))
        tolerance = max(4*MIB, target//20)
        free, total = self.runtime.memory()
        before = free
        event = dict(requested_free_bytes=int(requested), target_free_bytes=target,
                     target_tolerance_bytes=tolerance, allocation_attempts=[], status="running",
                     before_free_bytes=before, after_free_bytes=free, total_bytes=total,
                     external_owned_bytes=self.owned, external_limit_bytes=self.limit)
        self.events.append(event)
        chunk_limit, stagnant, oom_retries = self.block_bytes, 0, 0
        try:
            while free > target + tolerance:
                if len(event["allocation_attempts"]) >= 4096:
                    raise RuntimeError("external pressure exceeded the bounded allocation-attempt limit")
                count = min(chunk_limit, free-target, self.limit-self.owned)
                if count < MIB:
                    raise RuntimeError("pressure cap prevented the requested free-memory target")
                attempt = dict(requested_bytes=count, before_free_bytes=free, status="running")
                event["allocation_attempts"].append(attempt)
                try:
                    pointer = self.runtime.malloc(count)
                except HipAllocationOutOfMemoryError as error:
                    attempt.update(status="oom", error_type=type(error).__name__, error=str(error))
                    self.runtime.synchronize()
                    free, _ = self.runtime.memory()
                    attempt["after_free_bytes"] = free
                    if free < self.minimum_free:
                        raise RuntimeError("reported free device memory fell below the pressure safety floor")
                    oom_retries += 1
                    if count <= MIB or oom_retries >= 32:
                        raise RuntimeError("external pressure exhausted bounded HIP allocation retries") from error
                    chunk_limit = max(MIB, count//2)
                    continue
                except Exception as error:
                    attempt.update(status="failed", error_type=type(error).__name__, error=str(error))
                    raise
                # Record ownership immediately, before any further fallible operation.
                self.allocations.append((pointer, count))
                self.owned += count
                attempt["status"] = "allocated"
                current, _ = self.runtime.memory()
                attempt["free_samples_bytes"] = [current]
                # HIP can reuse cached allocations or report their charge late.
                # Preserve ownership and allow bounded further allocations only
                # after synchronization and fresh queries, never an assumed drop.
                for _ in range(3):
                    if current < free:
                        break
                    self.runtime.synchronize()
                    current, _ = self.runtime.memory()
                    attempt["free_samples_bytes"].append(current)
                attempt["after_free_bytes"] = current
                stagnant = stagnant+1 if current >= free else 0
                free = current
                if free < self.minimum_free:
                    raise RuntimeError("reported free device memory fell below the pressure safety floor")
                if stagnant >= 64:
                    raise RuntimeError("external allocations made no reported free-memory progress after 64 attempts")
            event["status"] = "passed"
        except Exception as error:
            event.update(status="failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            event.update(after_free_bytes=free, external_owned_bytes=self.owned)
        return event

    def close(self):
        errors = []
        while self.allocations:
            pointer, count = self.allocations.pop()
            try:
                self.runtime.free(pointer)
                self.owned -= count
            except Exception as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError("external allocation cleanup failed: " + "; ".join(errors))


def snapshot(hip, device):
    free, total = hip.mem_get_info(device)
    return dict(free_bytes=free, total_bytes=total, native_owned=hip.memory_stats(device))


def outputs(reference, actual, precision, *, exact=False):
    import numpy as np

    if set(reference) != set(actual):
        raise AssertionError("output fields changed after allocation failure")
    tolerance = 1e-10 if precision == "fp64" else 2e-6
    report = {}
    for name, expected in reference.items():
        expected, got = np.asarray(expected), np.asarray(actual[name])
        if expected.shape != got.shape or expected.dtype != got.dtype:
            raise AssertionError(f"{name} shape or dtype changed")
        if not np.isfinite(expected).all() or not np.isfinite(got).all():
            raise AssertionError(f"nonfinite {name}")
        difference = np.abs(got-expected)
        passed = np.array_equal(got, expected) if exact else np.all(difference <= tolerance*(1+np.abs(expected)))
        report[name] = dict(max_absolute_error=float(difference.max(initial=0)),
                            exact=bool(np.array_equal(got, expected)), passed=bool(passed))
        if not passed:
            raise AssertionError(f"{name} recovery differs beyond the unchanged path tolerance: {report[name]}")
    return dict(atol=0 if exact else tolerance, rtol=0 if exact else tolerance, quantities=report)


def require_retry(trace, systems):
    failures = [row for row in trace if row["status"] == "oom"]
    successes = [row for row in trace if row["status"] == "passed"]
    if not failures or not successes or failures[0]["systems"] != systems:
        raise AssertionError("batch acceptance requires an observed native OOM followed by successful retries")
    if max(row["systems"] for row in successes) >= systems or sum(row["systems"] for row in successes) != systems:
        raise AssertionError("batch retries did not split and complete the original ordered workload")


def species_key(atoms):
    return tuple(sorted({int(z) for z in atoms.numbers}))


def require_grouping(trace, atoms):
    groups = {}
    for index, structure in enumerate(atoms):
        groups.setdefault(species_key(structure), []).append(index)
    expected = [index for group in groups.values() for index in group]
    successful = [row for row in trace if row["status"] == "passed"]
    actual = [index for row in successful for index in row["original_indices"]]
    if actual != expected:
        raise AssertionError("successful retries did not preserve stable species-group execution order")
    if any(len({tuple(key) for key in row["species_sets"]}) != 1 for row in successful):
        raise AssertionError("a retry batch crossed a species-group boundary")


def compute_observed(tm, atoms, hip, trace):
    original = tm._compute_built
    original_indices = {id(structure): index for index, structure in enumerate(atoms)}

    def observe(chunk, *args, **kwargs):
        entry = dict(systems=len(chunk), atoms=sum(map(len, chunk)), status="running",
                     original_indices=[original_indices[id(structure)] for structure in chunk],
                     species_sets=[list(species_key(structure)) for structure in chunk])
        trace.append(entry)
        try:
            result = original(chunk, *args, **kwargs)
        except hip.OutOfMemoryError as error:
            entry.update(status="oom", error_type=type(error).__name__, error=str(error))
            raise
        else:
            entry["status"] = "passed"
            return result

    # Observe real calls and errors only; no injected allocation error or modified engine.
    tm._compute_built = observe
    try:
        result = tm.compute(atoms, max_atoms=sum(map(len, atoms)), node_energy=True)
    finally:
        del tm._compute_built
    require_retry(trace, len(atoms))
    require_grouping(trace, atoms)
    return result


def one_mode(args, program, atoms, hip, index, runtime, mode, checkpoint=lambda: None):
    import numpy as np
    from turbomace import load
    from turbomace.neighbors import build_graph

    precision, radial = mode["precision"], mode["radial"]
    def stage(name):
        mode["stage"] = name
        checkpoint()

    stage("load_model")
    tm = load(program, device=args.device, precision=precision, radial=radial,
              elements=[1, 6, 8], spline_tol=1e-10)
    pressure = None
    single_tm = None
    try:
        expected_engine = hip.HipEngineF32 if precision == "fp32" else hip.HipEngine
        if type(tm.engine) is not expected_engine:
            raise RuntimeError("memory pressure acceptance requires the real native HIP engine")
        # Prepare static model/table/BLAS storage before measuring transient workspace.
        stage("unpressured_references")
        reference_single = tm.compute(atoms[0], node_energy=True)
        qualification.record_radial_status(tm, mode)
        tm.engine.release_workspace()
        released = snapshot(hip, index)
        tm.compute(atoms[0], node_energy=True)
        single = snapshot(hip, index)
        tm.engine.release_workspace()
        reference = {key: np.asarray(value).copy() for key, value in
                     tm.compute(atoms, node_energy=True, max_atoms=sum(map(len, atoms))).items()}
        large = snapshot(hip, index)
        tm.engine.release_workspace()
        after = snapshot(hip, index)
        single_need = single["native_owned"]["current_bytes"]-released["native_owned"]["current_bytes"]
        batch_need = large["native_owned"]["current_bytes"]-after["native_owned"]["current_bytes"]
        mode["workspace_measurements"] = dict(released=released, single=single, full_batch=large,
                                               after_release=after, single_bytes=single_need, batch_bytes=batch_need)
        if single_need <= 2*args.minimum_free_mib*MIB or batch_need <= 2*single_need:
            raise RuntimeError("workload is too small to separate single/batch OOM under the free-memory floor; "
                               "increase --atoms or --systems")
        graph, _, _ = build_graph(atoms, tm.r_max, tm.species_of)
        pressure = Pressure(runtime, minimum_free=args.minimum_free_mib*MIB,
                            maximum_fraction=args.maximum_fraction)
        mode["pressure_events"] = pressure.events
        mode["direct_graph_attempts"] = []
        forced = False
        # The first target normally fits half the batch; smaller targets address
        # allocator rounding without using post-failure values as accuracy limits.
        targets = sorted({int((single_need+batch_need)/2), int(single_need*1.75),
                          int(single_need*1.25)}, reverse=True)
        for target in targets:
            stage("batch_pressure_allocation")
            pressure.hold_free(target)
            entry = dict(target_free_bytes=target, before=snapshot(hip, index))
            mode["direct_graph_attempts"].append(entry)
            stage("direct_graph_oom")
            try:
                tm.compute_graph(graph, node_energy=True)
            except hip.OutOfMemoryError as error:
                entry.update(status="oom", error_type=type(error).__name__, error=str(error),
                             runtime_error_subclass=isinstance(error, RuntimeError))
                forced = True
            else:
                entry["status"] = "did_not_oom"
            finally:
                tm.engine.release_workspace()
            if forced:
                break
        if not forced:
            raise AssertionError("direct native graph did not produce the required typed out-of-memory error")
        mode["retry_trace"] = []
        stage("grouped_batch_retry")
        actual = compute_observed(tm, atoms, hip, mode["retry_trace"])
        mode["pressured_batch_outputs"] = outputs(reference, actual, precision)
        stage("grouped_batch_passed")
        tm.engine.release_workspace()
        stage("batch_cleanup")
        # The batch model can retain large exact-radial scratch after release.
        # A retry could discard it and make a single system fit. Use a separately
        # warmed single-system model so its irreducible allocation is measured
        # without an oversized batch's retained scratch or unused species tables.
        pressure.close()
        mode["external_owned_after_batch_cleanup"] = pressure.owned
        stage("single_model_warmup")
        single_elements = sorted({int(z) for z in atoms[0].numbers})
        single_tm = load(program, device=args.device, precision=precision, radial=radial,
                         elements=single_elements, spline_tol=1e-10)
        if type(single_tm.engine) is not expected_engine:
            raise RuntimeError("single-system acceptance requires the real native HIP engine")
        single_reference = single_tm.compute(atoms[0], node_energy=True)
        mode["single_model_reference"] = outputs(reference_single, single_reference, precision, exact=True)
        single_tm.engine.release_workspace()
        single_released = snapshot(hip, index)
        single_tm.compute(atoms[0], node_energy=True)
        single_warm = snapshot(hip, index)
        single_tm.engine.release_workspace()
        single_after = snapshot(hip, index)
        single_need = single_warm["native_owned"]["current_bytes"]-single_after["native_owned"]["current_bytes"]
        mode["single_model_workspace"] = dict(elements=single_elements, released=single_released,
                                                warm=single_warm, after_release=single_after,
                                                transient_bytes=single_need)
        if single_need <= 2*args.minimum_free_mib*MIB:
            raise RuntimeError("single-model workspace is too small for the pressure safety floor; increase --atoms")
        pressure = Pressure(runtime, minimum_free=args.minimum_free_mib*MIB,
                            maximum_fraction=args.maximum_fraction)
        mode["single_pressure_events"] = pressure.events
        stage("single_pressure_allocation")
        pressure.hold_free(single_need//8)
        stage("single_system_oom")
        try:
            single_tm.compute(atoms[0], node_energy=True)
        except hip.OutOfMemoryError as error:
            mode["single_oom"] = dict(error_type=type(error).__name__, error=str(error),
                                      runtime_error_subclass=isinstance(error, RuntimeError),
                                      after_cleanup=snapshot(hip, index))
        else:
            raise AssertionError("single-system call did not rethrow the required typed native OOM")
    except Exception:
        mode["failed_stage"] = mode["stage"]
        raise
    finally:
        if pressure is not None:
            # A failed hipFree may have consumed its pointer. Never retry it,
            # and never run another mode with uncertain external ownership.
            try:
                try:
                    stage("external_cleanup")
                finally:
                    pressure.close()
            finally:
                mode["external_owned_after_cleanup"] = pressure.owned
                stage("external_cleanup_failed" if pressure.owned else "external_cleanup_complete")
    # Free pressure before the recovery call, preserving the same model object.
    stage("unpressured_recovery")
    recovered_single = single_tm.compute(atoms[0], node_energy=True)
    mode["single_recovery"] = outputs(reference_single, recovered_single, precision, exact=True)
    mode["single_model_radial"] = dict(radial=radial)
    qualification.record_radial_status(single_tm, mode["single_model_radial"])
    recovered = tm.compute(atoms, node_energy=True, max_atoms=sum(map(len, atoms)))
    mode["full_batch_recovery"] = outputs(reference, recovered, precision, exact=True)
    mode["final_memory"] = snapshot(hip, index)
    qualification.record_radial_status(tm, mode)
    stage("passed")


def run(args, report, report_path):
    hip, device_index = qualification.preflight(args.device)
    import torch
    from turbomace._testing import bulk_structures, make_model
    from turbomace.export import export_model

    if not issubclass(hip.OutOfMemoryError, RuntimeError) or not callable(getattr(hip, "mem_get_info", None)):
        raise RuntimeError("rebuild HIP with typed allocation errors and native free-memory queries")
    report.update(qualification.provenance(hip, device_index))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model = make_model(seed=31, hidden=f"{args.channels}x0e+{args.channels}x1o")
    program = export_model(model)
    program_path = args.output / "pressure.tmace"
    program.save(str(program_path))
    report["program"] = dict(sha256=qualification.sha256(program_path), path=str(program_path),
                              synthetic_seed=31, channels=args.channels, meta=program.meta)
    atoms = bulk_structures(args.atoms, args.systems, [1, 6, 8], seed=47)
    # Interleaved H/O and C/O systems require actual species grouping after OOM;
    # returning the correct total alone cannot establish original output order.
    for structure_index, structure in enumerate(atoms):
        structure.numbers[::2] = 1 if structure_index % 2 == 0 else 6
        structure.numbers[1::2] = 8
    report["structures"] = [qualification.geometry_record(f"system-{i}", at) for i, at in enumerate(atoms)]
    report["modes"] = []
    runtime = HipRuntime(device_index)
    try:
        for precision in ("fp64", "fp32"):
            for radial in ("exact", "spline"):
                mode = dict(precision=precision, radial=radial, status="running")
                report["modes"].append(mode)
                qualification.write_report(report_path, report)
                print(f"Native memory-pressure qualification: {precision}/{radial}", flush=True)
                try:
                    one_mode(args, program, atoms, hip, device_index, runtime, mode,
                             checkpoint=lambda: qualification.write_report(report_path, report))
                    mode["status"] = "passed"
                except Exception as error:
                    mode.setdefault("failed_stage", mode.get("stage"))
                    mode.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
                    if mode.get("external_owned_after_cleanup"):
                        raise
                finally:
                    gc.collect()
                    qualification.write_report(report_path, report)
    finally:
        runtime.restore()
    report["status"] = "passed" if all(mode["status"] == "passed" for mode in report["modes"]) else "failed"
    return 0 if report["status"] == "passed" else 1


def _worker(args, report, checkpoint):
    # Keep the HIP runtime and its allocator entirely in this process.
    try:
        status = run(args, report, checkpoint)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        status = 1
    qualification.write_report(checkpoint, report)
    raise SystemExit(status)


def _wait(process, timeout):
    """Always reap the worker before inspecting its final checkpoint."""
    reason = None
    try:
        process.join(timeout)
        if process.exitcode is None:
            reason = "timeout"
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if process.exitcode is None:
            process.terminate()
            process.join(5)
            if process.exitcode is None:
                process.kill()
                process.join()
    return reason


def _finish(report, checkpoint, exitcode, reason):
    """A completed JSON file alone cannot prove survival of runtime teardown."""
    evidence = {"exit_code": exitcode, "reason": reason}
    if exitcode is not None and exitcode < 0:
        try:
            evidence["signal"] = signal.Signals(-exitcode).name
        except ValueError:
            evidence["signal"] = f"signal {-exitcode}"
    try:
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("expected an object")
        modes = saved.get("modes", [])
        if not isinstance(modes, list) or any(not isinstance(mode, dict) for mode in modes):
            raise ValueError("invalid mode records")
        report.update(saved)
    except (OSError, ValueError) as error:
        evidence["checkpoint_error"] = str(error)
        modes = []
    report["worker"] = evidence
    expected = [(precision, radial) for precision in ("fp64", "fp32") for radial in ("exact", "spline")]
    complete = ([(m.get("precision"), m.get("radial")) for m in modes] == expected and
                all(m.get("status") == m.get("stage") == "passed" and
                    m.get("external_owned_after_batch_cleanup") == m.get("external_owned_after_cleanup") == 0
                    for m in modes))
    if exitcode == 0 and not reason and complete and report.get("status") == "passed":
        return 0
    report["status"] = "failed"
    why = reason or evidence.get("signal") or evidence.get("checkpoint_error") or (
        f"worker exited with status {exitcode}" if exitcode else "incomplete pressure qualification")
    report.setdefault("error", why)
    for mode in modes:
        if mode.get("status") == "running":
            mode.setdefault("failed_stage", mode.get("stage"))
            mode.update(status="failed", error=why)
    return 130 if reason == "interrupted" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="one explicit HIP device, e.g. hip:0; GPU must be exclusive")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--atoms", type=int, default=8192, help="approximate atoms per periodic structure")
    parser.add_argument("--systems", type=int, default=8)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--minimum-free-mib", type=int, default=64,
                        help="free-memory floor for ROCm queue/runtime allocations; do not reduce on MI210")
    parser.add_argument("--maximum-fraction", type=float, default=.9999,
                        help="maximum fraction of total GPU memory owned by external allocations")
    parser.add_argument("--timeout-seconds", type=int, help="stop the entire pressure worker after this many seconds")
    args = parser.parse_args(argv)
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if (args.atoms < 8 or args.systems < 4 or args.channels < 1 or args.minimum_free_mib < 64
            or not 0 < args.maximum_fraction < 1):
        parser.error("require atoms>=8, systems>=4, channels>=1, minimum-free-mib>=64 and 0<maximum-fraction<1")
    args.output = args.output.resolve()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("--output must name a new directory")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    report = dict(schema_version=1, status="running", started=datetime.now(timezone.utc).isoformat(),
                  command=[sys.executable, sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
                  device=args.device, timeout_seconds=args.timeout_seconds,
                  scope="Real allocation failure, stable species-group retry, original output ordering and model recovery on one GPU. "
                        "Path comparison only; independent numerical qualification and timing gates remain separate.",
                  pressure=dict(minimum_free_bytes=args.minimum_free_mib*MIB, maximum_fraction=args.maximum_fraction,
                                allocator="public libamdhip64 hipMalloc/hipFree; allocations are not touched"))
    report_path = args.output / "qualification.json"
    qualification.write_report(report_path, report)
    # Spawn from a clean interpreter. Forking an initialized GPU runtime is unsafe.
    checkpoint = args.output / "worker.json"
    qualification.write_report(checkpoint, report)
    try:
        process = multiprocessing.get_context("spawn").Process(target=_worker, args=(args, report, checkpoint))
        process.start()
        reason = _wait(process, args.timeout_seconds)
        status = _finish(report, checkpoint, process.exitcode, reason)
        process.close()
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        status = 130 if isinstance(error, KeyboardInterrupt) else 1
    report["finished"] = datetime.now(timezone.utc).isoformat()
    qualification.write_report(report_path, report)
    print(f"{report['status'].upper()}: {report_path}", flush=True)
    return status


def _interrupt(signum, frame):
    # A scheduler may signal only the supervisor. Stop its pressure worker too.
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
