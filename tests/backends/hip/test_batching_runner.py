"""Host checks of pressure ownership and fail-closed acceptance, not GPU evidence."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "qualify_batching", Path(__file__).resolve().parents[3] / "scripts/hip/qualify_batching.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Allocator:
    def __init__(self, free=100*runner.MIB):
        self.available = self.total = free
        self.live, self.freed = {}, []
        self.fail_on = None

    def memory(self):
        return self.available, self.total

    def synchronize(self):
        pass

    def malloc(self, count):
        if self.fail_on == len(self.live):
            raise RuntimeError("allocation failed")
        assert 0 < count <= self.available
        pointer = object()
        self.live[pointer] = count
        self.available -= count
        return pointer

    def free(self, pointer):
        self.available += self.live.pop(pointer)
        self.freed.append(pointer)


def test_pressure_stays_bounded_and_frees_only_owned_allocations():
    native = Allocator(1024*runner.MIB)
    external = native.malloc(5*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.99, block_bytes=17*runner.MIB)
    try:
        event = pressure.hold_free(200*runner.MIB)
        assert 200*runner.MIB <= event["after_free_bytes"] <= 210*runner.MIB
        assert event["external_owned_bytes"] == 1019*runner.MIB-event["after_free_bytes"]
        pressure.hold_free(1)
        assert native.available == 96*runner.MIB
    finally:
        pressure.close()
    assert pressure.owned == 0
    assert native.live == {external: 5*runner.MIB}
    assert external not in native.freed


def test_failed_free_is_not_retried_and_other_allocations_are_cleaned():
    native = Allocator(256*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.99, block_bytes=32*runner.MIB)
    pressure.hold_free(128*runner.MIB)
    old_free, last = native.free, pressure.allocations[-1][0]
    calls = []

    def fail(pointer):
        calls.append(pointer)
        if pointer is last:
            raise RuntimeError("uncertain free")
        old_free(pointer)

    native.free = fail
    with pytest.raises(RuntimeError, match="uncertain free"):
        pressure.close()
    pressure.close()
    assert native.live == {last: pressure.owned} and pressure.owned == 32*runner.MIB
    assert len(calls) == 4 and calls.count(last) == 1


def test_partial_allocation_failure_keeps_successful_ownership_for_cleanup():
    native = Allocator()
    native.fail_on = 2
    pressure = runner.Pressure(native, minimum_free=8*runner.MIB, maximum_fraction=.9, block_bytes=17*runner.MIB)
    try:
        with pytest.raises(RuntimeError, match="allocation failed"):
            pressure.hold_free(20*runner.MIB)
        assert len(native.live) == 2
    finally:
        pressure.close()
    assert not native.live and pressure.owned == 0


def test_external_hip_oom_is_typed_only_for_allocation_error_two():
    from types import SimpleNamespace

    runtime = runner.HipRuntime.__new__(runner.HipRuntime)
    runtime.lib = SimpleNamespace(hipGetLastError=lambda: 0, hipGetErrorString=lambda code: b"test error")
    with pytest.raises(runner.HipAllocationOutOfMemoryError, match="HIP 2"):
        runtime.check(2, "hipMalloc")
    for code, operation in ((1, "hipMalloc"), (2, "hipDeviceSynchronize")):
        with pytest.raises(RuntimeError) as caught:
            runtime.check(code, operation)
        assert type(caught.value) is RuntimeError


def test_fragmented_external_allocations_halve_only_typed_oom_and_record_every_attempt():
    class Fragmented(Allocator):
        def malloc(self, count):
            if count > 32*runner.MIB:
                raise runner.HipAllocationOutOfMemoryError("external pressure hipMalloc: HIP 2")
            return super().malloc(count)

    native = Fragmented(400*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.9999)
    try:
        event = pressure.hold_free(100*runner.MIB)
        attempts = event["allocation_attempts"]
        failed = [row for row in attempts if row["status"] == "oom"]
        assert [row["requested_bytes"] for row in failed] == [int(n*runner.MIB) for n in (300, 150, 75, 37.5)]
        assert all(row["before_free_bytes"] == row["after_free_bytes"] == 400*runner.MIB for row in failed)
        assert event["status"] == "passed" and native.available <= 105*runner.MIB
        assert sum(row["requested_bytes"] for row in attempts if row["status"] == "allocated") == pressure.owned
    finally:
        pressure.close()
    assert native.available == native.total and not native.live


def test_external_oom_retries_are_bounded_and_cleanup_is_retained():
    class Exhausted(Allocator):
        def malloc(self, count):
            if self.live:
                raise runner.HipAllocationOutOfMemoryError("external pressure hipMalloc: HIP 2")
            return super().malloc(count)

    native = Exhausted(400*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.9999,
                               block_bytes=64*runner.MIB)
    try:
        with pytest.raises(RuntimeError, match="bounded HIP allocation retries"):
            pressure.hold_free(100*runner.MIB)
        assert len(pressure.events[0]["allocation_attempts"]) == 8
        assert pressure.events[0]["status"] == "failed" and len(native.live) == 1
    finally:
        pressure.close()
    assert not native.live and native.available == native.total


def test_target_tolerance_avoids_a_needless_tail_allocation():
    class TailFails(Allocator):
        def malloc(self, count):
            raise AssertionError("already within the existing five-percent target tolerance")

    pressure = runner.Pressure(TailFails(104*runner.MIB), minimum_free=64*runner.MIB,
                               maximum_fraction=.9999)
    event = pressure.hold_free(100*runner.MIB)
    assert event["status"] == "passed" and not event["allocation_attempts"]


@pytest.mark.parametrize("delayed", [False, True])
def test_cached_or_delayed_allocations_requery_and_keep_ownership(delayed):
    class Cached(Allocator):
        def __init__(self):
            super().__init__(400*runner.MIB)
            self.syncs, self.pending, self.calls = 0, 0, 0

        def malloc(self, count):
            self.calls += 1
            pointer = super().malloc(count)
            if self.calls <= 2:
                self.available += count
                if delayed:
                    self.pending += count
                else:
                    # Reusing a cached allocation consumes no newly free bytes.
                    self.live[pointer] = 0
            return pointer

        def synchronize(self):
            self.syncs += 1
            self.available -= self.pending
            self.pending = 0

    native = Cached()
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.9999,
                               block_bytes=32*runner.MIB)
    try:
        event = pressure.hold_free(160*runner.MIB)
        assert event["status"] == "passed" and native.syncs >= 2
        assert 160*runner.MIB <= native.available <= 168*runner.MIB
        assert len(event["allocation_attempts"][0]["free_samples_bytes"]) >= 2
        assert len(native.live) == len(pressure.allocations)
    finally:
        pressure.close()
    assert pressure.owned == 0 and not native.live and native.available == native.total


def test_permanently_stale_accounting_fails_bounded_and_frees_every_success():
    class Stale(Allocator):
        def memory(self):
            return self.total, self.total

    native = Stale(4096*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.9999,
                               block_bytes=runner.MIB)
    try:
        with pytest.raises(RuntimeError, match="no reported free-memory progress after 64"):
            pressure.hold_free(100*runner.MIB)
        assert len(native.live) == len(pressure.events[0]["allocation_attempts"]) == 64
    finally:
        pressure.close()
    assert not native.live and native.available == native.total
    assert native.available == native.total


def test_pressure_cap_is_a_failure_not_an_unpressured_pass():
    native = Allocator()
    pressure = runner.Pressure(native, minimum_free=8*runner.MIB, maximum_fraction=.2)
    try:
        with pytest.raises(RuntimeError, match="pressure cap"):
            pressure.hold_free(20*runner.MIB)
    finally:
        pressure.close()
    assert not native.live


def test_new_pressure_phase_accounts_for_released_native_storage():
    native = Allocator(300*runner.MIB)
    retained_tables = native.malloc(100*runner.MIB)
    first = runner.Pressure(native, minimum_free=8*runner.MIB, maximum_fraction=.9999)
    try:
        first.hold_free(150*runner.MIB)
        native.free(retained_tables)  # A grouped retry contracts prepared tables.
        with pytest.raises(RuntimeError, match="pressure cap"):
            first.hold_free(10*runner.MIB)
    finally:
        first.close()
    assert first.owned == 0 and not native.live
    second = runner.Pressure(native, minimum_free=8*runner.MIB, maximum_fraction=.9999)
    try:
        assert second.hold_free(10*runner.MIB)["after_free_bytes"] == 40*runner.MIB
    finally:
        second.close()
    assert second.owned == 0 and native.available == native.total


def test_allocator_rounding_preserves_runtime_reserve():
    class CoarseAllocator(Allocator):
        def malloc(self, count):
            quantum = 16*runner.MIB
            return super().malloc((count+quantum-1)//quantum*quantum)

    native = CoarseAllocator(1003*runner.MIB)
    pressure = runner.Pressure(native, minimum_free=64*runner.MIB, maximum_fraction=.9999)
    try:
        event = pressure.hold_free(1)
        assert event["target_free_bytes"] == 96*runner.MIB
        assert 64*runner.MIB <= native.available < event["target_free_bytes"]
    finally:
        pressure.close()
    assert not native.live and native.available == native.total


def test_cleanup_still_owns_allocation_when_postallocation_query_fails():
    class BrokenQuery(Allocator):
        def memory(self):
            if self.live:
                raise RuntimeError("memory query failed")
            return super().memory()

    native = BrokenQuery()
    pressure = runner.Pressure(native, minimum_free=8*runner.MIB, maximum_fraction=.9)
    try:
        with pytest.raises(RuntimeError, match="memory query failed"):
            pressure.hold_free(20*runner.MIB)
        assert pressure.owned > 0
    finally:
        pressure.close()
    assert not native.live and pressure.owned == 0


@pytest.mark.parametrize("trace", [[], [{"systems": 8, "status": "passed"}],
                                   [{"systems": 8, "status": "oom"}, {"systems": 4, "status": "passed"}]])
def test_acceptance_requires_real_oom_and_a_complete_split(trace):
    with pytest.raises(AssertionError):
        runner.require_retry(trace, 8)
    runner.require_retry([dict(systems=8, status="oom"), dict(systems=4, status="passed"),
                          dict(systems=4, status="passed")], 8)


def test_output_checks_reject_nan_shape_changes_and_path_regressions():
    expected = dict(energy=np.array([1., 2.]), forces=np.ones((2, 3)))
    assert runner.outputs(expected, expected, "fp64", exact=True)["quantities"]["energy"]["passed"]
    for actual in (dict(expected, energy=np.array([np.nan, 2.])),
                   dict(expected, forces=np.ones((6,))), dict(expected, energy=np.array([1., 2.001]))):
        with pytest.raises(AssertionError):
            runner.outputs(expected, actual, "fp64")


def test_observer_records_real_errors_without_injecting_or_retaining_override():
    from ase import Atoms

    class OOM(RuntimeError):
        pass

    class Model:
        def _compute_built(self, chunk):
            if len(chunk) > 1:
                raise OOM("actual allocation failure")
            return len(chunk)

        def compute(self, atoms, **kwargs):
            try:
                self._compute_built(atoms)
            except OOM:
                return [self._compute_built([atom]) for atom in atoms]

    class Native:
        OutOfMemoryError = OOM

    model, trace = Model(), []
    assert runner.compute_observed(model, [Atoms("H"), Atoms("O")], Native, trace) == [1, 1]
    assert "_compute_built" not in model.__dict__
    assert trace[0]["error"] == "actual allocation failure"
    assert [entry["status"] for entry in trace] == ["oom", "passed", "passed"]


def test_grouping_acceptance_rejects_contiguous_mixed_retries():
    from ase import Atoms

    atoms = [Atoms("HO"), Atoms("CO"), Atoms("HO"), Atoms("CO")]
    contiguous = [dict(status="passed", original_indices=[0, 1], species_sets=[[1, 8], [6, 8]]),
                  dict(status="passed", original_indices=[2, 3], species_sets=[[1, 8], [6, 8]])]
    with pytest.raises(AssertionError, match="species-group"):
        runner.require_grouping(contiguous, atoms)
    grouped = [dict(status="passed", original_indices=[0, 2], species_sets=[[1, 8], [1, 8]]),
               dict(status="passed", original_indices=[1, 3], species_sets=[[6, 8], [6, 8]])]
    runner.require_grouping(grouped, atoms)


@pytest.mark.parametrize("uncertain_cleanup", [False, True])
def test_structure_enumeration_preserves_selected_gpu_for_every_mode(monkeypatch, tmp_path, uncertain_cleanup):
    from types import SimpleNamespace
    from ase import Atoms
    import torch
    from turbomace import _testing, export

    backend = SimpleNamespace(OutOfMemoryError=RuntimeError, mem_get_info=lambda index: (1, 2))
    monkeypatch.setattr(runner.qualification, "preflight", lambda device: (backend, 2))
    monkeypatch.setattr(runner.qualification, "provenance", lambda hip, index: {"device_index": index})
    monkeypatch.setattr(torch, "set_default_dtype", lambda dtype: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    monkeypatch.setattr(_testing, "make_model", lambda **kwargs: object())
    monkeypatch.setattr(_testing, "bulk_structures", lambda *args, **kwargs: [Atoms("HO") for _ in range(8)])
    program = SimpleNamespace(meta={}, save=lambda path: Path(path).write_bytes(b"fixture"))
    monkeypatch.setattr(export, "export_model", lambda model: program)
    devices, calls = [], []

    class Runtime:
        def __init__(self, index):
            devices.append(index)

        def restore(self):
            devices.append("restored")

    monkeypatch.setattr(runner, "HipRuntime", Runtime)

    def mode(args, program, atoms, hip, index, runtime, result, checkpoint):
        calls.append((index, result["precision"], result["radial"]))
        assert [runner.species_key(at) for at in atoms] == [(1, 8), (6, 8)] * 4
        result["stage"] = "observed"
        checkpoint()
        import json
        saved = json.loads((tmp_path / "qualification.json").read_text())
        assert saved["modes"][-1]["stage"] == "observed"
        if uncertain_cleanup:
            result["external_owned_after_cleanup"] = 128
            raise RuntimeError("failed to free pressure")

    monkeypatch.setattr(runner, "one_mode", mode)
    args = SimpleNamespace(device="hip:2", channels=16, atoms=2, systems=8, output=tmp_path)
    report = {}
    if uncertain_cleanup:
        with pytest.raises(RuntimeError, match="failed to free pressure"):
            runner.run(args, report, tmp_path / "qualification.json")
        assert devices == [2, "restored"] and calls == [(2, "fp64", "exact")]
        assert report["modes"][0]["failed_stage"] == "observed"
        return
    assert runner.run(args, report, tmp_path / "qualification.json") == 0
    assert devices == [2, "restored"] and report["device_index"] == 2
    assert calls == [(2, precision, radial) for precision in ("fp64", "fp32") for radial in ("exact", "spline")]


@pytest.mark.parametrize("fail_single_warmup", [False, True])
def test_single_pressure_uses_fresh_warmed_model_and_recovers_that_model(monkeypatch, fail_single_warmup):
    from types import SimpleNamespace
    from ase import Atoms
    import turbomace
    from turbomace import neighbors

    class OOM(RuntimeError):
        pass

    state = SimpleNamespace(phase=0, pressure_active=False)
    models, phases, calls = [], [], []

    class Engine:
        def __init__(self):
            self.workspace = 0

        def release_workspace(self):
            self.workspace = 0

    def result(count):
        return {"energy": np.ones(count), "forces": np.ones((count*2, 3))}

    class Model:
        def __init__(self, **settings):
            self.settings, self.engine, self.r_max, self.species_of = settings, Engine(), 5., object()
            self.identity = len(models)
            self.static = 64*runner.MIB
            self.notices, self.spline_error = [], 0.
            models.append(self)

        def compute(self, structures, **kwargs):
            count = len(structures) if isinstance(structures, list) else 1
            calls.append((self.identity, count, state.phase if state.pressure_active else 0))
            if self.identity == 1 and fail_single_warmup:
                raise RuntimeError("single warmup failed")
            if self.identity == 1 and state.pressure_active:
                assert state.phase == 2
                raise OOM("real single-model allocation failure")
            if count > 1:
                self.static = 1024*runner.MIB  # Large exact scratch retained by the batch model.
            self.engine.workspace = (256 if count == 1 else 2048)*runner.MIB
            return result(count)

        def compute_graph(self, graph, **kwargs):
            assert self.identity == 0 and state.pressure_active and state.phase == 1
            raise OOM("real direct batch allocation failure")

    class Pressure:
        def __init__(self, runtime, **kwargs):
            assert not state.pressure_active
            state.phase += 1
            self.phase, self.events, self.owned = state.phase, [], 0
            if self.phase == 2:
                assert len(models) == 2 and models[1].engine.workspace == 0
                assert calls[-1] == (1, 1, 0)
            phases.append(self)

        def hold_free(self, target):
            state.pressure_active, self.owned = True, runner.MIB
            self.events.append({"target": target})

        def close(self):
            state.pressure_active, self.owned = False, 0

    def observed(model, structures, backend, trace):
        assert model is models[0] and state.pressure_active and state.phase == 1
        return result(len(structures))

    monkeypatch.setattr(turbomace, "load", lambda program, **kwargs: Model(**kwargs))
    monkeypatch.setattr(neighbors, "build_graph", lambda *args: (object(), None, None))
    monkeypatch.setattr(runner, "Pressure", Pressure)
    monkeypatch.setattr(runner, "compute_observed", observed)
    owned = lambda: sum(model.static+model.engine.workspace for model in models)
    hip = SimpleNamespace(HipEngine=Engine, HipEngineF32=object, OutOfMemoryError=OOM,
                          mem_get_info=lambda index: (8*1024*runner.MIB-owned(), 8*1024*runner.MIB),
                          memory_stats=lambda index: {"current_bytes": owned()})
    args = SimpleNamespace(device="hip:2", minimum_free_mib=64, maximum_fraction=.9999)
    mode = {"precision": "fp64", "radial": "exact"}
    atoms = [Atoms("HO"), Atoms("CO"), Atoms("HO"), Atoms("CO")]
    if fail_single_warmup:
        with pytest.raises(RuntimeError, match="single warmup failed"):
            runner.one_mode(args, object(), atoms, hip, 2, object(), mode)
        assert len(phases) == 1
        assert mode["failed_stage"] == "single_model_warmup" and mode["stage"] == "external_cleanup_complete"
    else:
        runner.one_mode(args, object(), atoms, hip, 2, object(), mode)
        assert len(phases) == 2 and mode["stage"] == "passed"
        assert models[0].settings["elements"] == [1, 6, 8]
        assert models[1].settings["elements"] == [1, 8]
        assert mode["single_model_workspace"]["transient_bytes"] == 256*runner.MIB
        assert (1, 1, 2) in calls and (0, 1, 2) not in calls
        assert calls[-2:] == [(1, 1, 0), (0, 4, 0)]
        assert mode["single_oom"]["runtime_error_subclass"]
        assert mode["single_model_radial"] == {"radial": "exact", "notices": [], "spline_error": 0.}
    assert all(phase.owned == 0 for phase in phases) and not state.pressure_active


def _complete_run():
    return {"status": "passed", "modes": [
        dict(precision=p, radial=r, status="passed", stage="passed",
             external_owned_after_cleanup=0, external_owned_after_batch_cleanup=0)
        for p in ("fp64", "fp32") for r in ("exact", "spline")]}


def test_pressure_supervisor_requires_clean_exit_even_after_last_mode(tmp_path):
    import signal

    checkpoint = tmp_path / "worker.json"
    saved = _complete_run()
    runner.qualification.write_report(checkpoint, saved)
    report = {}
    assert runner._finish(report, checkpoint, 0, None) == 0
    assert report["status"] == "passed"
    for status in (1, -signal.SIGABRT):
        report = {}
        assert runner._finish(report, checkpoint, status, None) == 1
        assert report["status"] == "failed" and report["worker"]["exit_code"] == status
        if status < 0:
            assert report["worker"]["signal"] == "SIGABRT"


@pytest.mark.parametrize("change", ["missing", "duplicate", "running", "stage", "owned", "batch", "invalid"])
def test_zero_worker_exit_cannot_mask_missing_evidence(tmp_path, change):
    checkpoint = tmp_path / "worker.json"
    saved = _complete_run()
    if change == "missing":
        saved["modes"].pop()
    elif change == "duplicate":
        saved["modes"][0] = saved["modes"][1]
    elif change == "running":
        saved["status"] = "running"
    elif change == "stage":
        saved["modes"][0]["stage"] = "external_cleanup_complete"
    elif change == "owned":
        saved["modes"][0]["external_owned_after_cleanup"] = 1024
    elif change == "batch":
        del saved["modes"][0]["external_owned_after_batch_cleanup"]
    else:
        saved["modes"] = [False]
    runner.qualification.write_report(checkpoint, saved)
    report = {}
    assert runner._finish(report, checkpoint, 0, None) == 1 and report["status"] == "failed"


@pytest.mark.parametrize("content", [None, "{", "[]"])
def test_worker_death_without_a_readable_checkpoint(tmp_path, content):
    import signal

    checkpoint = tmp_path / "worker.json"
    if content is not None:
        checkpoint.write_text(content)
    report = {"status": "running", "device": "hip:1"}
    assert runner._finish(report, checkpoint, -signal.SIGTERM, None) == 1
    assert report["status"] == "failed" and report["device"] == "hip:1"
    assert report["worker"]["signal"] == "SIGTERM" and report["worker"]["checkpoint_error"]


@pytest.mark.parametrize("reason,expected", [(None, 1), ("timeout", 1), ("interrupted", 130)])
def test_worker_abort_records_last_success_and_active_stage(tmp_path, reason, expected):
    import signal

    checkpoint = tmp_path / "worker.json"
    saved = _complete_run()
    saved["status"] = "running"
    saved["modes"] = saved["modes"][:2]
    saved["modes"][1].update(status="running", stage="single_system_oom")
    runner.qualification.write_report(checkpoint, saved)
    report = {}
    assert runner._finish(report, checkpoint, -signal.SIGABRT, reason) == expected
    assert report["worker"]["signal"] == "SIGABRT"
    assert report["error"] == (reason or "SIGABRT")
    assert report["modes"][0]["status"] == "passed"
    failed = report["modes"][1]
    assert failed["status"] == "failed" and failed["failed_stage"] == "single_system_oom"
    assert "single_oom" not in failed


@pytest.mark.parametrize("interrupt,stuck", [(False, False), (False, True), (True, False)])
def test_pressure_supervisor_stops_and_reaps_the_worker(interrupt, stuck):
    calls = []

    class Process:
        exitcode = None

        def join(self, timeout=None):
            calls.append(("join", timeout))
            if len(calls) == 1 and interrupt:
                raise KeyboardInterrupt
            if timeout is None or (timeout == 5 and not stuck):
                self.exitcode = 1

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")

    process = Process()
    assert runner._wait(process, 10) == ("interrupted" if interrupt else "timeout")
    assert process.exitcode == 1
    assert calls == [("join", 10), "terminate", ("join", 5)] + (["kill", ("join", None)] if stuck else [])


def test_pressure_cli_spawns_worker_and_keeps_preflight_failure(tmp_path):
    import json
    import subprocess
    import sys

    # Reject a CPU request before importing ROCm or allocating anything.
    output = tmp_path / "bad-device"
    cmd = [sys.executable, str(SPEC.origin), "--device", "cpu", "--output", str(output)]
    failed = subprocess.run([*cmd, "--timeout-seconds", "0"], capture_output=True, text=True, timeout=30)
    assert failed.returncode == 2 and "positive" in failed.stderr and not output.exists()
    failed = subprocess.run([*cmd, "--timeout-seconds", "20"], capture_output=True, text=True, timeout=30)
    assert failed.returncode == 1, failed.stderr
    report = json.loads((output / "qualification.json").read_text())
    assert report["status"] == "failed" and report["worker"]["exit_code"] == 1
    assert "requires device hip" in report["error"] and report["finished"]
    assert report["timeout_seconds"] == 20
    assert json.loads((output / "worker.json").read_text())["error"] == report["error"]
