"""Host regression for the checkpoint pressure phase lifecycle (no GPU)."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json

import pytest


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("automatic_failure", [False, True])
@pytest.mark.parametrize("invalid_window", [False, True])
def test_pressure_phases_refresh_cap_and_keep_comparison_allocation(monkeypatch, tmp_path, automatic_failure, invalid_window):
    helper = module_from(Path(__file__).with_name("qualify_checkpoint.py"), "checkpoint_qualification")
    batching = helper.load_helpers(Path("/mnt/d/TurboMACE/wt/amd-engine-plan/scripts/hip"))
    mib = batching.MIB

    class OOM(RuntimeError):
        pass

    class Runtime:
        free_bytes = 896 * mib
        total = 1024 * mib
        allocations = {}
        sequence = 0

        def memory(self):
            return self.free_bytes, self.total

        def malloc(self, count):
            self.sequence += 1
            self.allocations[self.sequence] = count
            self.free_bytes -= count
            return self.sequence

        def free(self, pointer):
            self.free_bytes += self.allocations.pop(pointer)

    runtime = Runtime()
    phases, observations = [], []

    class Pressure(batching.Pressure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed = False
            if phases:
                assert phases[-1].closed and phases[-1].owned == 0
            phases.append(self)

        def close(self):
            super().close()
            self.closed = True

    class Engine:
        checkpointing = False
        _auto_checkpoint = 0
        automatic_setters = 0
        cached_choice = None
        checkpoint_active = False

        @property
        def auto_checkpoint(self):
            return self._auto_checkpoint

        @auto_checkpoint.setter
        def auto_checkpoint(self, value):
            self.automatic_setters += 1
            self._auto_checkpoint = value
            self.cached_choice = None

        def release_workspace(self):
            self.cached_choice = None

    class Model:
        engine = Engine()
        precision = "fp64"
        r_max = 5.0
        species_of = None

        def compute_graph(self, graph, node_energy):
            persisted = json.loads(journal_path.read_text())
            assert persisted["modes"][0]["in_progress"]["stage"] == expected_stage[0]
            assert persisted["modes"][0]["in_progress"]["memory"]["free_bytes"] == runtime.free_bytes
            held = sum(runtime.allocations.values())
            observations.append((len(phases), held, self.engine.checkpointing, self.engine.auto_checkpoint,
                                 self.engine.automatic_setters, id(self)))
            if held and not self.engine.checkpointing and self.engine.auto_checkpoint == 0:
                # abort_compute drops a persistent 64 MiB table; the second
                # phase needs a larger external-allocation cap than the first.
                runtime.free_bytes += 64 * mib
                raise OOM("real engine stand-in drops prepared tables")
            if held and self.engine.auto_checkpoint == -1 and automatic_failure:
                raise RuntimeError("automatic replay failed")
            if self.engine.auto_checkpoint == -1 and self.engine.cached_choice is None:
                self.engine.cached_choice = bool(held)
            self.engine.checkpoint_active = self.engine.checkpointing or (
                self.engine.cached_choice if self.engine.auto_checkpoint == -1 else bool(held))
            if held and self.engine.checkpointing:
                assert 64*mib <= runtime.free_bytes < 192*mib
                raise OOM("forced checkpoint workspace unavailable")
            return {"energy": 1.0}

    model = Model()
    graph = SimpleNamespace(version=None)
    import turbomace
    import turbomace.neighbors
    monkeypatch.setattr(turbomace, "load", lambda *a, **k: model)
    monkeypatch.setattr(turbomace.neighbors, "build_graph", lambda *a: (graph, None, None))

    def measure(model, graph, hip, index, checkpoint, auto, baseline, helpers, *journal_args):
        need = 192 * mib if checkpoint or auto == 1 else 384 * mib
        return {"energy": 1.0}, {
            "checkpoint_active": checkpoint or auto == 1,
            "engine_memory": {"node_arena_used": need, "node_values": need},
            "timing": {"median_seconds": 1.0}, "releasable_owned_bytes": need,
        }

    monkeypatch.setattr(helper, "measure", measure)
    output_checks = []

    def outputs(reference, actual, precision, exact):
        assert exact and reference == actual == {"energy": 1.0}
        output_checks.append((len(phases), sum(runtime.allocations.values()), id(model)))
        return {"passed": True}

    helpers = SimpleNamespace(
        MIB=mib, Pressure=Pressure, outputs=outputs,
        snapshot=lambda *a: {"free_bytes": runtime.free_bytes},
        qualification=SimpleNamespace(record_radial_status=lambda *a: None),
    )
    args = SimpleNamespace(device="hip:2", minimum_free_mib=64, verified_prefix_bytes=0,
                           verified_off_prefix_bytes=0, verified_recovery_peak_bytes=192*mib)
    mode = {"precision": "fp64", "radial": "spline"}
    journal_path = tmp_path / "checkpoint.json"
    expected_stage = [None]
    journal = helper.Journal(journal_path, {"status": "running", "modes": [mode]},
                             SimpleNamespace(), 2, helpers)
    original_record = journal.record

    def record(mode, stage, pressure=None):
        expected_stage[0] = stage
        original_record(mode, stage, pressure)

    journal.record = record
    if invalid_window:
        args.verified_recovery_peak_bytes = 384*mib
        with pytest.raises(AssertionError, match="no safe same-allocation"):
            helper.qualify_mode(args, None, [], SimpleNamespace(OutOfMemoryError=OOM), 2, runtime, helpers, mode, journal)
        assert not phases and not runtime.allocations and not observations
        return
    if automatic_failure:
        with pytest.raises(RuntimeError, match="automatic replay failed"):
            helper.qualify_mode(args, None, [], SimpleNamespace(OutOfMemoryError=OOM), 2, runtime, helpers, mode, journal)
        assert len(phases) == 1
    else:
        helper.qualify_mode(args, None, [], SimpleNamespace(OutOfMemoryError=OOM), 2, runtime, helpers, mode, journal)
        assert len(phases) == 2
        assert phases[1].limit == phases[0].limit + 64 * mib
        assert mode["checkpoint_pressure_events"][0]["after_free_bytes"] < 192*mib
        window = mode["forced_oom_window"]
        assert window["target_free_bytes"] + window["target_tolerance_bytes"] < window["arena_bytes"]
        assert mode["automatic_external_owned_after_cleanup"] == mode["external_owned_after_cleanup"] == 0
        # The pressured -> roomy automatic choice must change on this same
        # object before entering forced-checkpoint mode, without another setter.
        roomy = [entry for entry in observations if entry[0] == 1 and entry[1] == 0 and entry[3] == -1]
        pressured = [entry for entry in observations if entry[1] and entry[3] == -1]
        assert len(roomy) == 1 and roomy[0][4:] == pressured[-1][4:]
        assert (1, 0, id(model)) in output_checks
        assert mode["automatic_recovery"] == {"passed": True}
    # Both automatic comparisons retain exactly the external allocation which
    # caused the off path to fail; no phase teardown/reallocation may intervene.
    off = observations[0]
    automatic = [entry for entry in observations if entry[1] and entry[3] == -1]
    assert automatic and all(entry[:2] == off[:2] for entry in automatic)
    assert all(phase.closed and phase.owned == 0 for phase in phases)
    assert not runtime.allocations
    stages = [entry["stage"] for entry in mode["journal"]]
    assert "off-pressure/compute" in stages and "automatic-pressure/compute" in stages
    persisted = json.loads(journal_path.read_text())
    if automatic_failure:
        assert persisted["modes"][0]["in_progress"]["stage"] == "automatic-pressure/compute"
        assert persisted["modes"][0]["in_progress"]["external_owned_bytes"] > 0
    else:
        assert persisted["modes"][0]["in_progress"]["stage"] == "complete"
