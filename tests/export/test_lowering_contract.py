"""Frozen pre-consolidation IR plus the public Python lowering and fusion contracts.

lowering_golden.json was recorded from the original independent Python implementation before replacing it.
These expectations do not compare two entry points that now share the same native builder.
"""

import builtins
import copy
import gc
import json
from pathlib import Path
import weakref

import numpy as np
import pytest

from support.lowering_cases import FUSION_CASES, Recorder, all_ops_program, fusion_case, snapshot
from turbomace import _core, _isa
from turbomace.lowering import fuse_nl_gate, lower


GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "data" / "lowering_golden.json").read_text())


@pytest.mark.parametrize("fuse", [False, True])
def test_lowering_matches_frozen_ir(fuse):
    recorder, ids = lower(all_ops_program(), engine_cls=Recorder, fuse=fuse)
    assert snapshot(recorder, ids) == GOLDEN[str(fuse).lower()]
    gc.collect()  # recorder arrays retain their native owner after lower()'s local capsule is gone
    assert snapshot(recorder, ids) == GOLDEN[str(fuse).lower()]
    assert all(value.flags.c_contiguous for op in recorder.ops for values in op[3:] for value in values.values())


@pytest.mark.parametrize("case", FUSION_CASES)
@pytest.mark.parametrize("readonly", [False, True])
def test_fusion_matches_frozen_cases_without_mutating_input(case, readonly):
    calls, ids = fusion_case(case)
    if readonly:
        for call in calls:
            for params in call[3:]:
                for array in params.values():
                    array.setflags(write=False)
    original = Recorder(0, 0, 0, 0)
    original.ops = copy.deepcopy(calls)
    before = snapshot(original, ids)
    result = Recorder(0, 0, 0, 0)
    result.ops, result_ids = fuse_nl_gate(calls, ids)
    assert snapshot(result, result_ids) == GOLDEN["fusion_" + case]
    original.ops = calls
    assert snapshot(original, ids) == before
    if readonly:
        assert all(not array.flags.writeable for call in calls for params in call[3:] for array in params.values())


def test_explicit_fusion_overrides_environment_and_metal_fuses_by_default(monkeypatch):
    program = all_ops_program()
    monkeypatch.setenv("TM_NL_FUSE", " 0 ")
    off, _ = lower(program, engine_cls=Recorder)
    explicit, _ = lower(program, engine_cls=Recorder, fuse=True)
    assert "gate" in [call[0] for call in off.ops]
    assert "nl_gate" in [call[0] for call in explicit.ops]
    monkeypatch.delenv("TM_NL_FUSE")

    class MetalRecorder(Recorder):
        pass

    monkeypatch.setattr(_core, "MetalEngine", MetalRecorder, raising=False)
    metal, _ = lower(program, engine_cls=MetalRecorder)  # the Metal engine has nl_gate too
    unfused, _ = lower(program, engine_cls=MetalRecorder, fuse=False)
    assert "nl_gate" in [call[0] for call in metal.ops]
    assert "gate" in [call[0] for call in unfused.ops]


def test_arbitrary_callable_engine_protocol_and_options():
    instances = []

    def factory(*head):
        instance = Recorder(*head)
        instances.append(instance)
        return instance

    engine, ids = lower(all_ops_program(), engine_cls=factory, spline=False, spline_tol=2e-6,
                        spline_mem_budget=1234, fuse=False)
    assert instances == [engine]
    assert engine.options == (False, 2e-6, 1234)
    assert snapshot(engine, ids) == GOLDEN["false"]


@pytest.mark.parametrize("malformation,exception,message", [
    ("op", ValueError, "cannot lower op"), ("attr", KeyError, "irreps_out"),
    ("tensor", KeyError, "0_table"), ("activation", KeyError, "unknown_activation"),
])
def test_lowering_retains_public_argument_errors(malformation, exception, message):
    program = all_ops_program()
    if malformation == "op":
        program.ops[-1].op = "unknown_op"
    elif malformation == "attr":
        del program.ops[0].attrs["irreps_out"]
    elif malformation == "tensor":
        del program.tensors["0_table"]
    else:
        next(op for op in program.ops if op.op == "act").attrs["fn"] = "unknown_activation"
    with pytest.raises(exception, match=message):
        lower(program, engine_cls=Recorder)


def test_lowering_needs_no_torch_safetensors_or_file_io(monkeypatch):
    program = all_ops_program()
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "safetensors"}
        return original_import(name, *args, **kwargs)

    def no_open(*args, **kwargs):
        raise AssertionError("lowering must not use files")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(builtins, "open", no_open)
    lower(program, engine_cls=Recorder)


@pytest.mark.parametrize("module", [_core, _isa.cpu], ids=["baseline", "selected_isa"])
@pytest.mark.parametrize("precision", ["Engine", "EngineF32"])
def test_lower_builds_cpu_engine_across_binding_domains(module, precision):
    program = _minimal_program()
    engine, ids = lower(program, engine_cls=getattr(module, precision), spline=False)
    assert isinstance(engine, getattr(module, precision))
    assert list(ids) == ["Y", "r", "E", "x", "energy"]


def test_scalar_attributes_match_contiguous_numpy_convention():
    program = all_ops_program()
    program.ops[3].attrs["basis"]["w"] = 1.0
    recorder, _ = lower(program, engine_cls=Recorder, fuse=False)
    value = recorder.ops[3][4]["basis_w"]
    assert value.shape == (1,) and value.dtype == np.float64 and value[0] == 1.0


def test_unused_params_and_tensors_are_not_normalized():
    program = all_ops_program()

    class Unused:
        def __array__(self, *args, **kwargs):
            raise AssertionError("an unused tensor must not be converted")

    program.tensors["unused"] = Unused()
    program.ops[0].params.update(extra="unused", absent="missing")
    recorder, ids = lower(program, engine_cls=Recorder, fuse=False)
    assert snapshot(recorder, ids) == GOLDEN["false"]
    program.ops[0].op = "unknown_op"
    program.ops[0].params["table"] = "also_missing"
    with pytest.raises(ValueError, match="cannot lower op unknown_op"):
        lower(program, engine_cls=Recorder)


def test_shared_unsigned_tensor_is_cast_for_each_role_without_wrapping_real_weights():
    program = all_ops_program()
    unsigned = np.array([[2**63, 2**64 - 1]], dtype=np.uint64)
    program.tensors["shared"] = unsigned
    program.ops[0].params["table"] = "shared"
    conv = next(op for op in program.ops if op.op == "conv")
    conv.params["cg_idx0"] = "shared"
    recorder, _ = lower(program, engine_cls=Recorder, fuse=False)
    table = recorder.ops[0][4]["table"]
    indices = next(op for op in recorder.ops if op[0] == "conv")[3]["cg_idx0"]
    np.testing.assert_array_equal(table, [[float(2**63), float(2**64 - 1)]])
    np.testing.assert_array_equal(indices, [[-2**63, -1]])
    np.testing.assert_array_equal(unsigned, [[2**63, 2**64 - 1]])


def test_tensor_integer_precision_is_not_lost_through_float_normalization():
    program = all_ops_program()
    conv = next(op for op in program.ops if op.op == "conv")
    exact = np.array([[2**53 + 1, 2**53 + 3, 0]], dtype=np.int64)
    program.tensors[conv.params["cg_idx0"]] = exact
    recorder, _ = lower(program, engine_cls=Recorder, fuse=False)
    indices = next(op for op in recorder.ops if op[0] == "conv")[3]["cg_idx0"]
    np.testing.assert_array_equal(indices, exact)


def _minimal_program():
    from turbomace.program import Program

    program = Program(dict(atomic_numbers=[1], sh_lmax=0, r_max=2.0), [], {"e0": np.array([0.0])})
    program.add_op("embed", [], "x", dict(irreps_out=[[1, 0, 1]]), dict(table="e0"))
    program.add_op("energy", ["x"], "energy", dict(scale=1.0, shift=0.0), dict(e0="e0"))
    return program


def test_metadata_and_weight_arrays_survive_public_engine_construction():
    program = _minimal_program()
    description = json.dumps(dict(meta=program.meta, ops=[op.to_json() for op in program.ops]))
    capsule, head, _ = _core._lower_program(description, program.tensors, False)
    calls = _core._lowered_calls(capsule)
    table = calls[0][4]["table"]
    irreps = calls[0][3]["irreps_out"]
    for module in (_core, _isa.cpu):
        engine = module.Engine(*head)
        for call in calls:
            engine.add_op(*call)
    del call, calls, capsule, program
    gc.collect()
    np.testing.assert_array_equal(table, [0.0])
    np.testing.assert_array_equal(irreps, [1, 0, 1])


@pytest.mark.parametrize("engine_cls", [_core.Engine, _isa.cpu.Engine, Recorder],
                         ids=["baseline", "selected_isa", "recorder"])
def test_engine_owns_weights_and_recorder_retains_arrays_after_source_deletion(engine_cls):
    program = _minimal_program()
    source = np.array([7.0])
    program.tensors["e0"] = source
    source_ref = weakref.ref(source)
    engine, _ = lower(program, engine_cls=engine_cls)
    del source, program
    gc.collect()
    if engine_cls is Recorder:
        assert engine.ops[0][4]["table"] is source_ref()
        np.testing.assert_array_equal(source_ref(), [7.0])
    else:
        assert source_ref() is None  # native add_op copied the data without retaining source arrays
    del engine
    gc.collect()
    assert source_ref() is None


@pytest.mark.parametrize("writable", [False, True])
def test_recorder_preserves_normalized_array_identity_alias_shape_and_writeability(writable):
    program = _minimal_program()
    source = np.array([7.0])
    source.setflags(write=writable)
    table = source.reshape(1, 1)
    program.tensors.update(table=table, e0=source)
    program.ops[0].params["table"] = "table"
    recorder, _ = lower(program, engine_cls=Recorder)
    assert recorder.ops[0][4]["table"] is table
    assert recorder.ops[1][4]["e0"] is source
    assert table.shape == (1, 1) and source.shape == (1,)
    assert table.flags.writeable == source.flags.writeable == writable


@pytest.mark.parametrize("module", [_core, _isa.cpu], ids=["baseline", "selected_isa"])
@pytest.mark.parametrize("precision", ["Engine", "EngineF32"])
def test_native_engine_retains_readonly_parameter_contract(module, precision):
    program = _minimal_program()
    source = np.array([7.0])
    source.setflags(write=False)
    program.tensors["e0"] = source
    # The original native add_op requires writable ndarray inputs; recorders accept readonly arrays.
    with pytest.raises(TypeError, match="add_op"):
        lower(program, engine_cls=getattr(module, precision), spline=False)
    program.tensors["e0"] = source.copy()
    engine, _ = lower(program, engine_cls=getattr(module, precision), spline=False)
    energy = np.zeros(1)
    zero = np.zeros(1, dtype=np.int32)
    edges = np.empty(0, dtype=np.int32)
    engine.compute(np.zeros((1, 3)), zero, zero, edges, edges, np.empty((0, 3)), 1, -1,
                   False, False, energy, None, None, None)
    np.testing.assert_array_equal(energy, [14.0])  # embedding plus the same element's energy offset
    np.testing.assert_array_equal(source, [7.0])
    assert not source.flags.writeable


def test_normalized_borrowed_weights_survive_source_program_deletion():
    program = all_ops_program()
    description = json.dumps(dict(meta=program.meta, ops=[op.to_json() for op in program.ops]))
    capsule, head, ids = _core._lower_program(description, program.tensors, False)
    del program
    gc.collect()
    recorder = Recorder(*head)
    recorder.ops = _core._lowered_calls(capsule)
    del capsule
    gc.collect()
    assert snapshot(recorder, ids) == GOLDEN["false"]


def test_empty_tensor_shape_survives_normalization():
    program = _minimal_program()
    program.tensors["e0"] = np.empty((0, 2), dtype=np.float32)
    recorder, _ = lower(program, engine_cls=Recorder)
    for op, name in zip(recorder.ops, ("table", "e0")):
        array = op[4][name]
        assert array.shape == (0, 2) and array.dtype == np.float64


def test_referenced_tensor_conversion_error_is_a_python_exception():
    program = _minimal_program()
    program.tensors["e0"] = ["not a number"]
    with pytest.raises(ValueError, match="could not convert"):
        lower(program, engine_cls=Recorder)


def test_native_engine_subclass_keeps_add_op_override():
    class TracingEngine(_isa.cpu.Engine):
        def __init__(self, *args):
            super().__init__(*args)
            self.calls = []

        def add_op(self, kind, *args):
            self.calls.append(kind)
            super().add_op(kind, *args)

    engine, _ = lower(_minimal_program(), engine_cls=TracingEngine)
    assert engine.calls == ["embed", "energy"]


def test_tensor_callback_runtime_error_keeps_its_identity_and_cause():
    cause = ValueError("underlying conversion")
    failure = RuntimeError("custom tensor conversion failed")

    class FailingTensor:
        def __array__(self, *args, **kwargs):
            raise failure from cause

    program = _minimal_program()
    program.tensors["e0"] = FailingTensor()
    with pytest.raises(RuntimeError) as exc:
        lower(program, engine_cls=Recorder)
    assert exc.value is failure and exc.value.__cause__ is cause


def test_unicode_and_nul_names_round_trip_without_truncation():
    program = _minimal_program()
    tensor_name, value_name = "tensôr\0tail🌎", "feat\0one"
    program.tensors[tensor_name] = program.tensors.pop("e0")
    program.ops[0].params["table"] = tensor_name
    program.ops[1].params["e0"] = tensor_name
    program.ops[0].output = value_name
    program.ops[1].inputs = [value_name]
    recorder, ids = lower(program, engine_cls=Recorder)
    assert list(ids) == ["Y", "r", "E", value_name, "energy"]
    assert ids[value_name] == 3 and recorder.ops[1][1] == [3]
    np.testing.assert_array_equal(recorder.ops[0][4]["table"], [0.0])


class _NoFrameEngine:
    """Like the HIP engine: no edge-harmonics frame support, and one op kind rejected by name."""

    reject = None

    def __init__(self, *head):
        pass

    def set_options(self, *options):
        pass

    def add_op(self, kind, inputs, output, ints, reals):
        if kind == self.reject:
            raise ValueError(f"op {kind!r} is not supported by this backend")


def test_unsupported_frame_reports_a_rejected_op_first():
    recorder, _ = lower(all_ops_program(), engine_cls=Recorder)
    kind = recorder.ops[-1][0]
    program = all_ops_program()
    program.meta["sh_frame"] = "yzx"
    rejects = type("RejectsOne", (_NoFrameEngine,), {"reject": kind})
    with pytest.raises(ValueError, match=f"op {kind!r} is not supported"):
        lower(program, engine_cls=rejects)
    with pytest.raises(ValueError, match="edge harmonics frame 'yzx' is not supported by this engine"):
        lower(program, engine_cls=_NoFrameEngine)
