"""Fallbacks and missed accuracy targets produce notices once per distinct message."""

import dataclasses
import re
import warnings

import numpy as np
import pytest

from support.helpers import make_model, mace_oracle, sample_structures
from support.model_cases import engine_on_oracle_graph
from support.process_helpers import python_env, run_python
from turbomace import TurboMACEWarning, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def case():
    model = make_model()
    return export_model(model), mace_oracle(model, sample_structures())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_spline_budget_fallback_warns_once_and_stays_correct(case, precision):
    prog, o = case
    tm = load(prog, precision=precision)
    tm.engine.set_options(True, 1e-7, 1)  # a one-byte spline budget: the tables cannot fit
    assert tm.notices == []  # nothing is prepared before the first call
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    assert tm.notices and "set_options" in tm.notices[0]
    assert "on the CPU" in tm.notices[0] and "KB per edge" in tm.notices[0]  # cost and memory of the fallback
    with warnings.catch_warnings():  # the same notice is not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact", precision=precision), o)
    tol = 1e-9 if precision == "fp64" else 2e-4
    assert np.abs(res["forces"] - exact["forces"]).max() < tol * max(1.0, np.abs(exact["forces"]).max())


def test_packed_spline_table_refusal_warns_once(case):
    """fp64 CPU (#294): a spline_tol below the float floor of the packed table's C and D planes rebuilds the table in
    double (slower) with a notice; the default tolerance keeps the packed table silently (test_normal_run_is_silent)."""
    prog, o = case
    tm = load(prog, precision="fp64", spline_tol=1e-12)
    with pytest.warns(TurboMACEWarning, match="packed fp64 table.*float64 coefficients") as rec:
        engine_on_oracle_graph(tm, o, version=1)
    msgs = [str(r.message) for r in rec if "packed fp64 table" in str(r.message)]
    assert msgs and len(set(msgs)) == len(msgs)  # once per radial function whose table is refused
    assert sum("packed fp64 table" in n for n in tm.notices) == len(msgs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)


def test_normal_run_is_silent(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


def _with_subnormal_weights(prog, value, n=5):
    """A copy of ``prog`` whose first linear weight holds ``value`` in ``n`` entries of its first row."""
    op = next(o for o in prog.ops if o.op == "linear")
    name = op.params["w0"]
    w = np.array(prog.tensors[name], dtype=np.float64, copy=True)
    w.reshape(w.shape[0], -1)[0, :n] = value
    tensors = dict(prog.tensors)
    tensors[name] = w
    return dataclasses.replace(prog, tensors=tensors)


def _same_bits(a, b):
    for k in ("energy", "forces", "dE_dstrain"):
        assert np.array_equal(a[k], b[k]), k


# fp64 subnormal (a float cast makes it zero) and fp32 subnormal (a normal double)
@pytest.mark.parametrize("precision,value,other", [("fp64", 3e-310, "fp32"), ("fp32", 3e-40, "fp64")])
def test_subnormal_weights_notice_and_flush(case, monkeypatch, precision, value, other):
    prog, o = case
    sub = _with_subnormal_weights(prog, value)
    zero = _with_subnormal_weights(prog, 0.0)
    # default: the subnormal values are set to zero when the ops are built, silently
    monkeypatch.delenv("TM_FLUSH_SUBNORMAL", raising=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="subnormal model parameters", category=TurboMACEWarning)
        tm = load(sub, precision=precision)
        flushed = engine_on_oracle_graph(tm, o)
        assert not any(n.startswith("subnormal model parameters") for n in tm.notices), tm.notices
        _same_bits(flushed, engine_on_oracle_graph(load(zero, precision=precision), o))  # exactly those values zeroed
        default = engine_on_oracle_graph(load(prog, precision=precision), o)
    # TM_FLUSH_SUBNORMAL=0: the values are kept as stored and one notice gives their count and names the switch
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "0")
    tm = load(sub, precision=precision)
    with pytest.warns(TurboMACEWarning, match="TM_FLUSH_SUBNORMAL=0") as rec:
        engine_on_oracle_graph(tm, o, version=1)
    mine = [str(w.message) for w in rec if "subnormal model parameters" in str(w.message)]
    assert len(mine) == 1, [str(w.message) for w in rec]
    notes = [n for n in tm.notices if n.startswith("subnormal model parameters")]
    assert len(notes) == 1 and notes[0].startswith("subnormal model parameters: 5 weight values"), tm.notices
    assert precision in notes[0]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="subnormal model parameters", category=TurboMACEWarning)
        engine_on_oracle_graph(load(sub, precision=other), o)  # normal (fp32 above) or zero after the cast: silent
        kept = engine_on_oracle_graph(load(prog, precision=precision), o)
    _same_bits(default, kept)  # a model without subnormal weights is unchanged by the switch


def test_exact_radial_is_a_choice_not_a_fallback(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, radial="exact")
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.cuda
def test_cuda_normal_run_is_silent(case):
    """An achievable accuracy target and specialised kernels need no notice."""
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    prog, o = case
    for precision in ("fp64", "fp32"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            # Float coefficient rounding can exceed the default 1e-7 target;
            # that accuracy notice is independent of kernel fallback behaviour.
            tm = load(prog, device="cuda", precision=precision,
                      spline_tol=1e-6 if precision == "fp32" else 1e-7)
            engine_on_oracle_graph(tm, o)
            assert tm.spline_error <= tm.spline_tol
            assert tm.notices == []


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_spline_budget_fallback_warns_once_and_stays_correct(case, precision):
    """Over the budget CUDA falls back to the exact radial MLP on the GPU (#23) with the CPU's notice."""
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    prog, o = case
    tm = load(prog, device="cuda", precision=precision, spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1 and "set_options" in tm.notices[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact", precision=precision), o)
    tol = 1e-9 if precision == "fp64" else 2e-4
    assert np.abs(res["forces"] - exact["forces"]).max() < tol * max(1.0, np.abs(exact["forces"]).max())


# ---------------------------------------------------------------- Metal
def _metal_available():
    import turbomace._core as core

    return core.has_metal and bool(core.metal_devices())


metal_only = pytest.mark.skipif(not _metal_available(), reason="needs a Metal device")


@pytest.mark.metal
@metal_only
def test_metal_normal_run_is_silent(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.spline_error <= tm.spline_tol
        assert tm.notices == []


@pytest.mark.metal
@metal_only
def test_metal_symcon_fallback_warns_once_and_stays_correct():
    """A symmetric contraction beyond the specialised-kernel limits (16 components, correlation 4: 968
    stored monomials > 160) runs on the generic Metal kernels, says so once, and agrees with the CPU engine."""
    model = make_model(hidden="8x0e+8x1o", max_ell=3, correlation=4)
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
    assert tm.notices == []  # nothing is prepared before the first call
    with pytest.warns(TurboMACEWarning, match="too large for the model-specialised Metal kernels") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    assert tm.notices and "generic Metal kernels" in tm.notices[0]
    with warnings.catch_warnings():  # not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    ref = engine_on_oracle_graph(load(prog, precision="fp32"), o)
    for key, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(ref[key]).max())
        assert np.abs(res[key] - ref[key]).max() < tol * scale, key


@pytest.mark.metal
@metal_only
def test_metal_tm_jit_off_is_a_choice_not_a_fallback(case, monkeypatch):
    prog, o = case
    monkeypatch.setenv("TM_JIT", "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_polar_phase_tables_over_budget_warn_and_match(monkeypatch, precision):
    """Polar models on the CPU: k-space phase tables over TM_LR_MB are recomputed in every pass, with a notice."""
    from support.polar_cases import oracle_skip, structures, with_inputs

    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    from turbomace._testing import make_polar_model

    prog = export_model(make_polar_model())
    ats = with_inputs(structures())
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        ref = load(prog, radial="exact", precision=precision).compute(ats)
    monkeypatch.setenv("TM_LR_MB", "0")
    tm = load(prog, radial="exact", precision=precision)
    with pytest.warns(TurboMACEWarning, match="phase tables exceed TM_LR_MB") as rec:
        res = tm.compute(ats)
    assert len(rec) == 1
    for k in ("energy", "forces", "stress"):
        assert np.allclose(res[k], ref[k], rtol=1e-12 if precision == "fp64" else 1e-6, atol=1e-12), k


_CUDA_HOST_SYNC_CAPTURE = r"""
import os
import sys
import warnings
from dataclasses import replace

import numpy as np
from support.helpers import make_model, sample_structures
from turbomace import TurboMACEWarning, load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

precision, graph_mode = sys.argv[1:]
program = export_model(make_model())
reference = load(program, device="cuda", precision=precision)
reference.engine.conv_ghbuf = 0
reference.engine.host_offload = 0
candidate = load(program, device="cuda", precision=precision)
candidate.engine.tile_rows = 8
candidate.engine.keep_tiles = 0
candidate.engine.tile_geometry = 1
candidate.engine.host_offload = 0

graph, _, _ = build_graph(sample_structures(), candidate.r_max + 1.0, candidate.species_of)
graph.version = next_graph_version()
positions, shifts = graph.positions.copy(), graph.shifts.copy()
distances = np.linalg.norm(positions[graph.receiver] - positions[graph.sender] + shifts, axis=1)
assert np.any((0.97 * distances < candidate.r_max) != (1.03 * distances < candidate.r_max))
tol = 1e-11 if precision == "fp64" else 2e-5

# Start with GHBUF on so its specialised kernels are available when the setting changes later.
# The subblock-only case is independent of lazy sender lists; host offload with TM_DEBUG
# also reads device statistics on the host and must execute directly.
cases = [
    ("safe-before", 0, 1, None, 0, True),
    ("lazy-ghoff", 1, 0, None, 0, True),
    ("lazy-ghon", 1, 1, None, 0, True),
    ("subblocks", 0, 1, "3", 0, True),
    ("lazy-subblocks", 1, 1, "3", 0, True),
    ("offload-debug", 0, 0, None, 1, True),
    ("safe-after", 0, 1, None, 0, True),
    ("energy-only", 1, 1, None, 0, False),
]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", TurboMACEWarning)
    for label, lazy, ghbuf, sub, offload, gradients in cases:
        print("CAPTURE_CASE_BEGIN " + label, file=sys.stderr, flush=True)
        candidate.engine.lazy_tile_lists = lazy
        candidate.engine.conv_ghbuf = ghbuf
        candidate.engine.host_offload = offload
        if sub is None:
            os.environ.pop("TM_CONV_GHBUF_SUB", None)
        else:
            os.environ["TM_CONV_GHBUF_SUB"] = sub
        first = None
        for call, scale in enumerate((0.97, 1.03, 0.97)):
            graph.positions[:] = positions * scale
            graph.shifts[:] = shifts * scale
            # Changing the reference's version every call prevents its graph from capturing.
            direct_graph = replace(graph, version=next_graph_version())
            expected = reference.compute_graph(direct_graph, forces=gradients, virial=gradients, node_energy=True)
            actual = candidate.compute_graph(graph, forces=gradients, virial=gradients, node_energy=True)
            for key in expected:
                error = np.abs(actual[key] - expected[key]).max()
                assert error <= tol * max(1.0, float(np.abs(expected[key]).max())), (
                    label, call, precision, key, error)
            if first is None:
                first = actual
            elif call == 2:
                for key in actual:
                    assert np.array_equal(actual[key], first[key]), (label, precision, key)
            report = candidate.engine.memory_report()
            assert candidate.engine.tile_lists_lazy == bool(lazy and gradients), label
            assert candidate.engine.host_offload_active == bool(offload), label
            if sub:
                assert report["conv_gh_sub"] > 0, label
            if gradients and ghbuf:
                assert report["conv_gh_edge"] > 0, label
        print("CAPTURE_CASE_END " + label, file=sys.stderr, flush=True)

    notices = [str(w.message) for w in caught if "CUDA graph replay" in str(w.message)]
    assert len(notices) == (0 if graph_mode == "0" else 1), notices
    if notices:
        assert "host synchronization" in notices[0], notices
    recorded = [notice for notice in candidate.notices if "CUDA graph replay" in notice]
    assert recorded == notices, (recorded, notices)
"""


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda_device")
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("graph_mode", ["auto", "1", "0"])
def test_cuda_graph_capture_respects_host_synchronization(precision, graph_mode):
    """Moving geometry on one graph stays correct; unsupported schedules warn once and safe ones still capture."""
    env = python_env({"TM_DEBUG": "1", "TM_JIT": "1", "TM_TILE_HOST": "0", "TM_GRAPH_MAX": "1280"},
                     remove=("TM_GRAPH", "TM_PROFILE", "TM_CONV_GHBUF", "TM_CONV_GHBUF_SUB",
                             "TM_PLAN", "TM_CONV_FUSE", "TM_CONV_SPLIT", "TM_TILE_KEEP"))
    if graph_mode != "auto":
        env["TM_GRAPH"] = graph_mode
    result = run_python(_CUDA_HOST_SYNC_CAPTURE, precision, graph_mode, env=env, options=("-W", "ignore"))
    safe = {"safe-before", "safe-after", "energy-only"}
    sections = re.findall(r"CAPTURE_CASE_BEGIN ([\w-]+)\n(.*?)CAPTURE_CASE_END \1", result.stderr, re.S)
    assert len(sections) == 8, result.stderr
    for label, log in sections:
        captured = "cuda graph: instantiated" in log or "cuda graph: updated in place" in log
        assert captured == (graph_mode != "0" and label in safe), (graph_mode, precision, label, log)
