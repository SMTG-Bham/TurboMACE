"""Fallbacks and missed accuracy targets produce notices once per distinct message."""

import dataclasses
import json
import re
import warnings

import numpy as np
import pytest

from support.helpers import make_model, mace_oracle, sample_structures
from support.model_cases import engine_on_oracle_graph
from support.process_helpers import python_env, run_python
from support.devices import requires_metal, skip_unless_cuda
from turbomace import TurboMACEWarning, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def case():
    model = make_model()
    return export_model(model), mace_oracle(model, sample_structures())


def test_spline_budget_fallback_warns_once_and_stays_correct(case):
    prog, o = case
    tm = load(prog)
    tm.engine.set_options(True, 1e-7, 1)  # a one-byte spline budget: the tables cannot fit
    assert tm.notices == []  # nothing is prepared before the first call
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    assert tm.notices and "set_options" in tm.notices[0]
    assert "on the CPU" in tm.notices[0] and "KB per edge" in tm.notices[0]  # cost and memory of the fallback
    assert tm.spline_error == 0
    with warnings.catch_warnings():  # the same notice is not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact"), o)
    assert np.abs(res["forces"] - exact["forces"]).max() < 1e-9 * max(1.0, np.abs(exact["forces"]).max())


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_radial_memory_tracks_preparation_and_fallback(case, precision):
    prog, oracle = case
    model = load(prog, precision=precision)
    engine = model.engine
    assert engine.memory_report()["spline_tables"] == 0
    assert not any(k.startswith("radial ") for k in engine.memory_report())

    engine_on_oracle_graph(model, oracle, version=1)
    report = engine.memory_report()
    rows = {k: v for k, v in report.items() if k.startswith("radial ")}
    assert rows and all(k.endswith(" bspline") and v > 0 for k, v in rows.items())
    # the first convolution may have a table of its own, which processes do not share
    assert report["spline_tables"] == sum(rows.values()) >= sum(engine._table_bytes()) > 0
    engine.release_workspace()
    assert engine.memory_report()["spline_tables"] == sum(rows.values())

    engine.set_options(True, model.spline_tol, 1)
    with pytest.warns(TurboMACEWarning, match="exact radial MLP"):
        engine_on_oracle_graph(model, oracle, version=2)
    fallback = engine.memory_report()
    assert fallback["spline_tables"] == 0
    left = {k.split()[1]: (k.split()[2], v) for k, v in fallback.items() if k.startswith("radial ")}
    assert left and left.keys() <= {k.split()[1] for k in rows} and set(left.values()) == {("exact", 0)}


def test_first_layer_without_room_for_its_table(case):
    """A budget that the weights' table fits into, but not the larger one of the network's hidden layer: the first
    convolution reads the weights as the others do, without a message, and takes the other way when there is room."""
    prog, o = case
    tm = load(prog)
    engine = tm.engine

    def run(budget, version):
        engine.set_options(True, tm.spline_tol, budget)
        out = engine_on_oracle_graph(tm, o, version=version)
        return out, [v for k, v in engine.memory_report().items() if k.startswith("radial ")]

    first, tables = run(1 << 30, 1)
    if len(tables) == 1:
        pytest.skip("this processor's build has one table")
    weights = sum(engine._table_bytes())
    assert max(tables) > weights
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        small, left = run((weights + max(tables)) // 2, 2)
        again, both = run(1 << 30, 3)
    assert left == [weights] and both == tables and tm.notices == []
    assert np.abs(small["forces"] - first["forces"]).max() < 1e-7
    for key in ("energy", "forces"):
        assert np.array_equal(again[key], first[key])


def test_packed_spline_table_refusal_warns_once(case, monkeypatch):
    """Cubic tables, fp64 CPU: a spline_tol below the float floor of the packed table's C and D planes rebuilds the table in
    double (slower) with a notice; the default tolerance keeps the packed table silently (test_normal_run_is_silent)."""
    prog, o = case
    monkeypatch.setenv("TM_BSPLINE", "0")
    tm = load(prog, precision="fp64", spline_tol=1e-12)
    with pytest.warns(TurboMACEWarning, match="packed fp64 table.*float64 coefficients") as rec:
        engine_on_oracle_graph(tm, o, version=1)
    msgs = [str(r.message) for r in rec if "packed fp64 table" in str(r.message)]
    assert msgs and len(set(msgs)) == len(msgs)  # once per radial function whose table is refused
    assert sum("packed fp64 table" in n for n in tm.notices) == len(msgs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_normal_run_is_silent(case, precision):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, precision=precision)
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


def _check_subnormal_flush(case, monkeypatch, precision, value, other, device="cpu"):
    prog, o = case
    sub = _with_subnormal_weights(prog, value)
    zero = _with_subnormal_weights(prog, 0.0)
    kw = dict(device=device, precision=precision)
    if device != "cpu":
        kw["spline_tol"] = 1e-6 if precision == "fp32" else 1e-7
    # default: the subnormal values are set to zero when the ops are built, silently
    monkeypatch.delenv("TM_FLUSH_SUBNORMAL", raising=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="subnormal model parameters", category=TurboMACEWarning)
        tm = load(sub, **kw)
        flushed = engine_on_oracle_graph(tm, o)
        assert not any(n.startswith("subnormal model parameters") for n in tm.notices), tm.notices
        _same_bits(flushed, engine_on_oracle_graph(load(zero, **kw), o))  # exactly those values zeroed
        default = engine_on_oracle_graph(load(prog, **kw), o)
    # TM_FLUSH_SUBNORMAL=0: the values are kept as stored and one notice gives their count and names the switch
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "0")
    tm = load(sub, **kw)
    with pytest.warns(TurboMACEWarning, match="TM_FLUSH_SUBNORMAL=0") as rec:
        engine_on_oracle_graph(tm, o, version=1)
    mine = [str(w.message) for w in rec if "subnormal model parameters" in str(w.message)]
    assert len(mine) == 1, [str(w.message) for w in rec]
    notes = [n for n in tm.notices if n.startswith("subnormal model parameters")]
    assert len(notes) == 1 and notes[0].startswith("subnormal model parameters: 5 weight values"), tm.notices
    assert precision in notes[0]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="subnormal model parameters", category=TurboMACEWarning)
        if other is not None:  # normal (fp32 above) or zero after the cast: silent
            engine_on_oracle_graph(load(sub, **dict(kw, precision=other)), o)
        kept = engine_on_oracle_graph(load(prog, **kw), o)
    _same_bits(default, kept)  # a model without subnormal weights is unchanged by the switch


# fp64 subnormal (a float cast makes it zero) and fp32 subnormal (a normal double)
@pytest.mark.parametrize("precision,value,other", [("fp64", 3e-310, "fp32"), ("fp32", 3e-40, "fp64")])
def test_subnormal_weights_notice_and_flush(case, monkeypatch, precision, value, other):
    _check_subnormal_flush(case, monkeypatch, precision, value, other)


@pytest.mark.cuda
@pytest.mark.parametrize("precision,value,other", [("fp64", 3e-310, "fp32"), ("fp32", 3e-40, "fp64")])
def test_cuda_subnormal_weights_notice_and_flush(case, monkeypatch, precision, value, other):
    """The CUDA engine (and the HIP engine generated from it) sets subnormal weights to zero as the CPU does."""
    skip_unless_cuda()
    _check_subnormal_flush(case, monkeypatch, precision, value, other, device="cuda")


@pytest.mark.metal
@requires_metal
def test_metal_subnormal_weights_notice_and_flush(case, monkeypatch):
    """The Metal engine (fp32 only) sets fp32-subnormal weights to zero as the CPU does."""
    _check_subnormal_flush(case, monkeypatch, "fp32", 3e-40, None, device="metal")


def test_export_sets_float64_subnormal_values_to_zero(monkeypatch):
    """The exporter writes no float64-subnormal values (weight tensors and float attributes), so new `.tmace`
    files carry none for any backend; TM_FLUSH_SUBNORMAL=0 keeps them. A subnormal E0 stands in for a weight."""
    import torch

    from turbomace.export.mace_export import _flush_subnormal
    from turbomace.program import Op, Program

    tiny = np.finfo(np.float64).tiny

    def count(prog):
        return sum(int(np.count_nonzero((v != 0) & (np.abs(v) < tiny)))
                   for v in prog.tensors.values() if v.dtype == np.float64)

    model = make_model().double()
    with torch.no_grad():
        model.atomic_energies_fn.atomic_energies.view(-1)[0] = 3e-310
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "0")
    assert count(export_model(model)) == 1
    monkeypatch.delenv("TM_FLUSH_SUBNORMAL", raising=False)
    assert count(export_model(model)) == 0
    prog = Program({}, [Op("act", ["x"], "y", {"a": [1.0, 3e-310, {"b": -5e-324, "c": 2}], "d": 1e-300})],
                   {"t": np.array([1e-310, 2.0]), "i": np.array([1, 2], dtype=np.int64)})
    assert _flush_subnormal(prog) == 3
    assert prog.ops[0].attrs == {"a": [1.0, 0.0, {"b": 0.0, "c": 2}], "d": 1e-300}
    assert prog.tensors["t"].tolist() == [0.0, 2.0] and prog.tensors["i"].tolist() == [1, 2]


def test_exact_radial_is_a_choice_not_a_fallback(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, radial="exact")
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("hidden", ["12x0e+12x1o", "24x0e+24x1o+24x2e"])
def test_cpu_conv_any_channel_count_is_not_a_fallback(hidden, precision):
    """The CPU convolution has no slower path for particular channel counts, so none records a notice.
    Every count runs the same receiver, forward and sender kernels; 128, 64 and 32 channels differ only by a
    compile-time count that was worth 0.1-2.7% of a call at 96-192 channels (`TM_CONV_CC` in
    docs/reference/configuration.md). 12 channels leave a scalar tail in fp32, 24 an odd number of vectors."""
    model = make_model(hidden=hidden, max_ell=2, correlation=2)
    prog, o = export_model(model), mace_oracle(model, sample_structures())
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        # float coefficient rounding can exceed the default 1e-7 spline target: that accuracy notice is another matter
        tm = load(prog, precision=precision, spline_tol=1e-6 if precision == "fp32" else 1e-7)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.cuda
def test_cuda_normal_run_is_silent(case):
    """An achievable accuracy target and specialised kernels need no notice."""

    skip_unless_cuda()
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
def test_cuda_spline_budget_fallback_warns_once_and_stays_correct(case):
    """Over the budget CUDA falls back to the exact radial MLP on the GPU with the CPU's notice."""

    skip_unless_cuda()
    prog, o = case
    tm = load(prog, device="cuda", spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1 and "set_options" in tm.notices[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact"), o)
    assert np.abs(res["forces"] - exact["forces"]).max() < 1e-9 * max(1.0, np.abs(exact["forces"]).max())


# ---------------------------------------------------------------- Metal
@pytest.mark.metal
@requires_metal
def test_metal_normal_run_is_silent(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.spline_error <= tm.spline_tol
        assert tm.notices == []


@pytest.mark.metal
@requires_metal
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
@requires_metal
def test_metal_tm_jit_off_is_a_choice_not_a_fallback(case, monkeypatch):
    prog, o = case
    monkeypatch.setenv("TM_JIT", "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


def test_polar_phase_tables_over_budget_warn_and_match(monkeypatch):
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
        ref = load(prog, radial="exact").compute(ats)
    monkeypatch.setenv("TM_LR_MB", "0")
    tm = load(prog, radial="exact")
    with pytest.warns(TurboMACEWarning, match="phase tables exceed TM_LR_MB") as rec:
        res = tm.compute(ats)
    assert len(rec) == 1
    for k in ("energy", "forces", "stress"):
        assert np.allclose(res[k], ref[k], rtol=1e-12, atol=1e-12), k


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
@pytest.mark.parametrize("graph_mode", ["auto", "0"])
def test_cuda_graph_capture_respects_host_synchronization(graph_mode):
    """Moving geometry on one graph stays correct; unsupported schedules warn once and safe ones still capture."""
    env = python_env({"TM_DEBUG": "1", "TM_JIT": "1", "TM_TILE_HOST": "0", "TM_GRAPH_MAX": "1280"},
                     remove=("TM_GRAPH", "TM_PROFILE", "TM_CONV_GHBUF", "TM_CONV_GHBUF_SUB",
                             "TM_PLAN", "TM_CONV_FUSE", "TM_CONV_SPLIT", "TM_TILE_KEEP"))
    if graph_mode != "auto":
        env["TM_GRAPH"] = graph_mode
    result = run_python(_CUDA_HOST_SYNC_CAPTURE, "fp32", graph_mode, env=env, options=("-W", "ignore"))
    safe = {"safe-before", "safe-after", "energy-only"}
    sections = re.findall(r"CAPTURE_CASE_BEGIN ([\w-]+)\n(.*?)CAPTURE_CASE_END \1", result.stderr, re.S)
    assert len(sections) == 8, result.stderr
    for label, log in sections:
        captured = "cuda graph: instantiated" in log or "cuda graph: updated in place" in log
        assert captured == (graph_mode != "0" and label in safe), (graph_mode, label, log)


_UNKNOWN_BLAS = r"""
import json, sys, warnings
import numpy as np
from support.helpers import make_model, mace_oracle, sample_structures
from support.model_cases import engine_on_oracle_graph
from turbomace import TurboMACEWarning, _isa, load
from turbomace.export.mace_export import export_model

model = make_model()
prog, o = export_model(model), mace_oracle(model, sample_structures())
out = {"blas": _isa.cpu.blas_info()}
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter("always", TurboMACEWarning)
    tm = load(prog, radial="exact", precision=sys.argv[1])
    res = engine_on_oracle_graph(tm, o)
    engine_on_oracle_graph(tm, o, version=2)
out["warnings"] = [str(w.message) for w in rec if issubclass(w.category, TurboMACEWarning)]
out["forces"] = np.asarray(res["forces"]).tolist()
print("@@" + json.dumps(out))
"""


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_unrecognised_blas_warns_once_and_stays_correct(tmp_path, precision):
    """A BLAS whose threads TurboMACE cannot control: one notice, the same results. The engine's GEMMs are
    sent through a preloaded shim library (tests/native/blas_shim.c) that forwards them to the linked BLAS."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    if not sys.platform.startswith("linux"):
        pytest.skip("LD_PRELOAD shim: Linux only")
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("a C compiler is required for the BLAS shim")
    from turbomace import _isa

    real = _isa.cpu.blas_info()["path"]
    if not real:
        pytest.skip("no shared BLAS library to forward to")
    shim = tmp_path / "libtm_blas_shim.so"
    src = Path(__file__).resolve().parents[1] / "native" / "blas_shim.c"
    subprocess.run([cc, "-shared", "-fPIC", "-O1", str(src), "-o", str(shim), "-ldl"], check=True, timeout=60)
    env = python_env(remove=("TM_BLAS_SCOPE", "TM_PROFILE"))
    plain = json.loads(run_python(_UNKNOWN_BLAS, precision, env=env).stdout.split("@@", 1)[1])
    shimmed = json.loads(run_python(_UNKNOWN_BLAS, precision, env=dict(env, LD_PRELOAD=str(shim), TM_SHIM_BLAS=real))
                         .stdout.split("@@", 1)[1])
    assert plain["warnings"] == [] and plain["blas"]["name"] != "unknown"
    assert shimmed["blas"]["name"] == "unknown" and shimmed["blas"]["path"] == str(shim), shimmed["blas"]
    assert len(shimmed["warnings"]) == 1 and "not one TurboMACE recognises" in shimmed["warnings"][0]
    assert np.array_equal(np.asarray(shimmed["forces"]), np.asarray(plain["forces"]))


def test_halo_ghost_receiver_turns_overwrite_off_with_a_notice(variant_cases):
    """A ghost row of a CPU domain halo that receives an edge (outside the halo contract) makes the engine zero every
    gradient of that graph instead of overwriting under the halo (TM_HALO_OVW), with a notice; the same graph without
    the extra edge is silent. Byte identity with TM_HALO_OVW=0: tests/backends/cpu/test_cpu_halo.py."""
    import os

    from support.halo_helpers import _cell, _graphs
    from turbomace import _isa
    from turbomace.lowering import lower
    from turbomace.model import TurboMACE

    if os.environ.get("TM_HALO_OVW") == "0" or os.environ.get("TM_SKIP_GHOSTS") == "0":
        pytest.skip("the halo overwrite is off in this environment")
    prog, _ = variant_cases("residual")[0]
    tm = TurboMACE(prog, device="cpu")
    _, dom = _graphs(_cell(), tm.r_max, tm.species_of)
    e = int(np.flatnonzero(dom["sender"] >= dom["n_own"])[0])
    bad = dict(dom, sender=np.append(dom["sender"], dom["receiver"][e]).astype(np.int32),
               receiver=np.append(dom["receiver"], dom["sender"][e]).astype(np.int32),
               shifts=np.zeros((len(dom["sender"]) + 1, 3)))

    def notices(g):
        eng, _ = lower(prog, engine_cls=_isa.cpu.Engine)
        eng.set_halo(g["off"], g["send_rows"], g["off"], g["recv_rows"], 0, lambda r, c, s, d: d.__setitem__(
            slice(None), s))
        N = g["N"]
        eng.compute(g["pos"], g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                    1, True, True, np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N))
        return list(eng.notices)

    assert not any("ghost row" in n for n in notices(dom))
    got = notices(bad)
    assert sum("ghost row of the domain halo receives edges" in n for n in got) == 1, got


@pytest.mark.cuda
def test_multi_head_file_on_a_gpu_takes_its_default_head_and_warns():
    """A multi-head program (the default export of a multihead model) loaded on CUDA without ``head=`` runs its
    default head with a warning; with ``head=`` it does not warn."""
    skip_unless_cuda()
    model = make_model(heads=["a", "b"])
    prog = export_model(model)
    with pytest.warns(TurboMACEWarning, match="default head 'a'"):
        tm = load(prog, device="cuda")
    assert tm.available_heads == ["a"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        assert load(prog, device="cuda", head="b").available_heads == ["b"]
