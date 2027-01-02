"""Angular channels behind weights that are zero in fp32 (MACE-MP-0's second layer) are left out on the CPU too, in
fp32 and fp64: with weights of 1e-97 in place of a model's own, every output keeps its bits."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from support.helpers import sample_structures
from support.model_cases import cubic_radial_pair, rescaled_contraction_export, rescaled_radial_export, variant_export
from support.process_helpers import ROOT, python_env, run_python
from turbomace import load
from turbomace import _zero_projection as zp
from turbomace.neighbors import build_graph


def _angular_weights(program):
    """The nonscalar weights of the linear map before the last contraction."""
    last = max(i for i, op in enumerate(program.ops) if op.op == "symcon")
    linear = next(op for op in program.ops[:last] if op.output == program.ops[last].inputs[0])
    return [linear.params[f"w{j}"] for j, (_, out) in enumerate(linear.attrs["paths"]) if out]


def _dead(program, size=1e-97):
    tensors = dict(program.tensors)
    for key in _angular_weights(program):
        tensors[key] = np.asarray(tensors[key], np.float64) * size
    return replace(program, tensors=tensors)


SAME_BITS = r"""
import os, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from test_cpu_zero_projection import NAMES, _dead
from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import load
from turbomace.neighbors import build_graph

out = {}
for name in NAMES:
    program = _dead(variant_export(name))
    for precision in ("fp32", "fp64"):
        for on in ("0", "1"):
            os.environ["TM_ZERO_PROJECTION"] = on
            tm = load(program, precision=precision)
            assert tm.program is program
            g, *_ = build_graph(sample_structures(), tm.r_max, tm.species_of)
            got = dict(tm.compute_graph(g, node_energy=True))
            got["energy only"] = tm.compute_graph(g, forces=False, virial=False)["energy"]
            report = tm.engine.memory_report()
            got["memory"] = [report["node_values"], report["arena_used"]]
            out.update({f"{name}/{precision}/{on}/{key}": value for key, value in got.items()})
np.savez(sys.argv[1], **out)
"""
NAMES = ("residual", "corr4", "corr2_lmax2", "three_layers", "hidden_l2", "scalar_only")


@pytest.mark.parametrize("rows", ["0", "1"])
def test_same_bits(rows, tmp_path):
    """With either way to form the sender term of the convolution's backward pass (TM_CONV_SEND_ROWS). By default a layer
    picks one by the shape of its output, which changes when channels are left out."""
    run_python(SAME_BITS, tmp_path / "out.npz", Path(__file__).parent, cwd=ROOT, env=python_env({"TM_CONV_SEND_ROWS": rows}))
    with np.load(tmp_path / "out.npz") as out:
        for key in out.files:
            case, on, output = key.rsplit("/", 2)
            if on == "1":
                continue
            value, pruned = out[key], out[f"{case}/1/{output}"]
            if output == "memory":
                assert pruned[0] < value[0] and pruned[1] <= value[1], key
            else:
                np.testing.assert_array_equal(pruned, value, err_msg=key)


@pytest.mark.parametrize("powers,flush", [
    ({"h0": 163, "up0": -163, "sc0": -163}, "1"),  # both maps undo a change in the embedding
    ({"up1": 163, "msg1": -163}, "0"),  # pruning alone, without flushing any other channels
    ({"h0": 82, "sc0": -82, "up0": 81, "msg0": -163}, "1"),  # split the scale across two maps
    ({"e0": -163, "e1": -163, "E": 163}, "1"),  # the energy scale can also undo a small map
])
def test_fp64_rescaled_weights(powers, flush, monkeypatch):
    """A weight that rounds to zero in float32 can undo the scale of its input in float64."""
    p = variant_export("residual")
    tensors = p.tensors.copy()
    for op in p.ops:
        if op.output in powers:
            for key, name in op.params.items():
                if key == "table" or key.startswith("w"):
                    tensors[name] = np.ldexp(p.tensors[name].astype(np.float64), powers[op.output])
    ops = [replace(op, attrs={**op.attrs, "scale": op.attrs["scale"] * 2.0**powers[op.output]})
           if op.op == "energy" and op.output in powers else op for op in p.ops]
    q = replace(p, tensors=tensors, ops=ops)
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", flush)
    monkeypatch.setenv("TM_ZERO_PROJECTION", "0")
    original = load(p, precision="fp64")
    graph, *_ = build_graph(sample_structures(), original.r_max, original.species_of)
    reference = original.compute_graph(graph, node_energy=True)
    for enabled in (False, True):
        if enabled:
            monkeypatch.delenv("TM_ZERO_PROJECTION")
        got = load(q, precision="fp64").compute_graph(graph, node_energy=True)
        for key, value in reference.items():
            assert np.isfinite(value).all()
            assert value.tobytes() == got[key].tobytes(), (key, enabled)


def test_live_weights_stay():
    """Nothing is left out when one angular weight does not round to zero in fp32."""
    p = _dead(variant_export("residual"))
    assert zp.prune_zero_projection(p, double=True) is not p
    w = p.tensors[_angular_weights(p)[-1]]
    w[0, 0] = 2.0**-150
    assert zp.prune_zero_projection(p, double=True) is not p
    w[0, 0] = np.nextafter(2.0**-150, 1)
    assert zp.prune_zero_projection(p, double=True) is p
    p = variant_export("residual")
    assert zp.prune_zero_projection(p) is p


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("flush", ["0", "1"])
def test_fp64_radial_scales(monkeypatch, split, flush):
    _check_fp64_scaling(monkeypatch, variant_export("residual"), rescaled_radial_export(split), flush)


@pytest.mark.parametrize("name,power", [("corr2_lmax2", 83), ("residual", 55), ("corr4", 42)])
def test_fp64_contraction_scales(monkeypatch, name, power):
    """A power below 97 can undo a tiny weight when a monomial repeats the input."""
    _check_fp64_scaling(monkeypatch, variant_export(name), rescaled_contraction_export(name, power), "1")


@pytest.mark.parametrize("case", ["group", "edge", "src", "tgt", "b0", "lng0", "lnb0"])
def test_fp64_radial_group_before_contractions(monkeypatch, case):
    """Successive scales in each radial network multiply before the contraction."""
    _check_fp64_scaling(monkeypatch, *cubic_radial_pair(case), "1")


def _check_fp64_scaling(monkeypatch, p, q, flush):
    monkeypatch.setenv("TM_ZERO_PROJECTION", "0")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", flush)
    original = load(p, precision="fp64", radial="exact")
    g, *_ = build_graph(sample_structures(), original.r_max, original.species_of)
    ref = original.compute_graph(g, node_energy=True)
    for enabled in ("0", "1"):
        monkeypatch.setenv("TM_ZERO_PROJECTION", enabled)
        got = load(q, precision="fp64", radial="exact").compute_graph(g, node_energy=True)
        for key in ref:
            assert np.isfinite(ref[key]).all()
            assert ref[key].tobytes() == got[key].tobytes(), (key, enabled)


def test_two_factors_in_fp64():
    """In fp64 a term with a single factor from the channels that are left out would be 1e-97, not 1e-194."""
    p = _dead(variant_export("residual"))
    symcon = [op for op in p.ops if op.op == "symcon"][-1]
    mono, idx = (p.tensors[symcon.params[key]].copy() for key in ("mono0", "uidx0"))
    row = next(r for r in idx[:, 1] if (mono[r] > 0).sum() == 2)
    mono[row, np.flatnonzero(mono[row] > 0)[1]] = 0
    q = replace(p, tensors={**p.tensors, symcon.params["mono0"]: mono})
    assert zp.prune_zero_projection(q) is not q
    assert zp.prune_zero_projection(q, double=True) is q


@pytest.mark.parametrize("name", ["residual", "density", "three_layers"])
def test_tiny_weights(name, monkeypatch):
    """Weights that weight decay left behind in some channels count as zero on an fp64 engine, with the same bits."""
    p = variant_export(name)
    assert zp.flush_tiny_weights(p) is p
    tensors, tiny = dict(p.tensors), 0
    for op in p.ops:
        if op.op in ("linear", "symcon") and "w1" in op.params:
            for key in (k for k in op.params if k[0] == "w"):
                w = np.array(tensors[op.params[key]], np.float64)
                w[..., 1::2] *= 1e-105
                tensors[op.params[key]], tiny = w, tiny + w[..., 1::2].size
    p = replace(p, tensors=tensors)
    q = zp.flush_tiny_weights(p)
    assert tiny and sum((q.tensors[k] != v).sum() for k, v in p.tensors.items() if v.dtype.kind == "f") == tiny
    assert all((np.abs(v[v != 0]) > 2.0**-150).all() for k, v in q.tensors.items() if v is not p.tensors[k])
    out = []
    for on in ("0", "1"):
        monkeypatch.setenv("TM_ZERO_PROJECTION", on)
        tm = load(p, precision="fp64")
        g, *_ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        out.append(tm.compute_graph(g, node_energy=True))
    for key, value in out[0].items():
        np.testing.assert_array_equal(out[1][key], value, err_msg=key)
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "0")  # keeps all weights as stored
    assert zp.flush_tiny_weights(p) is p
