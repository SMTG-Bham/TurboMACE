"""Attention blocks (RealAgnosticAttResidualInteractionBlock, #23 att): the first layer's radial MLP exported as an
element-pair radial (TM_ATT_PAIR=0 keeps the per-edge edge_mlp op) and the lean edge MLP (TM_ATT_MLP=0 keeps the
original path). Parity of the default export with mace-torch is tests/qualification/test_q1_parity.py."""

from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS, check, engine_on_oracle_graph
from turbomace import load
from turbomace.export.mace_export import export_model

ATT = ["att", "att_mixed"]


def _export(name, pair, monkeypatch):
    monkeypatch.setenv("TM_ATT_PAIR", "1" if pair else "0")
    model = make_model(**VARIANTS[name])
    return model, export_model(model)


@pytest.mark.parametrize("name", ATT)
def test_att_first_layer_is_pair_radial(name, monkeypatch):
    """The first attention layer reads only the species embedding: its weights become columns of the shared
    radial op with element-pair inputs, the second keeps edge_mlp; the exact engine matches the edge_mlp export
    and mace-torch."""
    model, prog = _export(name, True, monkeypatch)
    _, prog_old = _export(name, False, monkeypatch)
    kinds = [op.op for op in prog.ops]
    kinds_old = [op.op for op in prog_old.ops]
    assert kinds.count("edge_mlp") == 1 and kinds_old.count("edge_mlp") == 2
    assert "radial" in kinds and "radial" not in kinds_old
    o = mace_oracle(model, sample_structures())
    a = engine_on_oracle_graph(load(prog, radial="exact"), o)
    b = engine_on_oracle_graph(load(prog_old, radial="exact"), o)
    for k in ("energy", "forces", "stress"):
        assert np.abs(a[k] - b[k]).max() < 1e-10 * max(1.0, np.abs(b[k]).max()), k
    check(o, a, 1e-10, 1e-9, 1e-9)


def test_att_pair_needs_bare_embedding(monkeypatch):
    """A first attention layer behind a joint (charge/spin) embedding keeps edge_mlp: its input is not a function
    of the species alone."""
    kw = dict(VARIANTS["att"], embedding=True)
    monkeypatch.setenv("TM_ATT_PAIR", "1")
    prog = export_model(make_model(**kw))
    kinds = [op.op for op in prog.ops]
    assert kinds.count("edge_mlp") == 2


_SCRIPT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS, engine_on_oracle_graph
from turbomace import load
from turbomace.export.mace_export import export_model
model = make_model(**VARIANTS[{name!r}])
o = mace_oracle(model, sample_structures())
tm = load(export_model(model), device={device!r}, precision={precision!r}, spline_tol=1e-10,
          spline_mem_budget=1536 << 20)
r = engine_on_oracle_graph(tm, o)
np.savez({out!r}, energy=r["energy"], forces=r["forces"], stress=r["stress"])
"""


def _run(tmp_path, name, device, precision, lean, extra=None):
    tag = "_".join(f"{k}{v}" for k, v in (extra or {}).items())
    out = tmp_path / f"{name}_{device}_{precision}_{int(lean)}{tag}.npz"
    env = python_env()
    env["TM_ATT_MLP"] = "1" if lean else "0"
    env["TM_ATT_PAIR"] = "0"  # both edge_mlp layers, so both paths run twice
    env.update(extra or {})
    env.pop("TM_PROFILE", None)
    tests = str(Path(__file__).resolve().parents[1])
    src = _SCRIPT.format(tests=tests, name=name, device=device, precision=precision, out=str(out))
    run_python(src, env=env)
    return dict(np.load(out))


def _lean_matches_original(tmp_path, name, device, precision):
    a = _run(tmp_path, name, device, precision, True)
    b = _run(tmp_path, name, device, precision, False)
    # apply_cutoff=True: the same operations in the same order; mixed: the cutoff scales the last hidden layer
    # instead of the output (rounding level)
    rel = (1e-12 if name == "att" else 1e-10) if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert np.abs(a[k] - b[k]).max() <= rel * max(1.0, np.abs(b[k]).max()), (k, np.abs(a[k] - b[k]).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cpu(tmp_path, name, precision):
    _lean_matches_original(tmp_path, name, "cpu", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cuda(tmp_path, name, precision):
    import torch
    import turbomace._core as core
    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    _lean_matches_original(tmp_path, name, "cuda", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("jit", ["1", "0"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cuda(tmp_path, precision, jit):
    """The Att conv's receiver pass writes dE/dR instead of adding into a zeroed buffer (TM_ATT_OVW=0 zeroes and
    adds): bit-identical, on the NVRTC and the generic kernels."""
    import torch
    import turbomace._core as core
    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    a = _run(tmp_path, "att_mixed", "cuda", precision, True, {"TM_ATT_OVW": "1", "TM_JIT": jit, "TM_GRAPH": "0"})
    b = _run(tmp_path, "att_mixed", "cuda", precision, True, {"TM_ATT_OVW": "0", "TM_JIT": jit, "TM_GRAPH": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cpu(tmp_path, precision):
    """CPU: the Att conv's receiver pass stores dE/dR into an unzeroed gradient (TM_ATT_OVW=0: zero and add),
    bit-identical."""
    a = _run(tmp_path, "att_mixed", "cpu", precision, True, {"TM_ATT_OVW": "1"})
    b = _run(tmp_path, "att_mixed", "cpu", precision, True, {"TM_ATT_OVW": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_conv_weights_in_place_cpu(tmp_path, name, precision):
    """CPU: the Att conv reads the edge MLP's weights in place (#291; TM_CONV_INPLACE=0 copies each edge's row and
    zero-fills an unused d/dr row), bit-identical."""
    a = _run(tmp_path, name, "cpu", precision, True, {"TM_CONV_INPLACE": "1"})
    b = _run(tmp_path, name, "cpu", precision, True, {"TM_CONV_INPLACE": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k
