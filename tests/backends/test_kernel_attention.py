"""Attention blocks (RealAgnosticAttResidualInteractionBlock, #23 att): the first layer's radial MLP exported as an
element-pair radial (TM_ATT_PAIR=0 keeps the per-edge edge_mlp op) and the lean edge MLP (TM_ATT_MLP=0 keeps the
original path). Parity of the default export with mace-torch is tests/qualification/test_q1_parity.py."""

from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

ATT = ["att", "att_mixed"]


def _export(name, pair, monkeypatch):
    monkeypatch.setenv("TM_ATT_PAIR", "1" if pair else "0")
    return export_model(make_model(**VARIANTS[name]))


def test_att_first_layer_is_pair_radial(monkeypatch):
    """The first attention layer reads only the species embedding: its weights become columns of the shared
    radial op with element-pair inputs, the second keeps edge_mlp; the exact engine matches the edge_mlp export."""
    prog = _export("att", True, monkeypatch)
    prog_old = _export("att", False, monkeypatch)
    kinds = [op.op for op in prog.ops]
    kinds_old = [op.op for op in prog_old.ops]
    assert kinds.count("edge_mlp") == 1 and kinds_old.count("edge_mlp") == 2
    assert "radial" in kinds and "radial" not in kinds_old
    a, b = load(prog, radial="exact"), load(prog_old, radial="exact")
    g, _, _ = build_graph(sample_structures(), a.r_max, a.species_of)
    a, b = a.compute_graph(g), b.compute_graph(g)
    for k in ("energy", "forces", "dE_dstrain"):
        assert np.abs(a[k] - b[k]).max() < 1e-10 * max(1.0, np.abs(b[k]).max()), k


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
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
out = {{}}
for name in {names!r}:
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device={device!r}, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        r = tm.compute_graph(g)
        for k in ("energy", "forces", "dE_dstrain"):
            out[f"{{name}}/{{precision}}/{{k}}"] = r[k]
np.savez({out!r}, **out)
"""
_RUNS = {}


def _run(tmp_path, device, env_extra):
    """Both attention variants in both precisions, one fresh process per setting (shared by the tests below)."""
    key = (device, tuple(sorted(env_extra.items())))
    if key not in _RUNS:
        tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
        out = tmp_path / f"{device}_{tag}.npz"
        env = python_env(dict(env_extra, TM_ATT_PAIR="0"),  # both edge_mlp layers, so both paths run twice
                         remove=("TM_PROFILE", "TM_ATT_MLP", "TM_ATT_OVW"))
        tests = str(Path(__file__).resolve().parents[1])
        run_python(_SCRIPT.format(tests=tests, names=ATT, device=device, out=str(out)), env=env)
        _RUNS[key] = dict(np.load(out))
    return _RUNS[key]


def _lean_matches_original(tmp_path, name, device, precision):
    a = _run(tmp_path, device, {})
    b = _run(tmp_path, device, {"TM_ATT_MLP": "0"})
    # apply_cutoff=True: the same operations in the same order; mixed: the cutoff scales the last hidden layer
    # instead of the output (rounding level)
    rel = (1e-12 if name == "att" else 1e-10) if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "dE_dstrain"):
        key = f"{name}/{precision}/{k}"
        assert np.abs(a[key] - b[key]).max() <= rel * max(1.0, np.abs(b[key]).max()), (k, np.abs(a[key] - b[key]).max())


def _same_bits(a, b, precision):
    for k in ("energy", "forces", "dE_dstrain"):
        key = f"att_mixed/{precision}/{k}"
        assert np.array_equal(a[key], b[key]), k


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
    a = _run(tmp_path, "cuda", {"TM_JIT": jit, "TM_GRAPH": "0"})
    b = _run(tmp_path, "cuda", {"TM_ATT_OVW": "0", "TM_JIT": jit, "TM_GRAPH": "0"})
    _same_bits(a, b, precision)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cpu(tmp_path, precision):
    """CPU: the Att conv's receiver pass stores dE/dR into an unzeroed gradient (TM_ATT_OVW=0: zero and add),
    bit-identical."""
    _same_bits(_run(tmp_path, "cpu", {}), _run(tmp_path, "cpu", {"TM_ATT_OVW": "0"}), precision)
