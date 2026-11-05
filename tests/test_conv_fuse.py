"""Fused conv sender pass (#23, residual kernels).

With a symmetric neighbour list (every edge s->n has the reverse edge n->s with the negated vector) and radial
weights that do not depend on the edge direction, the conv receiver pass also forms dE/dH through the reverse
edges and the separate sender pass is skipped (TM_CONV_FUSE=0 disables it). It changes only the summation
order: results must agree with the reference switch to rounding, and an asymmetric graph (one edge removed) must fall back to the separate sender pass.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from model_cases import VARIANTS

SCRIPT = r'''
import sys
import numpy as np
from helpers import make_model, sample_structures
from model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

device, precision, drop = sys.argv[2], sys.argv[3], int(sys.argv[4])
out = {}
for name in NAMES:
    kw = dict(VARIANTS[name])
    model = make_model(**kw)
    tm = load(export_model(model), device=device, precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    if drop:  # remove one edge: the list is no longer symmetric
        keep = np.ones(len(g.sender), bool)
        keep[len(keep) // 3] = False
        g.sender, g.receiver, g.shifts = g.sender[keep], g.receiver[keep], g.shifts[keep]
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, names, device, precision, env_extra, drop=False):
    root = Path(__file__).resolve().parents[1]
    script = SCRIPT.replace("NAMES", repr(names))
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{device}_{precision}_{tag}_{int(drop)}.npz"
    env = dict(os.environ, PYTHONPATH=str(root / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.update(env_extra)
    run = subprocess.run([sys.executable, "-c", script, str(path), device, precision, str(int(drop))], cwd=root,
                         env=env, capture_output=True, text=True, timeout=1800)
    assert run.returncode == 0, run.stdout + run.stderr
    return dict(np.load(path))


def _close(a, b, precision):
    assert a.keys() == b.keys()
    rtol = 1e-11 if precision == "fp64" else 2e-5
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


NAMES = ["residual", "plain_first", "agnostic", "three_layers", "agnesi_zbl", "density"]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_fused_sender_matches(tmp_path, precision):
    ref = _run(tmp_path, NAMES, "cpu", precision, {"TM_CONV_FUSE": "0"})
    _close(_run(tmp_path, NAMES, "cpu", precision, {}), ref, precision)


def test_cpu_asymmetric_graph_falls_back(tmp_path):
    ref = _run(tmp_path, ["residual"], "cpu", "fp64", {"TM_CONV_FUSE": "0"}, drop=True)
    got = _run(tmp_path, ["residual"], "cpu", "fp64", {}, drop=True)
    for k in ref:  # the separate sender pass ran: bit identical
        assert np.array_equal(got[k], ref[k]), k


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fused_sender_matches(tmp_path, precision):
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    ref = _run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "0"})
    # opt-in on CUDA (TM_CONV_FUSE=1)
    _close(_run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "1"}), ref, precision)
    # graph replay of the fused kernels (the symmetry check runs before capture)
    _close(_run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "1", "TM_GRAPH": "1"}), ref, precision)
    # three channels per thread
    _close(_run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "1", "TM_RECV_CPT": "3", "TM_SEND_CPT": "3"}),
           ref, precision)


@pytest.mark.cuda
def test_cuda_asymmetric_graph_falls_back(tmp_path):
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    ref = _run(tmp_path, ["residual"], "cuda", "fp64", {"TM_CONV_FUSE": "0"}, drop=True)
    got = _run(tmp_path, ["residual"], "cuda", "fp64", {"TM_CONV_FUSE": "1"}, drop=True)
    for k in ref:  # the fused kernel skipped its extra work and the sender kernel ran: bit identical
        assert np.array_equal(got[k], ref[k]), k


SKIN_SCRIPT = r'''
import sys
import numpy as np
from helpers import make_model, sample_structures
from model_cases import VARIANTS
from turbomace import load, Graph
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in NAMES:
    tm = load(export_model(make_model(**VARIANTS[name])), device="cpu", precision=sys.argv[2])
    at = sample_structures()[0]
    for skin in (0.0, 1.5):
        g, _, _ = build_graph([at], tm.r_max + skin, tm.species_of)
        r = np.linalg.norm(g.positions[g.receiver] - g.positions[g.sender] + g.shifts, axis=1)
        idx = np.lexsort((r < tm.r_max, g.receiver))  # per receiver: skin edges (r >= r_max) first
        G = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[idx],
                  receiver=g.receiver[idx], shifts=g.shifts[idx], n_systems=g.n_systems)
        res = tm.compute_graph(G, forces=True, virial=True)
        for k in ("energy", "forces", "dE_dstrain"):
            out[f"{name}/skin{skin}/{k}"] = res[k]
np.savez(sys.argv[1], **out)
'''


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_fused_sender_skin_pair_dependent(tmp_path, precision):
    """Review of #23: a pair-dependent radial (NonLinear block, ordered element-pair inputs) must never take the
    fused pass. With skin edges (r >= r_max) checked first, a sampled weight comparison saw zero weights in both
    directions and passed wrongly (forces off by up to 13 eV/A). Also checks fusion with a skin list on a
    direction-symmetric radial."""
    root = Path(__file__).resolve().parents[1]
    names = ["nonlinear", "residual"]
    res = {}
    for tag, extra in (("ref", {"TM_CONV_FUSE": "0"}), ("def", {})):
        path = tmp_path / f"skin_{precision}_{tag}.npz"
        env = dict(os.environ, PYTHONPATH=str(root / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""))
        env.pop("TM_CONV_FUSE", None)
        env.update(extra)
        run = subprocess.run([sys.executable, "-c", SKIN_SCRIPT.replace("NAMES", repr(names)), str(path), precision],
                             cwd=root, env=env, capture_output=True, text=True, timeout=1800)
        assert run.returncode == 0, run.stdout + run.stderr
        res[tag] = dict(np.load(path))
    _close(res["def"], res["ref"], precision)
    tol = 1e-9 if precision == "fp64" else 2e-4
    for name in names:  # skin edges contribute nothing
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = res["def"][f"{name}/skin1.5/{k}"], res["def"][f"{name}/skin0.0/{k}"]
            assert np.abs(a - b).max() <= tol * max(1.0, float(np.abs(b).max())), (name, k)
