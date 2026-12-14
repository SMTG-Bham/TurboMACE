"""node_div kernels (density follow-up): the default kernels against the previous ones (TM_NODE_DIV=0).

CPU: one parallel region over nodes doing every irreps block, the dE/drho sum with 8 partial accumulators, and
edge_sum keeps d(column)/dr from its forward for the backward (bit-identical to evaluating it again).
CUDA: the block table as a kernel argument and 16-byte vector loads (float4 / double2), and (the default,
TM_NODE_DIV=2) rho's edge_sum backward fused into the node_div backward when the plan is untiled; fusing
changes no arithmetic, so it is bit-identical to TM_NODE_DIV=1. The forward is the same arithmetic as before;
the backward sums dE/drho in a different order, so forces and stress agree with TM_NODE_DIV=0 to rounding.
Metal: the same three settings as CUDA (float4 loads; fp32 only), and the first call's dispatch list
(TM_TIMING=1) shows which kernels ran.
The switch is read once per process, hence one subprocess per setting.
"""


import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda, skip_unless_metal

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

device = sys.argv[2]
precisions = sys.argv[3].split(",")
out = {}
for name in ("density", "no_apply_cutoff", "nonlinear"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in precisions:
        tm = load(prog, device=device, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}/{precision}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, device, extra=None):
    results, logs = {}, {}
    precisions = "fp32" if device == "metal" else "fp64,fp32"
    for flag in ("2", "0") if device == "cpu" else ("2", "1", "0"):  # the CPU reads only TM_NODE_DIV=0
        path = tmp_path / f"nd{flag}.npz"
        env = python_env({"TM_NODE_DIV": flag, **({"TM_TIMING": "1"} if device == "metal" else {}), **(extra or {})})
        logs[flag] = run_python(SCRIPT, path, device, precisions, cwd=ROOT, env=env, timeout=1800).stderr
        results[flag] = dict(np.load(path))
    if device == "metal":  # the first call (the density model, with forces) lists its dispatches
        line = {f: next(s for s in logs[f].splitlines() if "metal dispatches per call" in s) for f in logs}
        assert "k_node_div_es_v=" in line["2"] and "k_node_div_bwd_v=" in line["2"], line["2"]
        assert "k_edge_sum=" not in line["2"], line["2"]  # every edge_sum of the density model is fused
        assert "k_node_div_v=" in line["1"] and "k_node_div_es_v=" not in line["1"], line["1"]
        assert "k_edge_sum=" in line["1"], line["1"]
        assert " k_node_div=" in line["0"] and not any(f"k_node_div{v}_v=" in line["0"] for v in ("", "_es", "_bwd")), line["0"]
    new, old = results["2"], results["0"]
    assert new.keys() == old.keys() and new
    if "1" in results:
        assert new.keys() == results["1"].keys()
        for key in new:
            assert np.array_equal(new[key], results["1"][key]), key
    for key in new:
        a, b = new[key], old[key]
        if "energy" in key and device in ("cpu", "metal"):
            assert np.array_equal(a, b), key  # the forward is unchanged
        tol = 1e-11 if "/fp64/" in key else 2e-5
        scale = max(1.0, float(np.abs(b).max()))
        assert np.abs(a - b).max() <= tol * scale, key


def test_cpu_node_div_matches_previous_kernels(tmp_path):
    _run(tmp_path, "cpu")


@pytest.mark.metal
def test_metal_node_div_matches_previous_kernels(tmp_path):
    skip_unless_metal()
    _run(tmp_path, "metal")


@pytest.mark.cuda
def test_cuda_node_div_matches_previous_kernels(tmp_path):
    skip_unless_cuda()
    # TM_EDGE_SUM2 (default on) adds two edge_sums' dE/dr terms in one backward, in another order when a fused node_div
    # does one of them itself, so it reorders the dE/dr sum; this test checks that node_div fusion alone is bit-identical
    _run(tmp_path, "cuda", {"TM_EDGE_SUM2": "0"})


@pytest.mark.cuda
def test_cuda_node_div_fused_with_edge_sum2(tmp_path):
    """TM_EDGE_SUM2 on: TM_NODE_DIV=2 (fused) against 1, to rounding (the dE/dr terms in another order)."""
    skip_unless_cuda()
    res = {}
    for flag in ("2", "1"):
        path = tmp_path / f"es2_nd{flag}.npz"
        env = python_env({"TM_NODE_DIV": flag, "TM_EDGE_SUM2": "1"})
        run_python(SCRIPT, path, "cuda", "fp64,fp32", cwd=ROOT, env=env, timeout=1800)
        res[flag] = dict(np.load(path))
    assert res["2"].keys() == res["1"].keys() and res["2"]
    for key, a in res["2"].items():
        b = res["1"][key]
        tol = 1e-13 if "/fp64/" in key else 2e-6
        assert np.abs(a - b).max() <= tol * max(1e-300, float(np.abs(b).max())), key
