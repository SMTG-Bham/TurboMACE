"""node_div kernels (#23 density follow-up): the default kernels against the previous ones (TM_NODE_DIV=0).

CPU: one parallel region over nodes doing every irreps block, the dE/drho sum with 8 partial accumulators, and
edge_sum keeps d(column)/dr from its forward for the backward (bit-identical to evaluating it again).
CUDA: the block table as a kernel argument and 16-byte vector loads (float4 / double2), and (the default,
TM_NODE_DIV=2) rho's edge_sum backward fused into the node_div backward when the plan is untiled; fusing
changes no arithmetic, so it is bit-identical to TM_NODE_DIV=1. The forward is the same arithmetic as before;
the backward sums dE/drho in a different order, so forces and stress agree with TM_NODE_DIV=0 to rounding.
The switch is read once per process, hence one subprocess per setting.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = r'''
import sys
import numpy as np
from helpers import make_model, sample_structures
from model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

device = sys.argv[2]
out = {}
for name in ("density", "no_apply_cutoff", "nonlinear"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device=device, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}/{precision}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, device):
    root = Path(__file__).resolve().parents[1]
    results = {}
    for flag in ("2", "1", "0"):
        path = tmp_path / f"nd{flag}.npz"
        env = dict(os.environ, PYTHONPATH=str(root / "tests") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   TM_NODE_DIV=flag)
        run = subprocess.run([sys.executable, "-c", SCRIPT, str(path), device], cwd=root, env=env,
                             capture_output=True, text=True, timeout=1800)
        assert run.returncode == 0, run.stdout + run.stderr
        results[flag] = dict(np.load(path))
    new, old = results["2"], results["0"]
    assert new.keys() == old.keys() == results["1"].keys() and new
    for key in new:
        assert np.array_equal(new[key], results["1"][key]), key
    for key in new:
        a, b = new[key], old[key]
        if "energy" in key and device == "cpu":
            assert np.array_equal(a, b), key  # the forward is unchanged
        tol = 1e-11 if "/fp64/" in key else 2e-5
        scale = max(1.0, float(np.abs(b).max()))
        assert np.abs(a - b).max() <= tol * scale, key


def test_cpu_node_div_matches_previous_kernels(tmp_path):
    _run(tmp_path, "cpu")


@pytest.mark.cuda
def test_cuda_node_div_matches_previous_kernels(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    _run(tmp_path, "cuda")
