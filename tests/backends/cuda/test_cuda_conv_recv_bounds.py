"""Wide receiver blocks launch (#367 follow-up).

In fp64 the NVRTC conv receiver kernel takes one channel per thread, so a model with 512 channels runs it in blocks
of 512 threads, which leave 128 registers per thread on a 64k-register SM. MACE-POLAR-1-S compiled to 134 and every
fp64 call failed with "NVRTC receiver kernel launch failed" (A100, CUDA 12.6). Blocks over 256 threads are now
compiled with ``__launch_bounds__``; a 512-channel model must evaluate and agree with the CPU engine, with spline
and exact (materialised-weight) radials, in both precisions.
"""

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def wide_program():
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return export_model(make_model(hidden="512x0e", max_ell=3, correlation=2, num_interactions=2))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


@pytest.mark.parametrize("radial", ["spline", "exact"])
@pytest.mark.parametrize("precision,tol", [("fp64", 1e-9), ("fp32", 2e-5)])
def test_512_channel_model_matches_cpu(wide_program, radial, precision, tol):
    cpu = load(wide_program, device="cpu", precision="fp64", radial=radial)
    gpu = load(wide_program, device="cuda", precision=precision, radial=radial)
    g, _, _ = build_graph(sample_structures(), cpu.r_max, cpu.species_of)
    ref = cpu.compute_graph(g, virial=True)
    out = gpu.compute_graph(g, virial=True)
    assert rel(out["energy"], ref["energy"]) < tol
    assert rel(out["forces"], ref["forces"]) < tol
