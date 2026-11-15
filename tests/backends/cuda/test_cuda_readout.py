"""CUDA readouts (#23, readout): hidden MLP widths (24, 40, 64) of the NonLinear and NonLinearBias readouts against
the CPU engine. The other readout variants (every head of a multihead model, one and three interaction layers, no
scale/shift, the embedding readout added outside scale/shift) are q1 variants: tests/qualification/test_q1_parity.py
compares them with the CPU engine and mace-torch.
"""

import numpy as np
import pytest

import turbomace._core as core

HAS_GPU = False
try:
    import torch

    HAS_GPU = bool(core.has_cuda and torch.cuda.is_available())
except ImportError:  # pragma: no cover
    pass

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA build and device")]

CASES = {
    "mlp24": dict(mlp="24x0e"),
    "mlp40_bias": dict(mlp="40x0e", readout="NonLinearBiasReadoutBlock"),
    "mlp64_bias": dict(mlp="64x0e", readout="NonLinearBiasReadoutBlock"),
}


def _close(got, ref, tol, what):
    for k in ("energy", "forces", "stress"):
        rel = np.abs(got[k] - ref[k]).max() / max(1.0, np.abs(ref[k]).max())
        assert rel <= tol, (what, k, rel)


@pytest.mark.parametrize("name", list(CASES))
def test_cuda_readout_matches_cpu(name):
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model(seed=5, **CASES[name]))
    structs = sample_structures(seed=2)
    cpu = load(prog).compute(structs)
    _close(load(prog, device="cuda").compute(structs), cpu, 1e-9, (name, "fp64"))
    _close(load(prog, device="cuda", precision="fp32").compute(structs), cpu, 2e-4, (name, "fp32"))
