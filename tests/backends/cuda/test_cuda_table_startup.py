"""Check the short-width table products against cuBLAS on the same device: all of them on SM100, one column on SM80."""

import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import load

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def test_table_products(checkpoint, precision, monkeypatch):
    import torch
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv(checkpoint)
    if not path or not os.path.isfile(path) or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip(f"requires an SM80 or SM100 GPU and {checkpoint}")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    monkeypatch.setenv("TM_TABLE_DEVICE", "1")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(0.02, seed=896)

    def compute(enabled):
        monkeypatch.setenv("TM_TABLE_FIXED", str(int(enabled)))
        tm = load(path, device="cuda", precision=precision, elements=[14])
        assert tm.spline_error > 0
        return tm.compute(atoms, skin=0)

    control, candidate = compute(False), compute(True)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_allclose(candidate[key], control[key], atol=1e-11 if precision == "fp64" else 2e-6,
                                   rtol=1e-11 if precision == "fp64" else 2e-6)
    monkeypatch.setenv("TM_TABLE_SCRATCH_MB", "262")  # one batch for the fill, instead of several
    larger = compute(True)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(larger[key], candidate[key])
