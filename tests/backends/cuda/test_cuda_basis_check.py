"""The device and host reconstruction checks must see the same coefficients."""

import os
import re

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import load

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def test_hidden_basis_check(checkpoint, precision, monkeypatch, capfd):
    import torch
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv(checkpoint)
    if not path or not os.path.isfile(path) or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip(f"requires an SM100 GPU and {checkpoint}")
    monkeypatch.setenv("TM_PROFILE", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    monkeypatch.delenv("TM_DEBUG", raising=False)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(0.02, seed=896)

    def evaluate(mode):
        monkeypatch.setenv("TM_BASIS_CHECK_DEVICE", str(int(mode == "device")))
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, elements=[14])
        log = capfd.readouterr().err
        error = re.search(rf"CUDA basis check {mode}: error ([^,]+),", log)
        assert error, log
        return float(error[1]), model.compute(atoms, skin=0)

    host_error, host = evaluate("host")
    device_error, device = evaluate("device")
    assert device_error == pytest.approx(host_error, rel=1e-6, abs=1e-14)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(device[key], host[key])
