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
    if not path or not os.path.isfile(path) or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip(f"requires SM80 or SM100 and {checkpoint}")
    monkeypatch.setenv("TM_PROFILE", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    monkeypatch.delenv("TM_DEBUG", raising=False)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(0.02, seed=896)

    def evaluate(mode, hit=False):
        monkeypatch.setenv("TM_BASIS_CHECK_DEVICE", str(int(mode == "device")))
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, elements=[14])
        log = capfd.readouterr().err
        error = re.search(rf"CUDA basis check {mode}: error ([^,]+),", log)
        assert error, log
        if hit:
            assert "CUDA reused hidden projection" in log
        return float(error[1]), model.compute(atoms, skin=0)

    host_error, host = evaluate("host")
    device_error, device = evaluate("device")
    reused_error, reused = evaluate("device", hit=True)
    assert reused_error == device_error
    assert device_error == pytest.approx(host_error, rel=1e-6, abs=1e-14)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(device[key], host[key])
        np.testing.assert_array_equal(reused[key], device[key])


def test_projection_key_and_table_recheck(monkeypatch, capfd):
    import torch

    skip_unless_cuda()
    a, b = os.getenv("TM_REPEATED_MP0"), os.getenv("TM_REPEATED_MPA0")
    if not all(p and os.path.isfile(p) for p in (a, b)) or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100 and the MP-0 and MPA-0 checkpoints")
    monkeypatch.setenv("TM_PROFILE", "1")
    monkeypatch.setenv("TM_BASIS_CHECK_DEVICE", "1")
    monkeypatch.delenv("TM_DEBUG", raising=False)

    def prepare(path, elements):
        capfd.readouterr()
        model = load(path, device="cuda", precision="fp64", elements=elements)
        log = capfd.readouterr().err
        assert "CUDA basis check device" in log
        return "CUDA reused hidden projection" in log

    prepare(a, [14])
    assert not prepare(b, [14])
    assert prepare(b, [13, 14])
    assert not prepare(a, [14])
