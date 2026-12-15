"""Cached CUDA spline grids on B200. No coefficient storage or trust in the hint."""

import hashlib
import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import load

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("precision", ["fp32", "fp64", "mixed"])
def test_spline_grid_cache(precision, monkeypatch, tmp_path, capfd):
    import torch
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires an SM100 GPU and TM_REPEATED_MPA0")

    monkeypatch.setenv("TM_KERNEL_CACHE", str(tmp_path))
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_JIT", "0")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    for var in ("TM_TABLE_CACHE", "TM_PAIR_DEDUP", "TM_PAIR_GRID", "TM_GRID_STEPS",
                "TM_PAIR_SEGS", "TM_TABLE_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    atoms = bulk("Ni", "fcc", a=3.60, cubic=True) * 3
    elements = [24, 25, 26, 27, 28]
    atoms.numbers[:] = np.resize(elements, len(atoms))
    atoms.rattle(0.02, seed=896)

    def evaluate(hit, *, present=elements, **kw):
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, elements=present, **kw)
        values = model.compute(atoms, skin=0)
        assert ("validated cached grid" in capfd.readouterr().err) == hit
        return values, model.spline_error, model.notices

    reference = evaluate(False)
    entry, = tmp_path.glob("*.grid")
    data = entry.read_bytes()

    def compare(hit):
        values, error, notices = evaluate(hit)
        for key in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(values[key], reference[0][key])
        assert error == reference[1]
        assert notices == reference[2]

    compare(True)
    monkeypatch.setenv("TM_TABLE_CACHE", "0")
    compare(False)
    monkeypatch.delenv("TM_TABLE_CACHE")
    entry.write_bytes(data[:-1])
    compare(False)
    assert entry.read_bytes() == data
    # Even an intact checksum cannot authorise an under-resolved grid.
    invalid = bytearray(data)
    invalid[88:] = (1).to_bytes(4, "little") * ((len(data) - 88) // 4)
    invalid[56:88] = hashlib.sha256(invalid[88:]).digest()
    entry.write_bytes(invalid)
    compare(False)
    assert entry.read_bytes() == data
    evaluate(False, spline_tol=5e-7)
    evaluate(False, present=[*elements, 29])
    assert len(list(tmp_path.glob("*.grid"))) == 3
