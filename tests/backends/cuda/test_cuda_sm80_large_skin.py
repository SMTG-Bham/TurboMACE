"""A native A100 list just above the portable ceiling, compared to tight evaluations."""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

from support.devices import requires_cuda
from turbomace import load

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(autouse=True)
def narrow_lists(monkeypatch):
    """The lists that follow the motion, instead of the 2 A ones."""
    monkeypatch.setenv("TM_SKIN_ROWS", "0")


def test_sm80_fp32_large_skin(monkeypatch):
    path = os.getenv("TM_OMAT_TMACE")
    if not path or torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80 and TM_OMAT_TMACE")
    a = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
              scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * (15, 19, 23)
    assert len(a) == 32775
    a.rattle(.015, seed=12)
    m = load(path, device="cuda", precision="fp32", radial="spline")
    m.compute(a, skin=0.)  # initialise native reduction mode
    for name in ("TM_DETERMINISTIC", "TM_SM80_AUTO_SKIN", "TM_ASE_DEVICE_LIST", "TM_PACKED_IO", "TM_CG_LEAN"):
        monkeypatch.delenv(name, raising=False)
    if torch.cuda.mem_get_info()[0] < 2 << 30:
        pytest.skip("insufficient memory to exercise extended list admission")
    history = []

    def record(stress=True):
        history.append((a.copy(), stress, m.compute(a, stress=stress)))

    record()
    assert getattr(m, "_auto_nl", None) is None
    record()
    first = m._auto_nl
    assert first.skin == .04
    a.positions[17, 0] += .002
    record()
    assert m._auto_nl is first
    # Wrap an unsampled site. Each jump changes images even though the
    # physical structure changes only slightly. The table survives while
    # the width, labels and fixed cell stay constant.
    table = None
    for shift in (1, -1):
        for _ in range(4):
            record()
        a.positions[17] += shift * a.cell[0]
        a.positions[19, 1] += .001
        old = m._auto_nl
        with torch.cuda.stream(torch.cuda.Stream()):
            record()
        assert m._auto_nl is not old
        current = m._auto_nl._ref["search_prep"]["search"][-1]
        if table is not None:
            assert current is table
        table = current
    record(stress=False)
    record()
    a.cell[0, 1] += .1
    a.positions[17] -= a.cell[0]
    record()
    assert "search_prep" not in m._auto_nl._ref
    for frame, stress, result in history:
        fresh = m.compute(frame, stress=stress, skin=0.)
        assert result.keys() == fresh.keys()
        for key in result:
            tol = {"energy": len(a) * 1e-6, "forces": 1e-5, "stress": 1e-7}[key]
            np.testing.assert_allclose(result[key], fresh[key], rtol=0., atol=tol)


def test_sm80_fixed_cell_projection_and_release(monkeypatch):
    import gc
    import weakref

    from ase.build import bulk

    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    for key in ("TM_SM80_AUTO_SKIN", "TM_SM80_MD_SKIN", "TM_ASE_DEVICE_LIST", "TM_PACKED_IO", "TM_CG_LEAN"):
        monkeypatch.delenv(key, raising=False)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    a.rattle(.01, seed=241)
    m = load(path, device="cuda", precision="fp32", radial="spline")
    oracle = load(path, device="cuda", precision="fp64", radial="exact")
    # Native reductions cache their mode separately for each dtype. Initialise
    # both under the suite setting before enabling automatic list selection.
    m.compute(a, skin=0.)
    oracle.compute(a, skin=0.)
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    initial = a.positions.copy()
    velocity = np.random.default_rng(71).uniform(-.009, .009, initial.shape)
    projected = False
    for i in range(32):
        a.positions[:] = initial + max(0, i - 4) * velocity
        if i == 30:
            a.positions[17] += a.cell[0]
        if i == 31:
            a.cell[0, 1] += .005
        expected = a.positions.copy()
        result = m.compute(a)
        np.testing.assert_array_equal(a.positions, expected)
        nl = getattr(m, "_auto_nl", None)
        if nl is not None and nl.skin in (.44, .64) and nl.n_builds and m._auto_hits == 0:
            projected |= not np.array_equal(nl._ref["pos"], a.positions)
        fresh = oracle.compute(a, skin=0.)
        for k, tol in (("energy", len(a) * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(result[k], fresh[k], rtol=0, atol=tol)
    assert projected
    m.compute(a, skin=.32)
    owner = weakref.ref(m)
    enabled = gc.isenabled()
    gc.disable()
    try:
        del m
        assert owner() is None
    finally:
        if enabled:
            gc.enable()
