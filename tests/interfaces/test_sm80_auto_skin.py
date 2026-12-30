"""Host checks for native SM80 FP32 search admission and metadata reuse."""

from contextlib import nullcontext
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace import _auto_skin as auto, neighbors


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("TM_SM80_AUTO_SKIN", "1")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    ops = [SimpleNamespace(op=op) for op in auto._MPA.split()]
    return SimpleNamespace(r_max=6., species_of=lambda z: z, _cuda_index=lambda: 0, _sm100_repeated=lambda: False,
                           precision="fp32", radial="spline", program=SimpleNamespace(ops=ops),
                           _prepared=None, _prepared_counts=False, _compute_skin_cuda=lambda *args: True)


def structure(n=32775):
    return Atoms(numbers=np.full(n, 14), pbc=True, cell=[85.] * 3)


def test_compressed_cell_uses_ordinary_padding(model, monkeypatch):
    """Even the cutoff sphere exceeds the packed-row budget after compression."""
    from turbomace import TurboMACE

    m = object.__new__(TurboMACE)
    m.r_max, m.program, m.radial, m.precision = model.r_max, model.program, model.radial, model.precision
    m.device = "cuda"
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 << 30, 16 << 30))
    for name in ("memory_reserved", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    for name in ("TM_SKIN_ROWS", "TM_JIT", "TM_CONV_ATOMIC"):
        monkeypatch.setenv(name, "1")
    a = structure(216)
    assert auto._wide(m, a) == 2.
    a.set_cell([9.] * 3)
    assert auto._build_width(m, a, None) is None
    a.positions[0, 0] += .06
    assert auto._build_width(m, a, None) == .32  # .06 exceeds a quarter of .16
    m._auto_hits = 4
    old = SimpleNamespace(skin=2., _ref={"numbers": a.numbers.copy()})
    assert auto._build_width(m, a, old) is None
    assert auto._wide(m, a) == 0.


def test_extended_dispatch(model, monkeypatch):
    monkeypatch.setattr(auto, "_run", lambda m, a, stress, portable: portable)
    for n in (32768, 32769, 32775, 65536, 65537):
        a = structure(n)
        assert auto.evaluate(model, a, True, True) is (True if n <= 65536 else None)
        assert auto.evaluate(model, a, True, False) is (True if n <= 32768 else None)
        a.pbc[0] = False
        assert auto.evaluate(model, a, True, True) is (True if n <= 32768 else None)
    for name in ("TM_ASE_DEVICE_LIST", "TM_SM80_AUTO_SKIN"):
        with monkeypatch.context() as ctx:
            ctx.setenv(name, "0")
            assert auto.evaluate(model, structure(), True, True) is None
            assert auto.evaluate(model, structure(32768), True, True) is True


@pytest.mark.parametrize("precision,radial,arch", [
    ("fp32", "exact", (8, 0)), ("mixed", "spline", (8, 0)), ("fp32", "spline", (8, 6)),
])
def test_extended_dispatch_rejects_other_models(model, monkeypatch, precision, radial, arch):
    model.precision, model.radial = precision, radial
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: arch)
    monkeypatch.setattr(auto, "_run", lambda *args: pytest.fail("ineligible"))
    assert auto.evaluate(model, structure(), True, True) is None


def test_padded_search_budget_and_all_atom_check(model, monkeypatch):
    a = structure()
    n = len(a)
    edges = n * 74
    queries = []
    free = (512 << 20) + 128 * edges - 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: queries.append(idx) or (free, 40 << 30))
    monkeypatch.setattr(neighbors, "_cuda_nl_device", lambda *args, **kw: (np.empty(edges + 2, dtype=np.int32),))

    def call():
        return auto.evaluate(model, a, True, True)

    assert call() is None
    for model._prepared in (None, (1, n + 1, edges, 1), (1, n, edges, 2), (1, n, 0, 1), (1, n, (1 << 22) + 1, 1)):
        assert call() is None
    model._prepared = (1, n, edges, 1)
    model._prepared_counts = True
    assert call() is None and not queries
    model._prepared_counts = False
    assert call() is None and queries == [0]
    free += 1
    assert call() is True and queries == [0, 0]
    assert call() is True and queries == [0, 0]  # no synchronising query on a hit
    # These atoms were outside the sample. Both are checked before reuse.
    # The larger edge count on the expired list now exceeds the same budget.
    a.positions[[17, 19], 0] = [.04, -.04]
    assert call() is None and queries == [0, 0, 0]
    assert model._auto_nl is None


def test_expired_edges_released_before_search(model, monkeypatch):
    a = structure(4096)
    monkeypatch.setattr(auto, "_build_width", lambda *args: .16)
    monkeypatch.setattr(neighbors, "_cuda_nl_device", lambda *args, **kw: (np.empty(2),))
    assert auto.evaluate(model, a, True, True)
    model._skin_rec = {}
    species = SimpleNamespace(device=torch.device("cpu", 0))
    model._topo_dev = (model._auto_nl._ref["version"], species, object())
    table = object()
    calls = []

    def search(xyz, cell, pbc, cutoff, system, *, trusted_system, prep):
        assert expired() is None
        np.testing.assert_array_equal(xyz.numpy(), a.positions)
        assert cutoff == 6.16 and trusted_system and not system.any()
        assert prep.get("search") is (table if calls else None)
        prep["search"] = table
        calls.append(system)
        return (np.empty(2),)

    def submit(m, td, record, *args):
        assert td[1] is species and record["version"] != td[0]
        m._topo_dev = (record["version"], *td[1:])
        return True

    monkeypatch.setattr(neighbors, "_cuda_nl_core", search)
    monkeypatch.setattr(auto, "_direct", submit)
    for dx in (.3, -.3):
        expired = ref(model._auto_nl._ref["dev"][0])
        a.positions[[17, 19], 0] = [dx, -dx]
        assert auto.evaluate(model, a, True, True)
    assert len(calls) == 2 and calls[0] is calls[1]
    a.numbers[-1] = 8
    assert auto.evaluate(model, a, True, True)
    assert "search_prep" not in model._auto_nl._ref
    assert len(calls) == 2


def test_lazy_fractional_reference():
    """Fixed-cell rebuilds need no fractional copy until a strain check."""
    import numpy as np

    from turbomace.neighbors import _SkinRecord

    pos = np.random.default_rng(36).uniform(-3., 7., (32775, 3))
    inv = np.linalg.inv([[5., 1., 0.], [0., 4., .5], [.2, 0., 7.]])
    ref = _SkinRecord(pos=pos, cinv=inv, lazy_frac=True)
    assert "frac" not in ref
    np.testing.assert_array_equal(ref["frac"], pos @ inv)
    assert ref["frac"] is ref["frac"]


@pytest.mark.parametrize("case", [
    "eligible", "disabled", "skin_off", "deterministic", "different_gpu", "other_cell",
    "species_change", "pbc_change", "jump", "stale_plan", "too_dense", "no_hits",
    "fast", "fast_jump", "dense_fast", "dense_jump", "dense_cool", "dense_over",
])
def test_sm80_motion_width(model, monkeypatch, case):
    monkeypatch.delenv("TM_SM80_MD_SKIN", raising=False)
    a = structure(4096)
    model._sm80_fp32_skin = True
    model._auto_hits = 6
    host = object()
    model._cuda_io = SimpleNamespace(_in_host=host)
    td = model._topo_dev = (17, object(), object())
    model._skin_rec = dict(auto=(td,), in_host=host, h_cell=a.cell.array.copy(), h_pos=a.positions.copy())
    degree = {"too_dense": 109, "dense_fast": 95, "dense_jump": 95,
              "dense_cool": 95, "dense_over": 121}.get(case, 46)
    old = neighbors._SkinRecord(n=len(a), cell=a.cell.array.copy(), pos=a.positions.copy(),
                                pbc=a.pbc.copy(), numbers=a.numbers.copy(), version=17,
                                dev=(np.empty(degree * len(a), dtype=np.int32),), roundoff=1e-12)
    builder = SimpleNamespace(_ref=old, cutoff=6., skin=.16)
    a.positions[17, 0] += {"fast": .022, "fast_jump": .031, "dense_fast": .029,
                           "dense_jump": .04, "dense_cool": .018, "dense_over": .027}.get(case, .012)
    if case == "disabled":
        monkeypatch.setenv("TM_SM80_MD_SKIN", "0")
    elif case == "skin_off":
        monkeypatch.setenv("TM_SM80_AUTO_SKIN", "0")
    elif case == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    elif case == "different_gpu":
        model._sm80_fp32_skin = False
    elif case == "other_cell":
        a.cell[0, 0] += .001
    elif case == "species_change":
        a.numbers[17] = 8
    elif case == "pbc_change":
        a.pbc[2] = False
    elif case == "jump":
        a.positions[19, 1] += .03
    elif case == "stale_plan":
        model._skin_rec["auto"] = (object(),)
    elif case == "no_hits":
        model._auto_hits = 0
    expected = {"eligible": .44, "fast": auto._SM80_FAST_SKIN, "dense_fast": auto._SM80_DENSE_SKIN,
                "dense_cool": .44}
    assert auto._sm80_md_width(model, a, builder) == expected.get(case, 0.)
    if case == "disabled":
        builder.skin = .44
        assert auto._build_width(model, a, builder, portable=True) == .32


@pytest.mark.parametrize("width,lead", [(.44, 8), (auto._SM80_FAST_SKIN, 12),
                                         (auto._SM80_DENSE_SKIN, 11)])
def test_projected_centre_respects_every_atom(model, width, lead):
    a = structure(4096)
    host = object()
    td = object()
    last = a.positions.copy()
    last[::2, 0] += .21
    a.positions[::2, 0] += .23
    model._skin_rec = dict(auto=(td,), in_host=host, h_cell=a.cell.array, h_pos=last)
    model._cuda_io = SimpleNamespace(_in_host=host)
    model._auto_hits = 22
    old = dict(cell=a.cell.array.copy(), condition=1., roundoff=1.e-12, pos=np.zeros_like(last))
    nl = SimpleNamespace(skin=width, cutoff=6.)
    centre = auto._md_anchor(model, nl, old, a.positions, td)
    np.testing.assert_allclose(centre, a.positions + lead * (a.positions - last))
    # One atom outside the sample can invalidate the entire proposal.
    a.positions[19, 1] += .08
    assert auto._md_anchor(model, nl, old, a.positions, td) is None


@pytest.mark.parametrize("portable", [False, True])
def test_small_list_keeps_width_on_cell_change(model, monkeypatch, portable):
    """Small systems already use 0.64 Å independently of the SM80 MD policy."""
    monkeypatch.setenv("TM_SM80_MD_SKIN", "0")
    a = structure(256)
    model._auto_hits = 6
    old = dict(n=len(a), pos=a.positions.copy(), cell=a.cell.array.copy(),
               numbers=a.numbers.copy(), pbc=a.pbc.copy())
    builder = SimpleNamespace(_ref=old, cutoff=6., skin=.64)
    a.cell[0, 0] += .005
    a.positions[17, 0] += .70  # Expire the list without disturbing the width sample.
    assert auto._build_width(model, a, builder, portable=portable) == .64
