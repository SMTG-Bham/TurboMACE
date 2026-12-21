"""CPU tests of the host side of CUDA ASE replay with a pre-staged topology."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ase.build import bulk

from turbomace import TurboMACE
from turbomace.ase import TurboMACECalculator
from turbomace.neighbors import _SkinRecord


@pytest.fixture
def staged(monkeypatch):
    for key in ("TM_CG_LEAN", "TM_PACKED_IO", "TM_STATIC_IO", "TM_ASE_LAUNCH_FIRST"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setattr("turbomace.model._raw_stream", lambda torch, index: 11)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    n = len(atoms)
    ref = _SkinRecord(version=7, i=np.arange(n), system=np.zeros(n, dtype=np.int32),
                      pos=atoms.positions.copy(), contained=0.1)
    model = TurboMACE.__new__(TurboMACE)
    model.program = SimpleNamespace(meta={})
    model.r_max = 6.
    model.radial, model.precision = "spline", "fp32"
    model.spline_tol, model.spline_mem_budget = 1e-7, 1 << 30
    model.dispersion = model._head_id = model._hx_id = None
    model.device, model.is_cuda, model.is_hip = "cuda:0", True, False
    model._cuda_device_index = 0
    model.engine = SimpleNamespace(compute_io=Mock(), finish_io=Mock())
    model._prepared = (7, n, n, 1)
    model._topo_dev = (7, SimpleNamespace(data_ptr=lambda: 22), SimpleNamespace(data_ptr=lambda: 33))
    io = model._cuda_io = SimpleNamespace(torch=torch, device=torch.device("cuda:0"),
                                         _in_host=object(), _out_host=object())
    model._skin_rec = dict(key=(n, True), index=0, in_host=io._in_host, out_host=io._out_host,
                           h_pos=np.empty_like(atoms.positions), h_cell=np.empty((3, 3)),
                           h_out={"e": np.array([1.]), "f": np.zeros((n, 3)), "w": np.zeros((1, 3, 3))},
                           d_pos=1, d_cell=2, outs=[3, 4, 5], in_ptr=6, out_ptr=7,
                           d_out=8, in_bytes=9, out_bytes=10)
    calc = TurboMACECalculator(model, neighbor_backend="native")
    calc.neighbors._ref = dict(inner=ref, n=n, numbers=atoms.numbers.copy(),
                               cell=atoms.cell.array.copy(), pbc=atoms.pbc.copy())
    calc.neighbors._small_motion = Mock(return_value=True)
    calc.calculate(atoms)
    return calc, atoms, ref


def test_cached_launch_uses_current_geometry_stream_and_copy_policy(staged, monkeypatch):
    calc, atoms, _ = staged
    model = calc.model
    before = model.engine.compute_io.call_args.args
    # compute_io appends the stream, six copy arguments and the static I/O settings.
    copies = (6, 1, 9, 7, 8, 10)
    assert before[-10:] == (11, *copies, True, 2, False)
    monkeypatch.setattr("turbomace.model._raw_stream", lambda torch, index: 88)
    monkeypatch.setenv("TM_STATIC_IO", "0")
    monkeypatch.setattr(model, "_launch_skin_cuda", Mock(side_effect=AssertionError("unexpected restaging")))
    atoms.positions[0, 0] += 0.01
    calc.calculate(atoms)
    after = model.engine.compute_io.call_args.args
    assert after == (*before[:-10], 88, *copies, False, 2, False)
    model.engine.finish_io.assert_called_with(88)
    assert calc.neighbors._small_motion.call_count == 2
    np.testing.assert_array_equal(model._skin_rec["h_pos"], atoms.positions)
    np.testing.assert_array_equal(model._skin_rec["h_cell"], atoms.cell.array)


@pytest.mark.parametrize("change", ["version", "buffers", "device", "head", "topology", "prepared", "disabled"])
def test_cached_launch_rejects_stale_arguments(staged, change, monkeypatch):
    calc, atoms, ref = staged
    model = calc.model
    if change == "version":
        ref["version"] += 1
    elif change == "buffers":
        model._cuda_io._out_host = object()
    elif change == "device":
        model._cuda_device_index = 1
    elif change == "head":
        model._head_id = 0
    elif change == "topology":
        model._topo_dev = (7, SimpleNamespace(data_ptr=lambda: 44), model._topo_dev[2])
    elif change == "prepared":
        model._prepared = (8, len(atoms), len(atoms), 1)
    else:
        monkeypatch.setenv("TM_CG_LEAN", "0")
    pending = model._launch_fixed_ase(ref, atoms.cell.array, atoms.pbc, atoms.positions, atoms.get_volume())
    assert pending is None
    assert model.engine.compute_io.call_count == 1


@pytest.mark.parametrize("error", ["out of memory", "launch failed"])
def test_cached_launch_discards_failed_record(staged, error):
    calc, atoms, _ = staged
    model = calc.model
    model.engine.compute_io.side_effect = RuntimeError(error)
    expected = torch.cuda.OutOfMemoryError if error == "out of memory" else RuntimeError
    with pytest.raises(expected, match=error):
        calc.calculate(atoms)
    assert model._skin_rec is None
    assert model.engine.finish_io.call_count == 1


def test_native_and_ase_plans_do_not_alias(staged):
    calc, atoms, ref = staged
    model = calc.model
    rec = model._skin_rec
    native = (42, None, b"species", b"pbc", Mock())
    rec["fixed"] = native
    calc.calculate(atoms)
    assert rec["fixed"] is native
    native[-1].assert_not_called()
    assert "ase_fixed" in rec
    del rec["ase_fixed"]
    assert model._launch_fixed_ase(ref, atoms.cell.array, atoms.pbc, atoms.positions, atoms.get_volume()) is None
