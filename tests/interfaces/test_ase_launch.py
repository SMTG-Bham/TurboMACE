"""CPU tests of the host side of CUDA ASE replay with a pre-staged topology."""
from contextlib import contextmanager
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
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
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
    model.engine = SimpleNamespace(compute_io=Mock(), finish_io=Mock(), set_list_cutoff=Mock())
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
    calc.neighbors._ref = dict(inner=ref, ase_short=True, n=n, numbers=atoms.numbers.copy(),
                               cell=atoms.cell.array.copy(), pbc=atoms.pbc.copy())
    calc.neighbors._small_motion = Mock(return_value=True)
    calc.calculate(atoms)
    return calc, atoms, ref


@pytest.mark.parametrize("short", ["0", "1"])
@pytest.mark.parametrize("fail", [False, True])
def test_restore_caller_device_after_ase_submission(staged, monkeypatch, short, fail):
    calc, atoms, _ = staged
    calc.neighbors.backend = "cuda"
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    current = 1

    @contextmanager
    def device(index):
        nonlocal current
        old, current = current, index
        try:
            yield
        finally:
            current = old

    def submit(*args):
        nonlocal current
        # compute_io calls cudaSetDevice(E.device) before enqueue.
        current = 0
        if fail:
            raise RuntimeError("submission error")

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    calc.model.engine.compute_io.side_effect = submit
    if fail:
        with pytest.raises(RuntimeError, match="submission error"):
            calc.calculate(atoms)
    else:
        calc.calculate(atoms)
    assert current == 1


def test_hidden_atomic_number_invalidates_ase_state(staged, monkeypatch):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", "1")
    assert calc._short_ase(atoms, ["forces"])
    # The model reads the underlying values. A filled byte string can
    # conceal a substitution behind the mask.
    z = np.ma.array(atoms.numbers, mask=False, fill_value=14)
    z.data[-1] = 8
    z.mask[-1] = True
    atoms.arrays["numbers"] = z
    assert z.tobytes() == calc.atoms.numbers.tobytes()
    assert "numbers" in calc.check_state(atoms)
    assert not calc._short_ase(atoms, ["forces"])


def test_masked_displacement_invalidates_ase_state(staged, monkeypatch):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", "1")
    pos = np.ma.array(atoms.positions, mask=False, fill_value=atoms.positions[0, 0])
    pos.data[0, 0] += .25
    pos.mask[0, 0] = True
    atoms.arrays["positions"] = pos
    assert pos.tobytes() == calc.atoms.positions.tobytes()
    assert "positions" in calc.check_state(atoms)
    calc.neighbors._small_motion = lambda current, ref, limit: np.max(abs(current - ref)) < limit
    assert not calc._short_ase(atoms, ["forces"])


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


@pytest.fixture
def restaging(staged, monkeypatch):
    """Allow the mock engine to rebuild the graph after losing a prepared version."""
    calc, atoms, ref = staged
    model = calc.model
    io = model._cuda_io
    rec = model._skin_rec
    n = len(atoms)
    ref.update(species=ref["system"], j=ref["i"], S=np.zeros((n, 3)))
    tensor = SimpleNamespace(device=io.device, data_ptr=lambda: 42)
    tensor.clone = lambda: tensor
    io.stage = Mock(return_value=[tensor] * 5)
    io._ev = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: SimpleNamespace(cuda_stream=11))

    def prepare(*args):
        model._prepared = (args[-1], n, n, 1)
        assert model._skin_rec is None
        model._skin_rec = rec.copy()

    monkeypatch.setattr(model, "prepare_graph", Mock(side_effect=prepare))
    return staged


@pytest.mark.parametrize("error", [RuntimeError("out of memory"), RuntimeError("launch failed"),
                                   ValueError("no matching graph")])
@pytest.mark.parametrize("short", ["0", "1"])
def test_cached_launch_discards_failed_record(restaging, monkeypatch, error, short):
    calc, atoms, _ = restaging
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    model = calc.model
    model.engine.compute_io.side_effect = error
    expected = torch.cuda.OutOfMemoryError if str(error) == "out of memory" else type(error)
    with pytest.raises(expected, match=str(error)):
        calc.calculate(atoms)
    assert model._skin_rec is None and model._prepared is None and not model._prepared_counts
    assert model.engine.finish_io.call_count == 1
    model.engine.compute_io.side_effect = None
    for _ in range(2):
        calc.calculate(atoms)
        assert calc.results["energy"] == 1.
    assert model.engine.finish_io.call_count == 3
    model.prepare_graph.assert_called_once()


def test_prepared_calculations_cannot_overwrite_pending_ase_output(staged, monkeypatch):
    from turbomace import _local_updates, _repeated

    calc, atoms, _ = staged
    model = calc.model
    evaluate = Mock()
    monkeypatch.setattr(_repeated, "prepare_strain", lambda *args: evaluate)
    monkeypatch.setattr(_local_updates, "prepare", lambda *args: evaluate)
    strain = model.prepare_crystal_strain(atoms)
    local = model.prepare_local_updates(atoms, [0])
    snapshot = calc._snapshot

    def nested(frame):
        with pytest.raises(RuntimeError, match="pending"):
            model.prepare_crystal_strain(atoms)
        with pytest.raises(RuntimeError, match="pending"):
            model.prepare_local_updates(atoms, [0])
        with pytest.raises(RuntimeError, match="pending"):
            strain(np.eye(3), forces=False)
        with pytest.raises(RuntimeError, match="pending"):
            local(atoms.positions[:1])
        snapshot(frame)

    monkeypatch.setattr(calc, "_snapshot", nested)
    calc.calculate(atoms)
    evaluate.assert_not_called()
    strain(np.eye(3), forces=False)
    local(atoms.positions[:1])
    assert evaluate.call_count == 2


@pytest.mark.parametrize("short", ["0", "1"])
def test_snapshot_cannot_overwrite_pending_ase_output(staged, monkeypatch, short):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    peer = TurboMACECalculator(calc.model, neighbor_backend="native")
    peer.neighbors = calc.neighbors
    moved = atoms.copy()
    moved.positions[-1, 0] += .001
    snapshot = calc._snapshot

    def nested(frame):
        with pytest.raises(RuntimeError, match="pending"):
            peer.calculate(moved)
        with pytest.raises(RuntimeError, match="pending"):
            calc.model.compute(moved)
        with pytest.raises(RuntimeError, match="pending"):
            calc.model.autotune(moved)
        with pytest.raises(RuntimeError, match="pending"):
            peer.autotune(moved)
        with pytest.raises(RuntimeError, match="pending"):
            calc.model.set_cell_list({})
        snapshot(frame)

    monkeypatch.setattr(calc, "_snapshot", nested)
    calc.calculate(atoms)
    assert calc.model.engine.compute_io.call_count == 2
    peer.calculate(moved)
    assert calc.model.engine.compute_io.call_count == 3


@pytest.mark.parametrize("short", ["0", "1"])
def test_submitted_slots_are_drained_on_notice_error(staged, monkeypatch, short):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    model = calc.model
    model.engine.finish_io.reset_mock()
    monkeypatch.setattr(model, "_flush_notices", Mock(side_effect=RuntimeWarning("notice")))
    with pytest.raises(RuntimeWarning, match="notice"):
        calc.calculate(atoms)
    model.engine.finish_io.assert_called_once_with(11)


def test_staged_ase_drains_producer_on_notice_error(staged, monkeypatch):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_CG_LEAN", "0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    model = calc.model
    io = model._cuda_io
    tensor = SimpleNamespace(device=io.device, data_ptr=lambda: 42)
    io.stage = Mock(return_value=(tensor, tensor))
    io.outputs = Mock(return_value=dict(e=tensor, f=tensor, w=tensor))
    producer = SimpleNamespace(device_index=0, cuda_stream=41, synchronize=Mock())
    current = Mock(return_value=producer)
    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(model, "_cuda_launch", Mock())

    def notice():
        current.return_value = Mock()  # a warning handler switches streams
        raise RuntimeWarning("notice")

    monkeypatch.setattr(model, "_flush_notices", notice)
    with pytest.raises(RuntimeWarning, match="notice"):
        calc.calculate(atoms)
    assert model._cuda_launch.call_args.args[0][-1] == producer.cuda_stream
    producer.synchronize.assert_called_once_with()
    current.return_value.synchronize.assert_not_called()
    assert calc.atoms is None and not calc.results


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


def test_short_io_matches_packed_results_exactly(staged, monkeypatch):
    calc, atoms, _ = staged
    model = calc.model
    hv = model._skin_rec["h_out"]
    rng = np.random.default_rng(17)
    hv["e"][0] = -17.235
    hv["f"][:] = rng.normal(size=hv["f"].shape)
    hv["w"][:] = rng.normal(size=(3, 3))  # independent transposed entries
    monkeypatch.setenv("TM_ASE_SHORT_IO", "0")
    calc.calculate(atoms)
    expected = dict(calc.results)
    monkeypatch.delenv("TM_ASE_SHORT_IO", raising=False)
    monkeypatch.setenv("TM_STATIC_IO", "0")
    monkeypatch.setattr("turbomace.model._raw_stream", lambda torch, index: 88)
    monkeypatch.setattr(calc.neighbors, "_ase_topology", Mock(side_effect=AssertionError("unexpected slow path")))
    atoms.positions[0, 0] += .001
    atoms.info["step"] = 2
    calc.calculate(atoms, ["energy", "forces", "stress"])
    assert model.engine.compute_io.call_args.args[-3:] == (False, 2, False)
    model.engine.finish_io.assert_called_with(88)
    np.testing.assert_array_equal(model._skin_rec["h_pos"], atoms.positions)
    assert calc.atoms.info == atoms.info and not calc.check_state(atoms)
    hv["f"].fill(0)
    hv["w"].fill(0)
    for key, value in expected.items():
        np.testing.assert_array_equal(calc.results[key], value)
    assert type(calc.results["energy"]) is float


@pytest.mark.parametrize("change", ["family", "cell", "pbc", "numbers", "motion", "inputs", "head", "packed", "buffer",
                                    "deterministic", "energies", "stresses", "becs"])
def test_short_io_declines_changed_inputs(staged, monkeypatch, change):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", "1")
    assert calc._short_ase(atoms, ["forces"])
    if change == "family":
        del calc.neighbors._ref["ase_short"]
    elif change == "cell":
        atoms.cell[1, 0] += 1e-6
    elif change == "pbc":
        atoms.pbc[0] = False
    elif change == "numbers":
        atoms.numbers[-1] = 6
    elif change == "motion":
        calc.neighbors._small_motion.return_value = False
    elif change == "inputs":
        calc.model.program.meta["embedding"] = {"features": []}
    elif change == "head":
        calc.model.program.meta["program_heads"] = ["A", "B"]
    elif change == "packed":
        monkeypatch.setenv("TM_PACKED_IO", "0")
    elif change == "buffer":
        calc.model._cuda_io._in_host = object()
    elif change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert not calc._short_ase(atoms, ["forces", change])
    assert calc.model.engine.compute_io.call_count == 2


def test_short_io_anchored_motion_and_partial_pbc(staged, monkeypatch):
    """The 0.625 A anchored trial uses a sphere, including in a skew slab cell."""
    from turbomace import _core

    calc, atoms, inner = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", "1")
    outer = calc.neighbors._ref
    atoms.pbc[2] = False
    atoms.cell[2, 0] += .2
    atoms.cell[2, 2] *= 1.1
    outer.update(cell=atoms.cell.array.copy(), pbc=atoms.pbc.copy())
    outer.pop("ase_signature", None)
    inner["contained"] = .625
    calc.neighbors._small_motion = _core._skin_fixed_motion
    calc.model._skin_rec["h_out"]["w"][0] = np.eye(3)
    atoms.positions[-1] = inner["pos"][-1] + .17
    assert calc._short_ase(atoms, ["forces"])
    np.testing.assert_array_equal(calc.results["stress"], np.array([1., 1., 1., 0., 0., 0.]) / atoms.get_volume())
    atoms.positions[-1] = inner["pos"][-1] + .19
    assert not calc._short_ase(atoms, ["forces"])
    assert calc.model.engine.compute_io.call_count == 2


@pytest.mark.parametrize("failure", ["snapshot", "finish"])
@pytest.mark.parametrize("short", ["0", "1"])
def test_ase_finishes_before_publishing_results(restaging, monkeypatch, failure, short):
    calc, atoms, _ = restaging
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    engine = calc.model.engine
    previous = calc.results
    expected = dict(previous)
    atoms.calc = calc
    atoms.positions[-1, 0] += .001
    calc.model._skin_rec["h_out"]["e"][0] = 42.
    if failure == "snapshot":
        monkeypatch.setattr(calc, "_snapshot", Mock(side_effect=RuntimeError(failure)))
    else:
        engine.finish_io.side_effect = RuntimeError(failure)
    with pytest.raises(RuntimeError, match=failure):
        calc.calculate(atoms)
    assert engine.compute_io.call_count == engine.finish_io.call_count == 2
    assert all(previous[k] is v for k, v in expected.items())
    assert calc.atoms is None and not calc.results and calc.check_state(atoms)
    with pytest.raises(RuntimeError, match=failure):
        atoms.get_forces()
    assert engine.compute_io.call_count == engine.finish_io.call_count == 3
    if failure == "finish":
        engine.finish_io.side_effect = None
        assert atoms.get_potential_energy() == 42.
        assert calc.model.prepare_graph.call_count == 2
        assert engine.compute_io.call_count == engine.finish_io.call_count == 4


@pytest.mark.parametrize("short", ["0", "1"])
def test_direct_calculation_invalidates_optional_results(staged, monkeypatch, short):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    previous = calc.results
    previous["energies"] = np.ones(len(atoms))
    previous["stresses"] = np.ones((len(atoms), 6))
    calc.calculate(atoms, system_changes=[])
    assert "energies" in calc.results and "stresses" in calc.results
    atoms.positions[-1, 0] += .001
    calc.calculate(atoms)
    assert "energies" not in calc.results and "stresses" not in calc.results
    assert "energies" in previous and "stresses" in previous


@pytest.mark.parametrize("delay,skin", [(15, 1.), (255, 1.), (255, 2.)])
def test_short_io_preserves_pending_trial(staged, monkeypatch, delay, skin):
    """A hit advances the trial exactly once. A fallback leaves it to the normal path."""
    calc, atoms, inner = staged
    calc.neighbors.skin = skin
    outer = calc.neighbors._ref
    outer.update(version=inner["version"], pos=atoms.positions.copy(), inner=delay - 2, inner_delay=delay,
                 condition=1., roundoff=1.e-12, position_scale=np.abs(atoms.positions).max())
    calc.neighbors._small_motion = Mock(side_effect=AssertionError("used inner test on nominal list"))
    atoms.positions[-1, 0] += .5 * skin - .01
    assert calc._short_ase(atoms, ["forces"])
    assert outer["inner"] == delay - 1
    atoms.positions[-1, 0] = outer["pos"][-1, 0] + .5 * skin - 1.e-13
    assert not calc._short_ase(atoms, ["forces"])  # within the roundoff guard
    atoms.positions[:] = outer["pos"]
    with monkeypatch.context() as ctx:
        ctx.setattr(calc.model, "_launch_fixed_ase", Mock(return_value=None))
        assert not calc._short_ase(atoms, ["forces"])
    assert outer["inner"] == delay - 1
    assert calc._short_ase(atoms, ["forces"])
    assert outer["inner"] == delay
    assert not calc._short_ase(atoms, ["forces"])
    assert outer["inner"] == delay


def test_short_io_after_inner_trial(staged):
    calc, atoms, inner = staged
    outer = calc.neighbors._ref
    outer.update(version=inner["version"], pos=atoms.positions.copy(), inner=None, contained=.97)
    assert calc._short_ase(atoms, ["forces"])
    calc.neighbors._small_motion.assert_called_with(atoms.positions, outer["pos"], .97)
    assert outer["inner"] is None
    outer["shell"] = Mock()
    assert not calc._short_ase(atoms, ["forces"])
    outer["shell"].assert_not_called()


@pytest.mark.parametrize("short", ["0", "1"])
def test_notice_callback_cannot_overwrite_pending_output(staged, monkeypatch, short):
    import warnings

    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    model = calc.model
    peer = TurboMACECalculator(model, neighbor_backend="native")
    peer.neighbors = calc.neighbors
    moved = atoms.copy()
    moved.positions[-1, 0] += .001
    model.engine.notices = ["test engine notice"]
    model._warned = set()
    seen = []

    def nested(message, *args, **kwargs):
        seen.append(str(message))
        with pytest.raises(RuntimeError, match="pending"):
            peer.calculate(moved)
        with pytest.raises(RuntimeError, match="pending"):
            model.compute(moved)

    with warnings.catch_warnings(), monkeypatch.context() as ctx:
        warnings.simplefilter("always")
        ctx.setattr(warnings, "showwarning", nested)
        calc.calculate(atoms)
    assert seen == model.engine.notices
    assert calc.results["energy"] == 1.
    np.testing.assert_array_equal(calc.results["forces"], np.zeros_like(atoms.positions))
    np.testing.assert_array_equal(calc.results["stress"], np.zeros(6))
    assert model.engine.compute_io.call_count == 2
    peer.calculate(moved)
    assert model.engine.compute_io.call_count == 3


@pytest.mark.parametrize("slots", ["input", "output"])
def test_io_growth_failure_keeps_matching_buffers(slots):
    """Retry the previous shape after allocating the host buffer but failing on device."""
    from turbomace._cuda_io import CudaIO

    # CPU tensors exercise the actual cached views and copies.
    fail = False

    def allocate(size, *, dtype, pin_memory=False, device=None):
        if fail and device is not None:
            raise torch.cuda.OutOfMemoryError("simulated allocation failure")
        return torch.zeros(size, dtype=dtype, device="cpu")

    io = CudaIO("cuda:0")
    stream = Mock()
    io.torch = SimpleNamespace(empty=allocate, float64=torch.float64, uint8=torch.uint8,
                               cuda=SimpleNamespace(current_stream=lambda _: stream))
    if slots == "input":
        io._grow_in(32)
        host, dev = io._in_host, io._in_dev
        fail = True
        with pytest.raises(torch.cuda.OutOfMemoryError):
            io._grow_in(8192)
        assert io._in_host is host and io._in_dev is dev
        assert np.shares_memory(io._in_np, host.numpy())
        return
    io.outputs(12, 1, True, True, cached=True)
    io.fetch(cached=True)
    fail = True
    with pytest.raises(torch.cuda.OutOfMemoryError):
        io.outputs(2048, 1, True, True, cached=True)
    fail = False
    for n in (12, 2048, 12):
        outputs = io.outputs(n, 1, True, True, cached=True)
        for i, view in enumerate(outputs.values(), start=1):
            view.fill_(i + n)
        result = io.fetch(cached=True)
        for name, view in outputs.items():
            np.testing.assert_array_equal(result[name], view.numpy())


def test_device_layout_rejects_same_pointer_changes():
    from turbomace.model import _device_layout

    device = torch.device("cpu")
    arrays = [torch.zeros(n, dtype=torch.int32) for n in [4, 4, 7, 7]]
    shifts = torch.zeros(7, 3, dtype=torch.float64)
    arrays.append(shifts)
    assert _device_layout(arrays, device, 4, 7)
    for a in arrays[:-1]:
        shape = a.shape
        a.unsqueeze_(1)
        assert not _device_layout(arrays, device, 4, 7)
        a.squeeze_(1)
        assert a.shape == shape
    address = shifts.data_ptr()
    shifts.as_strided_(shifts.shape, (1, 7))
    assert shifts.data_ptr() == address
    assert not _device_layout(arrays, device, 4, 7)


@pytest.mark.parametrize("short", ["0", "1"])
def test_finish_cannot_overwrite_pending_ase_output(staged, monkeypatch, short):
    calc, atoms, _ = staged
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    model = calc.model
    peer = TurboMACECalculator(model, neighbor_backend="native")
    peer.neighbors = calc.neighbors
    moved = atoms.copy()
    moved.positions[0, 0] += .01

    def compute(*args):
        rec = model._skin_rec
        rec["h_out"]["e"][0] = rec["h_pos"][0, 0]

    def finish(*args):
        # Another caller can run while finish_io releases the GIL.
        model.engine.finish_io.side_effect = None
        with pytest.raises(RuntimeError, match="pending"):
            peer.calculate(moved)

    model.engine.compute_io.side_effect = compute
    model.engine.finish_io.side_effect = finish
    calc.calculate(atoms)
    assert calc.results["energy"] == atoms.positions[0, 0]
    peer.calculate(moved)
    assert peer.results["energy"] == moved.positions[0, 0]
