"""CUDA ``compute_graph`` on one topology called repeatedly (#761): the device index cache of a non-negative version
and :meth:`TurboMACE.device_graph` (device-resident arrays read in place) give the bits of a fresh call (version -1,
every array copied, graph rebuilt) at moved positions, after a cell change under the same version, and when the cache
must be dropped (another version, size, topology, cell or periodicity, other engine users in between)."""

import dataclasses

import numpy as np
import pytest
import torch
from ase.build import bulk, molecule

from support.devices import requires_cuda
from turbomace import next_graph_version
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module", params=["fp32", "fp64"])
def model(request):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)), device="cuda", precision=request.param)


def _atoms(rep=(2, 2, 2), seed=1):
    rng = np.random.default_rng(seed)
    a = bulk("C", "diamond", a=3.57, cubic=True) * rep
    a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
    a.rattle(0.1, seed=seed)
    return a


def _same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


def _fresh(model, g, **kw):
    """The reference: every array copied again and the engine's graph rebuilt (version -1)."""
    return model.compute_graph(dataclasses.replace(g, version=-1), **kw)


def _graph(model, atoms):
    g, _, _ = build_graph(atoms if isinstance(atoms, list) else [atoms], model.r_max, model.species_of)
    return g


@pytest.mark.parametrize("structures", ["one", "batch"])
def test_repeated_calls_at_moved_positions(model, structures):
    atoms = _atoms() if structures == "one" else [_atoms(), _atoms((3, 2, 2), 2), molecule("CH3CH2OH")]
    g = _graph(model, atoms)
    gv = dataclasses.replace(g, version=next_graph_version())  # host arrays, a version: index cache
    dg = model.device_graph(g)  # device arrays, host positions assigned each step
    dt = model.device_graph(g)  # device arrays, positions overwritten in place
    assert isinstance(dg.sender, torch.Tensor) and dg.sender.is_cuda and dg.version >= 0
    key = (gv.version, len(g.positions), len(g.sender), g.n_systems)
    rng = np.random.default_rng(4)
    base = g.positions.copy()
    for step in range(5):
        pos = base + rng.uniform(-0.02, 0.02, size=base.shape)
        g.positions = gv.positions = dg.positions = pos
        dt.positions.copy_(torch.from_numpy(pos))
        want = _fresh(model, g)
        assert model._graph_cache.key is None  # a negative version keeps nothing
        _same(model.compute_graph(gv), want)
        held = model._graph_cache.arrays
        assert model._graph_cache.key == key and held is not None
        _same(model.compute_graph(gv), want)  # from the cache
        assert model._graph_cache.arrays is held
        _same(model.compute_graph(dg), want)
        assert model._graph_cache.key is None  # device index arrays: the cache is dropped
        _same(model.compute_graph(dt), want)
        _same(model.compute_graph(dt, forces=False, virial=False), _fresh(model, g, forces=False, virial=False))


def test_shifts_are_read_every_call(model):
    """A cell change under the same version (positions and Cartesian shifts scaled) is not served from the cache."""
    a = _atoms()
    g = _graph(model, a)
    gv = dataclasses.replace(g, version=next_graph_version())
    dg = model.device_graph(g)
    _same(model.compute_graph(gv), _fresh(model, g))
    for s in (1.001, 0.998):
        g.positions = gv.positions = dg.positions = g.positions * s
        g.shifts = gv.shifts = g.shifts * s
        dg.shifts = torch.as_tensor(g.shifts, device=dg.shifts.device)
        want = _fresh(model, g)
        _same(model.compute_graph(gv), want)
        _same(model.compute_graph(dg), want)
    gv.shifts = gv.shifts.copy()
    gv.shifts *= 1.002  # in place, same array object
    g.shifts = gv.shifts.copy()
    _same(model.compute_graph(gv), _fresh(model, g))


def test_cache_follows_the_graph(model):
    """Graphs of another version, size, topology (permuted atoms: same counts), cell or periodicity, called in turn:
    each call gives its fresh bits and the cache holds the last graph's key."""
    a = _atoms()
    perm = np.random.default_rng(6).permutation(len(a))
    slab = a.copy()
    slab.pbc = (True, True, False)
    strained = a.copy()
    strained.set_cell(a.cell * 1.01, scale_atoms=True)
    cases = [a, _atoms((3, 2, 2), 2), a[perm], slab, strained, [a, a[perm]]]
    graphs = [dataclasses.replace(_graph(model, x), version=next_graph_version()) for x in cases]
    assert len(graphs[0].sender) == len(graphs[2].sender)  # same counts, other arrays
    wants = [_fresh(model, g) for g in graphs]
    for i in [0, 1, 0, 2, 0, 3, 4, 3, 5, 0, 5]:
        g = graphs[i]
        _same(model.compute_graph(g), wants[i])
        assert model._graph_cache.key == (g.version, len(g.positions), len(g.sender), g.n_systems)


def test_other_engine_users_in_between(model):
    """The ASE calculator (engine-owned graph) and compute() replace the engine's graph between cached calls."""
    from turbomace.ase import TurboMACECalculator

    a, b = _atoms(), _atoms((3, 2, 2), 2)
    g = _graph(model, a)
    gv = dataclasses.replace(g, version=next_graph_version())
    dg = model.device_graph(g)
    want = _fresh(model, g)
    b.calc = TurboMACECalculator(model)
    for step in range(3):
        _same(model.compute_graph(gv), want)
        _same(model.compute_graph(dg), want)
        b.positions = b.positions + 0.001
        b.get_forces()
        _same(model.compute_graph(gv), want)
        model.compute(a)
        _same(model.compute_graph(dg), want)
        model.compute([a, b])


def test_device_graph_on_the_per_array_paths(model, monkeypatch):
    """node_energy and TM_PACKED_IO=0 take compute_graph's per-array path: device arrays there too."""
    g = _graph(model, [_atoms(), molecule("CH3CH2OH")])
    dg = model.device_graph(g)
    _same(model.compute_graph(dg, node_energy=True), _fresh(model, g, node_energy=True))
    monkeypatch.setenv("TM_PACKED_IO", "0")
    _same(model.compute_graph(dg), _fresh(model, g))
    gv = dataclasses.replace(g, version=next_graph_version())
    _same(model.compute_graph(gv), _fresh(model, g))


def test_device_graph_geometry_flag_after_replay(model):
    """The folded energy block must publish errors on every replay and clear them on recovery."""
    g = _graph(model, _atoms((4, 4, 4)))
    dg = model.device_graph(g)
    dg.positions = g.positions.copy()
    for _ in range(4):
        model.compute_graph(dg)
    dg.positions[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.compute_graph(dg)
    dg.positions[:] = g.positions
    for _ in range(4):
        assert np.isfinite(model.compute_graph(dg)["forces"]).all()
    shift = dg.shifts[0, 0].clone()
    dg.shifts[0, 0] = torch.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.compute_graph(dg)
    dg.shifts[0, 0] = shift
    assert np.isfinite(model.compute_graph(dg)["dE_dstrain"]).all()


@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_graph_replay_at_packed_output_limit(monkeypatch, precision):
    """Switch between packed and staged output sizes and recover from an invalid frame."""
    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("mapped host output requires SM80 or SM100")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_STATIC_IO", "1")
    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    model = load(export_model(make_model(seed=3)), device="cuda", precision=precision)
    sizes = (768, 769, 1279, 1280, 1281, 512) if torch.cuda.get_device_capability() == (10, 0) else (768, 769, 512)
    for n in sizes:
        g = _graph(model, _atoms((6, 6, 5))[:n])
        dg = model.device_graph(g, repeated=False)
        for _ in range(4):
            dg.positions = g.positions.copy()
            good = model.compute_graph(dg, forces=True, virial=True)
        dg.positions[0, 0] = np.nan
        with pytest.raises(RuntimeError, match="nonfinite"):
            model.compute_graph(dg, forces=True, virial=True)
        dg.positions[:] = g.positions
        recovered = model.compute_graph(dg, forces=True, virial=True)
        for key in ("energy", "forces", "dE_dstrain"):
            np.testing.assert_allclose(recovered[key], good[key], atol=2e-5, rtol=2e-5)


def test_skin_replay_switches_pinned_buffers(model, monkeypatch):
    """Keep a displaced ASE result valid after changing pinned buffers and replaying another graph."""
    from ase.stress import full_3x3_to_voigt_6_stress
    from turbomace.ase import TurboMACECalculator

    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    monkeypatch.setenv("TM_STATIC_IO", "1")
    a = _atoms()
    calc = TurboMACECalculator(model)
    frames = a.positions + np.random.default_rng(16).uniform(-.003, .003, (10, len(a), 3))
    expected = []
    for frame in frames:
        a.positions[:] = frame
        ref = model.compute(a, skin=0, forces=True, stress=True)
        expected.append(dict(ref, stress=full_3x3_to_voigt_6_stress(ref["stress"])))

    retained = []
    for i, frame in enumerate(frames):
        if i == 4:
            io = model._cuda_io
            old = io._out_host
            old.fill_(float("nan"))
            io._out_host = torch.empty_like(old, pin_memory=True)
            io._out_np = io._out_host.numpy()
            io._fetch_n = io._fetch_slices = None
        if i == 7:
            other = _graph(model, _atoms((3, 2, 2)))
            model.compute_graph(model.device_graph(other, repeated=False))
        a.positions[:] = frame
        calc.calculate(a, properties=["energy", "forces", "stress"])
        retained.append(calc.results.copy())
    for result, want in zip(retained, expected):
        for key in ("energy", "forces", "stress"):
            np.testing.assert_allclose(result[key], want[key], rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("fail", [False, True])
def test_ase_finish_io_follows_engine_device(model, monkeypatch, fail):
    """Drain the original default stream even if copying the atoms switched GPUs."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    from turbomace.ase import TurboMACECalculator

    for name in ("TM_PACKED_IO", "TM_CG_LEAN", "TM_ASE_LAUNCH_FIRST", "TM_ASE_DEVICE_LIST"):
        monkeypatch.setenv(name, "1")
    atoms = _atoms()
    calc = TurboMACECalculator(model)
    index = model._cuda_index()
    other = (index + 1) % torch.cuda.device_count()
    with torch.cuda.device(other):
        torch.cuda.synchronize()  # initialise the second device before the timed work
    with torch.cuda.device(index), torch.cuda.stream(torch.cuda.default_stream(index)):
        calc.calculate(atoms)
        assert model._skin_rec is not None and model._skin_rec["index"] == index
        expected = calc.results["forces"].copy()
        snapshot = calc._snapshot
        done = torch.cuda.Event()
        done.record()
        done.synchronize()

        def switch_device(atoms):
            snapshot(atoms)
            # A trailing event tests the stream drain even when the actual
            # model finishes before the host has completed the snapshot.
            torch.cuda._sleep(20_000_000)
            done.record()
            torch.cuda.set_device(other)
            if fail:
                raise RuntimeError("snapshot failed")

        monkeypatch.setattr(calc, "_snapshot", switch_device)
        try:
            if fail:
                with pytest.raises(RuntimeError, match="snapshot failed"):
                    calc.calculate(atoms)
                assert calc.results == {}
            else:
                calc.calculate(atoms)
            assert torch.cuda.current_device() == other
            assert done.query()
            if not fail:
                np.testing.assert_allclose(calc.results["forces"], expected, rtol=2e-5, atol=2e-5)
            monkeypatch.setattr(calc, "_snapshot", snapshot)
            calc.calculate(_atoms((3, 3, 3)))  # rebuild while the other device is current
            assert calc.neighbors._ref["dev"][0].device.index == index
            assert torch.cuda.current_device() == other
        finally:
            torch.cuda.set_device(index)
            done.synchronize()


@pytest.mark.parametrize("failure", [None, "snapshot", "notice"])
def test_staged_ase_stream_switch(model, monkeypatch, failure):
    """A callback can switch streams after submission, including on the error path."""
    from turbomace.ase import TurboMACECalculator

    for name in ("TM_PACKED_IO", "TM_ASE_LAUNCH_FIRST", "TM_ASE_DEVICE_LIST", "TM_IO_VIEWS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TM_CG_LEAN", "0")
    atoms = _atoms()
    calc = TurboMACECalculator(model)
    index = model._cuda_index()
    producer = torch.cuda.Stream(device=index)
    other = torch.cuda.Stream(device=index)
    producer.wait_stream(torch.cuda.current_stream(index))
    with torch.cuda.device(index), torch.cuda.stream(producer):
        calc.calculate(atoms)
        assert model._skin_rec is None
        expected = calc.results["forces"].copy()
        io = model._cuda_io
        done = torch.cuda.Event()
        done.record()
        done.synchronize()

        def switch_stream(*args):
            assert torch.cuda.current_stream(index) == producer
            original(*args)
            if failure == "notice":
                torch.cuda._sleep(20_000_000)
            done.record()
            torch.cuda.set_stream(other)
            if failure != "notice":
                # A copy on this stream would arrive too late for the host read.
                io._out_np.fill(np.nan)
                torch.cuda._sleep(20_000_000)
            if failure:
                raise RuntimeError(failure)

        target, name = (model, "_flush_notices") if failure == "notice" else (calc, "_snapshot")
        original = getattr(target, name)
        monkeypatch.setattr(target, name, switch_stream)
        try:
            if failure:
                with pytest.raises(RuntimeError, match=failure):
                    calc.calculate(atoms)
                assert calc.atoms is None and not calc.results
            else:
                calc.calculate(atoms)
            assert torch.cuda.current_stream(index) == other
            assert done.query()
            if failure != "notice":
                off, size, shape = io._layout["f"]
                f = io._out_np[off:off + size].reshape(shape)
                np.testing.assert_allclose(f, expected, rtol=2e-5, atol=2e-5)
            if failure is None:
                np.testing.assert_allclose(calc.results["forces"], expected, rtol=2e-5, atol=2e-5)
        finally:
            torch.cuda.set_stream(producer)
            producer.synchronize()
            other.synchronize()


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_static_plan_reuse(precision):
    """An unchanged capture can reuse storage, but changing the memory policy must prompt a fresh choice."""
    import sys

    from support.process_helpers import ROOT, python_env, run_python

    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80")
    env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_PACKED_IO": "1", "TM_GX_DEFER": "1",
                      "TM_STATIC_IO": "1", "TM_CG_LEAN": "1", "TM_SIO_EDGES": "1", "TM_PROFILE": "0",
                      "TM_DETERMINISTIC": "1", "TM_AUTO_CKPT": "0", "TM_CUDA_QUINTIC": "0"},
                     remove=("TM_SM80_STATIC_PLAN",))
    child = run_python("import sys\nfrom backends.cuda.test_cuda_compute_graph_reuse import _static_plan_check\n"
                       "_static_plan_check(sys.argv[1])", precision, env=env, cwd=ROOT,
                       options=("-S",) if sys.flags.no_site else ())
    cases = child.stderr.split("PLAN CASE ")[1:]
    assert cases, child.stderr
    for case in cases:
        assert ("cuda graph: reusing static plan" in case) == case.startswith("hit"), case


def _static_plan_check(precision):
    import sys

    from support.helpers import make_model
    from turbomace import TurboMACEWarning, load
    from turbomace.export.mace_export import export_model

    m = load(export_model(make_model(seed=3)), device="cuda", precision=precision, radial="spline")
    e = m.engine
    e.conv_ghbuf = 0
    g = _graph(m, _atoms((3, 2, 4)))
    frames = g.positions + np.random.default_rng(37).uniform(-.003, .003, (4, len(g.positions), 3))
    expected = [_fresh(m, dataclasses.replace(g, positions=p)) for p in frames]
    dg = m.device_graph(g, repeated=False)
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())

    def check(label, hit, n=4):
        print("PLAN CASE", "hit" if hit else "miss", label, file=sys.stderr, flush=True)
        for i in range(n):
            dg.positions = frames[i]
            with torch.cuda.stream(other if i % 2 else torch.cuda.current_stream()):
                actual = m.compute_graph(dg)
            for key, value in expected[i].items():
                np.testing.assert_allclose(actual[key], value, rtol=2e-5, atol=2e-5)

    check("steady", True)
    e.regrow_tiles = not e.regrow_tiles  # only the tile chooser is invalidated
    check("regrow", False, 1)
    check("regrown", True)
    e.reserve_external += 1024  # invalidates the plan without dropping the graph
    check("reserved", False, 1)
    check("steady again", True)
    e.checkpointing = True
    check("checkpoint", False)
    e.checkpointing = False
    e.tile_rows = 64
    check("tiled", False)
    e.tile_rows = 0
    e.auto_tile = False
    check("fixed", True)
    e.regrow_tiles = not e.regrow_tiles
    check("reset while fixed", False, 1)
    check("fixed again", True)
    e.release_workspace()
    check("released", False, 1)
    check("restored", True)
    m.compute_graph(dg, forces=False, virial=False)
    check("changed outputs", False, 1)
    if precision == "fp32":
        # Even a successful capture cannot reuse a plan after budget fallback.
        e.set_options(True, m.spline_tol, 1)
        print("PLAN CASE miss exact radial", file=sys.stderr, flush=True)
        with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
            for _ in range(4):
                assert np.isfinite(m.compute_graph(dg)["forces"]).all()
        assert e.memory_report()["radial_exact_planned"] > 0


def test_graph_replay_follows_pinned_output(model, monkeypatch):
    """Changing only the packed host address must redirect every output on a static replay."""
    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    monkeypatch.setenv("TM_STATIC_IO", "1")
    g = _graph(model, _atoms())
    dg = model.device_graph(g, repeated=False)
    frames = g.positions + np.random.default_rng(5).uniform(-0.002, 0.002, (6, len(g.positions), 3))
    expected = [_fresh(model, dataclasses.replace(g, positions=x)) for x in frames]
    for x, want in zip(frames[:3], expected):
        dg.positions = x
        _same(model.compute_graph(dg), want)
    rec = model._dg_rec
    old = rec["out_host"]
    old.fill_(float("nan"))
    # Keep the same device allocation and replace the host buffer only.
    io = model._cuda_io
    io._out_host = torch.empty_like(old, pin_memory=True)
    io._out_np = io._out_host.numpy()
    io._fetch_n = io._fetch_slices = None
    for x, want in zip(frames[3:], expected[3:]):
        dg.positions = x
        _same(model.compute_graph(dg), want)
        assert model._dg_rec["outs"] == rec["outs"]
        assert np.isnan(old.numpy()).all()

    # A caller requiring device results must still get them. An asynchronous
    # explicit graph call stages even when the host-only convention is requested.
    rec = model._dg_rec
    stream = torch.cuda.current_stream().cuda_stream
    for sync, out_dev in ((False, rec["outs"][0]), (False, 0), (True, rec["outs"][0])):
        np.copyto(rec["h_pos"], frames[0])
        io._out_dev.fill_(float("nan"))
        model.engine.compute_io(*rec["head"], stream, rec["in_ptr"], rec["d_pos"], rec["in_bytes"],
                                rec["out_ptr"], out_dev, rec["out_bytes"], True, 0, sync)
        if not sync:
            model.engine.finish_io(stream)
        for key, slot in (("energy", "e"), ("forces", "f"), ("dE_dstrain", "w")):
            np.testing.assert_array_equal(rec["h_out"][slot], expected[0][key])
            np.testing.assert_array_equal(io._out_views[slot].cpu().numpy(), expected[0][key])


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_extended_replay_positions(precision, monkeypatch):
    """Moved inputs and geometry errors must remain visible across the fifth call and a key change."""
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_STATIC_IO", "1")
    m = load(export_model(make_model(seed=3)), device="cuda", precision=precision)
    for n in (1280, 4096, 4097):
        atoms = _atoms((5, 4, 8) if n == 1280 else (8, 8, 9))[:n]
        atoms.set_cell(atoms.cell * (m.r_max / 3.57), scale_atoms=True)
        g = _graph(m, atoms)
        assert 0 < len(g.sender) <= 96 * n
        dg = m.device_graph(g, repeated=False)
        for i in range(7):
            g.positions[0, 0] += 0.002
            dg.positions = g.positions.copy()
            result = m.compute_graph(dg, forces=True, virial=True)
            if i == 3:
                before = result["forces"].copy()
        assert not np.array_equal(before, result["forces"])
        dg.positions[0, 0] = np.nan
        with pytest.raises(RuntimeError, match="nonfinite"):
            m.compute_graph(dg, forces=True, virial=True)
        dg.positions[:] = g.positions
        recovered = m.compute_graph(dg, forces=True, virial=True)
        fresh = _fresh(m, g, forces=True, virial=True)
        for key in ("energy", "forces", "dE_dstrain"):
            np.testing.assert_allclose(recovered[key], fresh[key], rtol=2e-5, atol=2e-5)


def test_host_launch_follows_stream_storage_and_static_io(model, monkeypatch):
    """Only host calls with the same stream and static-IO setting reuse their launch arguments."""
    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    g = _graph(model, _atoms())
    frames = g.positions + np.random.default_rng(1).uniform(-0.002, 0.002, (6, len(g.positions), 3))
    expected = [_fresh(model, dataclasses.replace(g, positions=x)) for x in frames]
    dg = model.device_graph(g, repeated=False)
    device_positions = dg.positions
    original, other = torch.cuda.current_stream(), torch.cuda.Stream()
    other.wait_stream(original)
    for i, (stream, static) in enumerate(((original, True), (original, True), (other, True),
                                           (other, False), (other, False), (original, True))):
        monkeypatch.setenv("TM_STATIC_IO", str(int(static)))
        with torch.cuda.stream(stream):
            if i == 4:
                # Same tensor with new storage, then use a device position pointer.
                old = dg.shifts.data_ptr()
                dg.shifts.set_(dg.shifts.clone())
                assert dg.shifts.data_ptr() != old
                dg.positions = device_positions
                dg.positions.copy_(torch.from_numpy(frames[i]))
            else:
                dg.positions = frames[i]
            _same(model.compute_graph(dg), expected[i])
            rec = model._dg_rec
            assert rec["ptrs"][4] == dg.shifts.data_ptr()
            if i == 4:
                assert rec["stream"] is None
            else:
                assert rec["args"][15] == stream.cuda_stream
                assert rec["args"][22] is static
                if i == 0:
                    initial = rec["args"]
                if i == 1:
                    assert rec["args"] is initial


def test_packed_fetch_uses_producer_stream():
    from turbomace._cuda_io import CudaIO

    stream = torch.cuda.Stream()
    other = torch.cuda.Stream()
    io = CudaIO(stream.device)
    views = io.outputs(64, 1, True, False)
    views["f"].fill_(-1.)
    torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        views["f"].fill_(3.)
    with torch.cuda.stream(other):
        result = io.fetch(stream)
        assert torch.cuda.current_stream() == other
    other.synchronize()
    np.testing.assert_array_equal(result["f"], 3.)


def test_device_graph_checks_same_address_strides(model, monkeypatch):
    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    g = _graph(model, _atoms())
    expected = _fresh(model, g)
    dg = model.device_graph(g, repeated=False)
    _same(model.compute_graph(dg), expected)
    shifts = dg.shifts
    before = shifts.data_ptr()
    assert model._dg_rec["ptrs"][4] == before
    original = shifts.clone()
    assert torch.count_nonzero(original)
    shifts.as_strided_(shifts.shape, (1, len(shifts))).copy_(original)
    assert shifts.data_ptr() == before and not shifts.is_contiguous()
    _same(model.compute_graph(dg), expected)


@pytest.mark.parametrize("path", ["graph", "checked", "atoms"])
@pytest.mark.parametrize("fail", [False, True])
def test_packed_call_follows_producer_after_notice(model, monkeypatch, path, fail):
    monkeypatch.setenv("TM_PACKED_IO", "1")
    monkeypatch.setenv("TM_CG_LEAN", "0" if path == "checked" else "1")
    a = _atoms((3, 3, 3))
    g = _graph(model, a)

    def evaluate():
        return model.compute(a, skin=0.) if path == "atoms" else model.compute_graph(g)

    producer = torch.cuda.Stream(device=model._cuda_index())
    other = torch.cuda.Stream(device=model._cuda_index())
    producer.wait_stream(torch.cuda.current_stream(model._cuda_index()))
    with torch.cuda.stream(producer):
        expected = evaluate()
        done = torch.cuda.Event()
        done.record()
        done.synchronize()
        notice = model._flush_notices

        def switch():
            notice()
            if torch.cuda.current_stream(producer.device) == other:
                return
            torch.cuda._sleep(20_000_000)
            done.record()
            torch.cuda.set_stream(other)
            if fail:
                raise RuntimeError("test notice callback")

        monkeypatch.setattr(model, "_flush_notices", switch)
        try:
            if fail:
                with pytest.raises(RuntimeError, match="test notice callback"):
                    evaluate()
            else:
                actual = evaluate()
            assert torch.cuda.current_stream(producer.device) == other
            assert done.query()
            if not fail:
                for key, value in actual.items():
                    np.testing.assert_allclose(value, expected[key], rtol=2e-5, atol=2e-5)
        finally:
            torch.cuda.set_stream(producer)
            producer.synchronize()
            other.synchronize()
