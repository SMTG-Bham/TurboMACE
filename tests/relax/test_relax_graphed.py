"""Padded CUDA-graph replay of the relaxation's per-step algebra (TM_PY_GRAPH_PAD, W4).

The L-BFGS step, the two-loop recursion of other optimisers and ExpCell's per-system cell algebra replay as CUDA graphs
(``turbomace._graphed``) on batches padded to bucket sizes, so a refill that changes the batch's shape mostly reuses a captured graph. The L-BFGS step keeps its
bits (the padding rows are one never-live system; ``test_relax.py::test_graphed_lbfgs_step_is_bit_identical`` runs shapes
that share a bucket); the per-system cell algebra agrees to rounding, as for any other batch size.
"""

import pytest
import torch

from turbomace import _graphed
from turbomace._graphed import bucket, pad0
from turbomace.relax import ExpCell

torch.set_default_dtype(torch.float64)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def close(a, b):
    assert torch.allclose(a, b, rtol=1e-13, atol=1e-14), float((a - b).abs().max())


def test_bucket_sizes():
    assert [bucket(n) for n in (1, 16, 17, 31, 32, 33, 100, 1000, 2047, 2048)] == \
        [16, 16, 18, 32, 32, 36, 104, 1024, 2048, 2048]
    for n in range(1, 5000):
        b = bucket(n)
        assert n <= b <= max(16, 1.125 * n + 1)


def test_pad0():
    t = torch.arange(6.0).view(2, 3)
    assert torch.equal(pad0(t, 2), t)
    assert torch.equal(pad0(t, 4), torch.cat([t, torch.zeros(2, 3)]))
    assert torch.equal(pad0(t, 3, torch.ones(())), torch.cat([t, torch.ones(1, 3)]))
    assert torch.equal(pad0(t, 5, dim=1), torch.cat([t, torch.zeros(2, 2)], 1))
    assert pad0(torch.ones(2, dtype=torch.bool), 4).tolist() == [True, True, False, False]


@pytest.mark.parametrize("name", ["ExpCell", "FrechetCell", "UnitCell", "StrainCell"])
def test_graph_step_owns_strain_mask(monkeypatch, name):
    """Run the replay body on CPU. Its mask must already be on the device and live as long as the step."""
    from types import SimpleNamespace

    import numpy as np

    from turbomace import neighbors, relax
    from turbomace.relax import driver
    from turbomace.relax._stepgraph import GraphStep

    class Pool:
        warm = set()

        def capture(self, fn, warm):
            return SimpleNamespace(replay=fn)

    monkeypatch.setattr(_graphed, "run_pool", lambda owner, dev: Pool())
    cell = getattr(relax, name)(mask=[1, 0, 0, 0, 0, 0])
    opt = relax.GradientDescent()
    item = driver._Item(0, np.array([14]), np.zeros((1, 3)), np.eye(3) * 5, np.ones(3, bool), masses=np.ones(1))
    b = driver._Batch([item], torch.device("cpu"), cell, lambda z: z, opt, 4)
    b.nl = {"version": 1, "ref": neighbors.skin_reference(b.s, b.ref_cell, b.pbc, b.system)}
    step = GraphStep(b, opt, 0.01, 20, 5.0)
    mask = step.twin.cellf.mask
    assert isinstance(mask, torch.Tensor) and mask.device == b.s.device and mask.dtype == b.s.dtype
    assert b.cellf is cell and isinstance(cell.mask, np.ndarray)
    # The caller's filter can change while the step still holds the address of the original mask.
    cell.mask[:] = np.diag([0, 1, 0])
    step.step(dict(energy=torch.zeros_like(b.energy), forces=torch.zeros_like(b.s),
                   dE_dstrain=torch.eye(3, dtype=b.s.dtype)[None]))
    assert b.x_cell[0, 0, 0] != 0 and torch.count_nonzero(b.x_cell) == 1


def test_run_pools_go_from_run_to_run(monkeypatch):
    """A run's pool serves the next run on the same stream, never two runs at once. Large ones are let go."""
    class Run:
        pass

    class Pool:
        bytes = 0

    monkeypatch.setattr(_graphed, "_POOLS", {})
    monkeypatch.setattr(_graphed, "RunPool", lambda device: Pool())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    stream = 1
    a, b = Run(), Run()
    first, second = (_graphed.run_pool(run, "cuda:0") for run in (a, b))
    assert first is not second
    del a
    a = Run()
    assert _graphed.run_pool(a, "cuda:0") is first
    del a, b
    stream, c = 2, Run()
    assert _graphed.run_pool(c, "cuda:0") not in (first, second)
    stream, d, e, f = 1, Run(), Run(), Run()
    first.bytes = _graphed._KEEP_BYTES + 1
    got = [_graphed.run_pool(run, "cuda:0") for run in (d, e)]
    assert first in got and second in got
    del d, e
    assert _graphed.run_pool(f, "cuda:0") is second
    g = Run()
    assert _graphed.run_pool(g, "cuda:0") not in (first, second)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, needs_cuda])])
def test_replayed_two_loop_keeps_its_bits(device, monkeypatch):
    """Both loops of the recursion on padded batches (on CUDA as graphs, replayed for the later batches of a bucket) give
    the bits of the loops on the batch as it is, with histories of any age and with a metric that works on the host."""
    from turbomace.relax import optimizers

    if device == "cpu":  # the padding alone
        monkeypatch.setattr(optimizers, "padding_on", lambda t: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    g = torch.Generator().manual_seed(4)
    calls = []
    graphed_core = optimizers._graphed_core
    monkeypatch.setattr(optimizers, "_graphed_core", lambda *a: calls.append(a[2]) or graphed_core(*a))
    for counts in ((3, 5), (4,), (3, 5), (2, 2, 6), (1, 6, 2)):
        R, S, m = sum(counts), len(counts), 4
        row_sys = torch.repeat_interleave(torch.arange(S), torch.tensor(counts)).to(device)
        lay = optimizers.Layout(row_sys, S, row_sys, max(counts))
        s, y = torch.randn((2, m, R, 3), generator=g).to(device)
        rho, valid = torch.rand((m, S), generator=g).to(device), (torch.rand((m, S), generator=g) > 0.3).to(device)
        head, grad = torch.randint(0, m, (S,), generator=g).to(device), torch.randn((R, 3), generator=g).to(device)
        args = (lay, s, y, rho, valid, head, grad, lambda q: (q.cpu() * 0.3).to(q))
        ref = optimizers._two_loop(*args)
        assert not calls
        assert torch.equal(optimizers._two_loop(*args, lean=True), ref)
        assert torch.equal(optimizers._two_loop(*args, replay=True), ref)
        assert len(calls) == 2 and calls.pop() == calls.pop() > S


@pytest.mark.cuda
@needs_cuda
def test_replayed_surrogate_steps_keep_their_bits():
    """GPMin's minimisation of its surrogate, replayed in parts, gives the bits of its operations run one by one."""
    from turbomace.relax import GPMin, gpmin

    g = torch.Generator().manual_seed(6)
    for S, M, D in ((1, 5, 12), (3, 4, 9), (1, 5, 12)):
        x, X, aG = (torch.randn(shape, generator=g).cuda() for shape in ((S, D), (S, M, D), (S, M, D)))
        args = (x, 0.1 * X, torch.zeros(S).cuda(), torch.randn((S, M), generator=g).cuda(), aG)
        opt = GPMin(inner_steps=25)
        out = opt._minimise(*args)
        replay, gpmin._minimise_steps = gpmin._minimise_steps, gpmin._minimise_steps.fn
        try:
            assert torch.equal(out, opt._minimise(*args))
        finally:
            gpmin._minimise_steps = replay
        assert not torch.equal(out, x)


@pytest.mark.cuda
@needs_cuda
def test_padded_graphed_cell_algebra():
    """ExpCell's geometry and gradients on CUDA (padded graphs) agree with the eager operations on the unpadded batch to
    rounding (the padded batch size can change the order of torch's per-system 3x3 reductions, as any other batch size
    does), and bit for bit with the eager operations on the same padded batch; for batch sizes that share a bucket
    (one graph replayed with stale padding) and with a pressure."""
    from turbomace._graphed import SYS_STEPS
    from turbomace.relax.cell import det33
    from turbomace.relax.filters import _exp_forces, _exp_geometry, _VariableCell

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(5)
    for pressure in (0.0, 0.01):
        filt = ExpCell(pressure=pressure)
        for S in (3, 5, 17, 3, 12):
            counts = torch.randint(2, 9, (S,), generator=g)
            system = torch.repeat_interleave(torch.arange(S), counts).to(dev)
            cf = counts.to(torch.float64).to(dev)
            x_cell = (0.05 * torch.randn((S, 3, 3), generator=g)).to(dev) * cf.view(-1, 1, 1)
            ref = (torch.eye(3) * 5 + 0.3 * torch.randn((S, 3, 3), generator=g)).to(dev)
            s = torch.randn((int(counts.sum()), 3), generator=g).to(dev)
            for _ in range(2):  # the first call with a signature captures, the second replays
                pos, cell = filt.geometry(s, x_cell, ref, cf, system)
                pos0, cell0 = _VariableCell.geometry(filt, s, x_cell, ref, cf, system)
                close(pos, pos0)
                close(cell, cell0)
                dE = torch.randn((S, 3, 3), generator=g).to(dev)
                forces = torch.randn_like(s)
                cf_, fa, vol = filt.gradients(x_cell, cf, cell, forces, dE, system)
                vol0 = det33(cell).abs()
                cf0, f_def0 = filt._cell_forces(x_cell, cf, dE, vol0)
                close(vol, vol0)
                close(cf_, cf0)
                close(fa, torch.einsum("ni,nij->nj", forces, f_def0[system]))
                # graph replay against the same function run op by op on the same padded inputs: same bits
                Sb = bucket(S, SYS_STEPS)
                eye = torch.eye(3, dtype=x_cell.dtype, device=dev)
                args = (pad0(x_cell, Sb), pad0(cf, Sb, cf.new_ones(())), pad0(ref, Sb, eye))
                for a, b in zip(_exp_geometry(*args), _exp_geometry.fn(*args)):
                    assert torch.equal(a, b)
                args = (float(pressure), pad0(x_cell, Sb), pad0(cf, Sb, cf.new_ones(())), pad0(dE, Sb),
                        pad0(cell, Sb, eye))
                for a, b in zip(_exp_forces(*args), _exp_forces.fn(*args)):
                    assert torch.equal(a, b)


@pytest.mark.cuda
@needs_cuda
def test_constrained_cell_runs_eagerly():
    """A masked ExpCell builds its projection from host data, which a capture cannot: it runs op by op (and agrees
    with the eager path trivially)."""
    from turbomace._graphed import padding_on

    filt = ExpCell(mask=[1, 1, 1, 0, 0, 0])
    x = torch.zeros((2, 3, 3), device="cuda")
    assert not filt._graph_systems(x) and ExpCell()._graph_systems(x) == padding_on(x)


@pytest.mark.cuda
@needs_cuda
def test_graphed_recaptures_after_a_device_loses_its_last_graph():
    """The graph cache is shared by every device, so evictions for one device can destroy all the graphs of another.
    A capture into the old pool would then hit torch's ``use_count > 0`` allocator assert; a device without
    a cached graph captures into a fresh pool. Emptying the cache reproduces that state on one device."""
    from turbomace._graphed import graphed

    @graphed(max_entries=2)
    def step(x, y):
        return (x * 2 + y).sin()

    dev = torch.device("cuda")
    x, y = torch.rand(64, device=dev), torch.rand(64, device=dev)
    ref = (x * 2 + y).sin()
    for _ in range(3):  # run, capture, replay
        close(step(x, y), ref)
    step.cache.clear()  # the device's last graph is gone, its pool's blocks are still cached
    for n in (64, 32, 16):  # captures again, then evicts on later shapes
        a, b = x[:n].clone(), y[:n].clone()
        for _ in range(3):
            close(step(a, b), ref[:n])
