"""Distributed cell and optimiser operations against the single-system equations."""

import math

import numpy as np
import pytest
import torch

from support.thread_comm import run_ok
from turbomace.relax import ExpCell, FrechetCell
from turbomace.relax.cell import MAX_LOG_STRAIN, VOLUME_RANGE, cell_gradient, expm


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


@pytest.mark.parametrize("filt", [
    ExpCell(mask=[True, False, True, True, False, True]), ExpCell(constant_volume=True),
    FrechetCell(pressure=-0.01, cell_factor=0.75), FrechetCell(cell_factor=5.0, hydrostatic_strain=True),
])
def test_distributed_filter_operations_preserve_single_system_equations(filt):
    rng = np.random.default_rng(19)
    counts = tensor([12.0])
    scale = float(filt.row_scale(counts)[0])
    x = filt.project(tensor(rng.normal(scale=0.1, size=(3, 3)))) * scale
    log_f = x / scale
    deformation = expm(log_f[None])[0]
    torch.testing.assert_close(filt.deformation(x[None], counts)[0], deformation, rtol=0, atol=0)
    cell = tensor([[5.0, 0.3, 0.0], [0.0, 6.0, 0.2], [0.0, 0.0, 7.0]]) @ deformation.T
    # The distributed path deliberately keeps its host NumPy determinant, including its rounding.
    volume = abs(float(np.linalg.det(cell.numpy())))
    stress = tensor(rng.normal(scale=0.002, size=(3, 3)))
    virial = stress * volume
    expected = filt.project(-cell_gradient(log_f[None], deformation[None], virial[None],
                                           tensor([volume]), filt.pressure)[0] / scale)
    got, f_def = filt._cell_forces(x[None], counts, virial[None], tensor([volume]))
    torch.testing.assert_close(got[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(f_def[0], deformation, rtol=0, atol=0)
    dx = tensor(rng.normal(scale=3.0, size=(3, 3))) * scale
    old_step = x + filt.project(dx)
    limit = MAX_LOG_STRAIN * scale
    old_step = filt.project(torch.maximum(torch.minimum(old_step, torch.full_like(old_step, limit)),
                                         torch.full_like(old_step, -limit)))
    new_step = filt._project_step(x[None], dx[None], filt.row_scale(counts).view(-1, 1, 1))[0]
    torch.testing.assert_close(new_step, old_step, rtol=0, atol=0)


def test_distributed_column_sums_are_reduced_over_the_ranks():
    from turbomace.domain_decomposition.relax import DistLayout

    class TwoEqualRanks:
        def allreduce(self, x, op="sum"):
            assert x.is_contiguous()  # the transports take one block of memory
            x.mul_(2)

    index = torch.zeros(7, dtype=torch.int64)
    lay = DistLayout(index, 1, torch.arange(7), 7, comm=TwoEqualRanks())
    values = torch.tensor(np.random.default_rng(5).normal(size=(3, 7)))
    torch.testing.assert_close(lay.scols(values), 2 * values.sum(1, keepdim=True), rtol=0, atol=1e-15)


@pytest.mark.parametrize("memory", [1, 4, 20])
def test_compact_lbfgs_collective_schedule(monkeypatch, memory):
    """Check each rank in isolation before using a transport. Even the three cell rows alone can change the
    local memory policy. Empty ranks still participate in both reductions."""
    from turbomace.domain_decomposition.relax import _layout
    from turbomace.relax import optimizers as opt

    monkeypatch.setenv("TM_LBFGS_COMPACT", "1")
    monkeypatch.delenv("TM_LBFGS_LEAN", raising=False)
    monkeypatch.setattr(opt, "_LBFGS_LEAN_ROWS", 5)

    class Recorder:
        def allreduce(self, t, op="sum"):
            assert t.is_contiguous()
            trace.append((op, t.dtype, tuple(t.shape)))

    for rows in (0, 2, 2 + 3, 9):
        trace = []
        x = torch.ones((rows, 3), dtype=torch.float64)
        alg = opt.LBFGS(memory=memory)
        st = alg.new_state(rows, 1, max(rows, 1), x)
        alg.step(st, _layout(Recorder(), rows, x.device), x, -x, torch.tensor([True]))
        assert trace == [("sum", x.dtype, (4, memory, 1)), ("max", x.dtype, (1,))]


def test_compact_lbfgs_mixed_memory_policies_and_migration(monkeypatch):
    """Vary ownership through ring wrap, negative curvature and an empty rank. The cell stays on rank zero."""
    from turbomace.domain_decomposition.relax import _layout, join_rows, split_rows
    from turbomace.relax import optimizers as opt

    monkeypatch.setenv("TM_LBFGS_COMPACT", "1")
    monkeypatch.delenv("TM_LBFGS_LEAN", raising=False)
    monkeypatch.setattr(opt, "_LBFGS_LEAN_ROWS", 5)
    alg = opt.LBFGS(memory=3, maxstep=0.01)
    lay = opt.Layout(torch.zeros(8, dtype=torch.int64), 1, torch.arange(8), 8)
    x = torch.randn((8, 3), generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    live = torch.tensor([True])
    ref = alg.new_state(8, 1, 8, x)
    st = alg.new_state(8, 1, 8, x)
    for i, cut in enumerate([2, 5, 0, 1, 4, 2, 3, 5, 0]):
        f = -x * (1 + x.square())
        if i == 4:
            f = -st["prev_g"] + (x - st["prev_x"])  # reject the new pair
        atom, cell = split_rows(alg.tags, st, 5)
        _, empty = split_rows(alg.tags, st, 8)

        def step(rank, comm):
            part = slice(0, cut) if rank == 0 else slice(cut, 5)
            rows = list(range(5))[part] + ([5, 6, 7] if rank == 0 else [])
            local = st.copy()
            join_rows(alg.tags, local, {k: v[part] for k, v in atom.items()}, cell if rank == 0 else empty)
            dx = alg.step(local, _layout(comm, len(rows), x.device), x[rows], f[rows], live)
            return rows, dx, local

        parts = run_ok(2, step)
        want = alg.step(ref, lay, x, f, live)
        dx = torch.empty_like(x)
        for rows, move, local in parts:
            dx[rows] = move
            for key, tag in alg.tags.items():
                if tag == "row":
                    st[key][rows] = local[key]
                elif tag == "hist_row":
                    st[key][:, rows] = local[key]
                else:
                    torch.testing.assert_close(local[key], ref[key], rtol=1e-11, atol=1e-13)
                    st[key] = local[key]
        torch.testing.assert_close(st, ref, rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(dx, want, rtol=1e-11, atol=1e-13)
        x = x + dx


@pytest.mark.parametrize("boundary", VOLUME_RANGE)
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_distributed_volume_boundary_decision_is_unchanged(boundary, direction):
    filt = FrechetCell(cell_factor=0.75)
    counts = torch.tensor([12.0], dtype=torch.float64)
    scale = float(filt.row_scale(counts)[0])
    trace = math.log(boundary)
    if direction:
        trace = np.nextafter(trace, math.inf if direction > 0 else -math.inf)
    x = torch.zeros((3, 3), dtype=torch.float64)
    dx = x.clone()
    dx[0, 0] = trace * scale
    old = x + filt.project(dx)
    lim = MAX_LOG_STRAIN * scale
    old = filt.project(old.clamp(-lim, lim))
    got = filt._project_step(x[None], dx[None], filt.row_scale(counts).view(-1, 1, 1))[0]
    old_ratio = math.exp(float(torch.diagonal(old / scale).sum()))
    ratio = math.exp(float(torch.diagonal(got / scale).sum()))
    assert ratio == old_ratio
    assert (VOLUME_RANGE[0] <= ratio <= VOLUME_RANGE[1]) == (VOLUME_RANGE[0] <= old_ratio <= VOLUME_RANGE[1])


@pytest.mark.parametrize("cut", [0, 1, 2])
@pytest.mark.parametrize("scale", [None, 2.0])
def test_packed_fire_matches_the_direct_state_and_step(monkeypatch, cut, scale):
    """Only rank zero holds the last three rows. The other rank can have no rows at all."""
    from turbomace.domain_decomposition.relax import _layout, _packed_fire
    from turbomace.relax.optimizers import FIRE, Layout

    monkeypatch.setenv("TM_FIRE_PACKED", "1")
    f = torch.arange(1, 16, dtype=torch.float64).reshape(5, 3) / 5
    live = torch.tensor([True])
    opts = dict(dt=0.5, maxstep=0.2, n_min=1)
    alg = FIRE(**opts)
    lay = Layout(torch.zeros(5, dtype=torch.long), 1, torch.arange(5), 5)
    if scale is not None:
        lay.step_scale = f.new_tensor([1, 1, scale, scale, scale])[:, None]
    forces = [f, f, f, -f, -f, -f]
    ref = []
    st = alg.new_state(5, 1, 5, f)
    for force in forces:
        dx = alg.step(st, lay, f, force, live)
        ref.append((dx, st.copy()))

    def run(rank, comm):
        rows = list(range(cut)) + [2, 3, 4] if rank == 0 else list(range(cut, 2))
        opt = FIRE(**opts)
        opt._packed = _packed_fire(comm, f.device)
        assert opt._packed
        local = _layout(comm, len(rows), f.device)
        if rank == 0 and scale is not None:
            local.step_scale = lay.step_scale[rows]
        state = opt.new_state(len(rows), 1, max(len(rows), 1), f)
        reduce = comm.allreduce
        calls = []

        def record(t, op="sum"):
            assert t.is_contiguous()
            calls.append((op, tuple(t.shape)))
            return reduce(t, op)

        comm.allreduce = record
        for i, (force, (move, expected)) in enumerate(zip(forces, ref)):
            if i == 2:  # restart with the stored velocity, even when the previous move was clipped
                state = {key: value.clone() for key, value in state.items()}
            calls.clear()
            dx = opt.step(state, local, f[rows], force[rows], live)
            assert calls == [("sum", (6, 1))]
            torch.testing.assert_close(dx, move[rows], rtol=1e-13, atol=1e-15)
            torch.testing.assert_close(state, dict(expected, v=expected["v"][rows]), rtol=1e-13, atol=1e-15)

    run_ok(2, run)


@pytest.mark.parametrize("v0,v1,limit,expected_calls", [
    (-1., 2., 0.2, [6, 1]),  # positive raw power, negative measured cross term, clipped
    (-1., 2., 2., [6, 1]),  # the upper bound exceeds the cap but the true length does not
    (-1., 2., .5 * math.sqrt(.9**2 * 104 + (.5 + .1 * math.sqrt(2.5))**2 * 101), [6, 1]),  # at the bound
    (-1., 2., 10., [6]),  # even the upper bound fits, so cancellation is irrelevant
    (-1., 1., 0.2, [6, 1, 1, 1, 1]),  # zero power
    (-1., 1. + 1e-15, 0.2, [6, 1, 1, 1, 1]),  # sign sensitive to reduction order
    (float("nan"), 1., 0.2, [6, 1, 1, 1, 1]),  # the scalar path resets the velocity
])
def test_packed_fire_ranks_agree_on_fallback(v0, v1, limit, expected_calls):
    from turbomace.domain_decomposition.relax import _layout
    from turbomace.relax.optimizers import FIRE

    def run(rank, comm):
        f = tensor([[1., 0., 0.]])
        lay = _layout(comm, 1, f.device)
        if rank == 0:
            lay.step_scale = f.new_tensor([[10.]])
        opt = FIRE(dt=0.5, maxstep=limit)
        state = opt.new_state(1, 1, 1, f)
        state["fresh"].fill_(False)
        state["v"][0, 0] = (v0, v1)[rank]
        ref = {key: val.clone() for key, val in state.items()}
        live = torch.tensor([True])
        want = opt.step(ref, lay, f, f, live)
        opt._packed = True
        calls = []
        reduce = comm.allreduce

        def record(t, op="sum"):
            calls.append(t.numel())
            return reduce(t, op)

        comm.allreduce = record
        got = opt.step(state, lay, f, f, live)
        assert calls == expected_calls
        torch.testing.assert_close(state, ref, rtol=0, atol=0)
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    run_ok(2, run)


def test_packed_fire_strain_cap_and_inactive_mask():
    from turbomace.relax.optimizers import FIRE, Layout

    opt = FIRE(dt=0.5, maxstep=0.2)
    opt._packed = True
    lay = Layout(torch.arange(2), 2, torch.zeros(2, dtype=torch.long), 1)
    f = tensor([[1., 0., 0.], [1., 0., 0.]])
    lay.step_scale = f.new_tensor([[2.], [1.]])
    st = opt.new_state(2, 2, 1, f)
    st["v"][1] = f[1]
    dx = opt.step(st, lay, f, f, torch.tensor([True, False]))
    torch.testing.assert_close(dx, f.new_tensor([[0.1, 0., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(st["v"], f.new_tensor([[0.5, 0., 0.], [1., 0., 0.]]))
    assert st["fresh"].tolist() == [False, True]
