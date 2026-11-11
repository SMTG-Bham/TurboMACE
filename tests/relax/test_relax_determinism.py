"""Deterministic per-system sums (:mod:`turbomace._segsum`) and run-to-run reproducible relaxations on CUDA.

``index_add_`` on CUDA sums with floating-point atomics in a varying order, so the optimisers' per-system sums
changed in their last bits between identical runs, and batched relaxations drifted apart (up to 61 eV in one
structure of a 256-structure L-BFGS/ExpCell run of MACE-OMAT-0). :class:`~turbomace._segsum.Segments` sums every
group in a fixed order; the CPU keeps ``index_add_`` (bit for bit the old results).
"""

import math

import numpy as np
import pytest
import torch
from ase.build import bulk

from turbomace._segsum import Segments, index_add_, segment_sum

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _case(seed, n_groups=300, max_rows=60, cols=()):
    """Unsorted group index (with empty groups) and mixed-sign values over 16 orders of magnitude."""
    g = torch.Generator().manual_seed(seed)
    counts = torch.randint(0, max_rows, (n_groups,), generator=g)
    index = torch.repeat_interleave(torch.arange(n_groups), counts)
    index = index[torch.randperm(index.numel(), generator=g)]
    n = index.numel()
    scale = torch.logspace(-8, 8, n, dtype=torch.float64)[torch.randperm(n, generator=g)]
    values = torch.randn((n,) + cols, generator=g, dtype=torch.float64) * scale.view((-1,) + (1,) * len(cols))
    return index, values, n_groups


def _exact(index, values, n):
    """Correctly rounded per-group sums (math.fsum), and the sums of magnitudes, ``(n, ...)``."""
    v = values.reshape(values.shape[0], -1).numpy()
    idx = index.numpy()
    out = np.zeros((n, v.shape[1]))
    mag = np.zeros((n, v.shape[1]))
    for s in range(n):
        rows = v[idx == s]
        for c in range(v.shape[1]):
            out[s, c] = math.fsum(rows[:, c])
            mag[s, c] = np.abs(rows[:, c]).sum()
    shape = (n,) + tuple(values.shape[1:])
    return torch.from_numpy(out).view(shape), torch.from_numpy(mag).view(shape)


@pytest.mark.parametrize("cols", [(), (3,), (3, 3)])
def test_cpu_keeps_index_add(cols):
    """On the CPU the plan is ``index_add_`` itself: the same bits as before."""
    index, values, n = _case(1, cols=cols)
    ref = values.new_zeros((n,) + cols).index_add_(0, index, values)
    assert torch.equal(Segments(index, n).sum(values), ref)
    assert torch.equal(segment_sum(values, index, n), ref)
    out = torch.ones((n,) + cols, dtype=torch.float64)
    assert torch.equal(index_add_(out.clone(), index, values), out.index_add_(0, index, values))
    assert not Segments(index, n).deterministic


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("cols", [(), (3,), (3, 3)])
def test_cuda_sums_are_fixed_order_and_accurate(cols):
    """On CUDA: the same bits on every call and in a captured CUDA graph, within float64 rounding of the exact
    sums (error below n eps sum|v| per group), zero for empty groups, and the same with a sorted index and host
    offsets; integer values keep index_add_ (exact)."""
    dev = torch.device("cuda")
    index, values, n = _case(2, cols=cols)
    exact, mag = _exact(index, values, n)
    i, v = index.to(dev), values.to(dev)
    seg = Segments(i, n)
    assert seg.deterministic
    first = seg.sum(v)
    for _ in range(5):
        assert torch.equal(Segments(i, n).sum(v), first)
    rows = torch.bincount(index, minlength=n).view((n,) + (1,) * len(cols)).to(torch.float64)
    err = (first.cpu() - exact).abs()
    assert bool((err <= rows * 2.3e-16 * mag + 1e-300).all()), float((err / mag.clamp_min(1e-300)).max())
    assert bool((first.cpu()[rows.view(-1) == 0] == 0).all())
    # sorted index with offsets from the host
    order = torch.argsort(index, stable=True)
    si = index[order]
    offsets = torch.searchsorted(si, torch.arange(n + 1))
    assert torch.equal(Segments(si.to(dev), n, offsets=offsets.to(dev)).sum(v[order.to(dev)]), first)
    assert torch.equal(Segments(si.to(dev), n, sorted=True).sum(v[order.to(dev)]), first)
    # in place
    base = torch.rand((n,) + cols, dtype=torch.float64, device=dev)
    assert torch.equal(index_add_(base.clone(), i, v), base + first)
    # graph capture: no host sync, same bits on replay
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        Segments(i, n).sum(v)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = Segments(i, n).sum(v)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
    ints = torch.randint(0, 5, (index.numel(),), device=dev)
    assert torch.equal(Segments(i, n).sum(ints), torch.zeros(n, dtype=ints.dtype, device=dev).index_add_(0, i, ints))


@pytest.mark.cuda
@needs_cuda
def test_cuda_layout_sums_do_not_depend_on_other_systems():
    """A system's sum depends only on its own rows: the same bits with other systems around it (batching,
    padding to bucket sizes) and with a variable cell's rows after all atom rows."""
    from turbomace.relax.optimizers import Layout

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(3)
    counts = [5, 17, 2, 40, 9]
    rows = [torch.randn((c + 3, 3), generator=g, dtype=torch.float64) for c in counts]

    def packed(sel):
        atoms = torch.cat([rows[s][:-3] for s in sel])
        cells = torch.cat([rows[s][-3:] for s in sel])
        row_sys = torch.cat([torch.repeat_interleave(torch.arange(len(sel)), torch.tensor([counts[s] for s in sel])),
                             torch.arange(len(sel)).repeat_interleave(3)])
        return Layout(row_sys.to(dev), len(sel), row_sys.to(dev), 0), torch.cat([atoms, cells]).to(dev)

    lay, x = packed(range(5))
    full = lay.sdot(x, x)
    for s in range(5):
        lay1, x1 = packed([s])
        assert torch.equal(lay1.sdot(x1, x1)[0], full[s])
    lay2, x2 = packed([3, 1])
    assert torch.equal(lay2.sdot(x2, x2), full[[3, 1]])


# ---------------------------------------------------------------- whole runs on the CUDA engine


@pytest.fixture(scope="module")
def synthetic():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _structures(n=24, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        reps = [(1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 2, 1)][k % 4]
        a = bulk("C", "diamond", a=3.57 + 0.2 * rng.random(), cubic=True) * reps
        a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
        a.set_cell(a.cell @ (np.eye(3) + 0.03 * rng.normal(size=(3, 3))), scale_atoms=True)
        a.rattle(0.08, seed=seed + k)
        out.append(a)
    return out


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_relaxations_repeat_bit_for_bit(synthetic, precision):
    """Two identical batched relaxations on CUDA (L-BFGS and FIRE with ExpCell, L-BFGS at a fixed cell) give the
    same energies, positions, cells and step counts bit for bit. ``refill="eager"``: ``"auto"`` times the steps, so
    its refills (and with them the batches, whose composition changes the engine's rounding on CUDA) can differ."""
    from turbomace import load
    from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell, relax

    tm = load(synthetic, device="cuda", precision=precision)
    structures = _structures()
    for opt, cell in ((LBFGS(), ExpCell()), (FIRE(), ExpCell()), (LBFGS(), NoCell())):
        runs = [relax([a.copy() for a in structures], tm, optimizer=opt, cell=cell, fmax=1e-3, steps=150,
                      refill="eager")
                for _ in range(2)]
        for r1, r2 in zip(*runs):
            assert r1.steps == r2.steps and r1.converged == r2.converged and r1.failed == r2.failed
            if r1.failed:
                continue
            assert r1.energy == r2.energy, (type(opt).__name__, r1.energy, r2.energy)
            assert np.array_equal(r1.atoms.positions, r2.atoms.positions)
            assert np.array_equal(r1.atoms.cell.array, r2.atoms.cell.array)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_auto_refill_repeats_bit_for_bit(synthetic, precision):
    """``refill="auto"`` decides from modelled costs, not step times, so on CUDA too the batches and with them the
    results repeat bit for bit (a small atom budget makes it refill and admit)."""
    from turbomace import load
    from turbomace.relax import FIRE, LBFGS, ExpCell, relax

    tm = load(synthetic, device="cuda", precision=precision)
    structures = _structures()
    for opt in (LBFGS(), FIRE()):
        runs = [relax([a.copy() for a in structures], tm, optimizer=opt, cell=ExpCell(), fmax=1e-3, steps=150,
                      max_atoms=120, refill="auto", return_stats=True)
                for _ in range(2)]
        (r1, s1), (r2, s2) = runs
        assert s1.refills >= 1 and s1.batch_atoms == s2.batch_atoms and s1.rebuilds == s2.rebuilds
        for a, b in zip(r1, r2):
            assert a.steps == b.steps and a.converged == b.converged and a.failed == b.failed
            if a.failed:
                continue
            assert a.energy == b.energy
            assert np.array_equal(a.atoms.positions, b.atoms.positions)
            assert np.array_equal(a.atoms.cell.array, b.atoms.cell.array)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fast_refill_equals_the_previous_path(synthetic, precision, monkeypatch):
    """``TM_REFILL_FAST=0`` and the default give the same results bit for bit on CUDA (eager refills, a small
    budget: stashed harvests, packed index tensors, a cell stiffness scale only for the optimiser that reads it)."""
    from turbomace import load
    from turbomace.relax import FIRE, LBFGS, CellAwareBFGS, ExpCell, NoCell, relax

    tm = load(synthetic, device="cuda", precision=precision)
    structures = _structures()
    for opt, cell in ((LBFGS(), ExpCell()), (FIRE(), ExpCell()), (LBFGS(), NoCell()), (CellAwareBFGS(), ExpCell())):
        out = {}
        for fast in ("0", "1"):
            monkeypatch.setenv("TM_REFILL_FAST", fast)
            out[fast] = relax([a.copy() for a in structures], tm, optimizer=opt, cell=cell, fmax=1e-3, steps=100,
                              max_atoms=100, refill="eager", return_stats=True)
        (r0, s0), (r1, s1) = out["0"], out["1"]
        assert s0.refills >= 1 and s0.batch_atoms == s1.batch_atoms
        for a, b in zip(r0, r1):
            assert a.steps == b.steps and a.converged == b.converged and a.failed == b.failed
            if a.failed:
                continue
            assert a.energy == b.energy
            assert np.array_equal(a.atoms.positions, b.atoms.positions)
            assert np.array_equal(a.atoms.cell.array, b.atoms.cell.array)
            assert np.array_equal(a.atoms.get_forces(), b.atoms.get_forces())
