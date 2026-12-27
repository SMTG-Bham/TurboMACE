"""Line-search quasi-Newton optimisers and MDMin in turbomace.relax.

ASE's ``LBFGSLineSearch``, ``BFGSLineSearch`` and ``MDMin`` are black-box oracles (public API only): the batched
optimisers must reach the same minima on the Lennard-Jones stand-in model, at fixed cell (crystals and a cluster)
and at variable cell (``ExpCell`` against ASE's ``FrechetCellFilter``, also under pressure). The line search itself
is checked on an analytic function: every accepted step satisfies the strong Wolfe conditions.
"""

import numpy as np
import pytest
import torch
from ase.filters import FrechetCellFilter
from ase.optimize import BFGSLineSearch as ASE_BFGSLS
from ase.optimize import LBFGSLineSearch as ASE_LBFGSLS
from ase.optimize import MDMin as ASE_MDMin

from support.relax_helpers import (LJCalculator, LJModel, argon_cluster as cluster, expanded_cluster, rosenbrock_rows,
                                  strained_argon as argon)
from turbomace.relax import (LBFGS, BFGSLineSearch, ExpCell, LBFGSLineSearch, LineSearchOptimizer, MDMin, NoCell,
                             Optimizer, Relaxation)
from turbomace.relax.linesearch import BRACKET, IDLE, ZOOM
from turbomace.relax.optimizers import Layout

torch.set_default_dtype(torch.float64)

CASES = {"lbfgs_ls": (LBFGSLineSearch, ASE_LBFGSLS), "bfgs_ls": (BFGSLineSearch, ASE_BFGSLS),
         "mdmin": (MDMin, ASE_MDMin)}


def ase_minimum(atoms, opt_cls, cell, fmax, pressure=0.0):
    b = atoms.copy()
    b.calc = LJCalculator()
    target = FrechetCellFilter(b, scalar_pressure=pressure) if cell else b
    opt = opt_cls(target, logfile=None)
    opt.run(fmax=fmax, steps=5000)
    return b


# ---------------------------------------------------------------- construction

@pytest.mark.parametrize("cls,kw", [(LBFGSLineSearch, dict(maxstep=0.1, memory=5, alpha=50.0, c1=1e-3, c2=0.8,
                                                           max_trials=8)),
                                    (BFGSLineSearch, dict(maxstep=0.3, alpha=30.0, c1=1e-4, c2=0.5, max_trials=5)),
                                    (MDMin, dict(dt=0.1, maxstep=0.05))])
def test_repr_and_dict_round_trip(cls, kw):
    opt = cls(**kw)
    assert eval(repr(opt)) == opt and repr(opt).startswith(cls.__name__ + "(")
    d = opt.to_dict()
    assert d["type"] == cls.__name__ and Optimizer.from_dict(d) == opt
    assert cls() == eval(repr(cls()))
    assert all(getattr(opt, k) == v for k, v in kw.items())


@pytest.mark.parametrize("cls,kw", [(LBFGSLineSearch, dict(c1=0.5, c2=0.4)), (BFGSLineSearch, dict(alpha=-1)),
                                    (MDMin, dict(dt=0))])
def test_invalid_arguments_raise(cls, kw):
    with pytest.raises(ValueError):
        cls(**kw)


def test_line_search_needs_the_energy():
    opt = LBFGSLineSearch()
    assert opt.needs_energy and not LBFGS.needs_energy and not MDMin.needs_energy
    lay = Layout(torch.zeros(2, dtype=torch.int64), 1, torch.arange(2), 2)
    st = opt.new_state(2, 1, 2, torch.zeros(1))
    with pytest.raises(ValueError, match="energy"):
        opt.step(st, lay, torch.zeros(2, 3), torch.ones(2, 3), torch.ones(1, dtype=torch.bool))


# ---------------------------------------------------------------- the line search on an analytic function

@pytest.mark.parametrize("cls", [LBFGSLineSearch, BFGSLineSearch])
def test_accepted_steps_satisfy_the_strong_wolfe_conditions(cls):
    """Drive ``step`` directly on two systems of different sizes: every accepted point (a new line starts there)
    satisfies sufficient decrease and the curvature condition for its line, both systems reach the minimum, and
    the line search used both the bracketing and the zoom phase."""
    opt = cls(maxstep=0.5).fresh()
    row_sys = torch.tensor([0, 0, 0, 1, 1])
    lay = Layout(row_sys, 2, torch.tensor([0, 1, 2, 0, 1]), 3)
    x = torch.tensor([[-1.2, 1.0, 0.3], [0.0, 0.5, -0.2], [2.0, 2.0, 0.0], [-0.5, 1.5, 0.1], [1.5, 1.0, 0.0]])
    st = opt.new_state(5, 2, 3, x)
    live = torch.ones(2, dtype=torch.bool)
    phases, accepted = set(), 0
    for _ in range(400):
        e_row, g = rosenbrock_rows(x)
        e = lay.ssum(e_row)
        conv = lay.smax(torch.linalg.vector_norm(g, dim=-1)) < 1e-8
        live = live & ~conv
        if not live.any():
            break
        before = {k: st[k].clone() for k in ("phase", "phi0", "dphi0", "a", "p", "amax", "it")}
        dx = opt.step(st, lay, x, -g, live, energy=e)
        new_line = live & (st["phase"] == BRACKET) & (st["it"] == 1) & (before["phase"] != IDLE)
        for s in torch.nonzero(new_line).flatten().tolist():  # the point just evaluated was accepted
            a, phi0, dphi0 = before["a"][s], before["phi0"][s], before["dphi0"][s]
            dphi = (g[row_sys == s] * before["p"][row_sys == s]).sum()
            assert e[s] <= phi0 + opt.c1 * a * dphi0 + 1e-14
            # the a_max cap (or the trial budget) may accept a point with sufficient decrease and a still-descending
            # slope
            capped = a >= before["amax"][s] * (1 - 1e-12) or before["it"][s] >= opt.max_trials
            assert abs(dphi) <= -opt.c2 * dphi0 + 1e-14 or (dphi < 0 and capped)
            accepted += 1
        phases |= set(st["phase"][live].tolist())
        x = x + dx
    assert not live.any(), "did not converge"
    assert torch.allclose(x[:, :2], torch.ones(5, 2), atol=1e-6)
    assert ZOOM in phases and accepted > 5


def test_line_search_restarts_after_failure():
    """A trial budget of 2 with a strict curvature condition makes some line searches fail: they fall back to the
    best point and steepest descent, and the minimisation still converges."""
    opt = LBFGSLineSearch(maxstep=0.5, c2=0.05, max_trials=2).fresh()
    lay = Layout(torch.zeros(3, dtype=torch.int64), 1, torch.arange(3), 3)
    x = torch.tensor([[-1.2, 1.0, 0.3], [0.0, 0.5, -0.2], [2.0, 2.0, 0.0]])
    st = opt.new_state(3, 1, 3, x)
    live = torch.ones(1, dtype=torch.bool)
    restarts = 0
    for _ in range(3000):
        e_row, g = rosenbrock_rows(x)
        if torch.linalg.vector_norm(g, dim=-1).max() < 1e-7:
            break
        x = x + opt.step(st, lay, x, -g, live, energy=lay.ssum(e_row))
        restarts += int(st["reset"][0])
    assert torch.linalg.vector_norm(g, dim=-1).max() < 1e-7 and restarts > 0
    assert torch.allclose(x[:, :2], torch.ones(3, 2), atol=1e-5)


# ---------------------------------------------------------------- minima against ASE (black box)

@pytest.fixture(scope="module")
def fixed_structures():
    return argon(2) + [cluster()]


@pytest.mark.parametrize("case", list(CASES))
def test_fixed_cell_reaches_ase_minimum(case, fixed_structures):
    cls, ase_cls = CASES[case]
    res = Relaxation(LJModel(), optimizer=cls(), cell=NoCell()).run([a.copy() for a in fixed_structures], fmax=1e-4, steps=5000)
    for a, r in zip(fixed_structures, res):
        ref = ase_minimum(a, ase_cls, cell=False, fmax=1e-4)
        assert r.converged and not r.failed
        assert np.array_equal(np.array(r.atoms.cell), np.array(a.cell))
        assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-6
        assert np.linalg.norm(r.atoms.get_forces(), axis=1).max() < 1e-4


@pytest.mark.parametrize("case,pressure", [("lbfgs_ls", 2e-4), ("mdmin", 0.0)])
def test_variable_cell_reaches_ase_minimum(case, pressure):
    """``ExpCell(pressure)``: the line search minimises the enthalpy E + pV, as ASE's filter does."""
    cls, ase_cls = CASES[case]
    structures = argon(2, seed=5)
    res = Relaxation(LJModel(), optimizer=cls(), cell=ExpCell(pressure=pressure)).run([a.copy() for a in structures], fmax=1e-5, steps=8000)
    for a, r in zip(structures, res):
        ref = ase_minimum(a, ase_cls, cell=True, fmax=1e-5, pressure=pressure)
        assert r.converged and not r.failed, (r.steps, r.converged)
        # the minimised quantity is the enthalpy; E itself moves by p dV across the soft minimum
        h, h_ref = r.energy + pressure * r.atoms.get_volume(), ref.get_potential_energy() + pressure * ref.get_volume()
        assert abs(h - h_ref) / len(a) < 1e-8
        assert np.allclose(r.atoms.cell.cellpar()[:3], ref.cell.cellpar()[:3], atol=5e-4)
    if pressure:  # the pressure changes the minimum: it is not the zero-pressure cell
        zero = Relaxation(LJModel(), optimizer=cls(), cell=ExpCell()).run([structures[0].copy()], fmax=1e-5, steps=8000)[0]
        assert res[0].atoms.get_volume() < zero.atoms.get_volume() - 0.05


# ---------------------------------------------------------------- cost and batching

def _calls(opt, structures):
    model = LJModel()
    res = Relaxation(model, optimizer=opt, cell=NoCell()).run([a.copy() for a in structures], fmax=1e-3, steps=3000)
    assert all(r.converged for r in res)
    return model.calls, res


def test_line_search_needs_fewer_force_calls_where_lbfgs_oscillates():
    """In the concave tail of the pair potential the curvature has the wrong sign: plain L-BFGS (no line search,
    fixed step cap) oscillates for hundreds of steps, the line-search optimisers converge in tens of evaluations
    to the same minimum."""
    c = [expanded_cluster(1.15)]
    n_plain, plain = _calls(LBFGS(), c)
    for opt in (LBFGSLineSearch(), BFGSLineSearch()):
        n_ls, ls = _calls(opt, c)
        assert 4 * n_ls < n_plain, (type(opt).__name__, n_ls, n_plain)
        assert abs(ls[0].energy - plain[0].energy) < 1e-4  # same basin (fmax 1e-3)


@pytest.mark.parametrize("case", list(CASES))
def test_batch_invariance(case):
    """Each structure's trajectory is the same alone, in one batch with others (systems in different line-search
    phases side by side) and across refills under a small atom budget."""
    cls = CASES[case][0]
    structures = argon(4, seed=21) + [expanded_cluster(1.1)]
    cell = NoCell()
    alone = [Relaxation(LJModel(), optimizer=cls(), cell=cell).run([a.copy()], fmax=1e-3, steps=2000)[0] for a in structures]
    batched = Relaxation(LJModel(), optimizer=cls(), cell=cell, max_atoms=10_000).run([a.copy() for a in structures], fmax=1e-3, steps=2000)
    refilled, st = Relaxation(LJModel(), optimizer=cls(), cell=cell, max_atoms=13, refill="eager").run([a.copy() for a in structures], fmax=1e-3, steps=2000, return_stats=True)
    assert st.refills >= 2
    for a, b, c in zip(alone, batched, refilled):
        assert a.converged and a.steps == b.steps == c.steps
        assert abs(a.energy - b.energy) < 1e-10 and abs(a.energy - c.energy) < 1e-10
        assert np.allclose(a.atoms.positions, b.atoms.positions, atol=1e-9)
        assert np.allclose(a.atoms.positions, c.atoms.positions, atol=1e-9)


def test_step_limit_and_non_finite_energy():
    cls = LBFGSLineSearch
    r = Relaxation(LJModel(), optimizer=cls()).run(argon(1), fmax=1e-7, steps=3)[0]
    assert not r.converged and not r.failed and r.steps == 3
    structures = argon(3)
    structures[1].numbers[0] = 36  # the model makes this structure's energy NaN
    res = Relaxation(LJModel(nan_element=36), optimizer=cls(), max_atoms=10_000).run(structures, fmax=1e-3)
    assert res[1].failed and np.isnan(res[1].energy)
    assert res[0].converged and res[2].converged


@pytest.mark.parametrize("cls, make, cell", [
    (BFGSLineSearch, lambda: [expanded_cluster(1.15)], NoCell()),
    (LBFGSLineSearch, lambda: argon(2, seed=5), ExpCell(pressure=1e-3)),
])
def test_step_limit_reports_the_best_point_of_the_line(cls, make, cell):
    """A structure stopped by ``steps`` in the middle of a line search is reported at the lowest point of that line
    it has evaluated, never at a rejected trial: the reported objective does not rise with the step limit, the
    reported energy is the calculator's (the point was evaluated again) and ``steps`` stays within the limit.
    Without the retreat both cases report uphill points (by up to 6e-3 eV and 3e-5 eV)."""
    best = None
    retreated = False
    for k in range(1, 26):
        res = Relaxation(LJModel(), optimizer=cls(), cell=cell).run(make(), fmax=1e-6, steps=k)
        h = np.array([r.energy + cell.pressure * r.atoms.get_volume() for r in res])
        for r in res:
            assert not r.failed and r.steps <= k
            assert abs(r.atoms.get_potential_energy() - r.energy) < 1e-12
        if best is not None:
            assert (h <= best + 1e-10).all(), (k, (h - best).max())
            retreated |= bool((h < best - 1e-12).any())
        best = h if best is None else np.minimum(best, h)
    assert retreated


def test_retreat_stays_on_iterates_for_other_optimisers():
    """Optimisers that evaluate only their iterates keep the default: no retreat."""
    x = torch.zeros((2, 3))
    for opt in (LBFGS(), MDMin()):
        st = opt.new_state(2, 1, 2, x)
        assert opt.retreat(st, Layout(torch.zeros(2, dtype=torch.int64), 1, torch.arange(2), 2), x,
                           torch.ones(1, dtype=torch.bool)) is None


def test_line_search_base_is_extensible():
    """A new line-search optimiser only supplies its inverse Hessian: steepest descent with H = I / alpha."""

    class Steepest(LineSearchOptimizer):
        hess_tags = {}
        params = ("maxstep", "alpha", "c1", "c2", "max_trials")

        def hess_state(self, n_rows, n_sys, max_rows, like):
            return {}

        def hess_apply(self, st, lay, g):
            return self.h0 * g

        def hess_update(self, st, lay, s, y, ok):
            pass

        def hess_reset(self, st, mask):
            pass

    r = Relaxation(LJModel(), optimizer=Steepest(), cell=NoCell()).run([cluster()], fmax=1e-3, steps=3000)[0]
    ref = Relaxation(LJModel(), optimizer=LBFGSLineSearch(), cell=NoCell()).run([cluster()], fmax=1e-3)[0]
    assert r.converged and abs(r.energy - ref.energy) < 1e-4 and r.steps > ref.steps


# ---------------------------------------------------------------- the domain path's reductions (CPU stand-in)

def test_retry_collectives_and_extension_hooks():
    """Compare every field with the eager subclass path, including a failed zoom and the following reset."""
    from turbomace.domain_decomposition.relax import _layout

    class Recorder:
        def allreduce(self, t, op="sum"):
            assert t.numel() == 1
            trace.append(op)

    class EagerWolfe(LBFGSLineSearch):
        def direction_chosen(self, st, lay, g, newdir, steep):
            decisions.append(bool(newdir[0]))

    x = torch.ones(2, 3)
    live = torch.tensor([True])
    opt, ref = (cls(maxstep=0.4, alpha=10, max_trials=3) for cls in (LBFGSLineSearch, EagerWolfe))
    st, eager = (alg.new_state(2, 1, 2, x) for alg in (opt, ref))
    lay = _layout(Recorder(), len(x), x.device)
    local = Layout(lay.row_sys, 1, lay.row_local, 2)
    decisions = []
    # Start, extrapolate, enter zoom, exhaust the budget, restart, accept.
    for i, (phi, grad, fresh) in enumerate([(4., 1., True), (3., 1., False), (5., 1., False),
                                            (6., 1., False), (3., 1., True), (2., .3, True)]):
        trace = []
        e, f = x.new_tensor([phi]), x.new_full(x.shape, -grad)
        dx = opt.step(st, lay, x, f, live, energy=e)
        want = ref.step(eager, local, x, f, live, energy=e)
        assert decisions[i] == fresh
        assert trace == (["sum"] * (2 * opt.memory + 5) + ["max"] if fresh else ["sum"])
        torch.testing.assert_close(dx, want, rtol=0, atol=0)
        torch.testing.assert_close(st, eager, rtol=0, atol=0)
        torch.testing.assert_close(opt.retreat(st, lay, x, live, energy=e),
                                   ref.retreat(eager, local, x, live, energy=e), rtol=0, atol=0)
        if i == 2:
            assert st["phase"][0] == ZOOM
        if i == 3:
            assert st["reset"][0] and st["phase"][0] == IDLE
        x = x + dx


class _ThreadComm:
    """Two "ranks" as threads of one process: ``allreduce`` sums (or maxes) in place over both, as
    ``turbomace.domain_decomposition.Comm`` does over a ``torch.distributed`` job."""

    def __init__(self, rank, shared):
        self.rank, self.shared = rank, shared

    def allreduce(self, t, op="sum"):
        slots, barrier = self.shared
        slots[self.rank] = t.clone()
        barrier.wait()
        parts = [slots[r] for r in sorted(slots)]
        out = parts[0]
        for p in parts[1:]:
            out = torch.maximum(out, p) if op == "max" else out + p
        barrier.wait()
        t.copy_(out)


@pytest.mark.parametrize("cls,cut", [(LBFGSLineSearch, 0), (LBFGSLineSearch, 2), (MDMin, 2)])
def test_rows_split_over_ranks_take_the_same_steps(cls, cut):
    """``relax(..., domains=)`` runs LBFGSLineSearch and MDMin on each rank's rows with sums and maxima reduced over
    the ranks (``domain_decomposition.relax.DistLayout``) and the total energy: split over two ranks, the
    line-search decisions agree and the trajectory is the one-rank trajectory to rounding."""
    import threading

    from turbomace.domain_decomposition.relax import DistLayout

    x0 = torch.tensor([[-1.2, 1.0, 0.3], [0.0, 0.5, -0.2], [2.0, 2.0, 0.0], [-0.5, 1.5, 0.1], [1.5, 1.0, 0.0]])
    n_steps = 40

    def run(x, lay, total):
        opt = cls(maxstep=0.5).fresh()
        st = opt.new_state(x.shape[0], 1, x.shape[0], x)
        live = torch.ones(1, dtype=torch.bool)
        for _ in range(n_steps):
            e_row, g = rosenbrock_rows(x)
            kw = {"energy": total(e_row.sum().reshape(1))} if opt.needs_energy else {}
            x = x + opt.step(st, lay, x, -g, live, **kw)
        return x

    one = run(x0.clone(), Layout(torch.zeros(5, dtype=torch.int64), 1, torch.arange(5), 5), lambda e: e)
    shared = ({}, threading.Barrier(2, timeout=15))
    out, errors = {}, []

    def rank_main(rank, rows):
        try:
            comm = _ThreadComm(rank, shared)
            lay = DistLayout(torch.zeros(len(rows), dtype=torch.int64), 1, torch.arange(len(rows)), len(rows), comm=comm)

            def total(e):
                comm.allreduce(e)
                return e
            out[rank] = run(x0[rows].clone(), lay, total)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
            shared[1].abort()

    parts = (list(range(cut)), list(range(cut, len(x0))))
    threads = [threading.Thread(target=rank_main, args=(r, rows)) for r, rows in enumerate(parts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert torch.allclose(torch.cat([out[0], out[1]]), one, atol=1e-10)


@pytest.mark.parametrize("cls", [LBFGSLineSearch, MDMin])
def test_rows_migrating_between_ranks_with_cell_rows(cls):
    """The domain path's state handling under migration: rank 0 also holds the "cell" rows after its atom rows;
    between steps (mid line search) atom rows move from one rank to the other with their optimiser state
    (``domain_decomposition.relax.split_rows`` / ``join_rows``, as at a domain rebuild), and at the end the
    step-limit retreat runs on the split rows. The trajectory and the retreat are the one-rank ones to rounding."""
    import threading

    from turbomace.domain_decomposition.relax import DistLayout, join_rows, split_rows

    x0 = torch.tensor([[-1.2, 1.0, 0.3], [0.0, 0.5, -0.2], [2.0, 2.0, 0.0], [-0.5, 1.5, 0.1], [1.5, 1.0, 0.0],
                       [0.3, -0.4, 0.2]])
    cell_rows = [5]  # stays on rank 0, after its atom rows
    n_steps, migrate_at = 31, (7, 15, 22)  # LBFGSLineSearch ends 31 steps mid line search, at a rejected trial

    def total_one(e):
        return e

    def run(ids, lay_of, total, exchange):
        """ids: this rank's atom rows then its cell rows; exchange(ids, st, x) -> (ids, x) after migration."""
        opt = cls(maxstep=0.5).fresh()
        x = x0[ids].clone()
        st = opt.new_state(len(ids), 1, len(ids), x)
        live = torch.ones(1, dtype=torch.bool)
        for i in range(n_steps):
            e_row, g = rosenbrock_rows(x)
            kw = {"energy": total(e_row.sum().reshape(1))} if opt.needs_energy else {}
            x = x + opt.step(st, lay_of(len(ids)), x, -g, live, **kw)
            if i in migrate_at:
                ids, x = exchange(ids, opt, st, x)
        e_row, g = rosenbrock_rows(x)
        kw = {"energy": total(e_row.sum().reshape(1))} if opt.needs_energy else {}
        back = opt.retreat(st, lay_of(len(ids)), x, live, **kw)
        if back is not None:
            x = x + back[0]
        return ids, x, None if back is None else bool(back[1])

    def lay1(n):
        return Layout(torch.zeros(n, dtype=torch.int64), 1, torch.arange(n), n)

    ids1, one, back1 = run(list(range(6)), lay1, total_one, lambda ids, opt, st, x: (ids, x))
    assert ids1 == list(range(6))
    shared = ({}, threading.Barrier(2))
    box = {}
    out, errors = {}, []

    def rank_main(rank, ids):
        try:
            comm = _ThreadComm(rank, shared)

            def lay_of(n):
                return DistLayout(torch.zeros(n, dtype=torch.int64), 1, torch.arange(n), n, comm=comm)

            def total(e):
                comm.allreduce(e)
                return e

            def exchange(ids, opt, st, x):
                # rank 0's first atom row moves to rank 1 and rank 1's first atom row to rank 0
                n_atoms = len(ids) - (len(cell_rows) if rank == 0 else 0)
                mine, keep = split_rows(opt.tags, st, n_atoms)
                mine["__x"], keep["__x"] = x[:n_atoms], x[n_atoms:]
                atom_ids = ids[:n_atoms]
                box[rank] = (atom_ids[0], {k: v[:1] for k, v in mine.items()})
                shared[1].wait()
                got_id, got = box[1 - rank]
                shared[1].wait()
                mine = {k: torch.cat([v[1:], got[k]]) for k, v in mine.items()}
                atom_ids = atom_ids[1:] + [got_id]
                x_new = torch.cat([mine.pop("__x"), keep.pop("__x")])
                join_rows(opt.tags, st, mine, keep)
                return atom_ids + ids[n_atoms:], x_new

            out[rank] = run(ids, lay_of, total, exchange)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
            shared[1].abort()

    threads = [threading.Thread(target=rank_main, args=(r, ids))
               for r, ids in enumerate(([0, 1] + cell_rows, [2, 3, 4]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    ids = out[0][0] + out[1][0]
    x = torch.cat([out[0][1], out[1][1]])
    assert sorted(ids) == list(range(6)) and out[0][0][-1] == cell_rows[0]
    assert torch.allclose(x, one[ids], atol=1e-10)
    assert out[0][2] == out[1][2] == back1
    assert back1 is (True if cls is LBFGSLineSearch else None)
