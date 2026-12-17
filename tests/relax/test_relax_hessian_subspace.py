"""RFO and TrustRegionQuasiNewton steps in the subspace of the BFGS updates (#781) against the dense steps
(``TM_RELAX_SUBSPACE=0``).

* Driven step by step on Rosenbrock rows (two systems of different sizes, so one is padded): the same trajectory,
  energies and trust radii as the dense steps up to rounding, while the eigenproblems solved stay far smaller than
  the dense matrices.
* The invariant the steps rest on: the basis is orthonormal and ``B - alpha I`` is zero outside it.
* A basis that fills up hands the batch to the dense step, with the same trajectory.
* Whole relaxations of Lennard-Jones clusters large enough for the subspace, with refills under a small atom budget:
  the same minima, step counts and positions as the dense steps.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.relax_helpers import LJModel, rosenbrock_rows
from turbomace.relax import RFO, NoCell, Relaxation, TrustRegionQuasiNewton
from turbomace.relax import hessian
from turbomace.relax.optimizers import Layout

torch.set_default_dtype(torch.float64)

METHODS = [(RFO, dict(maxstep=0.5)), (TrustRegionQuasiNewton, dict(maxstep=0.5, radius=0.3, max_radius=1.0))]


def _systems(n0=20, n1=16, seed=3):
    """Two systems of Rosenbrock rows (60 and 48 dense coordinates after padding to 20 rows)."""
    g = torch.Generator().manual_seed(seed)
    row_sys = torch.cat([torch.zeros(n0, dtype=torch.int64), torch.ones(n1, dtype=torch.int64)])
    row_local = torch.cat([torch.arange(n0), torch.arange(n1)])
    lay = Layout(row_sys, 2, row_local, max(n0, n1))
    x = torch.cat([torch.rand(n0 + n1, 2, generator=g) * 2.4 - 1.2, torch.rand(n0 + n1, 1, generator=g) - 0.5], 1)
    return lay, x


def _drive(cls, kw, monkeypatch, subspace, iters=60, record=None):
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "compact" if subspace == "compact" else "1" if subspace else "0")
    lay, x = _systems()
    opt = cls(**kw).fresh()
    st = opt.new_state(x.shape[0], lay.n_sys, lay.max_rows, x)
    live = torch.ones(lay.n_sys, dtype=torch.bool)
    traj = []
    for _ in range(iters):
        e_row, g = rosenbrock_rows(x)
        e = lay.ssum(e_row)
        kwe = {"energy": e} if opt.needs_energy else {}
        x = x + opt.step(st, lay, x, -g, live, **kwe)
        traj.append((x.clone(), e.clone(), st["r"].clone() if "r" in st else None))
        if record is not None:
            record(opt, st)
    return traj, st, opt


@pytest.mark.parametrize("cls,kw", METHODS)
def test_subspace_steps_are_the_dense_steps(cls, kw, monkeypatch):
    sizes = []
    real_eigh = torch.linalg.eigh

    def eigh(a, *args, **kwargs):
        sizes.append(a.shape[-1])
        return real_eigh(a, *args, **kwargs)

    # 14 steps add at most 26 directions: the basis (30 columns at 60 rows) does not fill, so every step is
    # solved in the subspace (a full basis is the next test)
    dense, _, _ = _drive(cls, kw, monkeypatch, subspace=False, iters=14)
    monkeypatch.setattr(torch.linalg, "eigh", eigh)
    sub, st, _ = _drive(cls, kw, monkeypatch, subspace=True, iters=14)
    assert max(sizes) < 30, sizes  # never the dense 60 x 60 (or its 61 x 61 augmented RFO matrix)
    assert sizes[0] <= 3, sizes  # first step: the gradient alone (and RFO's extra row)
    assert int(st["nq"].max()) > 10  # the subspace did grow
    for k, ((xd, ed, rd), (xs, es, rs)) in enumerate(zip(dense, sub)):
        assert torch.allclose(xs, xd, atol=1e-9, rtol=0), (k, float((xs - xd).abs().max()))
        assert torch.allclose(es, ed, atol=1e-9, rtol=1e-12), k
        if rd is not None:
            assert torch.allclose(rs, rd, atol=1e-9, rtol=0), k


@pytest.mark.parametrize("cls,kw", METHODS)
def test_hessian_is_alpha_outside_the_basis(cls, kw, monkeypatch):
    checked = []

    def check(opt, st):
        b, q, nq = st["b"], st["q"], st["nq"]
        d = b.shape[-1]
        for s in range(b.shape[0]):
            k = int(nq[s])
            qs = q[s, :, :k]
            assert torch.allclose(qs.T @ qs, torch.eye(k), atol=1e-10)
            assert not bool(q[s, :, k:].any())
            p = torch.eye(d) - qs @ qs.T  # projector on the complement
            off = p @ (b[s] - opt.alpha * torch.eye(d))
            assert float(off.abs().max()) <= 1e-9 * max(1.0, float(b[s].abs().max())), (s, k)
        checked.append(int(nq.max()))

    _drive(cls, kw, monkeypatch, subspace=True, iters=14, record=check)
    assert max(checked) > 10


@pytest.mark.parametrize("cls,kw", METHODS)
def test_a_full_basis_takes_the_dense_step(cls, kw, monkeypatch):
    """With room for 6 directions the basis fills after a few accepted pairs: from then on the batch takes the dense
    step, and the trajectory stays the dense one."""
    dense, _, _ = _drive(cls, kw, monkeypatch, subspace=False, iters=30)
    monkeypatch.setattr(hessian, "_basis_cols", lambda d: 6 if d >= hessian.SUBSPACE_MIN_ROWS else 0)
    sub, st, _ = _drive(cls, kw, monkeypatch, subspace=True, iters=30)
    assert bool((st["nq"] > 6).all())  # both systems marked full
    for k, ((xd, _, _), (xs, _, _)) in enumerate(zip(dense, sub)):
        assert torch.allclose(xs, xd, atol=1e-9, rtol=0), (k, float((xs - xd).abs().max()))


def test_small_matrices_keep_the_dense_step(monkeypatch):
    opt = RFO().fresh()
    st = opt.new_state(5, 2, 3, torch.zeros(1))
    assert st["q"].shape == (2, 9, 0)


def _clusters():
    """Rattled argon clusters of 19, 27 and 23 atoms (57 to 81 dense coordinates), non-periodic."""
    out = []
    for n, seed in ((19, 1), (27, 2), (23, 3)):
        g = np.arange(-2, 3) * 3.75
        grid = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
        pos = grid[np.argsort(np.linalg.norm(grid, axis=1), kind="stable")[:n]] + 15.0
        a = Atoms(f"Ar{n}", positions=pos, cell=np.eye(3) * 40, pbc=False)
        a.rattle(0.08, seed=seed)
        out.append(a)
    return out


def _relax(cls, kw, monkeypatch, flag, **run):
    monkeypatch.setenv("TM_RELAX_SUBSPACE", flag)
    res, st = Relaxation._run_with_options([a.copy() for a in _clusters()], LJModel(), optimizer=cls(**kw),
                                           cell=NoCell(), max_atoms=50, refill="eager", return_stats=True, **run)
    assert st.refills >= 1
    return res


@pytest.mark.parametrize("cls,kw", METHODS)
@pytest.mark.parametrize("storage", ["1", "compact"])
def test_relaxations_match_the_dense_steps(cls, kw, storage, monkeypatch):
    """Whole relaxations, batched with refills under a small atom budget. Over the first 25 steps the positions are
    the dense steps' to rounding; run to convergence, both find the same minimum in the same number of steps
    (over a few hundred steps of a flat Lennard-Jones landscape the rounding grows, so the minima agree to the
    accuracy of the force target, not to rounding)."""
    short = {f: _relax(cls, kw, monkeypatch, f, fmax=1e-9, steps=25) for f in ("0", storage)}
    for d, s in zip(short["0"], short[storage]):
        assert d.steps == s.steps == 25
        assert np.allclose(d.atoms.positions, s.atoms.positions, atol=1e-9, rtol=0), \
            np.abs(d.atoms.positions - s.atoms.positions).max()
    full = {f: _relax(cls, kw, monkeypatch, f, fmax=1e-3, steps=2000) for f in ("0", storage)}
    for d, s in zip(full["0"], full[storage]):
        assert d.converged and s.converged
        assert d.steps == s.steps, (d.steps, s.steps)
        assert abs(d.energy - s.energy) < 1e-6, d.energy - s.energy
        assert np.allclose(d.atoms.positions, s.atoms.positions, atol=1e-4), \
            np.abs(d.atoms.positions - s.atoms.positions).max()


@pytest.mark.parametrize("cls,kw", METHODS)
def test_orthogonality_until_dense_fallback(cls, kw, monkeypatch):
    ranks = []

    def check(opt, state):
        for q, rank in zip(state["q"], state["nq"].tolist()):
            if 0 < rank <= q.shape[1]:
                active = q[:, :rank]
                error = torch.linalg.matrix_norm(active.T @ active - torch.eye(rank), ord=2)
                assert error < 1e-10
                ranks.append(rank)

    _, state, _ = _drive(cls, kw, monkeypatch, subspace=True, iters=60, record=check)
    capacity = state["q"].shape[-1]
    assert max(ranks) >= capacity - 2
    assert (state["nq"] > capacity).any()


@pytest.mark.parametrize("cls,kw", METHODS)
@pytest.mark.parametrize("storage", ["1", "compact"])
def test_constrained_variable_cell_steps_match_dense(cls, kw, storage, monkeypatch):
    from ase.build import bulk
    from turbomace.constraints import FixAtoms
    from turbomace.relax import UnitCell

    atoms = bulk("Ar", "fcc", a=5.4, cubic=True) * (2, 2, 2)
    atoms.rattle(0.02, seed=18)
    results = []
    for flag in ("0", storage):
        monkeypatch.setenv("TM_RELAX_SUBSPACE", flag)
        opt = Relaxation(LJModel(), optimizer=cls(**kw), cell=UnitCell(), constraints=[FixAtoms([0])])
        result = opt.run(atoms.copy(), fmax=1e-12, steps=8)
        assert not result.failed and result.steps == 8
        results.append(result)
    dense, subspace = results
    assert np.linalg.norm(dense.atoms.cell.array - atoms.cell.array) > 1e-6
    np.testing.assert_allclose(subspace.atoms.cell.array, dense.atoms.cell.array, atol=1e-9, rtol=0)
    np.testing.assert_allclose(subspace.atoms.positions, dense.atoms.positions, atol=1e-9, rtol=0)


@pytest.mark.parametrize("cls,kw", METHODS)
@pytest.mark.parametrize("storage", ["1", "compact"])
def test_restart_with_saved_subspace_state(cls, kw, storage, monkeypatch, tmp_path):
    """Resume two differently padded systems mid-update and compare each subsequent step."""
    monkeypatch.setenv("TM_RELAX_SUBSPACE", storage)
    layout, x = _systems()
    live = torch.ones(layout.n_sys, dtype=torch.bool)

    def advance(opt, state, positions):
        e, g = rosenbrock_rows(positions)
        opts = {"energy": layout.ssum(e)} if opt.needs_energy else {}
        return positions + opt.step(state, layout, positions, -g, live, **opts)

    original = cls(**kw).fresh()
    state = original.new_state(len(x), layout.n_sys, layout.max_rows, x)
    for _ in range(8):
        x = advance(original, state, x)
    assert (state["nq"] > 2).all()
    path = tmp_path / "optimizer.pt"
    torch.save((x, state), path)
    resumed_x, resumed_state = torch.load(path, weights_only=True)
    resumed = cls(**kw).fresh()
    for _ in range(18):
        x = advance(original, state, x)
        resumed_x = advance(resumed, resumed_state, resumed_x)
        torch.testing.assert_close(resumed_x, x, atol=0, rtol=0)
        for key in state:
            torch.testing.assert_close(resumed_state[key], state[key], atol=0, rtol=0)


@pytest.mark.parametrize("cls,kw", METHODS)
def test_geometry_restart_reaches_same_minimum_as_dense(cls, kw, monkeypatch):
    """Restart through Relaxation.run with the returned geometry and a fresh optimiser."""
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "1")
    stopped = Relaxation(LJModel(), optimizer=cls(**kw), cell=NoCell()).run(_clusters()[0], steps=7, fmax=1e-6)
    assert not stopped.failed and stopped.steps == 7
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("TM_RELAX_SUBSPACE", flag)
        result = Relaxation(LJModel(), optimizer=cls(**kw), cell=NoCell()).run(stopped.atoms.copy(),
                                                                              steps=1200, fmax=1e-3)
        assert result.converged and not result.failed
        results.append(result)
    assert results[0].steps == results[1].steps
    np.testing.assert_allclose(results[0].atoms.positions, results[1].atoms.positions, rtol=0, atol=1e-4)
    assert abs(results[0].energy - results[1].energy) < 1e-6


def test_disabled_subspace_allocates_no_basis(monkeypatch):
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "0")
    opt = RFO()
    state = opt.new_state(40, 2, 20, torch.zeros(1))
    assert state["q"].numel() == 0
    opt.resize_dense(state, 30)
    assert state["q"].numel() == 0


@pytest.mark.parametrize("old_rows", [10, 20])
def test_growing_batch_keeps_dense_fallback(old_rows):
    opt = RFO()
    state = opt.new_state(old_rows * 2, 2, old_rows, torch.zeros(1))
    # System 0 has accepted Hessian updates without a complete basis. System 1 is newly admitted.
    state["has_prev"][0] = True
    if state["q"].shape[-1]:
        state["nq"][0] = state["q"].shape[-1] + 1
    opt.resize_dense(state, 36)
    assert state["nq"].tolist() == [state["q"].shape[-1] + 1, 0]


@pytest.mark.parametrize("cls,kw", METHODS)
def test_compact_growth_and_dense_fallback(cls, kw, monkeypatch):
    sizes = []

    def check(opt, st):
        b, q = st["b"], st["q"]
        sizes.append((b.shape[-1], q.shape[-1]))
        for basis, rank in zip(q, st["nq"].tolist()):
            active = basis[:, :rank]
            torch.testing.assert_close(active.T @ active, torch.eye(rank), atol=1e-10, rtol=0)

    dense, _, _ = _drive(cls, kw, monkeypatch, False, iters=30)
    monkeypatch.setattr(hessian, "_basis_cols", lambda d: 18)
    compact, _, _ = _drive(cls, kw, monkeypatch, "compact", iters=30, record=check)
    assert set(sizes) == {(16, 16), (18, 18), (60, 0)}
    for (x, _, r), (xd, _, rd) in zip(compact, dense):
        torch.testing.assert_close(x, xd, atol=1e-9, rtol=0)
        if r is not None:
            torch.testing.assert_close(r, rd, atol=1e-9, rtol=0)


def test_compact_rejected_steps_and_stalled_gradient(monkeypatch):
    opt = TrustRegionQuasiNewton(alpha=2.0)
    lay, x = _systems()
    live = torch.ones(2, dtype=torch.bool)
    x.zero_()
    f = torch.zeros_like(x)
    f[0, 0] = 1.0
    initial = torch.zeros(2)
    results = []
    for mode in ("1", "compact"):
        monkeypatch.setenv("TM_RELAX_SUBSPACE", mode)
        st = opt.new_state(len(x), 2, lay.max_rows, x)
        trial = opt.step(st, lay, x, f, live, energy=initial)
        higher = torch.tensor([2., 0.])
        step = opt.step(st, lay, trial, f - trial * 3., live, energy=higher)
        back, stop = opt.retreat(st, lay, trial, live, energy=higher)
        assert stop.tolist() == [True, False]
        assert st["nq"].tolist() == [1, 0]
        assert torch.equal(st["xb"], x)
        assert torch.equal(back, -trial)
        assert torch.equal(step[20:], torch.zeros_like(step[20:]))
        results.append((step, st["pred"], st["r"], st["slen"], st["eb"]))
    torch.testing.assert_close(*results, atol=1e-12, rtol=0)


def test_compact_resize_and_legacy_restart(monkeypatch):
    # Legacy states carry dense b even when the basis is not full.
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "1")
    opt = RFO(alpha=5.)
    legacy = opt.new_state(16, 1, 20, torch.zeros(1))
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "compact")
    compact = opt.new_state(16, 1, 20, torch.zeros(1))
    eye = torch.eye(60)
    mask = torch.ones(1, dtype=torch.bool)
    for state in (legacy, compact):
        for direction in range(15):
            pair = eye[direction:direction+1]
            opt._update_all(state, pair, 3 * pair + 1e-14 * eye[17:18], mask)
        before = state["b"].clone()
        opt._update_all(state, eye[15:16], -eye[15:16], mask)
        torch.testing.assert_close(before, state["b"], atol=0., rtol=0.)
        assert state["nq"].item() == 15
        opt.resize_dense(state, 31)
        fresh = opt.new_state(31, 1, 31, torch.zeros(1))
        opt.align_fresh(state, fresh)
        assert fresh["b"].shape == state["b"].shape
        assert fresh["q"].shape == state["q"].shape
        opt.resize_dense(state, 15)
    assert compact["b"].shape == (1, 45, 45)
    torch.testing.assert_close(compact["b"], legacy["b"], atol=1e-12, rtol=0)


def test_automatic_compact_selection(monkeypatch):
    from types import SimpleNamespace

    cuda = SimpleNamespace(is_cuda=True, dtype=torch.float64)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("TM_RELAX_SUBSPACE", raising=False)
    for mode in (None, "auto"):
        if mode:
            monkeypatch.setenv("TM_RELAX_SUBSPACE", mode)
        assert hessian._compact_on(1536, 8, cuda)
        assert hessian._compact_on(5184, 1, cuda)
        assert not hessian._compact_on(1536, 7, cuda)
        assert not hessian._compact_on(1533, 12, cuda)
        assert not hessian._compact_on(1536, 8, torch.zeros(1))
        assert not hessian._compact_on(1536, 8, SimpleNamespace(is_cuda=True, dtype=torch.float32))
    monkeypatch.setattr(torch.version, "hip", "test")
    assert not hessian._compact_on(1536, 8, cuda)
    monkeypatch.setattr(torch.version, "hip", None)
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_RELAX_SUBSPACE", mode)
        assert not hessian._compact_on(1536, 8, cuda)
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "compact")
    assert hessian._compact_on(60, 1, torch.zeros(1))


def test_automatic_refill_and_retry_preserve_history(monkeypatch):
    # Simulate a CUDA batch becoming too small for automatic selection at a refill.
    monkeypatch.delenv("TM_RELAX_SUBSPACE", raising=False)
    monkeypatch.setattr(hessian, "_compact_on", lambda d, n, like: n >= 2)
    opt = RFO(alpha=3.)
    state = opt.new_state(40, 2, 20, torch.zeros(1))
    old = dict(state)
    s, y = torch.eye(60)[:2], torch.eye(60)[2:4] + 2 * torch.eye(60)[:2]
    mask = torch.ones(2, dtype=torch.bool)
    opt._update_all(state, s, y, mask)
    assert not old["q"].any() and not old["nq"].any()
    opt._update_all(old, s, y, mask)
    torch.testing.assert_close(old, state, atol=0., rtol=0.)
    fresh = opt.new_state(20, 1, 20, torch.zeros(1))
    assert not hessian._compact(fresh)
    opt.align_fresh(state, fresh)
    assert hessian._compact(fresh) and fresh["q"].shape[2] == 16
    opt._materialise(state)
    opt.resize_dense(state, 31)
    assert not hessian._compact(state) and state["q"].shape[2] == 0
    # A subsequent refill may qualify on its own. Its fresh state must match
    # the dense fallback and cannot resurrect the earlier subspace.
    fresh = opt.new_state(62, 2, 31, torch.zeros(1))
    assert hessian._compact(fresh)
    opt.align_fresh(state, fresh)
    assert not hessian._compact(fresh) and fresh["q"].shape[2] == 0
    torch.testing.assert_close(fresh["b"][0], 3 * torch.eye(93))


@pytest.mark.parametrize("variable", [False, True])
def test_refill_reserves_padded_fallback_for_retained_system(monkeypatch, variable):
    from types import SimpleNamespace

    from turbomace.relax import driver

    # The retained structure is bigger than the incoming one. Both Hessians
    # use its padded dimension, including any cell rows.
    item = SimpleNamespace(n=64)
    run = SimpleNamespace(relax_cell=variable, queue=[item], max_systems=None, budget=1024, bfgs=True)
    needed = 2 * (3 * (512 + 3 * int(variable))) ** 2 * 8
    monkeypatch.setattr(driver, "BFGS_BUDGET", needed - 1)
    assert driver._BatchedRelaxRun.admit(run, [512]) == []
    monkeypatch.setattr(driver, "BFGS_BUDGET", needed)
    assert driver._BatchedRelaxRun.admit(run, [512]) == [item]
