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
    monkeypatch.setenv("TM_RELAX_SUBSPACE", "1" if subspace else "0")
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
def test_relaxations_match_the_dense_steps(cls, kw, monkeypatch):
    """Whole relaxations, batched with refills under a small atom budget. Over the first 25 steps the positions are
    the dense steps' to rounding; run to convergence, both find the same minimum in the same number of steps
    (over a few hundred steps of a flat Lennard-Jones landscape the rounding grows, so the minima agree to the
    accuracy of the force target, not to rounding)."""
    short = {f: _relax(cls, kw, monkeypatch, f, fmax=1e-9, steps=25) for f in ("0", "1")}
    for d, s in zip(short["0"], short["1"]):
        assert d.steps == s.steps == 25
        assert np.allclose(d.atoms.positions, s.atoms.positions, atol=1e-9, rtol=0), \
            np.abs(d.atoms.positions - s.atoms.positions).max()
    full = {f: _relax(cls, kw, monkeypatch, f, fmax=1e-3, steps=2000) for f in ("0", "1")}
    for d, s in zip(full["0"], full["1"]):
        assert d.converged and s.converged
        assert d.steps == s.steps, (d.steps, s.steps)
        assert abs(d.energy - s.energy) < 1e-6, d.energy - s.energy
        assert np.allclose(d.atoms.positions, s.atoms.positions, atol=1e-4), \
            np.abs(d.atoms.positions - s.atoms.positions).max()
