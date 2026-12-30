"""Preconditioned optimisers (turbomace.relax.PreconLBFGS / PreconFIRE with Exp, Packwood et al. 2016).

Checked on the smooth Lennard-Jones stand-in of ``relax_helpers``: the metric against its definition (eqs. 13 and
16), the direct and CG solves against each other, the ``mu`` probe against eq. 14 evaluated independently, the
minima against ASE's PreconLBFGS / PreconFIRE (black box), the step count against plain L-BFGS on a long,
ill-conditioned cell, and batch and refill invariance.
"""

from functools import lru_cache

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize.precon import Exp as ASE_Exp
from ase.optimize.precon import PreconFIRE as ASE_PreconFIRE
from ase.optimize.precon import PreconLBFGS as ASE_PreconLBFGS

from support.relax_helpers import LJCalculator, LJModel
from turbomace.relax import (FIRE, LBFGS, Exp, ExpCell, NoCell, Optimizer, PreconFIRE, PreconLBFGS,
                             Preconditioner, StepContext, Relaxation)
from turbomace.relax.optimizers import Layout

torch.set_default_dtype(torch.float64)


@pytest.fixture(autouse=True)
def _one_thread():
    # the LJ stand-in's gathers are many times slower on two threads of a shared node
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


class _Calc(LJCalculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        self.results["free_energy"] = self.results["energy"]


def vacancy(rep=(2, 2, 2), a=5.3, rattle=0.03, seed=1):
    s = bulk("Ar", "fcc", a=a, cubic=True).repeat(rep)
    del s[0]
    s.rattle(rattle, seed=seed)
    return s


def long_cell(n=24, amp=0.4, seed=0):
    """``n`` x 1 x 1 cubic fcc argon cells with a long-wavelength displacement and a small rattle: the
    unpreconditioned optimisers see a condition number growing with ``n``."""
    s = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((n, 1, 1))
    x = s.positions[:, 0]
    s.positions[:, 0] += amp * np.sin(2 * np.pi * x / s.cell[0, 0])
    s.rattle(0.02, seed=seed)
    return s


def ase_min(atoms, cls, cell=False, fmax=1e-4, steps=3000):
    b = atoms.copy()
    b.calc = _Calc()
    opt = cls(FrechetCellFilter(b) if cell else b, precon=ASE_Exp(), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return b, opt.nsteps


def unshift(a, b):
    """``b - a`` without the overall translation (the minimum of a periodic cell is defined up to one)."""
    d = b - a
    return d - d.mean(0)


def ctx_of(atoms_list):
    pos = torch.tensor(np.concatenate([a.positions for a in atoms_list]))
    cell = torch.tensor(np.stack([a.cell.array for a in atoms_list]))
    pbc = torch.tensor(np.stack([a.pbc for a in atoms_list]))
    sysi = torch.tensor(np.repeat(np.arange(len(atoms_list)), [len(a) for a in atoms_list]))
    lay = Layout(sysi, len(atoms_list), torch.cat([torch.arange(len(a)) for a in atoms_list]),
                 max(len(a) for a in atoms_list))
    return StepContext(pos, cell, pbc, sysi, len(pos), torch.zeros(len(atoms_list))), lay


# ---------------------------------------------------------------- construction

def test_constructors_validate():
    for kw in ({"A": -1}, {"r_cut": 0}, {"r_nn": -2}, {"mu": 0}, {"mu_c": float("nan")}, {"c_stab": 0},
               {"probe": -1e-2}, {"rebuild": 0}, {"mu_min": 0}, {"solver": "amg"}, {"tol": 1.0},
               {"max_iter": 0}, {"max_iter": 2.5}, {"r_cut": 3.0, "r_nn": 3.5}, {"A": True}):
        with pytest.raises(ValueError):
            Exp(**kw)
    for kw in ({"maxstep": 0}, {"memory": 0}, {"c1": 0.5}, {"c1": 0}, {"precon": "exp"}):
        with pytest.raises(ValueError):
            PreconLBFGS(**kw)
    for kw in ({"dt": 0}, {"fdec": 1.5}, {"finc": 0.9}, {"n_min": -1}, {"precon": 3}):
        with pytest.raises(ValueError):
            PreconFIRE(**kw)


@pytest.mark.parametrize("obj", [
    Exp(A=0.0, r_cut=4.0, r_nn=3.7, mu=0.05, mu_c=1.0, solver="cg", tol=1e-6, max_iter=50),
    PreconLBFGS(precon=Exp(A=1.5, solver="direct"), maxstep=0.1, memory=5, c1=0.2),
    PreconFIRE(precon=Exp(mu=0.1), dt=0.2, dtmax=2.0, n_min=3, astart=0.2),
])
def test_repr_and_round_trip(obj):
    import turbomace.relax as r

    again = eval(repr(obj), vars(r))
    assert again == obj and repr(again) == repr(obj)
    d = obj.to_dict()
    back = (Preconditioner if isinstance(obj, Preconditioner) else Optimizer).from_dict(d)
    assert back == obj and back.to_dict() == d
    import json

    assert json.loads(json.dumps(d)) == d


def _fire_dts(opt, n_steps, ctx=None):
    """dt after each of ``n_steps`` steps of a 1-row system under a constant force (every step after the first is
    downhill)."""
    lay = Layout(torch.zeros(1, dtype=torch.int64), 1, torch.arange(1), 1)
    st = opt.new_state(1, 1, 1, torch.zeros(1))
    live = torch.ones(1, dtype=torch.bool)
    kw = {} if ctx is None else {"ctx": ctx}
    out = []
    for _ in range(n_steps):
        opt.step(st, lay, torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 0.0]]), live, **kw)
        out.append(float(st["dt"][0]))
    return out


def test_precon_fire_grows_dt_one_step_after_fire():
    """DR1 (owner decision): PreconFIRE keeps ASE's timing, growing dt once the count of earlier downhill steps
    exceeds ``n_min``; FIRE follows Guenole et al. Algorithm 1, whose count includes the current step, so it grows
    one step earlier. With the identity metric PreconFIRE's step is otherwise FIRE's."""
    opt = PreconFIRE(n_min=3)
    opt.precon.begin = lambda st, lay, ctx, x, g, live: (torch.zeros_like(live), torch.zeros_like(x))
    opt.precon.solve = lambda st, lay, ctx, q: q
    opt.precon.apply = lambda st, lay, ctx, u: u
    precon = _fire_dts(opt, 7, ctx=object())
    fire = _fire_dts(FIRE(n_min=3), 7)
    # step 1 is fresh; steps 2.. are downhill. FIRE grows from step 5, PreconFIRE from step 6.
    assert fire[:4] == [0.1] * 4 and fire[4] == pytest.approx(0.11)
    assert precon[:5] == [0.1] * 5 and precon[5] == pytest.approx(0.11) and precon[6] == pytest.approx(0.121)
    assert precon[5:] == pytest.approx(fire[4:6])


# ---------------------------------------------------------------- the metric

def _dense_metric(atoms, A, rnn, rcut, c_stab):
    """Eq. 16 written out from all image pairs (independent of the module)."""
    from ase.neighborlist import neighbor_list

    i, j, d = neighbor_list("ijd", atoms, rcut)
    n = len(atoms)
    p = np.zeros((n, n))
    for a, b, r in zip(i, j, d):
        if r > 0:
            p[a, b] -= np.exp(-A * (r / rnn - 1))
    p[np.diag_indices(n)] = -p.sum(1) + c_stab
    return p


@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_metric_matches_definition_and_solves(solver):
    atoms = [vacancy(), vacancy((3, 2, 2), rattle=0.1, seed=4)]
    ctx, lay = ctx_of(atoms)
    pre = Exp(solver=solver, tol=1e-12)
    st = pre.new_state(ctx.n_atoms, 2, ctx.positions)
    st["p_mu"] = torch.tensor([1.0, 2.5])
    pre._build(st, ctx)
    for s, a in enumerate(atoms):
        d = a.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        assert float(st["p_rnn"][s]) == pytest.approx(d.min(1).max(), abs=1e-12)  # r_nn = max_i min_j r_ij
    u = torch.randn(ctx.n_atoms, 3, generator=torch.Generator().manual_seed(0))
    pu = pre.apply(st, lay, ctx, u)
    off = 0
    for s, a in enumerate(atoms):
        rnn = float(st["p_rnn"][s])
        p = float(st["p_mu"][s]) * _dense_metric(a, 3.0, rnn, 2 * rnn, 0.1)
        assert np.allclose(p, p.T)
        n = len(a)
        assert np.allclose(pu[off:off + n].numpy(), p @ u[off:off + n].numpy(), atol=1e-12)
        off += n
    z = pre.solve(st, lay, ctx, pu)
    assert torch.allclose(z, u, atol=1e-8)


@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_native_laplacian_matches_tensor_edge_order(solver, monkeypatch):
    from turbomace.relax import _host

    ctx, lay = ctx_of([vacancy(), long_cell()])
    pre = Exp(solver=solver, mu=1.0)
    st = pre.new_state(ctx.n_atoms, 2, ctx.positions)
    pre._build(st, ctx)
    graph = st["_graph"]
    q = torch.randn(ctx.positions.shape, generator=torch.Generator().manual_seed(7))
    before = q.clone()
    calls = []
    lap = _host.laplacian

    def counted(*args):
        calls.append(1)
        return lap(*args)

    monkeypatch.setattr(_host, "laplacian", counted)
    probe = pre._lap(graph, q, 0.0)
    y = pre.solve(st, lay, ctx, q)
    applied = pre.apply(st, lay, ctx, q)
    assert len(calls) >= 2 and (len(calls) > 2) == (solver == "cg")
    assert torch.equal(q, before)
    promoted = pre._lap(graph, q.float().double(), 0.0)
    calls.clear()
    for other in (q.t().contiguous().t(), q.float(), q.clone().requires_grad_()):
        got = pre._lap(graph, other, 0.0)
        assert got.dtype == probe.dtype
        assert got.requires_grad == other.requires_grad
        assert torch.equal(got, promoted if other.dtype == torch.float32 else probe)
    assert not calls
    monkeypatch.setattr(_host, "on_host", lambda *t: False)
    assert torch.equal(pre._lap(graph, q, 0.0), probe)
    assert torch.equal(pre.apply(st, lay, ctx, q), applied)
    assert torch.equal(pre.solve(st, lay, ctx, q), y)


@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_stabilisation_change_refreshes_the_inverse(solver):
    ctx, lay = ctx_of([vacancy(), long_cell()])
    pre = Exp(solver=solver, mu=1.0)
    st = pre.new_state(ctx.n_atoms, 2, ctx.positions)
    pre._build(st, ctx)
    q = torch.randn(ctx.positions.shape, generator=torch.Generator().manual_seed(7))
    for stab in (0.1, 0.4, 0.1):
        pre.c_stab = stab
        applied = pre.apply(st, lay, ctx, q)
        solved = pre.solve(st, lay, ctx, q)
        fresh = pre.new_state(ctx.n_atoms, 2, ctx.positions)
        pre._build(fresh, ctx)
        assert torch.equal(applied, pre.apply(fresh, lay, ctx, q))
        assert torch.equal(solved, pre.solve(fresh, lay, ctx, q))


def test_native_laplacian_bounds_and_empty_rows():
    from turbomace import _core

    lap = _core._relax_laplacian
    u = np.arange(6, dtype=np.float64).reshape(2, 3)
    out = np.empty_like(u)
    diag = np.array([3.0, 4.0])
    ids = np.array([1, 0], dtype=np.int64)
    off = np.array([-1.0, -2.0])
    lap(ids[:0], ids[:0], off[:0], diag, u, out)
    np.testing.assert_array_equal(out, u * diag[:, None])
    for bad in (ids - 1, ids + 1):
        with pytest.raises(IndexError):
            lap(ids, bad, off, diag, u, out)
        with pytest.raises(IndexError):
            lap(bad, ids, off, diag, u, out)
    with pytest.raises(ValueError):
        lap(ids, ids[:-1], off, diag, u, out)
    with pytest.raises(ValueError):
        lap(ids, ids, off, diag, u, out[:1])
    with pytest.raises(TypeError):
        lap(ids, ids, off, diag, u, out.astype(np.float32))


def _device_model(monkeypatch, atoms, batch_atoms):
    """Let ``solver="auto"`` choose as it does with a device model, with these limits for a solve on the host."""
    from turbomace.relax import precon

    monkeypatch.setattr(precon, "_DIRECT_ATOMS", atoms)
    monkeypatch.setattr(precon, "_DIRECT_BATCH_ATOMS", batch_atoms)
    monkeypatch.setattr(Exp, "_uses_cg", lambda self, device: self.solver != "direct")


@pytest.mark.parametrize("solver, sizes, host", [
    ("auto", (31,), True), ("auto", (31, 31), True), ("auto", (31, 31, 31), False), ("auto", (47,), False),
    ("auto", (31, 47), False), ("cg", (31,), False), ("direct", (47, 47, 47), True),
])
def test_auto_solves_small_batches_on_the_host(monkeypatch, solver, sizes, host):
    """At most 40 atoms per structure and 80 in the batch here."""
    _device_model(monkeypatch, 40, 80)
    atoms = [vacancy() if n == 31 else vacancy((3, 2, 2), rattle=0.1, seed=4) for n in sizes]
    assert tuple(map(len, atoms)) == sizes
    ctx, lay = ctx_of(atoms)
    pre = Exp(solver=solver, mu=1.0, tol=1e-12)
    st = pre.new_state(ctx.n_atoms, len(atoms), ctx.positions)
    pre._build(st, ctx)
    used = []
    for name in ("_cg", "_direct"):
        solve = getattr(Exp, name)
        monkeypatch.setattr(Exp, name, lambda *args, name=name, solve=solve: used.append(name) or solve(*args))
    u = torch.randn(ctx.n_atoms, 3, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(pre.solve(st, lay, ctx, pre.apply(st, lay, ctx, u)), u, rtol=0, atol=1e-8)
    assert used == ["_direct" if host else "_cg"]


def test_cg_cap_warns():
    """A CG solve stopped by max_iter above tol warns (the preconditioner is then approximate); one that converges
    does not."""
    import warnings

    from turbomace import TurboMACEWarning
    atoms = [vacancy((3, 2, 2), rattle=0.1, seed=4)]
    ctx, lay = ctx_of(atoms)
    q = torch.randn(ctx.n_atoms, 3, generator=torch.Generator().manual_seed(1))
    for max_iter, warns in ((3, True), (1000, False)):
        pre = Exp(solver="cg", tol=1e-12, max_iter=max_iter, mu=1.0)
        st = pre.new_state(ctx.n_atoms, 1, ctx.positions)
        pre._build(st, ctx)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            z = pre.solve(st, lay, ctx, q)
        hit = [w for w in rec if issubclass(w.category, TurboMACEWarning) and "max_iter=3" in str(w.message)]
        assert bool(hit) == warns, [str(w.message) for w in rec]
        if not warns:
            assert torch.allclose(pre.apply(st, lay, ctx, z), q, atol=1e-9)


@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_armijo_retries_reuse_the_direction(solver, monkeypatch):
    """Keep probes, ordinary retries, mixed acceptance, history reset and give-up in step with the eager path."""
    class EagerArmijo(PreconLBFGS):
        pass

    ctx, lay = ctx_of([vacancy(), vacancy(seed=3)])
    live = torch.tensor([True, True])
    opt, ref = (cls(precon=Exp(solver=solver), memory=3) for cls in (PreconLBFGS, EagerArmijo))
    x = ctx.positions.clone()
    initial = x.clone()
    st, eager = (alg.new_state(len(x), 2, lay.max_rows, x) for alg in (opt, ref))
    f0 = torch.randn(x.shape, generator=torch.Generator().manual_seed(7))
    solve = opt.precon.solve
    calls = []

    def counted(*args):
        calls.append(1)
        return solve(*args)

    monkeypatch.setattr(opt.precon, "solve", counted)
    for i, (energies, solves) in enumerate([([0., 0.], 0), ([0., 0.], 1), ([1., 1.], 0),
                                            ([-1., 1.], 1), ([2., 2.], 1)]):
        if i == 4:
            # Only the first system has an accepted pair. The other gives up at the trial.
            assert st["valid"].any(0).tolist() == [True, False]
            for state in (st, eager):
                state["alpha"].fill_(1e-12)
            x = st["x0"] + lay.rows(st["alpha"]) * st["p"]
        ctx.energy = x.new_tensor(energies)
        ctx.positions = x
        f = f0 - 2 * (x - initial)
        calls.clear()
        dx = opt.step(st, lay, x, f, live, ctx=ctx)
        want = ref.step(eager, lay, x, f, live, ctx=ctx)
        assert len(calls) == solves
        torch.testing.assert_close(dx, want, rtol=0, atol=0)
        for key in opt.tags:
            torch.testing.assert_close(st[key], eager[key], rtol=0, atol=0, equal_nan=True)
        x = x + dx
    assert not st["valid"].any()
    assert st["e0"].tolist() == [-1., 2.]


@pytest.mark.parametrize("retry", [True, False])
def test_discarded_direction_does_not_extend_batched_cg(retry, monkeypatch):
    """The long system either backtracks or finishes. Only the vacancy needs a direction."""
    import warnings

    from turbomace import TurboMACEWarning
    from turbomace.relax.precon import _CG_CHECK

    class EagerArmijo(PreconLBFGS):
        pass

    ctx, lay = ctx_of([vacancy(), long_cell()])
    x = ctx.positions
    f = torch.randn(x.shape, generator=torch.Generator().manual_seed(19))
    opt, ref = (cls(precon=Exp(solver="cg", mu=1.0), memory=3) for cls in (PreconLBFGS, EagerArmijo))
    st, eager = (alg.new_state(len(x), 2, lay.max_rows, x) for alg in (opt, ref))
    live = torch.ones(2, dtype=torch.bool)
    dx = opt.step(st, lay, x, f, live, ctx=ctx)
    torch.testing.assert_close(dx, ref.step(eager, lay, x, f, live, ctx=ctx), rtol=0, atol=0)
    ctx.positions = x + dx
    ctx.energy = x.new_tensor([-1e4, 1e4])
    live[1] = retry
    calls = []
    lap = Exp._lap

    def counted(pre, graph, u, stab):
        if stab:  # exclude the common probe bookkeeping
            calls.append(1)
        return lap(pre, graph, u, stab)

    monkeypatch.setattr(Exp, "_lap", counted)
    args = (lay, ctx.positions, f - 2 * dx, live)
    # The vacancy passes at the first check. A discarded system must not trigger a warning.
    opt.precon.max_iter = _CG_CHECK
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        got = opt.step(st, *args, ctx=ctx)
    needed = len(calls)
    calls.clear()
    want = ref.step(eager, *args, ctx=ctx)
    assert 0 < needed < len(calls)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    for key in opt.tags:
        torch.testing.assert_close(st[key], eager[key], rtol=0, atol=0, equal_nan=True)


def test_finished_probes_skip_the_metric_but_still_rebuild(monkeypatch):
    """A system can start its probe after another has finished. Once both are done only the graph can change."""
    ctx, lay = ctx_of([vacancy(), long_cell()])
    pre = Exp(solver="cg")
    x = ctx.positions
    st = pre.new_state(len(x), 2, x)
    live = torch.tensor([True, False])

    def begin():
        return pre.begin(st, lay, ctx, ctx.positions, 2 * ctx.positions, live)

    first, dr = begin()
    assert first.tolist() == [True, False]
    ctx.positions = x + dr
    live[1] = True
    second, dr = begin()
    assert second.tolist() == [False, True]
    ctx.positions = ctx.positions + dr
    begin()
    assert st["p_phase"].tolist() == [2, 2]
    mu = st["p_mu"].clone()
    assert torch.isfinite(mu).all()

    def unexpected(*args):
        pytest.fail("repeated the completed probe")

    monkeypatch.setattr(pre, "_lap", unexpected)
    monkeypatch.setattr(pre, "_probe", unexpected)
    before = st["_graph"]
    for rebuild in (False, True):
        if rebuild:
            ctx.positions = ctx.positions.clone()
            ctx.positions[0, 0] += st["p_rnn"][0]
        start, dr = begin()
        assert not start.any() and not dr.any()
        assert (st["_graph"] is not before) == rebuild
        assert torch.equal(st["p_mu"], mu)


def test_cg_reuses_the_system_plan_and_skips_converged_rhs(monkeypatch):
    from turbomace.relax import precon

    ctx, lay = ctx_of([vacancy(), long_cell()])
    pre = Exp(solver="cg", mu=1.0)
    x = ctx.positions
    st = pre.new_state(len(x), 2, x)
    plans, calls = [], []
    segments, lap = precon.Segments, pre._lap

    def plan(index, *args, **kwargs):
        if index is ctx.system:
            plans.append(index)
        return segments(index, *args, **kwargs)

    def counted(*args):
        calls.append(1)
        return lap(*args)

    monkeypatch.setattr(precon, "Segments", plan)
    monkeypatch.setattr(pre, "_lap", counted)
    pre._build(st, ctx)
    q = torch.zeros_like(x)
    assert torch.equal(pre.solve(st, lay, ctx, q), q)
    assert len(calls) <= 1  # already converged at the initial residual
    q = torch.randn(x.shape, generator=torch.Generator().manual_seed(7))
    q[ctx.system == 1] = 0.0
    before = q.clone()
    y = pre.solve(st, lay, ctx, q)
    assert torch.equal(pre.solve(st, lay, ctx, q), y)
    assert torch.equal(q, before) and not y[ctx.system == 1].any()
    assert len(plans) == 1
    pre._build(st, ctx)
    assert torch.equal(pre.solve(st, lay, ctx, q), y)
    assert len(plans) == 2


def test_cg_keeps_the_stable_edge_order(monkeypatch):
    """Supply the deterministic device plan on a CPU. A rebuild should consume its permutation once."""
    from turbomace.relax import precon

    ctx, lay = ctx_of([vacancy(), long_cell()])
    pre = Exp(solver="cg", mu=1.0)
    st = pre.new_state(ctx.n_atoms, 2, ctx.positions)
    q = torch.randn(ctx.positions.shape, generator=torch.Generator().manual_seed(7))
    pre._build(st, ctx)
    ref = st["_graph"]
    expected = pre.solve(st, lay, ctx, q)
    segments = precon.Segments
    order = torch.argsort(ref["rcv"], stable=True)
    bounds = torch.searchsorted(ref["rcv"][order], torch.arange(ctx.n_atoms + 1))

    def plan(index, size, *, sorted=False, offsets=None):
        seg = segments(index, size, sorted=sorted)
        if not sorted:
            seg.perm, seg.offsets = order, bounds
        elif size == ctx.n_atoms:
            assert offsets is bounds
        return seg

    monkeypatch.setattr(precon, "Segments", plan)
    pre._build(st, ctx)
    graph = st["_graph"]
    assert graph["seg"].perm is None
    for key in ("snd", "rcv", "off"):
        assert torch.equal(graph[key], ref[key][order])
    assert torch.equal(pre.solve(st, lay, ctx, q), expected)


def test_mu_probe_matches_eq14():
    """The first step is the test displacement of eq. 15; mu then follows eq. 14 (checked with ASE forces)."""
    a = vacancy((3, 2, 2), rattle=0.05)
    ctx, lay = ctx_of([a])
    opt = PreconLBFGS().fresh()
    st = opt.new_state(len(a), 1, len(a), ctx.positions)
    calc = _Calc()
    b = a.copy()
    b.calc = calc
    f0 = torch.tensor(b.get_forces())
    ctx.energy[:] = b.get_potential_energy()
    x0 = ctx.positions.clone()
    v = opt.step(st, lay, x0, f0, torch.ones(1, dtype=torch.bool), ctx=ctx)
    rnn = float(st["p_rnn"][0])
    L = np.linalg.norm(a.cell.array, axis=1)
    assert np.allclose(v.numpy(), 1e-2 * rnn * np.sin(a.positions / L), atol=1e-14)
    b.positions = a.positions + v.numpy()
    f1 = b.get_forces()
    ctx1 = StepContext(torch.tensor(b.positions), ctx.cell, ctx.pbc, ctx.system, len(a),
                       torch.tensor([b.get_potential_energy()]))
    opt.step(st, lay, ctx1.positions, torch.tensor(f1), torch.ones(1, dtype=torch.bool), ctx=ctx1)
    vv = v.numpy()
    p1 = _dense_metric(a, 3.0, rnn, 2 * rnn, 0.0)
    mu = np.sum(vv * -(f1 - f0.numpy())) / np.sum(vv * (p1 @ vv))
    assert mu > 0
    assert float(st["p_mu"][0]) == pytest.approx(mu, rel=1e-6)


# ---------------------------------------------------------------- minima against ASE

@pytest.mark.parametrize("ours,theirs", [(PreconLBFGS, ASE_PreconLBFGS), (PreconFIRE, ASE_PreconFIRE)])
def test_fixed_cell_minimum_matches_ase(ours, theirs):
    a = vacancy((3, 2, 2), rattle=0.05)
    ref, _ = ase_min(a, theirs)
    r = Relaxation(LJModel(), optimizer=ours(precon=Exp(solver="direct")), cell=NoCell()).run(a, fmax=1e-4, steps=2000)
    assert r.converged
    assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-8
    assert np.abs(unshift(ref.positions, r.atoms.positions)).max() < 2e-3


def test_cluster_minimum_matches_ase():
    from ase import Atoms

    pos = bulk("Ar", "fcc", a=5.3, cubic=True).repeat((2, 2, 2)).positions
    pos = pos[np.argsort(np.linalg.norm(pos - pos.mean(0), axis=1))[:13]]
    a = Atoms("Ar13", positions=pos, cell=np.eye(3) * 30, pbc=False)
    a.rattle(0.05, seed=1)
    ref, _ = ase_min(a, ASE_PreconLBFGS)
    r = Relaxation(LJModel(), optimizer=PreconLBFGS(), cell=NoCell()).run(a, fmax=1e-4)
    assert r.converged and abs(r.energy - ref.get_potential_energy()) < 1e-6


def strained_vacancy():
    a = vacancy((2, 2, 2), rattle=0.03)
    a.set_cell(a.cell * 1.02, scale_atoms=True)
    return a


@lru_cache(maxsize=None)
def ase_variable_cell():
    return ase_min(strained_vacancy(), ASE_PreconLBFGS, cell=True, fmax=1e-5)[0]


@pytest.mark.parametrize("ours", [PreconLBFGS, PreconFIRE])
def test_variable_cell_minimum_matches_ase(ours):
    a = strained_vacancy()
    ref = ase_variable_cell()
    r = Relaxation(LJModel(), optimizer=ours(), cell=ExpCell()).run(a, fmax=1e-5, steps=3000)
    assert r.converged
    assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-8
    assert np.abs(r.atoms.cell.lengths() - ref.cell.lengths()).max() < 2e-3


# ---------------------------------------------------------------- conditioning

def test_fewer_steps_on_a_long_cell():
    """On a 48 x 1 x 1 cell with a long-wavelength displacement PreconLBFGS needs far fewer evaluations than plain
    L-BFGS (Packwood et al. Fig. 4), and reaches the minimum."""
    a = long_cell(48)
    steps, energy = {}, {}
    for opt in (LBFGS(), PreconLBFGS()):
        r = Relaxation(LJModel(), optimizer=opt, cell=NoCell()).run(a, fmax=1e-4, steps=3000)
        assert r.converged
        steps[type(opt).__name__], energy[type(opt).__name__] = r.steps, r.energy
    assert steps["PreconLBFGS"] <= 0.5 * steps["LBFGS"], steps
    # the plain optimiser can stop on the soft long-wavelength mode, above the minimum
    assert energy["LBFGS"] > energy["PreconLBFGS"] - 1e-6, energy


# ---------------------------------------------------------------- batching

@pytest.mark.parametrize("opt,variable", [(PreconLBFGS(), True), (PreconFIRE(), False),
                                          (PreconLBFGS(precon=Exp(solver="cg")), False)])
def test_batch_and_refill_invariance(opt, variable):
    structs = [vacancy((2, 2, 2), rattle=0.04, seed=1), vacancy((3, 2, 2), rattle=0.06, seed=2),
               vacancy((2, 2, 2), a=5.4, rattle=0.05, seed=3)]
    cell = ExpCell() if variable else NoCell()
    alone = [Relaxation(LJModel(), optimizer=opt, cell=cell).run(s, fmax=1e-4, steps=500) for s in structs]
    for kw in ({}, {"max_systems": 2, "refill": "eager"}):
        together = Relaxation._run_with_options(structs, LJModel(), optimizer=opt, cell=cell, fmax=1e-4, steps=500, **kw)
        for x, y in zip(alone, together):
            assert x.converged and y.converged
            assert x.steps == y.steps
            assert abs(x.energy - y.energy) < 1e-10
            assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-7
            assert np.abs(x.atoms.cell.array - y.atoms.cell.array).max() < 1e-7


def test_refills_that_change_the_solver_keep_the_result(monkeypatch):
    """The first two structures are solved on the host. The larger third one, refilled later, needs CG."""
    _device_model(monkeypatch, 40, 70)
    structs = [vacancy((2, 2, 2), rattle=0.04, seed=1), vacancy((2, 2, 2), a=5.4, rattle=0.05, seed=3),
               vacancy((3, 2, 2), rattle=0.06, seed=2)]
    options = dict(optimizer=PreconLBFGS(), cell=ExpCell(), fmax=1e-4, steps=500)
    alone = [Relaxation._run_with_options([a], LJModel(), **options)[0] for a in structs]
    used = []
    for name in ("_cg", "_direct"):
        solve = getattr(Exp, name)
        monkeypatch.setattr(Exp, name, lambda *args, name=name, solve=solve: used.append(name) or solve(*args))
    together = Relaxation._run_with_options(structs, LJModel(), max_systems=2, refill="eager", **options)
    assert used[0] == "_direct" and "_cg" in used
    for want, got in zip(alone, together):
        assert want.converged and got.converged and got.steps == want.steps
        assert abs(got.energy - want.energy) < 1e-10
        assert np.abs(got.atoms.positions - want.atoms.positions).max() < 1e-7
        assert np.abs(got.atoms.cell.array - want.atoms.cell.array).max() < 1e-7


@pytest.mark.parametrize("cell", [ExpCell(hydrostatic_strain=True), ExpCell(constant_volume=True),
                                  ExpCell(mask=[1, 1, 0, 0, 0, 1], pressure=0.002)])
def test_constrained_cells_match_lbfgs(cell):
    """The cell probe keeps a part under every constraint, so mu_c is a real estimate and the minimum is the
    plain optimiser's."""
    a = strained_vacancy()
    a.set_cell(a.cell.array @ (np.eye(3) + 0.01 * np.array([[1, 0.3, 0], [0.3, -1, 0], [0, 0, 0.5]])),
               scale_atoms=True)
    ref = Relaxation(LJModel(), optimizer=LBFGS(), cell=cell).run(a, fmax=1e-5, steps=3000)
    r = Relaxation(LJModel(), optimizer=PreconLBFGS(), cell=cell).run(a, fmax=1e-5, steps=3000)
    assert r.converged
    # the enthalpy is the objective (E alone moves with the volume inside the force threshold); the cell is
    # defined up to a rotation
    h, h_ref = (x.energy + cell.pressure * x.atoms.get_volume() for x in (r, ref))
    assert abs(h - h_ref) / len(a) < 1e-8
    par, par_ref = r.atoms.cell.cellpar(), ref.atoms.cell.cellpar()
    assert np.abs(par[:3] - par_ref[:3]).max() < 2e-3 and np.abs(par[3:] - par_ref[3:]).max() < 0.02
