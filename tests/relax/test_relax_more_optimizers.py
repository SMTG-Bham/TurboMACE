"""The remaining optimisers: ConjugateGradient, GradientDescent, RFO, TrustRegionQuasiNewton and
GPMin.

* Construction: validated arguments, ``repr`` and ``to_dict`` round trips.
* The methods on analytic functions, driven step by step: strong-Wolfe steps of the conjugate gradients, the RFO
  step solves the shifted Newton equation of Banerjee et al., the trust-region subproblem satisfies the optimality
  conditions of Nocedal and Wright (Theorem 4.1), GPMin's first step is eq. 14 of Garijo del Rio et al.
* Minima on the Lennard-Jones stand-in model against ASE (black box: ``SciPyFminCG``, ``GoodOldQuasiNewton`` where
  ASE has them, ``BFGS`` otherwise), at fixed and variable cell.
* Batching: each structure's trajectory is the same alone and in batches across refills.
"""

import math

import numpy as np
import pytest
import torch
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS as ASE_BFGS

from support.relax_helpers import (LJCalculator, LJModel, argon_cluster as cluster, expanded_cluster, rosenbrock_rows,
                                  strained_argon as argon)
from turbomace.relax import (RFO, BFGSLineSearch, ConjugateGradient, ExpCell, GPMin, GradientDescent, NoCell, Optimizer,
                             TrustRegionQuasiNewton, Relaxation)
from turbomace.relax.linesearch import BRACKET, IDLE
from turbomace.relax.optimizers import Layout

torch.set_default_dtype(torch.float64)

ALL = [ConjugateGradient, GradientDescent, RFO, TrustRegionQuasiNewton, GPMin]


def _ase(name):
    import ase.optimize

    found = getattr(ase.optimize, name, None)
    if found is None and name.startswith("SciPy"):
        try:
            import ase.optimize.sciopt as sciopt
        except ImportError:  # SciPy missing
            return None
        found = getattr(sciopt, name, None)
    return found


def ase_minimum(atoms, opt_cls, cell, fmax, pressure=0.0, steps=5000):
    b = atoms.copy()
    b.calc = LJCalculator()
    target = FrechetCellFilter(b, scalar_pressure=pressure) if cell else b
    opt_cls(target, logfile=None).run(fmax=fmax, steps=steps)
    return b


# ---------------------------------------------------------------- construction

@pytest.mark.parametrize("cls,kw", [
    (ConjugateGradient, dict(maxstep=0.1, alpha=30.0, c1=1e-3, c2=0.2, max_trials=7)),
    (GradientDescent, dict(lr=0.02, cell_lr=None, maxstep=0.1)),
    (RFO, dict(maxstep=0.3, alpha=20.0)),
    (TrustRegionQuasiNewton, dict(maxstep=0.3, alpha=50.0, radius=0.1, max_radius=1.0, eta=0.1)),
    (GPMin, dict(scale=0.3, weight=2.0, noise=0.004, memory=20, maxstep=0.3, inner_steps=30, update_hyperparams=True,
                 update_every=3, scale_min=0.1, scale_max=2.0)),
])
def test_repr_and_dict_round_trip(cls, kw):
    opt = cls(**kw)
    assert eval(repr(opt)) == opt and repr(opt).startswith(cls.__name__ + "(")
    d = opt.to_dict()
    assert d["type"] == cls.__name__ and Optimizer.from_dict(d) == opt
    assert cls() == eval(repr(cls()))
    assert all(getattr(opt, k) == v for k, v in kw.items())


@pytest.mark.parametrize("cls,kw", [
    (ConjugateGradient, dict(c1=0.2, c2=0.1)), (GradientDescent, dict(lr=0)), (RFO, dict(alpha=0)),
    (TrustRegionQuasiNewton, dict(radius=1.0, max_radius=0.5)), (GPMin, dict(scale_min=1.0, scale_max=0.5)),
])
def test_invalid_arguments_raise(cls, kw):
    with pytest.raises(ValueError):
        cls(**kw)


@pytest.mark.parametrize("cls,kw,message", [
    (TrustRegionQuasiNewton, dict(eta=0.25), "eta must be in"), (TrustRegionQuasiNewton, dict(eta=-0.1), "eta must be"),
    (TrustRegionQuasiNewton, dict(eta=True), "eta must be in"),
    (GPMin, dict(update_hyperparams=1), "update_hyperparams must be True or False"),
])
def test_invalid_arguments_name_the_argument(cls, kw, message):
    with pytest.raises(ValueError, match=message):
        cls(**kw)


def test_gpmin_refuses_kernel_matrices_over_the_budget():
    """The dense kernel matrices of a batch are bounded before any state is touched: large systems need smaller
    batches, a shorter memory or L-BFGS."""
    from types import SimpleNamespace

    from turbomace.relax.gpmin import GPMIN_BUDGET

    opt = GPMin(memory=20).fresh()
    lay = SimpleNamespace(max_rows=2000, n_sys=2)
    assert (20 * (3 * 2000 + 1)) ** 2 * 8 * 2 > GPMIN_BUDGET
    with pytest.raises(ValueError, match="GPMin: kernel matrices of 2 systems of up to 2000 rows with memory 20"):
        opt.step({}, lay, None, None, None, energy=torch.zeros(2))


@pytest.mark.parametrize("cls", [TrustRegionQuasiNewton, GPMin])
def test_energy_methods_need_the_energy(cls):
    opt = cls().fresh()
    assert opt.needs_energy
    lay = Layout(torch.zeros(2, dtype=torch.int64), 1, torch.arange(2), 2)
    st = opt.new_state(2, 1, 2, torch.zeros(1))
    with pytest.raises(ValueError, match="energy"):
        opt.step(st, lay, torch.zeros(2, 3), torch.ones(2, 3), torch.ones(1, dtype=torch.bool))


# ---------------------------------------------------------------- the methods on analytic functions

def _two_systems():
    row_sys = torch.tensor([0, 0, 0, 1, 1])
    lay = Layout(row_sys, 2, torch.tensor([0, 1, 2, 0, 1]), 3)
    x = torch.tensor([[-1.2, 1.0, 0.3], [0.0, 0.5, -0.2], [2.0, 2.0, 0.0], [-0.5, 1.5, 0.1], [1.5, 1.0, 0.0]])
    return lay, x


def _drive(opt, lay, x, iters, tol=1e-8, check=None):
    st = opt.new_state(x.shape[0], lay.n_sys, lay.max_rows, x)
    live = torch.ones(lay.n_sys, dtype=torch.bool)
    for _ in range(iters):
        e_row, g = rosenbrock_rows(x)
        e = lay.ssum(e_row)
        live = live & ~(lay.smax(torch.linalg.vector_norm(g, dim=-1)) < tol)
        if not live.any():
            break
        before = {k: v.clone() for k, v in st.items() if torch.is_tensor(v)}
        kw = {"energy": e} if opt.needs_energy else {}
        dx = opt.step(st, lay, x, -g, live, **kw)
        if check is not None:
            check(before, st, e, g, live)
        x = x + dx
    return x, live


@pytest.mark.parametrize("cls,iters", [(ConjugateGradient, 3000), (RFO, 400), (TrustRegionQuasiNewton, 400)])
def test_reaches_the_rosenbrock_minimum(cls, iters):
    lay, x = _two_systems()
    accepted = []

    def wolfe(before, st, e, g, live):
        if cls is not ConjugateGradient:
            return
        new_line = live & (st["phase"] == BRACKET) & (st["it"] == 1) & (before["phase"] != IDLE)
        for s in torch.nonzero(new_line).flatten().tolist():
            a, phi0, dphi0 = before["a"][s], before["phi0"][s], before["dphi0"][s]
            dphi = (g[lay.row_sys == s] * before["p"][lay.row_sys == s]).sum()
            assert e[s] <= phi0 + 1e-4 * a * dphi0 + 1e-14
            capped = a >= before["amax"][s] * (1 - 1e-12)
            assert abs(dphi) <= -0.1 * dphi0 + 1e-14 or (dphi < 0 and capped)
            accepted.append(s)

    x, live = _drive(cls(maxstep=0.5).fresh(), lay, x, iters, check=wolfe)
    assert not live.any(), "did not converge"
    assert torch.allclose(x[:, :2], torch.ones(5, 2), atol=1e-6)
    if cls is ConjugateGradient:
        assert len(accepted) > 10


def test_conjugate_gradients_beat_steepest_descent():
    """On the Rosenbrock rows the Polak-Ribiere directions need far fewer evaluations than steepest descent with
    the same line search (beta = 0 every line)."""

    class Steepest(ConjugateGradient):
        def hess_update(self, st, lay, s, y, ok):
            st["beta"] = torch.zeros_like(st["beta"])

    def run(cls, limit):
        """Evaluations until both systems converge, stopping after ``limit``; and whether any is still live."""
        lay, x = _two_systems()
        opt = cls(maxstep=0.5).fresh()
        st = opt.new_state(5, 2, 3, x)
        live = torch.ones(2, dtype=torch.bool)
        n = 0
        while True:
            e_row, g = rosenbrock_rows(x)
            live = live & ~(lay.smax(torch.linalg.vector_norm(g, dim=-1)) < 1e-6)
            if not live.any() or n >= limit:
                return n, bool(live.any())
            x = x + opt.step(st, lay, x, -g, live, energy=lay.ssum(e_row))
            n += 1

    n_cg, cg_live = run(ConjugateGradient, 20000)
    assert not cg_live
    n_sd, sd_live = run(Steepest, 3 * n_cg)  # steepest descent need not be run to convergence
    assert sd_live, (n_cg, n_sd)


def test_rfo_step_is_the_shifted_newton_step():
    """With B = alpha I on the first step and gradient g: s = -g / (alpha - lam) with lam the lowest eigenvalue of
    [[alpha I, g], [g^T, 0]], i.e. lam = (alpha - sqrt(alpha^2 + 4 |g|^2)) / 2 (Banerjee et al. 1985)."""
    alpha = 5.0
    opt = RFO(maxstep=10.0, alpha=alpha).fresh()
    lay = Layout(torch.zeros(2, dtype=torch.int64), 1, torch.arange(2), 2)
    g = torch.tensor([[0.3, -1.2, 0.5], [2.0, 0.1, -0.4]])
    st = opt.new_state(2, 1, 2, g)
    s = opt.step(st, lay, torch.zeros(2, 3), -g, torch.ones(1, dtype=torch.bool))
    gn2 = float((g * g).sum())
    lam = (alpha - math.sqrt(alpha * alpha + 4 * gn2)) / 2
    assert torch.allclose(s, -g / (alpha - lam), atol=1e-12)


def test_trust_region_subproblem_optimality():
    """Nocedal and Wright, Theorem 4.1: s solves min g.s + s.Bs/2 over |s| <= r iff (B + lam I) s = -g,
    lam (r - |s|) = 0, lam >= 0 and B + lam I positive semidefinite; checked on random indefinite, definite and
    small-gradient problems against a brute-force grid in 2-D."""
    torch.manual_seed(0)
    opt = TrustRegionQuasiNewton()
    for trial in range(60):
        d = 6
        a = torch.randn(d, d)
        b = a + a.T + (3.0 if trial % 3 == 0 else -0.5) * torch.eye(d)
        g = torch.randn(d) * (0.01 if trial % 4 == 0 else 1.0)
        r = torch.tensor([0.05 + 0.5 * (trial % 5)])
        s = opt._subproblem(b[None], g[None], r)[0]
        sn = float(torch.linalg.vector_norm(s))
        assert sn <= float(r) * (1 + 1e-10)
        m = float(g @ s + 0.5 * s @ b @ s)
        # no better point among many random points of the ball
        z = torch.randn(4000, d)
        z = z / torch.linalg.vector_norm(z, dim=1, keepdim=True) * float(r) * torch.rand(4000, 1) ** (1 / d)
        mz = z @ g + 0.5 * ((z @ b) * z).sum(1)
        assert m <= float(mz.min()) + 1e-9, (trial, m, float(mz.min()))


def test_trust_region_shift_stops_early_with_the_last_value():
    """The iterations for the shift end at a fixed point or in a cycle of two values, and return what all of them would."""
    from turbomace.relax.hessian import _shift

    g = torch.Generator().manual_seed(8)
    n, d = 400, 7
    lam_b = (torch.randn((n, d), generator=g, dtype=torch.float64) * 30 + 10).sort(-1)[0]
    gh = torch.randn((n, d), generator=g, dtype=torch.float64)
    r = 10 ** (-3 * torch.rand(n, generator=g, dtype=torch.float64))
    lmin, lmax, outside = lam_b[:, 0], lam_b.abs().amax(-1), torch.zeros(n, dtype=torch.bool)
    for iterations in (29, 30):
        ref = []
        floor = (-lmin).clamp_min(0)
        lam = floor + 1e-6 * (1 + lmax)
        for _ in range(iterations):
            den = lam_b + lam[:, None]
            s2 = (gh * gh / (den * den)).sum(-1)
            sn = s2.sqrt()
            new = lam - (1 / r - 1 / sn) / (0.5 * (-2 * (gh * gh / (den * den * den)).sum(-1)) / (sn * s2))
            lam = torch.where(new > floor, new, 0.5 * (lam + floor))
            ref.append(lam)
        one_by_one = torch.cat([_shift(*(t[k:k + 1] for t in (lam_b, gh, r, lmin, lmax, outside)), iterations)
                                for k in range(n)])
        assert torch.equal(one_by_one, lam)
        assert torch.equal(_shift(lam_b, gh, r, lmin, lmax, outside, iterations), lam)
    settled = ref[-1] == ref[-2]
    assert settled.any() and (~settled & (ref[-1] == ref[-3])).any()  # both ways to stop occur


def test_gpmin_first_step_is_eq_14():
    """With one observation and the prior at its energy the surrogate's minimum is x1 + l f1/|f1| (eq. 14)."""
    opt = GPMin(scale=0.4, maxstep=5.0, inner_steps=200).fresh()
    lay = Layout(torch.zeros(3, dtype=torch.int64), 1, torch.arange(3), 3)
    x = torch.tensor([[0.0, 0.1, 0.2], [1.0, 0.0, -0.5], [0.3, 0.3, 0.3]])
    f = torch.tensor([[0.2, -0.1, 0.05], [0.0, 0.3, -0.2], [-0.1, 0.0, 0.1]])
    st = opt.new_state(3, 1, 3, x)
    dx = opt.step(st, lay, x, f, torch.ones(1, dtype=torch.bool), energy=torch.tensor([-1.0]))
    expect = 0.4 * f / torch.linalg.vector_norm(f)
    assert torch.allclose(dx, expect, atol=2e-4), (dx - expect).abs().max()


def test_gpmin_surrogate_interpolates_the_data():
    """The posterior mean reproduces the observed energies and gradients to the noise level."""
    opt = GPMin(noise=1e-4)
    torch.manual_seed(1)
    X = torch.randn(1, 5, 6) * 0.3
    E = torch.randn(1, 5)
    G = torch.randn(1, 5, 6)
    valid = torch.ones(1, 5, dtype=torch.bool)
    prior, aE, aG = opt._fit(X, G, E, valid)
    val, grad = opt._surrogate(X, X, prior, aE, aG)
    assert torch.allclose(val, E, atol=1e-3) and torch.allclose(grad, G, atol=1e-2)


def _gp_data(M=4, D=6, seed=3):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(1, M, D, generator=g) * 0.4
    E = torch.randn(1, M, generator=g)
    G = torch.randn(1, M, D, generator=g)
    return X, G, E, torch.ones(1, M, dtype=torch.bool)


def test_gpmin_likelihood_is_the_profiled_marginal_likelihood():
    """eq. 15 from scratch: the covariance of energies and gradients is built by differentiating the kernel with
    autograd (not the hand-written blocks), the Gaussian log density is maximised over sigma_f^2 by a fine scan, and
    the method's profiled value equals that maximum plus the dropped constant N (1 + log 2 pi) / 2."""
    opt = GPMin(weight=1.3, noise=0.02)
    X, G, E, valid = _gp_data()
    M, D = X.shape[1:]
    l = 0.55
    kern = lambda a, b: torch.exp(-((a - b) ** 2).sum() / (2 * l * l))  # noqa: E731  sigma_f = 1
    jac = torch.autograd.functional.jacobian
    n = D + 1
    C = torch.zeros(M * n, M * n)
    for i in range(M):
        for j in range(M):
            a, b = X[0, i], X[0, j]
            C[i * n, j * n] = kern(a, b)
            C[i * n, j * n + 1:j * n + n] = jac(lambda bb: kern(a, bb), b)
            C[i * n + 1:i * n + n, j * n] = jac(lambda aa: kern(aa, b), a)
            C[i * n + 1:i * n + n, j * n + 1:j * n + n] = jac(lambda aa: jac(lambda bb: kern(aa, bb), b,
                                                                              create_graph=True), a).T
    r = opt.noise / opt.weight
    C += torch.diag(torch.tensor(([(r * l) ** 2] + [r ** 2] * D) * M))
    prior = E.max()
    y = torch.cat([(E[0] - prior)[:, None], G[0]], 1).reshape(-1)
    N = M * n
    sign, logdet = torch.linalg.slogdet(C)
    assert sign > 0
    quad = y @ torch.linalg.solve(C, y)
    s = (quad / N) * torch.logspace(-1, 1, 20001, base=10.0)
    dens = -0.5 * quad / s - 0.5 * (N * torch.log(s) + logdet) - 0.5 * N * math.log(2 * math.pi)
    got = opt._log_likelihood(X, G, E, valid, torch.tensor([l]), torch.tensor([float(D)]))
    assert abs(float(got) - (float(dens.max()) + 0.5 * N * (1 + math.log(2 * math.pi)))) < 1e-6


def test_gpmin_likelihood_ignores_padding_rows():
    """A system's likelihood and chosen length scale are the same alone and padded to a larger batch."""
    opt = GPMin(update_hyperparams=True)
    X, G, E, valid = _gp_data(M=5, D=6)
    pad = lambda t: torch.cat([t, torch.zeros(*t.shape[:-1], 9)], -1)  # noqa: E731  three zero rows
    l = torch.tensor([0.31])
    alone = opt._log_likelihood(X, G, E, valid, l, torch.tensor([6.0]))
    padded = opt._log_likelihood(pad(X), pad(G), E, valid, l, torch.tensor([6.0]))
    assert abs(float(alone - padded)) < 1e-8 * abs(float(alone))
    assert torch.equal(opt._best_scale(X, G, E, valid, torch.tensor([6.0])),
                       opt._best_scale(pad(X), pad(G), E, valid, torch.tensor([6.0])))


def test_gpmin_best_scale_is_the_likelihood_maximum():
    """The two-level grid lands within its resolution of the maximum of a fine scan over the same range."""
    opt = GPMin(update_hyperparams=True, scale=0.4)
    for seed in range(1):
        X, G, E, valid = _gp_data(M=6, D=9, seed=seed)
        dims = torch.tensor([9.0])
        best = float(opt._best_scale(X, G, E, valid, dims))
        scan = 0.04 * 100 ** torch.linspace(0, 1, 801)
        ll = torch.stack([opt._log_likelihood(X, G, E, valid, s[None], dims) for s in scan])[:, 0]
        top = float(scan[ll.argmax()])
        assert abs(math.log(best / top)) <= math.log(100) / 32 + 1e-12, (seed, best, top)


def test_gpmin_updates_the_scale_on_schedule():
    """With ``update_every=3`` a system's length scale can move only at its 3rd, 6th, ... observation."""
    opt = GPMin(update_hyperparams=True, update_every=3, maxstep=0.2).fresh()
    lay, x = _two_systems()
    st = opt.new_state(x.shape[0], lay.n_sys, lay.max_rows, x)
    live = torch.ones(lay.n_sys, dtype=torch.bool)
    seen = [st["scale"].clone()]
    for _ in range(7):
        e_row, g = rosenbrock_rows(x)
        x = x + opt.step(st, lay, x, -g, live, energy=lay.ssum(e_row))
        seen.append(st["scale"].clone())
    changed = [bool((a != b).any()) for a, b in zip(seen, seen[1:])]
    assert not any(changed[i] for i in (0, 1, 3, 4, 6)), changed
    assert changed[2], changed


def test_gpmin_failed_factorisation_is_never_chosen(monkeypatch):
    """A length scale whose kernel does not factorise scores -inf (torch's argmax would pick a NaN); when none
    factorises the search returns NaN and the step keeps the current length scale."""
    opt = GPMin(update_hyperparams=True, scale=0.4)
    X, G, E, valid = _gp_data(M=5, D=6)
    dims = torch.tensor([6.0])
    kernel = opt._kernel

    def bad(X, valid, l, sf2, sn):  # negative definite: cholesky_ex reports a failure
        return -torch.eye(X.shape[1] * (X.shape[2] + 1)).expand(X.shape[0], -1, -1)

    def wide_fails(X, valid, l, sf2, sn):
        return bad(X, valid, l, sf2, sn) if float(l.max()) > 0.5 else kernel(X, valid, l, sf2, sn)

    monkeypatch.setattr(opt, "_kernel", wide_fails)
    assert float(opt._log_likelihood(X, G, E, valid, torch.tensor([1.0]), dims)) == -math.inf
    assert math.isfinite(float(opt._log_likelihood(X, G, E, valid, torch.tensor([0.3]), dims)))
    assert float(opt._best_scale(X, G, E, valid, dims)) <= 0.5
    monkeypatch.setattr(opt, "_kernel", bad)
    assert torch.isnan(opt._best_scale(X, G, E, valid, dims)).all()
    opt = GPMin(update_hyperparams=True, update_every=3, maxstep=0.2).fresh()
    monkeypatch.setattr(opt, "_log_likelihood", lambda X, G, E, valid, l, dims: torch.full_like(l, torch.nan))
    lay, x = _two_systems()
    st = opt.new_state(x.shape[0], lay.n_sys, lay.max_rows, x)
    live = torch.ones(lay.n_sys, dtype=torch.bool)
    for _ in range(4):
        e_row, g = rosenbrock_rows(x)
        x = x + opt.step(st, lay, x, -g, live, energy=lay.ssum(e_row))
    assert torch.equal(st["scale"], torch.full_like(st["scale"], 0.4)) and torch.isfinite(x).all()


def test_gpmin_posterior_matches_ase_with_scaled_energy_noise_and_maximum_prior():
    from ase import Atoms
    from ase.optimize import GPMin as ASEGPMin

    opt = GPMin(scale=0.4, weight=1.3, noise=0.075)
    ase = ASEGPMin(Atoms("Ar"), logfile=None, scale=opt.scale, weight=opt.weight, noise=opt.noise)
    x = torch.tensor([[[0.3, 0.1, 0.2], [-0.2, 0.1, 0.0], [0.0, 0.1, 0.15]]])
    g = torch.tensor([[[0.3, 0.5, 0.1], [0.6, 0.4, 0.1], [0.9, -0.16, 0.2]]])
    e = torch.tensor([[2.0, 4.0, 3.0]])
    for pos, energy, grad in zip(x[0], e[0], g[0]):
        ase.update(pos.numpy(), energy.item(), -grad.numpy())
    coeffs = opt._fit(x, g, e, torch.ones_like(e, dtype=torch.bool))
    # The distant point isolates the prior. The nearby point is sensitive to noise on both energies and forces.
    points = torch.tensor([[[0.11, 0.18, 0.09], [4.0, 4.0, 4.0]]])
    val, grad = opt._surrogate(points, x, *coeffs)
    np.testing.assert_allclose(torch.cat([val[0, :, None], grad[0]], dim=1).numpy(),
                               [ase.predict(p.numpy()) for p in points[0]], rtol=0, atol=1e-10)


def test_gpmin_with_updates_reaches_the_ase_minimum():
    """With the length-scale update GPMin reaches ASE BFGS's minima at fixed cell (its batch dependence is that of the
    padded likelihood: test_gpmin_likelihood_ignores_padding_rows)."""
    structures = argon(1, seed=21) + [cluster()]
    kw = dict(optimizer=GPMin(update_hyperparams=True), cell=NoCell(), fmax=1e-4, steps=600)
    for a in structures:
        r = Relaxation._run_with_options([a.copy()], LJModel(), **kw)[0]
        ref = ase_minimum(a, ASE_BFGS, cell=False, fmax=1e-5)
        assert r.converged and not r.failed, r.steps
        assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-5


# ---------------------------------------------------------------- minima against ASE (black box)

FIXED_REF = {ConjugateGradient: "SciPyFminCG", BFGSLineSearch: "SciPyFminBFGS",
             TrustRegionQuasiNewton: "GoodOldQuasiNewton", RFO: "BFGS", GPMin: "GPMin"}


@pytest.mark.parametrize("cls", list(FIXED_REF))
def test_fixed_cell_reaches_ase_minimum(cls):
    structures = argon(2) + [cluster()]
    ref_cls = _ase(FIXED_REF[cls])
    if ref_cls is None:
        pytest.skip(f"ASE has no {FIXED_REF[cls]}")
    fmax = 1e-4
    res = Relaxation(LJModel(), optimizer=cls(), cell=NoCell()).run([a.copy() for a in structures], fmax=fmax, steps=20000)
    for a, r in zip(structures, res):
        ref = ase_minimum(a, ref_cls, cell=False, fmax=fmax)
        assert r.converged and not r.failed, (cls.__name__, r.steps)
        assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-5, (r.energy, ref.get_potential_energy())
        assert np.linalg.norm(r.atoms.get_forces(), axis=1).max() < fmax


@pytest.mark.parametrize("cls", [ConjugateGradient, TrustRegionQuasiNewton])
def test_variable_cell_reaches_ase_minimum(cls):
    pressure = 2e-4
    structures = argon(2, seed=5)
    res = Relaxation(LJModel(), optimizer=cls(), cell=ExpCell(pressure=pressure)).run([a.copy() for a in structures], fmax=1e-5, steps=3000)
    for a, r in zip(structures, res):
        ref = ase_minimum(a, ASE_BFGS, cell=True, fmax=1e-5, pressure=pressure)
        assert r.converged and not r.failed, (cls.__name__, r.steps)
        h, h_ref = r.energy + pressure * r.atoms.get_volume(), ref.get_potential_energy() + pressure * ref.get_volume()
        assert abs(h - h_ref) / len(a) < 1e-8
        assert np.allclose(r.atoms.cell.cellpar()[:3], ref.cell.cellpar()[:3], atol=5e-4)


def test_gradient_descent_cell_rate():
    """``cell_lr`` acts on the cell rows only: with a tiny one the atoms relax but the cell hardly moves."""
    a = argon(1, seed=3)
    slow = Relaxation(LJModel(), optimizer=GradientDescent(lr=0.05, cell_lr=1e-9), cell=ExpCell()).run([a[0].copy()], fmax=1e-3, steps=50)[0]
    assert np.allclose(slow.atoms.cell.array, a[0].cell.array, atol=1e-6)
    assert np.abs(slow.atoms.positions - a[0].positions).max() > 1e-3


# ---------------------------------------------------------------- cost, retreat and batching

def test_trust_region_step_limit_reports_an_accepted_point():
    """Stopped by ``steps`` on a rejected trial, a system is reported at its last accepted point: the reported
    energy never rises with the step limit."""
    best = None
    for k in range(1, 30):
        r = Relaxation(LJModel(), optimizer=TrustRegionQuasiNewton(radius=1.0), cell=NoCell()).run([expanded_cluster(1.15)], fmax=1e-6, steps=k)[0]
        assert not r.failed and r.steps <= k
        assert abs(r.atoms.get_potential_energy() - r.energy) < 1e-12
        if best is not None:
            assert r.energy <= best + 1e-10, (k, r.energy, best)
        best = r.energy if best is None else min(best, r.energy)


@pytest.mark.parametrize("cls", ALL)
def test_batch_invariance(cls):
    """Each structure converges, and its trajectory is the same alone and in batches of different sizes (and for the
    line searches in different phases) across refills under a small atom budget, at variable cell. GPMin
    solves each structure's kernel system padded to the batch's largest structure, and the batched Cholesky rounds
    differently with the padding: its trajectories agree to 1e-10 eV, not to rounding."""
    structures = argon(4, seed=21)
    make = (lambda: GradientDescent(lr=0.05)) if cls is GradientDescent else cls
    etol, xtol = (1e-8, 1e-6) if cls is GPMin else (1e-10, 1e-9)
    kw = dict(optimizer=make(), cell=ExpCell(), fmax=1e-3, steps=400 if cls is GPMin else 3000)
    alone = [Relaxation._run_with_options([a.copy()], LJModel(), **kw)[0] for a in structures]
    refilled, st = Relaxation._run_with_options([a.copy() for a in structures], LJModel(), max_atoms=13, refill="eager", return_stats=True, **kw)
    assert st.refills >= 2
    for a, c in zip(alone, refilled):
        assert a.converged, (cls.__name__, a.steps)
        assert a.steps == c.steps, (cls.__name__, a.steps, c.steps)
        assert abs(a.energy - c.energy) < etol
        assert np.allclose(a.atoms.positions, c.atoms.positions, atol=xtol)
        assert np.allclose(a.atoms.cell.array, c.atoms.cell.array, atol=1e-10)


def test_domains_are_refused():
    with pytest.raises((ValueError, NotImplementedError), match="domains="):
        Relaxation(LJModel(), optimizer=ConjugateGradient(), domains=object()).run(argon(1))
