"""Quasi-Newton optimisers with a strong-Wolfe line search, batched per system.

:class:`LBFGSLineSearch` and :class:`BFGSLineSearch` choose a search direction ``p = -H g`` from an inverse-Hessian
approximation ``H`` (limited-memory or dense) and step along it to a point that satisfies the strong Wolfe
conditions (J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer 2006, eqs. 3.7a and 3.7b)::

    phi(a) <= phi(0) + c1 a phi'(0)             (sufficient decrease)
    |phi'(a)| <= c2 |phi'(0)|                    (curvature)

with ``phi(a) = H(x0 + a p)`` the objective along the line (the energy, or the enthalpy ``E + pV`` of a variable
cell) and ``phi'(a) = g(x0 + a p) . p``. The search is Algorithm 3.5 (bracketing) with Algorithm 3.6 (``zoom``) of
the same book; trial step lengths inside a bracket come from the cubic interpolation of eq. 3.59, safeguarded by
bisection when the cubic step falls outside the middle 80% of the bracket.

**How a line search runs in the batched driver.** The driver evaluates every live system once per step and calls
:meth:`~turbomace.relax.Optimizer.step` with the forces and (``needs_energy``) the objective of each system at the
point just evaluated. Each system is a small state machine: an evaluation is a trial point of the current line
search; the optimiser decides whether the trial is accepted (then it updates ``H`` and returns the displacement to
the first trial along the next direction) or not (then it returns the displacement from the trial to the next trial
step length on the same line). Systems are independent: in one batch one system may be bracketing while another
zooms or starts a new direction. Single-device accelerator batches stay on device. ``RelaxResult.steps`` counts
evaluations (force calls), which include the extra trials of the line searches. A system stopped by the step limit
in the middle of a line search is moved back to the lowest point of that line it has evaluated
(:meth:`LineSearchOptimizer.retreat`), so a rejected trial is never reported.

The optimisers use only the layout's per-system sums and maxima, so they also run over the ranks of a domain
decomposition (``relax(..., domains=)``): :class:`BFGSLineSearch` like :class:`~turbomace.relax.BFGS` with its rows
gathered, :class:`LBFGSLineSearch` on each rank's rows. Distributed L-BFGS reads the common line decision
once per step to avoid the two-loop collectives during retries.

Details not fixed by the book, chosen here:

* The first trial is the full quasi-Newton step ``a = 1`` (the book's choice for quasi-Newton methods, section 3.5),
  shortened so that no row moves more than ``maxstep``; that length is also the line's ``a_max`` (Algorithm 3.5).
  When the bracketing phase reaches ``a_max`` with sufficient decrease and a still-descending slope, ``a_max`` is
  accepted. Extrapolation doubles the step length.
* A line search that fails (more than ``max_trials`` trials, or a bracket shorter than 1e-10 of its step length)
  moves to the best point found (``a_lo``, with sufficient decrease) and restarts from the initial ``H``. A direction
  that is not a descent direction (``g . p >= 0``) is replaced by steepest descent with the initial ``H``.
* A pair ``(s, y)`` with ``s . y <= 1e-12`` is not used (it would make ``H`` indefinite); the strong Wolfe conditions
  guarantee ``s . y > 0`` for an accepted step (section 6.1), so this only happens at the ``a_max`` cap.
* :class:`LBFGSLineSearch` scales its initial matrix by ``gamma = s.y / y.y`` of the newest pair (eq. 7.20);
  :class:`BFGSLineSearch` rescales the initial matrix the same way before its first update (eq. 6.20). Before the
  first pair both use ``1 / alpha``.
"""

from __future__ import annotations

import torch

from . import _host
from .optimizers import BFGS, CURVATURE_EPS, Layout, Optimizer, _bfgs_update, _fraction, _positive, _two_loop

__all__ = ["BFGSLineSearch", "ConjugateGradient", "LBFGSLineSearch", "LineSearchOptimizer"]

IDLE, BRACKET, ZOOM = 0, 1, 2  # phases of a system's line search
_MIN_BRACKET = 1e-10            # relative bracket width below which a line search has failed


def _cubic_min(a0, f0, d0, a1, f1, d1):
    """Minimiser of the cubic through ``(a0, f0, d0)`` and ``(a1, f1, d1)`` (Nocedal and Wright, eq. 3.59);
    NaN where it does not exist."""
    da = a1 - a0
    da_safe = torch.where(da == 0, torch.ones_like(da), da)
    e1 = d0 + d1 - 3 * (f0 - f1) / (a0 - a1 + (da == 0).to(da.dtype))
    disc = e1 * e1 - d0 * d1
    e2 = torch.sign(da_safe) * torch.sqrt(disc.clamp_min(0))
    den = d1 - d0 + 2 * e2
    out = a1 - da * (d1 + e2 - e1) / torch.where(den == 0, torch.ones_like(den), den)
    bad = (disc < 0) | (den == 0) | (da == 0)
    return torch.where(bad, torch.full_like(out, float("nan")), out)


class LineSearchOptimizer(Optimizer):
    """Base of the quasi-Newton optimisers with a strong-Wolfe line search (see the module docstring).

    A subclass keeps an inverse-Hessian approximation in its own state (``hess_tags``) and implements
    ``hess_state``, ``hess_apply`` (``H g``), ``hess_update`` (the pair ``(s, y)`` for the systems in a mask) and
    ``hess_reset``. Parameters common to all: ``maxstep`` (Angstrom, longest row displacement of a trial point from
    the start of its line), ``alpha`` (eV/Angstrom^2, the initial inverse Hessian is ``1/alpha``), ``c1`` and ``c2``
    (the Wolfe constants, ``0 < c1 < c2 < 1``) and ``max_trials`` (trial points per line search).
    """

    needs_energy = True
    hess_tags: dict = {}
    ls_tags = {"x0": "row", "g0": "row", "p": "row",
               "phase": "sys", "reset": "sys", "it": "sys", "a": "sys", "amax": "sys", "phi0": "sys",
               "dphi0": "sys", "a_prev": "sys", "phi_prev": "sys", "dphi_prev": "sys", "a_lo": "sys",
               "phi_lo": "sys", "dphi_lo": "sys", "a_hi": "sys", "phi_hi": "sys", "dphi_hi": "sys"}

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls.tags = {**cls.ls_tags, **cls.hess_tags}

    def __init__(self, maxstep=0.2, alpha=70.0, c1=1e-4, c2=0.9, max_trials=20):
        super().__init__(maxstep)
        self.alpha = _positive("alpha", alpha)
        self.c1 = _fraction("c1", c1, closed_top=False)
        self.c2 = _fraction("c2", c2, closed_top=False)
        if not self.c1 < self.c2:
            raise ValueError(f"the Wolfe constants need c1 < c2, got c1={c1!r}, c2={c2!r}")
        self.max_trials = _positive("max_trials", max_trials, integer=True, minimum=2)
        self.h0 = 1.0 / self.alpha

    # ---- the inverse Hessian (subclasses)

    def hess_state(self, n_rows, n_sys, max_rows, like) -> dict:
        raise NotImplementedError

    def hess_apply(self, st, lay, g) -> torch.Tensor:
        raise NotImplementedError

    def hess_update(self, st, lay, s, y, ok) -> None:
        raise NotImplementedError

    def hess_reset(self, st, mask) -> None:
        raise NotImplementedError

    def direction_chosen(self, st, lay, g, newdir, steep) -> None:
        """Called once per step after the search directions are chosen: ``newdir`` marks the systems that start a
        new line, ``steep`` those of them whose ``-H g`` was not a descent direction and that take steepest descent
        ``-g / alpha`` instead. Default: nothing (methods whose next direction depends on this one override it)."""

    # ---- the line search

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        st = {k: z((n_rows, 3)) for k in ("x0", "g0", "p")}
        for k, tag in self.ls_tags.items():
            if tag == "sys":
                st[k] = z(n_sys)
        st["phase"] = torch.full((n_sys,), IDLE, dtype=torch.int64, device=like.device)
        st["it"] = torch.zeros(n_sys, dtype=torch.int64, device=like.device)
        st["reset"] = torch.zeros(n_sys, dtype=torch.bool, device=like.device)
        st.update(self.hess_state(n_rows, n_sys, max_rows, like))
        return st

    def _start_lines(self, st, lay, x, g, phi, start, accept, newdir):
        """Update the inverse Hessian and choose directions for systems starting a line."""
        w = torch.where
        s, y = x - st["x0"], g - st["g0"]
        sy = lay.sdot(s, y)
        ok = accept & (sy > CURVATURE_EPS)
        if type(self) is LBFGSLineSearch:
            self._store_pair(st, lay, s, y, ok, sy)
        else:
            self.hess_update(st, lay, s, y, ok)
        self.hess_reset(st, start & st["reset"])
        p_new = -self.hess_apply(st, lay, g)
        d_new = lay.sdot(g, p_new)
        steep = newdir & ~(d_new < 0)
        self.hess_reset(st, steep)
        p_new = w(lay.rows(steep), -self.h0 * g, p_new)
        d_new = w(steep, -self.h0 * lay.sdot(g, g), d_new)
        self.direction_chosen(st, lay, g, newdir, steep)
        longest = lay.smax(torch.linalg.vector_norm(lay._measure(p_new), dim=-1))
        amax = self.maxstep / longest.clamp_min(1e-300)
        rn = lay.rows(newdir)
        st["x0"] = w(rn, x, st["x0"])
        st["g0"] = w(rn, g, st["g0"])
        st["p"] = w(rn, p_new, st["p"])
        st["phi0"] = w(newdir, phi, st["phi0"])
        st["dphi0"] = w(newdir, d_new, st["dphi0"])
        st["amax"] = w(newdir, amax, st["amax"])

    def step(self, st, lay, x, f, live, energy=None):
        if energy is None:
            raise ValueError(f"{type(self).__name__} needs the energy of every system (needs_energy)")
        w = torch.where
        g = -f
        phi = energy.to(x.dtype)
        dphi = lay.sdot(g, st["p"])
        ph, a, it = st["phase"], st["a"], st["it"]
        phi0, dphi0 = st["phi0"], st["dphi0"]
        suff = phi <= phi0 + self.c1 * a * dphi0
        curv = dphi.abs() <= -self.c2 * dphi0

        # Algorithm 3.5: bracketing
        inb = live & (ph == BRACKET)
        b_fail = inb & (~suff | ((it > 1) & (phi >= st["phi_prev"])))
        b_ok = inb & ~b_fail
        b_acc = b_ok & curv
        b_up = b_ok & ~curv & (dphi >= 0)
        b_ext = b_ok & ~curv & ~(dphi >= 0)
        b_cap = b_ext & ((a >= st["amax"] * (1 - 1e-12)) | (it >= self.max_trials))
        b_ext = b_ext & ~b_cap
        # Algorithm 3.6: zoom
        inz = live & (ph == ZOOM)
        z_hi = inz & (~suff | (phi >= st["phi_lo"]))
        z_ok = inz & ~z_hi
        z_acc = z_ok & curv
        z_lo = z_ok & ~curv
        z_swap = z_lo & (dphi * (st["a_hi"] - st["a_lo"]) >= 0)

        # new bracket ends: (lo, hi) = (prev, cur) on b_fail, (cur, prev) on b_up; zoom moves one end to cur
        cur = (a, phi, dphi)
        prev = (st["a_prev"], st["phi_prev"], st["dphi_prev"])
        lo = (st["a_lo"], st["phi_lo"], st["dphi_lo"])
        hi = (st["a_hi"], st["phi_hi"], st["dphi_hi"])
        lo_n, hi_n = [], []
        for c, p_, l_, h_ in zip(cur, prev, lo, hi):
            h2 = w(z_swap, l_, h_)
            h2 = w(z_hi, c, h2)
            h2 = w(b_fail, c, w(b_up, p_, h2))
            l2 = w(z_lo, c, l_)
            l2 = w(b_fail, p_, w(b_up, c, l2))
            lo_n.append(l2)
            hi_n.append(h2)
        zooming = b_fail | b_up | z_hi | z_lo
        a_lo, a_hi = lo_n[0], hi_n[0]
        width = (a_hi - a_lo).abs()
        z_fail = zooming & ((it >= self.max_trials) | (width <= _MIN_BRACKET * torch.maximum(a_lo.abs(), a_hi.abs())))
        zooming = zooming & ~z_fail
        a_cubic = _cubic_min(lo_n[0], lo_n[1], lo_n[2], hi_n[0], hi_n[1], hi_n[2])
        left, right = torch.minimum(a_lo, a_hi), torch.maximum(a_lo, a_hi)
        safe = torch.isfinite(a_cubic) & (a_cubic >= left + 0.1 * width) & (a_cubic <= right - 0.1 * width)
        a_zoom = w(safe, a_cubic, 0.5 * (a_lo + a_hi))

        accept = b_acc | b_cap | z_acc
        start = live & (ph == IDLE)
        newdir = start | accept

        # All ranks have the same energy, reduced slope and bracket. Only the built-in L-BFGS has
        # side-effect-free hooks on an empty update. Keep single-device accelerator batches branchless.
        can_skip = type(self) is LBFGSLineSearch and (x.device.type == "cpu" or lay._distributed)
        if not can_skip or bool(newdir.any()):
            self._start_lines(st, lay, x, g, phi, start, accept, newdir)
        # bracketing state: the previous trial (0 at the start of a line, the current one on extrapolation)
        st["a_prev"] = w(newdir, torch.zeros_like(a), w(b_ext, a, st["a_prev"]))
        st["phi_prev"] = w(newdir, phi, w(b_ext, phi, st["phi_prev"]))
        st["dphi_prev"] = w(newdir, st["dphi0"], w(b_ext, dphi, st["dphi_prev"]))
        for k, v in zip(("a_lo", "phi_lo", "dphi_lo"), lo_n):
            st[k] = w(zooming | z_fail, v, st[k])
        for k, v in zip(("a_hi", "phi_hi", "dphi_hi"), hi_n):
            st[k] = w(zooming | z_fail, v, st[k])
        a_next = w(newdir, torch.clamp(st["amax"], max=1.0), a)
        a_next = w(b_ext, torch.minimum(2 * a, st["amax"]), a_next)
        a_next = w(zooming, a_zoom, a_next)
        a_next = w(z_fail, a_lo, a_next)
        st["a"] = a_next
        st["it"] = w(newdir, torch.ones_like(it), w(b_ext | zooming, it + 1, it))
        st["phase"] = w(newdir, torch.full_like(ph, BRACKET),
                        w(zooming, torch.full_like(ph, ZOOM), w(z_fail, torch.full_like(ph, IDLE), ph)))
        st["reset"] = (st["reset"] & ~start) | z_fail
        target = st["x0"] + lay.rows(a_next) * st["p"]
        return (target - x) * lay.rows(live)


    def retreat(self, st, lay, x, stop, energy=None):
        """A system stopped at the step limit in the middle of a line search goes back to the lowest point of the
        line it has evaluated: the start of the line or the last trial with sufficient decrease (``a_prev`` while
        bracketing, ``a_lo`` while zooming, which is never above the start), if that is lower than the trial just
        evaluated. A rejected trial is thus never reported."""
        if energy is None:
            raise ValueError(f"{type(self).__name__} needs the energy of every system (needs_energy)")
        w, ph = torch.where, st["phase"]
        zoom = ph == ZOOM
        a_best = w(zoom, st["a_lo"], st["a_prev"])
        phi_best = w(zoom, st["phi_lo"], st["phi_prev"])
        back = stop & (ph != IDLE) & (phi_best < energy.to(x.dtype))
        target = st["x0"] + lay.rows(a_best) * st["p"]
        return w(lay.rows(back), target - x, torch.zeros_like(x)), back


class LBFGSLineSearch(LineSearchOptimizer):
    """L-BFGS (Nocedal and Wright, Algorithm 7.4 with the scaling of eq. 7.20) with a strong-Wolfe line search
    (Algorithms 3.5 and 3.6; see :mod:`turbomace.relax.linesearch`).

    Parameters
    ----------
    maxstep : float
        Longest row displacement (Angstrom) of a trial point from the start of its line (default 0.2).
    memory : int
        Stored ``(s, y)`` pairs (default 20).
    alpha : float
        Initial inverse Hessian ``1/alpha`` before the first pair (eV/Angstrom^2, default 70).
    c1, c2 : float
        Sufficient-decrease and curvature constants of the strong Wolfe conditions, ``0 < c1 < c2 < 1``
        (defaults 1e-4 and 0.9, the book's values for quasi-Newton methods).
    max_trials : int
        Trial points per line search before it is abandoned (default 20).
    """

    hess_tags = {"s": "hist_row", "y": "hist_row", "rho": "hist_sys", "gamma": "hist_sys", "valid": "hist_sys",
                 "head": "sys"}
    params = ("maxstep", "memory", "alpha", "c1", "c2", "max_trials")

    def __init__(self, maxstep=0.2, memory=20, alpha=70.0, c1=1e-4, c2=0.9, max_trials=20):
        super().__init__(maxstep, alpha, c1, c2, max_trials)
        self.memory = _positive("memory", memory, integer=True, minimum=1)

    def hess_state(self, n_rows, n_sys, max_rows, like):
        z, m = like.new_zeros, self.memory
        return {"s": z((m, n_rows, 3)), "y": z((m, n_rows, 3)), "rho": z((m, n_sys)), "gamma": z((m, n_sys)),
                "valid": torch.zeros((m, n_sys), dtype=torch.bool, device=like.device),
                "head": torch.zeros(n_sys, dtype=torch.int64, device=like.device)}

    def hess_update(self, st, lay, s, y, ok):
        self._store_pair(st, lay, s, y, ok, lay.sdot(s, y))

    def _store_pair(self, st, lay, s, y, ok, sy):
        # each system writes its own history slot (a system in mid line search keeps its pairs)
        k = st["head"]
        rows = torch.arange(s.shape[0], device=s.device)
        kr = k[lay.row_sys]
        okr = lay.rows(ok)
        st["s"][kr, rows] = torch.where(okr, s, st["s"][kr, rows])
        st["y"][kr, rows] = torch.where(okr, y, st["y"][kr, rows])
        yy = lay.sdot(y, y)
        sysi = torch.arange(k.shape[0], device=k.device)
        st["rho"][k, sysi] = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), st["rho"][k, sysi])
        st["gamma"][k, sysi] = torch.where(ok, sy / yy.clamp_min(1e-300), st["gamma"][k, sysi])
        st["valid"][k, sysi] = st["valid"][k, sysi] | ok
        st["head"] = torch.where(ok, (k + 1) % self.memory, k)

    def hess_reset(self, st, mask):
        st["valid"] = st["valid"] & ~mask[None]
        st["head"] = torch.where(mask, torch.zeros_like(st["head"]), st["head"])

    def hess_apply(self, st, lay, g):
        if type(lay) is Layout and _host.on_host(g):
            return _host.two_loop(st, lay, g, self.h0)
        m = self.memory
        sysi = torch.arange(st["head"].shape[0], device=g.device)
        # H0 = gamma I (eq. 7.20) from the newest valid pair: scan the slots oldest to newest
        gamma = torch.full_like(st["rho"][0], self.h0)
        for i in reversed(range(m)):
            j = (st["head"] - 1 - i) % m
            gamma = torch.where(st["valid"][j, sysi], st["gamma"][j, sysi], gamma)
        return _two_loop(lay, st["s"], st["y"], st["rho"], st["valid"], st["head"], g,
                         lambda q: lay.rows(gamma) * q)


class BFGSLineSearch(LineSearchOptimizer):
    """BFGS with a dense inverse Hessian per system (Nocedal and Wright, eq. 6.17, initial scaling eq. 6.20) and
    a strong-Wolfe line search (Algorithms 3.5 and 3.6; see :mod:`turbomace.relax.linesearch`).

    Parameters are those of :class:`LBFGSLineSearch` without ``memory``. The dense matrix is ``(3 n)^2`` per system
    of ``n`` rows, so batches are limited by the same budget as :class:`~turbomace.relax.BFGS`.
    """

    hess_tags = {"h": "dense", "h_fresh": "sys"}
    params = ("maxstep", "alpha", "c1", "c2", "max_trials")

    def hess_state(self, n_rows, n_sys, max_rows, like):
        return {"h": self._eye(n_sys, max_rows, like),
                "h_fresh": torch.ones(n_sys, dtype=torch.bool, device=like.device)}

    _eye = BFGS._eye
    resize_dense = BFGS.resize_dense
    _dense = staticmethod(BFGS._dense)

    def hess_update(self, st, lay, s, y, ok):
        s, y = self._dense(lay, s), self._dense(lay, y)
        sy, yy = (s * y).sum(-1), (y * y).sum(-1)
        h = st["h"]
        # eq. 6.20: before the first update, H0 = (s.y / y.y) I
        scale = torch.where(ok & st["h_fresh"], sy / yy.clamp_min(1e-300) / self.h0, torch.ones_like(sy))
        h = h * scale[:, None, None]
        st["h"] = _bfgs_update(h, s, y, sy, ok)
        st["h_fresh"] = st["h_fresh"] & ~ok

    def hess_reset(self, st, mask):
        h = st["h"]
        eye = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device) * self.h0
        st["h"] = torch.where(mask[:, None, None], eye, h)
        st["h_fresh"] = st["h_fresh"] | mask

    def hess_apply(self, st, lay, g):
        d = torch.einsum("sij,sj->si", st["h"], self._dense(lay, g)).view(lay.n_sys, lay.max_rows, 3)
        return d[lay.row_sys, lay.row_local]


class ConjugateGradient(LineSearchOptimizer):
    """Nonlinear conjugate gradients, Polak-Ribiere with ``beta+ = max(beta, 0)`` (Nocedal and Wright, Algorithm 5.4
    with eq. 5.44 and the restart of eq. 5.45), with the strong-Wolfe line search of
    :mod:`turbomace.relax.linesearch` (the counterpart of ASE's ``SciPyFminCG``, which calls SciPy's ``fmin_cg``,
    also a Polak-Ribiere method with a Wolfe line search; the batched one here runs on the device).

    The direction of line ``k`` is ``d_k = -g_k + beta_k d_(k-1)`` with ``beta_k = max(0, g_k . (g_k - g_(k-1)) /
    |g_(k-1)|^2)`` (``beta = 0``, steepest descent, on the first line, after a failed line search and whenever
    ``d_k`` is not a descent direction). Its first trial point is chosen by eq. 3.60 of the book, ``a_k (g_k . d_k)
    = a_(k-1) (g_(k-1) . d_(k-1))`` (the same first-order change as the previous accepted step), and
    ``1/alpha`` times ``d_k`` on the first line; no row moves more than ``maxstep``.

    Parameters
    ----------
    maxstep : float
        Longest row displacement (Angstrom) of a trial point from the start of its line (default 0.2).
    alpha : float
        The first line's trial step is ``-g / alpha`` (eV/Angstrom^2, default 70).
    c1, c2 : float
        Strong-Wolfe constants, ``0 < c1 < c2 < 1/2`` for Polak-Ribiere (defaults 1e-4 and 0.1, the book's
        suggestion for conjugate gradients).
    max_trials : int
        Trial points per line search before it is abandoned (default 20).
    """

    hess_tags = {"d": "row", "beta": "sys", "nlines": "sys"}
    params = ("maxstep", "alpha", "c1", "c2", "max_trials")

    def __init__(self, maxstep=0.2, alpha=70.0, c1=1e-4, c2=0.1, max_trials=20):
        super().__init__(maxstep, alpha, c1, c2, max_trials)

    def hess_state(self, n_rows, n_sys, max_rows, like):
        return {"d": like.new_zeros((n_rows, 3)), "beta": like.new_zeros(n_sys),
                "nlines": torch.zeros(n_sys, dtype=torch.int64, device=like.device)}

    def hess_update(self, st, lay, s, y, ok):
        g0 = st["g0"]  # gradient at the start of the accepted line (st is updated after this call)
        g = g0 + y
        beta = (lay.sdot(g, y) / lay.sdot(g0, g0).clamp_min(1e-300)).clamp_min(0.0)
        st["beta"] = torch.where(ok, beta, torch.zeros_like(beta))

    def hess_reset(self, st, mask):
        st["beta"] = torch.where(mask, torch.zeros_like(st["beta"]), st["beta"])

    def hess_apply(self, st, lay, g):
        d = -g + lay.rows(st["beta"]) * st["d"]
        # eq. 3.60 for systems that just accepted a line (still in their old phase); 1/alpha otherwise
        gd = lay.sdot(g, d)
        prev = (st["phase"] != IDLE) & (st["nlines"] > 0)
        c = st["a"] * st["dphi0"] / torch.where(gd < 0, gd, -torch.ones_like(gd))
        c = torch.where(prev & (gd < 0) & torch.isfinite(c) & (c > 0), c, torch.full_like(c, self.h0))
        st["_draw"] = d
        return -lay.rows(c) * d

    def direction_chosen(self, st, lay, g, newdir, steep):
        d = torch.where(lay.rows(newdir & ~steep), st.pop("_draw"), st["d"])
        st["d"] = torch.where(lay.rows(steep), -g, d)
        st["nlines"] = st["nlines"] + newdir.to(torch.int64)
