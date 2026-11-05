"""Optimisers with a dense model Hessian per system (#45): :class:`RFO` and :class:`TrustRegionQuasiNewton`.

Both keep the Hessian ``B`` itself (not its inverse) of every system as a dense ``[3 n, 3 n]`` matrix over its padded
rows (``n`` the largest number of rows in the batch), start it at ``alpha I`` and update it with the BFGS formula
for the Hessian (J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer 2006, eq. 6.19)::

    B <- B - (B s)(B s)^T / (s . B s) + y y^T / (y . s)

skipping a pair with ``y . s <= 1e-12`` (which keeps ``B`` positive definite). Each step diagonalises ``B``
(``torch.linalg.eigh``, batched over the systems), so they suit systems of up to a few hundred atoms; the dense
matrices count against the same budget as :class:`~turbomace.relax.BFGS`. Padded rows have ``B = alpha I`` and a
zero gradient, so they decouple and never move.

* :class:`RFO`: the rational function optimisation step of A. Banerjee, N. Adams, J. Simons and R. Shepard, J. Phys.
  Chem. 89, 52 (1985): the lowest eigenvector of the augmented Hessian.
* :class:`TrustRegionQuasiNewton`: the trust-region method of Nocedal and Wright, Algorithm 4.1, with the nearly
  exact subproblem solution of their Algorithm 4.3 (J. J. More and D. C. Sorensen, SIAM J. Sci. Stat. Comput. 4,
  553 (1983)) from the eigenvalues of ``B``.

Neither runs with ``domains=`` (their dense matrices are per device).
"""

from __future__ import annotations

import torch

from .optimizers import CURVATURE_EPS, BFGS, Optimizer, _fraction, _positive, cap_rows

__all__ = ["RFO", "TrustRegionQuasiNewton"]


class _HessianOptimizer(Optimizer):
    """Dense model Hessian ``B`` per system with BFGS updates (see the module docstring)."""

    tags = {"b": "dense", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    params = ("maxstep", "alpha")

    def __init__(self, maxstep=0.2, alpha=70.0):
        super().__init__(maxstep)
        self.alpha = _positive("alpha", alpha)

    def _eye(self, n_sys, max_rows, like):
        d = 3 * max_rows
        return (torch.eye(d, dtype=like.dtype, device=like.device) * self.alpha).expand(n_sys, d, d).clone()

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        return {"b": self._eye(n_sys, max_rows, like), "prev_x": z((n_rows, 3)), "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def resize_dense(self, st, max_rows):
        b = st["b"]
        d_new, d_old = 3 * max_rows, b.shape[-1]
        if d_new == d_old:
            return
        out = self._eye(b.shape[0], max_rows, b)
        d = min(d_new, d_old)
        out[:, :d, :d] = b[:, :d, :d]
        st["b"] = out

    _dense = staticmethod(BFGS._dense)

    @staticmethod
    def _rows(lay, d):
        return d.view(lay.n_sys, lay.max_rows, 3)[lay.row_sys, lay.row_local]

    def _update(self, b, s, y, ok):
        """BFGS update of the Hessians ``b`` ``[S, D, D]`` with dense pairs ``s``, ``y`` where ``ok``."""
        sy = (s * y).sum(-1)
        bs = torch.einsum("sij,sj->si", b, s)
        sbs = (s * bs).sum(-1)
        ok = ok & (sy > CURVATURE_EPS) & (sbs > 0)
        one = torch.ones_like(sy)
        upd = (-bs[:, :, None] * bs[:, None, :] / torch.where(ok, sbs, one)[:, None, None]
               + y[:, :, None] * y[:, None, :] / torch.where(ok, sy, one)[:, None, None])
        return b + upd * ok[:, None, None]


class RFO(_HessianOptimizer):
    """Rational function optimisation (Banerjee, Adams, Simons and Shepard, J. Phys. Chem. 89, 52 (1985)).

    The step ``s`` minimises the rational model ``(g . s + s.B s/2) / (1 + s . s)`` instead of the quadratic one: it
    is ``v / v_0`` for the eigenvector ``(v, v_0)`` of the lowest eigenvalue ``lam`` of the augmented Hessian
    ``[[B, g], [g^T, 0]]``, i.e. ``(B - lam I) s = -g`` with ``lam`` below the lowest eigenvalue of ``B``. The shift
    makes it a descent step whatever the curvature and shortens it far from a minimum; near one ``lam -> 0`` and it
    becomes the Newton step. ``B`` is the BFGS Hessian of the module docstring. The longest row step is capped at
    ``maxstep``.

    Parameters
    ----------
    maxstep : float
        Longest row displacement per step (Angstrom, default 0.2).
    alpha : float
        Initial Hessian ``alpha I`` (eV/Angstrom^2, default 70).
    """

    def step(self, st, lay, x, f, live):
        g = -f
        gd = self._dense(lay, g)
        ok = live & st["has_prev"]
        b = self._update(st["b"], self._dense(lay, x - st["prev_x"]), self._dense(lay, g - st["prev_g"]), ok)
        st["b"] = b
        n, d = b.shape[0], b.shape[-1]
        aug = b.new_zeros((n, d + 1, d + 1))
        aug[:, :d, :d] = b
        aug[:, :d, d] = gd
        aug[:, d, :d] = gd
        _, vec = torch.linalg.eigh(aug)
        v = vec[:, :, 0]
        v0 = v[:, d]
        good = v0.abs() > 1e-12
        s = torch.where(good[:, None], v[:, :d] / torch.where(good, v0, torch.ones_like(v0))[:, None], gd / -self.alpha)
        dr = cap_rows(lay, self._rows(lay, s), self.maxstep) * lay.rows(live)
        lv = lay.rows(live)
        st["prev_x"] = torch.where(lv, x, st["prev_x"])
        st["prev_g"] = torch.where(lv, g, st["prev_g"])
        st["has_prev"] = st["has_prev"] | live
        return dr


class TrustRegionQuasiNewton(_HessianOptimizer):
    """Trust-region quasi-Newton (Nocedal and Wright, Algorithm 4.1) with BFGS Hessian updates and the nearly exact
    solution of the trust-region subproblem from the eigenvalues of ``B`` (their Algorithm 4.3, More and Sorensen
    1983): ASE's ``GoodOldQuasiNewton`` is the corresponding classic quasi-Newton method with a trust radius;
    this one is written from the book and compared with ASE's only by the minima it finds.

    From the last accepted point ``x_b`` (gradient ``g_b``, objective ``E_b``) the step minimises the model
    ``m(s) = g_b . s + s.B s/2`` over ``|s| <= r`` (the 2-norm of the system's step): the Newton step ``-B^-1 g_b``
    when ``B`` is positive definite and that step lies inside, otherwise ``s(lam) = -(B + lam I)^-1 g_b`` with
    ``lam > max(0, -lam_min(B))`` such that ``|s(lam)| = r`` (Newton's method on ``1/r - 1/|s(lam)|``, eq. 4.39,
    with ``B`` diagonalised; ``hard_iterations`` iterations). The longest row of the step is then capped at
    ``maxstep``. After the objective ``E`` at ``x_b + s`` is evaluated, ``rho = (E - E_b) / m(s)`` decides:
    ``rho > eta`` accepts the point; ``rho < 1/4`` shrinks the radius to ``|s|/4``; ``rho > 3/4`` with a step on the
    boundary doubles it (up to ``max_radius``). A rejected point is not the base of the next step (the next trial
    starts again from ``x_b``, without a wasted evaluation), but its gradient still updates ``B`` (the pair is valid
    information about the function). A system stopped by the step limit on a rejected point is moved back to
    ``x_b`` (:meth:`~turbomace.relax.Optimizer.retreat`).

    Parameters
    ----------
    maxstep : float
        Longest row displacement per step (Angstrom, default 0.2).
    alpha : float
        Initial Hessian ``alpha I`` (eV/Angstrom^2, default 70).
    radius : float
        Initial trust radius, the 2-norm of a system's whole step (Angstrom, default 0.2).
    max_radius : float
        Largest trust radius (Angstrom, default 2).
    eta : float
        Acceptance threshold on ``rho``, in ``[0, 1/4)`` (default 0: any decrease is accepted).
    """

    needs_energy = True
    tags = {**_HessianOptimizer.tags, "xb": "row", "gb": "row", "eb": "sys", "r": "sys", "pred": "sys",
            "slen": "sys"}
    params = ("maxstep", "alpha", "radius", "max_radius", "eta")
    hard_iterations = 30

    def __init__(self, maxstep=0.2, alpha=70.0, radius=0.2, max_radius=2.0, eta=0.0):
        super().__init__(maxstep, alpha)
        self.radius = _positive("radius", radius)
        self.max_radius = _positive("max_radius", max_radius)
        if self.max_radius < self.radius:
            raise ValueError(f"max_radius ({max_radius!r}) must be at least radius ({radius!r})")
        try:
            e = float(eta)
        except (TypeError, ValueError):
            raise ValueError(f"eta must be a number, got {eta!r}") from None
        if isinstance(eta, bool) or not 0 <= e < 0.25:
            raise ValueError(f"eta must be in [0, 0.25), got {eta!r}")
        self.eta = e

    def new_state(self, n_rows, n_sys, max_rows, like):
        st = super().new_state(n_rows, n_sys, max_rows, like)
        z = like.new_zeros
        st.update(xb=z((n_rows, 3)), gb=z((n_rows, 3)), eb=z(n_sys), r=like.new_full((n_sys,), self.radius),
                  pred=z(n_sys), slen=z(n_sys))
        return st

    def _subproblem(self, b, g, r):
        """Minimiser of ``g . s + s.B s/2`` over ``|s| <= r`` for every system (dense ``[S, D]``)."""
        lam_b, q = torch.linalg.eigh(b)
        gh = torch.einsum("sji,sj->si", q, g)                 # Q^T g
        lmin = lam_b[:, 0]
        pos = lmin > 1e-12
        newton = -gh / torch.where(lam_b.abs() > 1e-300, lam_b, torch.full_like(lam_b, 1e-300))
        inside = pos & (torch.linalg.vector_norm(newton, dim=-1) <= r)
        # boundary solution: lam > max(0, -lmin) with |s(lam)| = r (eq. 4.39, Newton on 1/r - 1/|s|)
        lam = (-lmin).clamp_min(0) + 1e-6 * (1 + lam_b.abs().amax(-1))
        for _ in range(self.hard_iterations):
            den = lam_b + lam[:, None]
            s2 = (gh * gh / (den * den)).sum(-1)
            sn = s2.sqrt().clamp_min(1e-300)
            ds2 = -2 * (gh * gh / (den * den * den)).sum(-1)    # d|s|^2 / dlam
            phi = 1 / r - 1 / sn
            dphi = 0.5 * ds2 / (sn * s2.clamp_min(1e-300))      # d(1/r - 1/|s|)/dlam = (d|s|^2/dlam) / (2 |s|^3)
            lam_new = lam - phi / torch.where(dphi.abs() > 1e-300, dphi, torch.full_like(dphi, -1e-300))
            floor = (-lmin).clamp_min(0)
            lam = torch.where(lam_new > floor, lam_new, 0.5 * (lam + floor))
        boundary = -gh / (lam_b + lam[:, None])
        sh = torch.where(inside[:, None], newton, boundary)
        sh = sh * (r / torch.linalg.vector_norm(sh, dim=-1).clamp_min(1e-300)).clamp(max=1.0)[:, None]
        return torch.einsum("sij,sj->si", q, sh)

    def step(self, st, lay, x, f, live, energy=None):
        if energy is None:
            raise ValueError(f"{type(self).__name__} needs the energy of every system (needs_energy)")
        w = torch.where
        g = -f
        e = energy.to(x.dtype)
        first = live & ~st["has_prev"]
        tried = live & st["has_prev"]
        # B learns from every evaluated pair (the previous evaluation to this one)
        st["b"] = self._update(st["b"], self._dense(lay, x - st["prev_x"]), self._dense(lay, g - st["prev_g"]),
                               tried)
        actual = e - st["eb"]
        rho = actual / torch.where(st["pred"] < 0, st["pred"], -torch.ones_like(st["pred"]))
        rho = w(st["pred"] < 0, rho, w(actual <= 0, torch.ones_like(rho), -torch.ones_like(rho)))
        accept = first | (tried & (rho > self.eta))
        r = st["r"]
        r = w(tried & (rho < 0.25), 0.25 * st["slen"], r)
        r = w(tried & (rho > 0.75) & (st["slen"] >= 0.99 * r), torch.clamp(2 * r, max=self.max_radius), r)
        r = r.clamp_min(1e-8)
        st["r"] = w(live, r, st["r"])
        ra = lay.rows(accept)
        st["xb"] = w(ra, x, st["xb"])
        st["gb"] = w(ra, g, st["gb"])
        st["eb"] = w(accept, e, st["eb"])
        gb = self._dense(lay, st["gb"])
        s = self._subproblem(st["b"], gb, st["r"])
        s = cap_rows(lay, self._rows(lay, s), self.maxstep)
        sd = self._dense(lay, s)
        st["pred"] = w(live, (gb * sd).sum(-1) + 0.5 * (sd * torch.einsum("sij,sj->si", st["b"], sd)).sum(-1),
                       st["pred"])
        st["slen"] = w(live, torch.linalg.vector_norm(sd, dim=-1), st["slen"])
        lv = lay.rows(live)
        st["prev_x"] = w(lv, x, st["prev_x"])
        st["prev_g"] = w(lv, g, st["prev_g"])
        st["has_prev"] = st["has_prev"] | live
        return (st["xb"] + s - x) * lv

    def retreat(self, st, lay, x, stop, energy=None):
        """A system stopped on a point that would be rejected (higher than its last accepted point) goes back
        there."""
        if energy is None:
            raise ValueError(f"{type(self).__name__} needs the energy of every system (needs_energy)")
        back = stop & st["has_prev"] & (energy.to(x.dtype) > st["eb"])
        return torch.where(lay.rows(back), st["xb"] - x, torch.zeros_like(x)), back
