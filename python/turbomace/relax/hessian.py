"""Optimisers with a dense model Hessian per system: :class:`RFO` and :class:`TrustRegionQuasiNewton`.

Both model the Hessian ``B`` itself (not its inverse) of every system over its padded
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

Steps in the update subspace (#781; ``TM_RELAX_SUBSPACE=0`` diagonalises the dense ``B`` every step). Every BFGS
update adds ``-(B s)(B s)^T / (s . B s) + y y^T / (y . s)``, and ``B s`` lies in the span of ``s`` and of what
earlier updates added, so ``B - alpha I`` is zero outside the span ``V`` of the accepted pairs' ``s`` and ``y``.
Each system keeps an orthonormal basis ``Q`` of ``V`` (``s`` and ``y`` orthogonalised in two Gram-Schmidt passes
as they are accepted). With the step's gradient ``g`` appended to ``Q`` (as ``Qe``), the orthogonal complement of
``Qe`` has curvature ``alpha`` and no gradient, so both steps lie in ``Qe``: the RFO eigenvector of the lowest
eigenvalue (which is at most 0, below ``alpha``) and the trust-region step ``-(B + lam I)^-1 g``, whose spectrum
outside ``Qe`` is ``alpha``. The steps are solved with ``Qe^T B Qe`` (``k + 1`` rows for ``k`` accepted directions)
instead of ``B`` (``3 n`` rows) and are the dense ones up to rounding. The basis holds up to half the coordinates;
a batch in which a system has filled it, or whose matrices have fewer than ``SUBSPACE_MIN_ROWS`` rows, takes the
dense step.

Large CUDA batches (or ``TM_RELAX_SUBSPACE=compact``) store only ``H = Q^T B Q`` and update it in basis coordinates.
Extending Q adds uncoupled rows of curvature alpha. Reconstruct ``B = alpha I + Q (H - alpha I) Q^T``
before a dense fallback. The shapes of b and q distinguish compact and legacy dense restart state.
"""

from __future__ import annotations

import os

import torch

from .._validation import as_float
from .optimizers import CURVATURE_EPS, BFGS, Optimizer, _positive, cap_rows, _resize_dense, _scaled_eye

__all__ = ["RFO", "TrustRegionQuasiNewton"]

SUBSPACE_MIN_ROWS = 48  # smaller dense matrices are diagonalised directly (no gain to win there)
_INDEPENDENT = 1e-10    # a direction joins the basis when its part outside it is at least this fraction of it


def _subspace_on():
    return not os.environ.get("TM_RELAX_SUBSPACE", "").strip().startswith("0")


def _basis_cols(d):
    """Columns of the basis of a system with ``d`` dense rows: half of them, none for small matrices."""
    return d // 2 if d >= SUBSPACE_MIN_ROWS and _subspace_on() else 0


def _orthogonalise(q, v):
    """``v`` ``[S, D]`` minus its projection on the orthonormal columns of ``q`` ``[S, D, K]`` (two passes; columns
    that are zero do nothing)."""
    for _ in range(2):
        v = v - torch.einsum("sdk,sk->sd", q, torch.einsum("sdk,sd->sk", q, v))
    return v


def _compact_on(d, n_sys, like):
    """Choose storage once per fresh batch. The padded matrix size predicts the cost of dense updates."""
    mode = os.environ.get("TM_RELAX_SUBSPACE", "").strip()
    if mode not in ("", "auto"):
        return mode == "compact"
    # Avoid changing the short CPU and small-batch paths. Eight Si-512 matrices
    # need 144 MiB even before the basis or transient updates are allocated.
    return (like.is_cuda and torch.version.hip is None and like.dtype == torch.float64
            and d >= 3 * 512 and n_sys * d * d * 8 >= (144 << 20))


def _compact(st):
    return st["b"].shape[-1] != st["q"].shape[1]


def _initial_matrix(count, size, scale, like):
    out = like.new_zeros(count, size, size)
    out.diagonal(dim1=1, dim2=2).fill_(scale)
    return out


class _HessianOptimizer(Optimizer):
    """Model Hessian ``B`` per system with BFGS updates (see the module docstring)."""

    tags = {"b": "dense", "q": "dense", "nq": "sys", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    params = ("maxstep", "alpha")

    def __init__(self, maxstep=0.2, alpha=70.0):
        super().__init__(maxstep)
        self.alpha = _positive("alpha", alpha)

    def _eye(self, n_sys, max_rows, like):
        return _scaled_eye(self.alpha, n_sys, max_rows, like)

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        d = 3 * max_rows
        k = _basis_cols(d)
        if k and _compact_on(d, n_sys, like):
            k = min(k, 16)
            b = _initial_matrix(n_sys, k, self.alpha, like)
        else:
            b = self._eye(n_sys, max_rows, like)
        return {"b": b, "q": z((n_sys, d, k)),
                "nq": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "prev_x": z((n_rows, 3)), "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def _resize_compact(self, st, d, k):
        """Pad unused directions with zero columns in Q and alpha on the diagonal of H."""
        q, b = st["q"], st["b"]
        if q.shape[1:] == (d, k):
            return
        n, rows, cols = q.shape
        fresh = q.new_zeros(n, d, k)
        rows, cols = min(rows, d), min(cols, k)
        fresh[:, :rows, :cols] = q[:, :rows, :cols]
        st["q"] = fresh
        if k != b.shape[-1]:
            st["b"] = _initial_matrix(n, k, self.alpha, b)
            st["b"][:, :cols, :cols] = b[:, :cols, :cols]

    def _materialise(self, st):
        q, h = st["q"], st["b"]
        correction = q @ h - self.alpha * q
        dense = _initial_matrix(q.shape[0], q.shape[1], self.alpha, q)
        st["b"] = dense.baddbmm_(correction, q.transpose(1, 2))
        st["q"] = q.new_empty(q.shape[0], q.shape[1], 0)
        st["nq"] = torch.zeros_like(st["nq"])

    def align_fresh(self, st, fresh):
        """A refill inherits the retained systems' storage mode and spare capacity."""
        n, d, _ = fresh["q"].shape
        k = st["q"].shape[-1]
        size = st["b"].shape[-1]
        if fresh["b"].shape[-1] != size:
            fresh["b"] = _initial_matrix(n, size, self.alpha, fresh["b"])
        if fresh["q"].shape[-1] != k:
            fresh["q"] = fresh["q"].new_zeros(n, d, k)

    def resize_dense(self, st, max_rows):
        d = 3 * max_rows
        if _compact(st):
            limit = _basis_cols(d)
            k = st["q"].shape[2]
            if limit and (k <= limit or int(st["nq"].max()) <= limit):
                # A larger new batch needs two free columns for its next pair.
                self._resize_compact(st, d, min(limit, max(k, int(st["nq"].max()) + 2)))
                return
            self._materialise(st)
        if not st["q"].shape[2] and (st["q"].shape[1] >= SUBSPACE_MIN_ROWS
                                     or os.environ.get("TM_RELAX_SUBSPACE", "").strip() == "compact"):
            # Once a batch has fallen back keep its dense representation through refills.
            _resize_dense(st, "b", self.alpha, max_rows)
            st["q"] = st["q"].new_empty(len(st["b"]), d, 0)
            return
        _resize_dense(st, "b", self.alpha, max_rows)
        # The basis follows B: the rows added or cropped are padding rows of every system (zero in every basis
        # vector), so the columns stay orthonormal. A system with more directions than the new size holds is
        # marked full (nq > columns: dense steps from then on).
        q = st["q"]
        d_new, d_old, k_old = 3 * max_rows, q.shape[1], q.shape[2]
        k_new = _basis_cols(d_new)
        if d_new == d_old and k_new == k_old:
            return
        out = q.new_zeros((q.shape[0], d_new, k_new))
        d, k = min(d_new, d_old), min(k_new, k_old)
        out[:, :d, :k] = q[:, :d, :k]
        st["q"] = out
        # Growing a previously full (or untracked) basis cannot recover the directions lost
        # before the resize. Keep those systems on dense steps when new systems enter the batch.
        incomplete = (st["nq"] > min(k_new, k_old)) | ((k_old == 0) & st["has_prev"])
        st["nq"] = torch.where(incomplete, torch.full_like(st["nq"], k_new + 1), st["nq"])

    _dense = staticmethod(BFGS._dense)

    @staticmethod
    def _rows(lay, d):
        return d.view(lay.n_sys, lay.max_rows, 3)[lay.row_sys, lay.row_local]

    def _update(self, b, s, y, ok, sy=None):
        """BFGS update of the Hessians ``b`` ``[S, D, D]`` with dense pairs ``s``, ``y`` where ``ok``; returns the
        updated matrices and which systems took their pair."""
        if sy is None:
            sy = (s * y).sum(-1)
        bs = torch.einsum("sij,sj->si", b, s)
        sbs = (s * bs).sum(-1)
        ok = ok & (sy > CURVATURE_EPS) & (sbs > 0)
        one = torch.ones_like(sy)
        upd = (-bs[:, :, None] * bs[:, None, :] / torch.where(ok, sbs, one)[:, None, None]
               + y[:, :, None] * y[:, None, :] / torch.where(ok, sy, one)[:, None, None])
        return b + upd * ok[:, None, None], ok

    def _update_all(self, st, s, y, ok):
        """``_update`` of ``st["b"]``, and the pair's directions added to the basis of the systems that took it."""
        compact = _compact(st)
        if compact:
            sy = (s * y).sum(-1)
            ok = ok & (sy > CURVATURE_EPS)
            if not _subspace_on():
                self._materialise(st)
                compact = False
        if not compact:
            st["b"], ok = self._update(st["b"], s, y, ok)
        q, nq = st["q"], st["nq"]
        k = q.shape[2]
        if k == 0:
            return
        if compact:
            # The driver saves a shallow snapshot for a CUDA OOM retry. Scatter
            # into a fresh basis so the snapshot still matches its rank and H.
            st["q"] = q = q.clone()
        for v in (s, y):
            vo = _orthogonalise(q, v)
            norm = torch.linalg.vector_norm(vo, dim=-1)
            new = ok & (norm > _INDEPENDENT * torch.linalg.vector_norm(v, dim=-1))
            room = new & (nq < k)
            # Fixed-shape gather/scatter keeps the acceptance mask on the GPU. Inactive
            # systems write their existing column back without touching the stored basis.
            column = nq.clamp_max(k - 1)[:, None, None].expand(-1, q.shape[1], 1)
            direction = vo / torch.where(room, norm, torch.ones_like(norm))[:, None]
            value = torch.where(room[:, None, None], direction[:, :, None], q.gather(2, column))
            q.scatter_(2, column, value)
            nq = torch.where(room, nq + 1, torch.where(new & (nq >= k), torch.full_like(nq, k + 1), nq))
        st["nq"] = nq
        if compact:
            m = int(nq.max()) if nq.numel() else 0
            if m > k:
                # New columns still have the identity curvature. Materialise before
                # applying either term, including when just the second column overflowed.
                self._materialise(st)
                st["b"], _ = self._update(st["b"], s, y, ok, sy)
                return
            sq = torch.einsum("sdk,sd->sk", q, s)
            yq = torch.einsum("sdk,sd->sk", q, y)
            st["b"], _ = self._update(st["b"], sq, yq, ok, sy)
            # Reserve room for both directions in the next step until the fallback limit.
            limit = _basis_cols(q.shape[1])
            if k < limit and m + 2 > k:
                self._resize_compact(st, q.shape[1], min(limit, 2 * k))
            return m

    def _projected(self, st, g, live, rank=None):
        """The step's subspace: ``Qe`` ``[S, D, m]`` (the basis and ``g``'s part outside it), ``Qe^T B Qe`` (columns
        that are zero get ``alpha`` on the diagonal: the complement) and ``Qe^T g``; None when a live system's basis
        is full, or there is none (small matrices, or ``TM_RELAX_SUBSPACE=0``)."""
        q, nq = st["q"], st["nq"]
        k = q.shape[2]
        if rank is None:
            if k == 0 or not _subspace_on() or bool((live & (nq > k)).any()):
                return None
            m = int(nq.max()) if nq.numel() else 0
        else:
            m = rank
        qm = q[:, :, :m]
        gr = _orthogonalise(qm, g)
        gn = torch.linalg.vector_norm(gr, dim=-1)
        keep = gn > _INDEPENDENT * torch.linalg.vector_norm(g, dim=-1)
        gq = torch.where(keep[:, None], gr / torch.where(keep, gn, torch.ones_like(gn))[:, None], torch.zeros_like(gr))
        qe = torch.cat([qm, gq[:, :, None]], 2)
        if rank is not None:
            # The last column points outside the pair span, so it has no coupling to H.
            bs = _initial_matrix(q.shape[0], m + 1, self.alpha, q)
            bs[:, :m, :m] = st["b"][:, :m, :m]
            return qe, bs, torch.einsum("sdk,sd->sk", qe, g)
        bq = torch.einsum("sij,sjk->sik", st["b"], qe)
        bs = torch.einsum("sik,sil->skl", qe, bq)
        bs = 0.5 * (bs + bs.transpose(1, 2))
        empty = torch.linalg.vector_norm(qe, dim=1) < 0.5  # zero columns: padding of a smaller basis
        bs = bs + torch.diag_embed(empty.to(bs.dtype) * self.alpha)
        gs = torch.einsum("sdk,sd->sk", qe, g)
        return qe, bs, gs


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
        rank = self._update_all(st, self._dense(lay, x - st["prev_x"]), self._dense(lay, g - st["prev_g"]), ok)
        sub = self._projected(st, gd, live, rank)
        # dense: [[B, g], [g^T, 0]]; in the subspace: [[Qe^T B Qe, Qe^T g], [g^T Qe, 0]], step lifted with Qe
        b, gv = (st["b"], gd) if sub is None else (sub[1], sub[2])
        n, d = b.shape[0], b.shape[-1]
        aug = b.new_zeros((n, d + 1, d + 1))
        aug[:, :d, :d] = b
        aug[:, :d, d] = gv
        aug[:, d, :d] = gv
        _, vec = torch.linalg.eigh(aug)
        v = vec[:, :, 0]
        v0 = v[:, d]
        good = v0.abs() > 1e-12
        sv = v[:, :d] / torch.where(good, v0, torch.ones_like(v0))[:, None]
        if sub is not None:
            sv = torch.einsum("sdk,sk->sd", sub[0], sv)
        s = torch.where(good[:, None], sv, gd / -self.alpha)
        dr = cap_rows(lay, self._rows(lay, s), self.maxstep) * lay.rows(live)
        lv = lay.rows(live)
        st["prev_x"] = torch.where(lv, x, st["prev_x"])
        st["prev_g"] = torch.where(lv, g, st["prev_g"])
        st["has_prev"] = st["has_prev"] | live
        return dr


def _shift(lam_b, gh, r, lmin, lmax, inside, iterations):
    """The shifts ``lam > max(0, -lmin)`` with ``|s(lam)| = r`` of :meth:`TrustRegionQuasiNewton._subproblem`, for the
    gradients ``gh`` in the eigenvectors of eigenvalues ``lam_b``. On the host: its 15 operations per iteration are on a
    few numbers of each system, so a device spends its time on their launches. It stops early once every system is at a
    fixed point or alternates between two values, with the value of the last iteration, or needs no shift (``inside``)."""
    device = lam_b.device
    lam_b, gh, r, lmin, lmax, inside = (t.cpu() for t in (lam_b, gh, r, lmin, lmax, inside))
    floor = (-lmin).clamp_min(0)
    lam = floor + 1e-6 * (1 + lmax)
    before = lam
    for left in reversed(range(0 if bool(inside.all()) else iterations)):
        den = lam_b + lam[:, None]
        s2 = (gh * gh / (den * den)).sum(-1)
        sn = s2.sqrt().clamp_min(1e-300)
        ds2 = -2 * (gh * gh / (den * den * den)).sum(-1)    # d|s|^2 / dlam
        phi = 1 / r - 1 / sn
        dphi = 0.5 * ds2 / (sn * s2.clamp_min(1e-300))      # d(1/r - 1/|s|)/dlam = (d|s|^2/dlam) / (2 |s|^3)
        new = lam - phi / torch.where(dphi.abs() > 1e-300, dphi, torch.full_like(dphi, -1e-300))
        new = torch.where(new > floor, new, 0.5 * (lam + floor))
        before, lam, last = lam, new, before
        if bool((inside | (lam == before) | (lam == last) & (left % 2 == 0)).all()):
            break
    return lam.to(device)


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
        e = as_float("eta", eta)
        if isinstance(eta, bool) or not 0 <= e < 0.25:
            raise ValueError(f"eta must be in [0, 0.25), got {eta!r}")
        self.eta = e

    def new_state(self, n_rows, n_sys, max_rows, like):
        st = super().new_state(n_rows, n_sys, max_rows, like)
        z = like.new_zeros
        st.update(xb=z((n_rows, 3)), gb=z((n_rows, 3)), eb=z(n_sys), r=like.new_full((n_sys,), self.radius),
                  pred=z(n_sys), slen=z(n_sys))
        return st

    def _subproblem(self, b, g, r, complement=None):
        """Minimiser of ``g . s + s.B s/2`` over ``|s| <= r`` for every system (dense ``[S, D]``). ``complement``:
        ``b`` and ``g`` are a subspace's (``Qe^T B Qe``, ``Qe^T g``) whose orthogonal complement has curvature
        ``complement`` and no gradient; it then counts in the lowest and largest eigenvalues as in the dense ``B``."""
        lam_b, q = torch.linalg.eigh(b)
        gh = torch.einsum("sji,sj->si", q, g)                 # Q^T g
        lmin = lam_b[:, 0]
        lmax = lam_b.abs().amax(-1)
        if complement is not None:
            lmin = lmin.clamp_max(complement)
            lmax = lmax.clamp_min(abs(complement))
        pos = lmin > 1e-12
        newton = -gh / torch.where(lam_b.abs() > 1e-300, lam_b, torch.full_like(lam_b, 1e-300))
        inside = pos & (torch.linalg.vector_norm(newton, dim=-1) <= r)
        # boundary solution: lam > max(0, -lmin) with |s(lam)| = r (eq. 4.39, Newton on 1/r - 1/|s|)
        lam = _shift(lam_b, gh, r, lmin, lmax, inside, self.hard_iterations)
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
        rank = self._update_all(st, self._dense(lay, x - st["prev_x"]), self._dense(lay, g - st["prev_g"]), tried)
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
        sub = self._projected(st, gb, live, rank)
        if sub is None:
            s = self._subproblem(st["b"], gb, st["r"])
        else:
            s = torch.einsum("sdk,sk->sd", sub[0], self._subproblem(sub[1], sub[2], st["r"], complement=self.alpha))
        s = cap_rows(lay, self._rows(lay, s), self.maxstep)
        sd = self._dense(lay, s)
        if rank is None:
            curvature = (sd * torch.einsum("sij,sj->si", st["b"], sd)).sum(-1)
        else:
            # Evaluate the quadratic model after the row cap, in the enlarged step basis.
            qs = torch.einsum("sdk,sd->sk", sub[0], sd)
            curvature = (qs * torch.einsum("sij,sj->si", sub[1], qs)).sum(-1)
        st["pred"] = w(live, (gb * sd).sum(-1) + 0.5 * curvature, st["pred"])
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
