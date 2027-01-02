"""Preconditioned optimisers for :class:`turbomace.relax.Relaxation`: :class:`PreconLBFGS` and :class:`PreconFIRE` with
the :class:`Exp` preconditioner.

Reference
---------
D. Packwood, J. Kermode, L. Mones, N. Bernstein, J. Woolley, N. Gould, C. Ortner and G. Csanyi, "A universal
preconditioner for simulating condensed phase materials", J. Chem. Phys. 144, 164109 (2016), arXiv:1604.02570.
Equation and section numbers below are those of arXiv:1604.02570v1 (the only arXiv version).

* The metric (eq. 13, stabilised in eq. 16): for atoms ``i, j`` closer than ``r_cut``,
  ``P_ij = -mu c_ij`` with ``c_ij = exp(-A (r_ij / r_nn - 1))`` and ``P_ii = -sum_j P_ij + mu c_stab``. It acts on
  each Cartesian component alone (``P`` times the 3x3 identity). The graph is the full neighbour list, so a pair
  seen through several periodic images adds one term per image.
* Defaults (Section II.E): ``r_nn = max_i min_j r_ij`` from the first configuration, ``A = 3``, ``r_cut = 2 r_nn``
  (``1.1 r_nn`` for ``A = 0``), ``c_stab = 0.1``; ``mu`` from eq. 14, ``v^T (grad E(x0 + v) - grad E(x0)) =
  mu v^T P_{mu=1} v``, with the test displacement of eq. 15, ``v = M (sin(x / L_x), sin(y / L_y), sin(z / L_z))``,
  ``M = 10^-2 r_nn``. ``P_{mu=1}`` is the unstabilised metric of eq. 13 (the stabilisation is introduced later in
  the paper, and only conditions the operator). ``L_i`` are the lengths of the lattice vectors; along a
  non-periodic direction the extent of the structure plus ``r_nn``.
* Rebuilds (Section II.F): the graph and the coefficients ``c_ij`` are rebuilt when an atom has moved more than
  ``rebuild * r_nn`` (default ``r_nn / 2``) since the last build. ``r_nn`` and ``mu`` are kept for the whole run.
* Variable cell (Section II.F, eq. 17): the cell degrees of freedom are preconditioned in magnitude only, by
  ``mu_c`` times the identity, with ``mu_c`` estimated together with ``mu`` from a cell probe of ``10^-2`` strain
  (``10^-2 I`` in the deformation, added to the probe of eq. 15). Here the cell variable is the filter's (for :class:`ExpCell`, ``n_atoms`` times
  the log-strain), so the probe is ``10^-2`` strain expressed in that variable and ``mu_c`` has units of eV per
  unit of it. The probe strain is the paper's identity plus half of it off the diagonal, so that part of it survives
  the filter's constraints (a constant volume removes the identity), and both estimates use the displacement
  actually taken.
* Preconditioned L-BFGS (Section II.C, eq. 11): the two-loop recursion of Nocedal and Wright with the initial
  inverse Hessian ``P^-1`` (the boxed step). Step lengths by the backtracking Armijo line search of Appendix A
  (eqs. A1 and A3: ``c1 = 0.1``, initial step 1, the minimiser of the quadratic through ``f(x)``,
  ``grad f(x) . p`` and ``f(x + a p)``, at least a tenth of the previous step). When the step falls below
  ``1e-10`` the history is reset and the line search restarted (Appendix A resets the history when the line
  search fails; the ``1e-10`` threshold is our choice, the paper gives none); without history the point is taken.
* Preconditioned FIRE: the paper's change of coordinates (Section II.B, ``x~ = P^1/2 x``, so that the gradient is
  ``P^-1/2 grad f``) applied to FIRE (Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006)) and written back in
  ``x``: the power ``F . v`` is unchanged, the velocity update uses ``P^-1 F`` and the mixing uses the ``P`` norms,
  ``v <- (1 - a) v + a (|v|_P / |P^-1 F|_P) P^-1 F`` with ``|u|_P^2 = u^T P u``. This is our derivation; the paper
  defines the metric and the coordinate change, not a FIRE variant.

The objective of the line search is the filter's: the energy at a fixed cell, the enthalpy ``E + p V`` with
:class:`ExpCell`. These optimisers need the geometry and the objective at each step, which the driver hands over
as a :class:`~turbomace.relax.optimizers.StepContext` (``uses_context = True``).

Solvers: ``"direct"`` factorises ``P`` once per rebuild on the host (``scipy.sparse.linalg.splu``) and solves with
it every step; ``"cg"`` runs Jacobi-preconditioned conjugate gradients on the device, batched over systems,
with a host check every 25 iterations. ``"auto"`` picks ``"direct"`` on the CPU. On other devices it picks
``"direct"`` for small batches, where a host solve takes less time than the launches of the CG iterations, and
``"cg"`` otherwise (see ``_DIRECT_ATOMS``). The two solutions differ by the CG tolerance.
Host reads per step include the rebuild test (one value). Standard :class:`PreconLBFGS` with :class:`Exp` reads
one value to decide whether any system needs a direction and one to check descent when it computes one.
A rebuild adds a few more (the unknown ``r_nn``, the graph cutoff). The direct solver also
copies its right-hand side to the host and back for every solve, and the CG solver reads one value every 25
iterations. A CG solve that reaches ``max_iter`` before ``tol`` warns (:class:`~turbomace.TurboMACEWarning`) and
returns its last iterate.

Not supported over many GPUs (``relax(..., domains=...)``): the metric graph and its solve are not distributed.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import torch

from .._segsum import Segments
from .._threads import omp_threads
from . import _host
from .optimizers import CURVATURE_EPS, Optimizer, _fraction, _positive, _two_loop, cap_norm

__all__ = ["Exp", "PreconFIRE", "PreconLBFGS", "Preconditioner"]

_REGISTRY: dict = {}
_SOLVERS = ("auto", "cg", "direct")
_NN_START, _NN_MAX = 3.0, 12.0   # Angstrom: first search radius for r_nn, and the largest (isolated atoms)
_CG_CHECK = 25                    # CG iterations between host convergence checks
# With a device model "auto" solves on the host if no structure is larger than the first number of atoms and the batch
# is not larger than the second. The LU of a compact cell grows faster than its size, and the structures are solved one
# after another, while the time of a CG iteration hardly depends on either (#1250).
_DIRECT_ATOMS, _DIRECT_BATCH_ATOMS = 1024, 2048
_ALPHA_MIN = 1e-10                # line-search step below which the history is reset (our threshold; Appendix A
                                  # resets on a failed search but gives no value)


def _optional_positive(name, value):
    return None if value is None else _positive(name, value)


class Preconditioner:
    """Base of the preconditioners (``params``: the constructor's arguments, for ``repr`` and ``to_dict``).

    A preconditioner keeps no run state on itself: its state lives in the optimiser's state dict (``tags`` merged
    into the optimiser's), so one object can drive concurrent runs.
    """

    params: tuple = ()
    tags: dict = {}

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: getattr(self, p) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "Preconditioner":
        d = dict(d)
        cls = _REGISTRY.get(d.pop("type", None))
        if cls is None:
            raise ValueError(f"unknown preconditioner in {d!r}")
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def as_preconditioner(precon) -> Preconditioner:
    if isinstance(precon, Preconditioner):
        return copy.deepcopy(precon)
    if isinstance(precon, dict):
        return Preconditioner.from_dict(precon)
    raise ValueError(f"precon must be a preconditioner such as Exp() or its to_dict(), got {precon!r}")


class Exp(Preconditioner):
    """The exponential metric of Packwood et al. 2016 (eqs. 13 and 16), see the module docstring.

    Parameters
    ----------
    A : float
        Decay exponent of the coefficients ``c_ij = exp(-A (r_ij / r_nn - 1))`` (dimensionless, default 3;
        ``A = 0`` is the adjacency matrix with a hard cutoff).
    r_cut : float, optional
        Cutoff of the metric graph (Angstrom). Default ``2 r_nn`` for ``A > 0`` and ``1.1 r_nn`` for ``A = 0``.
    r_nn : float, optional
        Nearest-neighbour distance (Angstrom). Default per structure, ``max_i min_j r_ij`` at the start.
    mu : float, optional
        Energy scale of the atom block (eV/Angstrom^2). Default per structure from eq. 14 (one extra evaluation).
    mu_c : float, optional
        Energy scale of the cell block (eV per unit of the filter's cell variable). Default per structure from
        the same probe. Ignored at a fixed cell.
    c_stab : float
        Stabilisation of the diagonal (eq. 16, dimensionless, default 0.1).
    probe : float
        Amplitude of the test displacement in units of ``r_nn`` (eq. 15, default 1e-2), and the cell probe strain.
    rebuild : float
        Rebuild the graph when an atom moved more than ``rebuild * r_nn`` since the last build (default 0.5).
    mu_min : float
        Floor of the estimated ``mu`` (eV/Angstrom^2) and of ``mu_c / r_nn^2``, used when the probe finds a
        non-positive curvature (default 1e-4).
    solver : str
        ``"direct"`` (sparse LU on the host), ``"cg"`` (conjugate gradients on the device) or ``"auto"`` (default):
        ``"direct"`` on the CPU and, on other devices, for batches of up to 2048 atoms without a structure of more
        than 1024 atoms.
    tol : float
        Relative residual of the CG solve per structure (default 1e-8).
    max_iter : int
        Largest number of CG iterations (default 1000).
    """

    params = ("A", "r_cut", "r_nn", "mu", "mu_c", "c_stab", "probe", "rebuild", "mu_min", "solver", "tol",
              "max_iter")
    tags = {"p_mu": "sys", "p_muc": "sys", "p_rnn": "sys", "p_rcut": "sys", "p_phase": "sys", "p_g0": "row",
            "p_x0": "row", "p_ref": "row", "p_rcell": "sys", "p_built": "sys"}

    def __init__(self, A=3.0, r_cut=None, r_nn=None, mu=None, mu_c=None, c_stab=0.1, probe=1e-2, rebuild=0.5,
                 mu_min=1e-4, solver="auto", tol=1e-8, max_iter=1000):
        self.A = _positive("A", A, minimum=0.0)
        self.r_cut, self.r_nn = _optional_positive("r_cut", r_cut), _optional_positive("r_nn", r_nn)
        if self.r_cut is not None and self.r_nn is not None and not self.r_cut > self.r_nn:
            raise ValueError(f"r_cut ({r_cut}) must exceed r_nn ({r_nn})")
        self.mu, self.mu_c = _optional_positive("mu", mu), _optional_positive("mu_c", mu_c)
        self.c_stab, self.probe = _positive("c_stab", c_stab), _positive("probe", probe)
        self.rebuild, self.mu_min = _positive("rebuild", rebuild), _positive("mu_min", mu_min)
        if solver not in _SOLVERS:
            raise ValueError(f"solver must be one of {', '.join(_SOLVERS)}, got {solver!r}")
        self.solver = solver
        self.tol = _fraction("tol", tol, closed_top=False)
        self.max_iter = _positive("max_iter", max_iter, integer=True, minimum=1)

    # ---- state

    def new_state(self, n_rows, n_sys, like):
        nan = float("nan")
        return {"p_mu": like.new_full((n_sys,), self.mu if self.mu is not None else nan),
                "p_muc": like.new_full((n_sys,), self.mu_c if self.mu_c is not None else nan),
                "p_rnn": like.new_full((n_sys,), self.r_nn if self.r_nn is not None else nan),
                "p_rcut": like.new_full((n_sys,), nan),
                "p_phase": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "p_g0": like.new_zeros((n_rows, 3)), "p_x0": like.new_zeros((n_rows, 3)),
                "p_ref": like.new_zeros((n_rows, 3)), "p_rcell": like.new_zeros((n_sys, 3, 3)),
                "p_built": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    # ---- the metric graph

    def _nearest(self, ctx, which):
        """``r_nn`` of the systems ``which`` (host bool array), as a host array (NaN elsewhere)."""
        S = ctx.cell.shape[0]
        out = np.full(S, np.nan)
        pending = which.copy()
        cut = _NN_START
        from ..neighbors import batched_neighbor_list
        while pending.any():
            with omp_threads(getattr(ctx, "model", None)):  # a CPU model's num_threads
                snd, rcv, esys, sh = batched_neighbor_list(ctx.positions, ctx.cell, ctx.pbc, cut, ctx.system, S)
            snd, rcv, esys = snd.long().to(ctx.positions.device), rcv.long().to(ctx.positions.device), \
                esys.long().to(ctx.positions.device)
            d = _distances(ctx, snd, rcv, esys, sh)
            keep = d > 0
            dmin = ctx.positions.new_full((ctx.positions.shape[0],), float("inf")).scatter_reduce(
                0, rcv[keep], d[keep], "amin", include_self=True)
            # an atom with no neighbour within the radius is isolated: -1 marks it for the per-system test
            iso = torch.isinf(dmin)
            any_iso = torch.zeros(S, dtype=torch.bool, device=dmin.device).index_fill_(0, ctx.system[iso], True)
            dmax = dmin.new_full((S,), -1.0).scatter_reduce(
                0, ctx.system, torch.where(iso, -1.0, dmin), "amax", include_self=True)
            any_iso, dmax = any_iso.cpu().numpy(), dmax.cpu().numpy()
            last = cut >= _NN_MAX
            done = pending & (~any_iso | last)
            out[done] = np.where(dmax[done] > 0, dmax[done], cut)  # no neighbour at all: the largest radius
            pending &= ~done
            cut = min(cut * 1.5, _NN_MAX)
        return out

    def _build(self, st, ctx):
        """Build the graph and coefficients of every system at the geometry of ``ctx``; computes ``r_nn`` and
        ``r_cut`` where unknown."""
        rnn = st["p_rnn"]
        unknown = torch.isnan(rnn).cpu().numpy()
        if unknown.any():
            est = torch.from_numpy(self._nearest(ctx, unknown)).to(rnn)
            st["p_rnn"] = rnn = torch.where(torch.from_numpy(unknown).to(rnn.device), est, rnn)
        if self.r_cut is not None:
            rcut = torch.full_like(rnn, self.r_cut)
        else:
            rcut = rnn * (2.0 if self.A > 0 else 1.1)
        st["p_rcut"] = rcut
        S = ctx.cell.shape[0]
        from ..neighbors import batched_neighbor_list
        dev = ctx.positions.device
        with omp_threads(getattr(ctx, "model", None)):  # a CPU model's num_threads
            snd, rcv, esys, sh = batched_neighbor_list(ctx.positions, ctx.cell, ctx.pbc, float(rcut.max()),
                                                       ctx.system, S)
        snd, rcv, esys = snd.long().to(dev), rcv.long().to(dev), esys.long().to(dev)
        d = _distances(ctx, snd, rcv, esys, sh)
        keep = (d > 0) & (d < rcut[esys])
        snd, rcv, esys, d = snd[keep], rcv[keep], esys[keep], d[keep]
        c = torch.exp(-self.A * (d / rnn[esys] - 1.0))
        n = ctx.positions.shape[0]
        seg = Segments(rcv, n)  # edge sums into receivers, deterministic on CUDA
        cg = self._uses_cg(dev) and not self._small(ctx)
        if cg and seg.perm is not None:
            # Keep the plan's stable receiver order for the lifetime of the graph. Otherwise each
            # iteration gathers the same three-component edge array a second time before summing it.
            snd = snd.index_select(0, seg.perm)
            rcv = rcv.index_select(0, seg.perm)
            c = c.index_select(0, seg.perm)
            seg = Segments(rcv, n, sorted=True, offsets=seg.offsets)
        deg = seg.sum(c)
        # Both plans belong to this metric, including after a refill.
        st["_graph"] = {"snd": snd, "rcv": rcv, "off": -c, "deg": deg, "fac": None, "n": n, "seg": seg,
                        "atoms": Segments(ctx.system, S, sorted=True), "cg": cg}

    def _ensure(self, st, ctx):
        """Return the graph and whether probes can still be active. Rebuild if missing or a system needs it.

        A system is rebuilt at its current geometry when it has none yet or one of its atoms moved more than
        ``rebuild * r_nn`` since its last build; every other system keeps the geometry of its last build
        (``p_ref``, ``p_rcell``, kept through refills), so its metric does not depend on the rest of the batch.
        """
        n = ctx.n_atoms
        need = ~st["p_built"]
        moved = torch.linalg.vector_norm(ctx.positions - st["p_ref"][:n], dim=-1)
        far = moved > (self.rebuild * st["p_rnn"]).index_select(0, ctx.system)
        need = need | torch.zeros_like(need).index_fill_(0, ctx.system[far], True)
        g = st.get("_graph")
        pending = True
        if g is not None and g["n"] == n:
            # Share the rebuild decision's host read. Include dormant systems, which may start a probe later.
            rebuild, pending = torch.stack((need.any(), (st["p_phase"] != 2).any())).tolist()
            if not rebuild:
                return g, pending
        atoms = need.index_select(0, ctx.system).unsqueeze(-1)
        pos = torch.where(atoms, ctx.positions, st["p_ref"][:n])
        cell = torch.where(need.view(-1, 1, 1), ctx.cell, st["p_rcell"])
        st["p_ref"] = torch.cat([pos, st["p_ref"][n:]])
        st["p_rcell"], st["p_built"] = cell, torch.ones_like(need)
        self._build(st, dataclasses.replace(ctx, positions=pos, cell=cell))
        return st["_graph"], pending

    # ---- the operator: atom rows L + c_stab (times mu), cell rows mu_c

    def _lap(self, g, u, stab):
        """``(L + stab I) u`` on the atom rows (unit mu)."""
        diag = g["diag"] if g["cg"] and stab == g.get("stab") else (g["deg"] + stab).unsqueeze(-1)
        if u.shape == (g["n"], 3) and _host.on_host(u, diag, g["off"]):
            return _host.laplacian(g, diag, u)
        out = diag * u
        # index_select owns its storage. Scale it in place when the product needs no promotion.
        near = u.index_select(0, g["snd"])
        off = g["off"].unsqueeze(-1)
        if near.dtype == out.dtype:
            near.mul_(off)
        else:
            near = off * near
        return g["seg"].add_(out, near)

    def apply(self, st, lay, ctx, u):
        """``P u`` on all rows."""
        g, n = st["_graph"], ctx.n_atoms
        out = self._lap(g, u[:n], self.c_stab) * st["p_mu"][ctx.system].unsqueeze(-1)
        if u.shape[0] > n:
            out = torch.cat([out, u[n:] * lay.rows(st["p_muc"])[n:]])
        return out

    def _uses_cg(self, device):
        """Whether batches on ``device`` can use CG."""
        return self.solver == "cg" or (self.solver == "auto" and device.type != "cpu")

    def _small(self, ctx):
        """Whether ``solver="auto"`` solves this batch on the host although the model is on a device."""
        return (self.solver == "auto" and ctx.n_atoms <= _DIRECT_BATCH_ATOMS
                and int(torch.bincount(ctx.system).max()) <= _DIRECT_ATOMS)

    def solve(self, st, lay, ctx, q):
        """``P^-1 q`` on all rows."""
        g, n = st["_graph"], ctx.n_atoms
        y = self._cg(g, q[:n], ctx) if g["cg"] else self._direct(g, q[:n], ctx.system)
        out = y / st["p_mu"][ctx.system].unsqueeze(-1)
        if q.shape[0] > n:
            out = torch.cat([out, q[n:] / lay.rows(st["p_muc"])[n:]])
        return out

    def _direct(self, g, q, system):
        """Sparse LU of each system's block (factorised once per build), so a system's solution does not depend
        on the rest of the batch."""
        if g["fac"] is None or g["stab"] != self.c_stab:
            import scipy.sparse as sp
            from scipy.sparse.linalg import splu
            sysi = system.cpu().numpy()
            bounds = np.concatenate([[0], np.cumsum(np.bincount(sysi))])  # atoms are grouped by system
            rcv, snd, off = g["rcv"].cpu().numpy(), g["snd"].cpu().numpy(), g["off"].cpu().numpy()
            diag = g["deg"].cpu().numpy() + self.c_stab
            order = np.argsort(rcv, kind="stable")
            rcv, snd, off = rcv[order], snd[order], off[order]
            fac = []
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                e0, e1 = np.searchsorted(rcv, [lo, hi])
                n = hi - lo
                a = sp.coo_matrix((off[e0:e1], (rcv[e0:e1] - lo, snd[e0:e1] - lo)), shape=(n, n)).tocsc()
                fac.append((lo, hi, splu((a + sp.diags(diag[lo:hi], format="csc")).tocsc())))
            g.update(fac=fac, stab=self.c_stab)
        qh = q.cpu().numpy()
        out = np.empty_like(qh)
        for lo, hi, lu in g["fac"]:
            out[lo:hi] = lu.solve(np.ascontiguousarray(qh[lo:hi]))
        return torch.from_numpy(out).to(q)

    def _cg(self, g, q, ctx):
        """Jacobi-preconditioned CG on ``(L + c_stab) y = q``, per system (3 right-hand sides each)."""
        sysi, seg = ctx.system, g["atoms"]

        def sdot(a, b):
            return seg.sum((a * b).sum(-1))

        if g.get("stab") != self.c_stab:
            diag = (g["deg"] + self.c_stab).unsqueeze(-1)
            g.update(diag=diag, minv=1.0 / diag, stab=self.c_stab)
        minv = g["minv"]
        y = q * minv
        r = q - self._lap(g, y, self.c_stab)
        z = r * minv
        p = z
        rz = sdot(r, z)
        bound = (self.tol ** 2) * sdot(q, q)
        # a system stops at the first check (every _CG_CHECK iterations) where its residual is small enough, so its
        # solution does not depend on the other systems of the batch
        run = ~(sdot(r, r) <= bound)
        if q.device.type == "cpu" and not bool(run.any()):  # no extra host read on a device
            return y
        one = torch.ones_like(rz)
        for it in range(self.max_iter):
            ap = self._lap(g, p, self.c_stab)
            pap = sdot(p, ap)
            ok = run & (pap > 0)
            alpha = torch.where(ok, rz / torch.where(ok, pap, one), 0.0)
            a = alpha.index_select(0, sysi).unsqueeze(-1)
            y = y + a * p
            r = r - a * ap
            z = r * minv
            rz_new = sdot(r, z)
            positive = rz > 0
            beta = torch.where(positive, rz_new / torch.where(positive, rz, one), 0.0)
            p = z + beta.index_select(0, sysi).unsqueeze(-1) * p
            rz = rz_new
            if (it + 1) % _CG_CHECK == 0 or it + 1 == self.max_iter:
                run = run & ~(sdot(r, r) <= bound)
                if not bool(run.any()):
                    break
        else:
            # max_iter reached with a system above tol: the solve is approximate, so P^-1 is degraded
            import warnings
            from .._warn import TurboMACEWarning
            warnings.warn(f"Exp preconditioner: the CG solve reached max_iter={self.max_iter} before the relative "
                          f"residual tol={self.tol} for some structures; the last iterate is used (raise max_iter or "
                          f"use solver='direct')", TurboMACEWarning, stacklevel=2)
        return y

    # ---- the probe of eqs. 14 and 15

    def begin(self, st, lay, ctx, x, g, live):
        """Probe bookkeeping before an optimiser step. Returns ``(probing, dr)``: the systems whose step this is
        the test displacement ``dr`` (eq. 15). Systems whose probe was evaluated get ``mu`` (and ``mu_c``) here."""
        graph, pending = self._ensure(st, ctx)
        if not pending:
            return torch.zeros_like(live), torch.zeros_like(x)
        n = ctx.n_atoms
        cell_rows = x.shape[0] > n
        need_mu = torch.isnan(st["p_mu"]) | (torch.isnan(st["p_muc"]) if cell_rows else torch.zeros_like(live))
        phase = st["p_phase"]
        phase = torch.where((phase == 0) & ~need_mu, torch.full_like(phase, 2), phase)
        start = live & (phase == 0)
        finish = live & (phase == 1)
        # estimate from the probe evaluated now (eq. 14), per system, with the displacement actually taken (a cell
        # filter projects the cell rows onto its constraints)
        dg = g - st["p_g0"]
        v = x - st["p_x0"]
        va, dga = v[:n], dg[:n]
        aseg = graph["atoms"]
        num = aseg.sum((va * dga).sum(-1))
        den = aseg.sum((va * self._lap(graph, va, 0.0)).sum(-1))
        rnn = st["p_rnn"]
        mu_est = torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), float("nan"))
        mu_est = torch.where(torch.isfinite(mu_est), mu_est.clamp_min(self.mu_min),
                             torch.full_like(mu_est, self.mu_min))
        upd = finish & torch.isnan(st["p_mu"])
        st["p_mu"] = torch.where(upd, mu_est, st["p_mu"])
        if cell_rows:
            vc, dgc = v[n:], dg[n:]
            cseg = Segments(lay.row_sys[n:], lay.n_sys, sorted=True)
            numc = cseg.sum((vc * dgc).sum(-1))
            denc = cseg.sum((vc * vc).sum(-1))
            muc = torch.where(denc > 0, numc / torch.where(denc > 0, denc, torch.ones_like(denc)), float("nan"))
            floor = self.mu_min * rnn * rnn
            muc = torch.where(torch.isfinite(muc) & (muc > floor), muc, floor)
            updc = finish & torch.isnan(st["p_muc"])
            st["p_muc"] = torch.where(updc, muc, st["p_muc"])
        # (the LU factor is of L + c_stab, free of mu, so a new mu does not invalidate it)
        # the test displacement of eq. 15 for the systems starting a probe
        probe = self._probe(st, lay, ctx, x)
        rows_start = lay.rows(start)
        st["p_x0"] = torch.where(rows_start, x, st["p_x0"])
        st["p_g0"] = torch.where(rows_start, g, st["p_g0"])
        phase = torch.where(start, torch.ones_like(phase), torch.where(finish, torch.full_like(phase, 2), phase))
        st["p_phase"] = phase
        return start, probe * rows_start

    def _probe(self, st, lay, ctx, x):
        n = ctx.n_atoms
        rnn = st["p_rnn"]
        pos = ctx.positions
        lengths = torch.linalg.vector_norm(ctx.cell, dim=-1)  # (S, 3)
        lo = pos.new_full((lay.n_sys, 3), float("inf")).scatter_reduce(
            0, ctx.system.unsqueeze(-1).expand(-1, 3), pos, "amin", include_self=True)
        hi = pos.new_full((lay.n_sys, 3), -float("inf")).scatter_reduce(
            0, ctx.system.unsqueeze(-1).expand(-1, 3), pos, "amax", include_self=True)
        extent = (hi - lo) + rnn.unsqueeze(-1)
        L = torch.where(ctx.pbc.to(torch.bool) & (lengths > 0), lengths, extent)
        va = (self.probe * rnn)[ctx.system].unsqueeze(-1) * torch.sin(pos / L[ctx.system])
        out = x.new_zeros(x.shape)
        out[:n] = va
        if x.shape[0] > n:
            # a strain of size `probe` in the filter's variable (n_atoms L): the identity of the paper plus half of it
            # off the diagonal, so that a part survives every constraint (hydrostatic, constant volume, masks)
            counts = Segments(ctx.system, lay.n_sys, sorted=True).sum(torch.ones_like(pos[:, 0]))
            shape = torch.full((3, 3), 0.5, dtype=x.dtype, device=x.device).fill_diagonal_(1.0)
            out[n:] = (self.probe * counts.view(-1, 1, 1) * shape).reshape(-1, 3)
        return out


def _distances(ctx, snd, rcv, esys, sh):
    pos = ctx.positions
    vec = pos.index_select(0, rcv) - pos.index_select(0, snd) + torch.einsum(
        "ej,ejk->ek", sh.to(pos), ctx.cell.index_select(0, esys))
    return torch.linalg.vector_norm(vec, dim=-1)


def _hist_get(h, kr):
    """Row ``r`` of history slot ``kr[r]``: ``(R, 3)`` from ``h`` ``(m, R, 3)``."""
    return h.gather(0, kr.view(1, -1, 1).expand(1, -1, 3))[0]


def _hist_set(h, kr, val):
    h.scatter_(0, kr.view(1, -1, 1).expand(1, -1, 3), val.unsqueeze(0))


class _Precon(Optimizer):
    """Common parts of the preconditioned optimisers (``precon`` argument, context, serialisation)."""

    uses_context = True

    def _set_precon(self, precon):
        self.precon = as_preconditioner(Exp() if precon is None else precon)
        self.tags = {**type(self).tags, **self.precon.tags}

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["precon"] = self.precon.to_dict()
        return d


class PreconLBFGS(_Precon):
    """Preconditioned L-BFGS with a backtracking Armijo line search (Packwood et al. 2016, eq. 11 and Appendix A).

    Parameters
    ----------
    precon : Preconditioner or dict, optional
        The metric (default :class:`Exp`).
    maxstep : float
        Longest row of a step (Angstrom; default 0.2): the initial step length of a line search is
        ``min(1, maxstep / longest row of the direction)``.
    memory : int
        Stored pairs (default 20).
    c1 : float
        Armijo constant in (0, 1/2) (eq. A1; default 0.1).
    """

    tags = {"s": "hist_row", "y": "hist_row", "rho": "hist_sys", "valid": "hist_sys", "head": "sys",
            "x0": "row", "g0": "row", "p": "row", "e0": "sys", "alpha": "sys", "slope": "sys", "started": "sys"}
    params = ("precon", "maxstep", "memory", "c1")

    def __init__(self, precon=None, maxstep=0.2, memory=20, c1=0.1):
        super().__init__(maxstep)
        self._set_precon(precon)
        self.memory = _positive("memory", memory, integer=True, minimum=1)
        self.c1 = _positive("c1", c1)
        if not self.c1 < 0.5:
            raise ValueError(f"c1 must be in (0, 0.5), got {c1!r}")

    def new_state(self, n_rows, n_sys, max_rows, like):
        z, m = like.new_zeros, self.memory
        dev = like.device
        st = {"s": z((m, n_rows, 3)), "y": z((m, n_rows, 3)), "rho": z((m, n_sys)),
              "valid": torch.zeros((m, n_sys), dtype=torch.bool, device=dev),
              "head": torch.zeros(n_sys, dtype=torch.int64, device=dev),
              "x0": z((n_rows, 3)), "g0": z((n_rows, 3)), "p": z((n_rows, 3)), "e0": z(n_sys), "alpha": z(n_sys),
              "slope": z(n_sys), "started": torch.zeros(n_sys, dtype=torch.bool, device=dev)}
        st.update(self.precon.new_state(n_rows, n_sys, like))
        return st

    def _direction(self, st, lay, ctx, gb):
        """``-H gb``: the two-loop recursion with ``P^-1`` as the initial inverse Hessian (eq. 11), newest first
        per system."""
        return -_two_loop(lay, st["s"], st["y"], st["rho"], st["valid"], st["head"], gb,
                          lambda q: self.precon.solve(st, lay, ctx, q), replay=True)

    @staticmethod
    def _trial(st, lay, x, act, probing, dr_probe):
        target = st["x0"] + lay.rows(st["alpha"]) * st["p"]
        dr = (target - x) * lay.rows(act)
        return torch.where(lay.rows(probing), dr_probe, dr)

    def step(self, st, lay, x, f, live, ctx=None):
        if ctx is None:
            raise ValueError("PreconLBFGS needs the driver's step context")
        g = -f
        probing, dr_probe = self.precon.begin(st, lay, ctx, x, g, live)
        act = live & ~probing
        e = ctx.energy
        started = st["started"]
        trial = act & started
        de = e - st["e0"]
        ok = trial & (de <= self.c1 * st["alpha"] * st["slope"])
        fail = trial & ~ok
        # backtracking (eq. A3): minimiser of the quadratic through f(x0), slope and f(x0 + a p)
        a = st["alpha"]
        denom = de / a.clamp_min(1e-300) - st["slope"]
        a_q = -0.5 * a * st["slope"] / torch.where(denom > 0, denom, torch.ones_like(denom))
        a_new = torch.maximum(torch.where(denom > 0, a_q, 0.1 * a), 0.1 * a)
        tiny = fail & (a_new < _ALPHA_MIN)
        has_hist = st["valid"].any(0)
        reset = tiny & has_hist
        giveup = tiny & ~has_hist
        back = fail & ~tiny
        # A tiny step needs a new direction from the origin (reset) or the trial point (give up).
        # Ordinary retries keep the line. The probe and graph bookkeeping in begin still run.
        at_x = act & (~started | ok | giveup)
        new_dir = at_x | reset
        builtin = type(self) is PreconLBFGS and type(self.precon) is Exp
        if builtin and not bool(new_dir.any()):
            st["alpha"] = torch.where(back, a_new, a)
            return self._trial(st, lay, x, act, probing, dr_probe)
        # the pair of an accepted step
        s, y = x - st["x0"], g - st["g0"]
        sy = lay.sdot(s, y)
        add = ok & (sy > CURVATURE_EPS)
        k = st["head"]
        rows_add = lay.rows(add)
        kr = k[lay.row_sys]
        _hist_set(st["s"], kr, torch.where(rows_add, s, _hist_get(st["s"], kr)))
        _hist_set(st["y"], kr, torch.where(rows_add, y, _hist_get(st["y"], kr)))
        k1 = k.unsqueeze(0)
        rho_new = torch.where(add, 1.0 / torch.where(add, sy, torch.ones_like(sy)), st["rho"].gather(0, k1)[0])
        st["rho"].scatter_(0, k1, rho_new.unsqueeze(0))
        st["valid"].scatter_(0, k1, (st["valid"].gather(0, k1)[0] | add).unsqueeze(0))
        st["head"] = torch.where(add, (k + 1) % self.memory, k)
        st["valid"] = st["valid"] & ~reset.unsqueeze(0)
        # a new direction from x (first step, accepted step, failed search without history) or from x0 (reset)
        rx = lay.rows(at_x)
        xb, gb = torch.where(rx, x, st["x0"]), torch.where(rx, g, st["g0"])
        eb = torch.where(at_x, e, st["e0"])
        rn = lay.rows(new_dir)
        if builtin and lay.n_sys > 1 and self.precon._uses_cg(gb.device):
            # A discarded direction must not keep the entire batch iterating. A zero gradient
            # stays zero through the first loop and already meets the per-system CG tolerance.
            gb = torch.where(rn, gb, 0.0)
        d = self._direction(st, lay, ctx, gb)
        slope = lay.sdot(gb, d)
        uphill = new_dir & ~(slope < 0)
        if bool(uphill.any()):  # not a descent direction: drop the history, preconditioned steepest descent
            st["valid"] = st["valid"] & ~uphill.unsqueeze(0)
            d = torch.where(lay.rows(uphill), -self.precon.solve(st, lay, ctx, gb), d)
            slope = lay.sdot(gb, d)
        longest = lay.smax(torch.linalg.vector_norm(lay._measure(d), dim=-1))
        a0 = torch.clamp(self.maxstep / longest.clamp_min(1e-300), max=1.0)
        st["x0"] = torch.where(rn, xb, st["x0"])
        st["g0"] = torch.where(rn, gb, st["g0"])
        st["p"] = torch.where(rn, d, st["p"])
        st["e0"] = torch.where(new_dir, eb, st["e0"])
        st["slope"] = torch.where(new_dir, slope, st["slope"])
        st["alpha"] = torch.where(new_dir, a0, torch.where(back, a_new, st["alpha"]))
        st["started"] = started | act
        return self._trial(st, lay, x, act, probing, dr_probe)


class PreconFIRE(_Precon):
    """FIRE in the metric of the preconditioner (see the module docstring): the parameters of
    :class:`~turbomace.relax.FIRE` (``dt`` and ``dtmax`` dimensionless here, since ``P^-1 F`` is a length;
    ``maxstep`` the largest step norm per system in Angstrom) plus ``precon`` (default :class:`Exp`)."""

    tags = {"v": "row", "dt": "sys", "a": "sys", "n": "sys", "fresh": "sys"}
    params = ("precon", "dt", "maxstep", "dtmax", "n_min", "finc", "fdec", "astart", "fa")

    def __init__(self, precon=None, dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1,
                 fa=0.99):
        super().__init__(maxstep)
        self._set_precon(precon)
        self.dt, self.dtmax = _positive("dt", dt), _positive("dtmax", dtmax)
        self.n_min = _positive("n_min", n_min, integer=True, minimum=0)
        self.finc = _positive("finc", finc, minimum=1.0)
        self.fdec, self.astart, self.fa = _fraction("fdec", fdec), _fraction("astart", astart), _fraction("fa", fa)

    def new_state(self, n_rows, n_sys, max_rows, like):
        st = {"v": like.new_zeros((n_rows, 3)), "dt": like.new_full((n_sys,), self.dt),
              "a": like.new_full((n_sys,), self.astart),
              "n": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
              "fresh": torch.ones(n_sys, dtype=torch.bool, device=like.device)}
        st.update(self.precon.new_state(n_rows, n_sys, like))
        return st

    def step(self, st, lay, x, f, live, ctx=None):
        if ctx is None:
            raise ValueError("PreconFIRE needs the driver's step context")
        probing, dr_probe = self.precon.begin(st, lay, ctx, x, -f, live)
        live = live & ~probing
        z = self.precon.solve(st, lay, ctx, f)        # P^-1 F
        v = st["v"]
        p = lay.sdot(f, v)                              # F~ . v~ = F . v
        up = live & ~st["fresh"] & (p > 0)
        down = live & ~st["fresh"] & ~(p > 0)
        zn = lay.sdot(z, f).clamp_min(0).sqrt().clamp_min(1e-300)          # |P^-1 F|_P
        vn = lay.sdot(v, self.precon.apply(st, lay, ctx, v)).clamp_min(0).sqrt()  # |v|_P
        mixed = (1 - lay.rows(st["a"])) * v + lay.rows(st["a"] * vn / zn) * z
        v = torch.where(lay.rows(up), mixed, v)
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        # ASE's timing, kept deliberately: the count excludes this step, so dt grows one step later than in FIRE
        # (Guenole et al. Algorithm 1); pinned by test_precon_fire_grows_dt_one_step_after_fire.
        grow = up & (st["n"] > self.n_min)
        st["dt"] = torch.where(grow, torch.clamp(st["dt"] * self.finc, max=self.dtmax), st["dt"])
        st["a"] = torch.where(grow, st["a"] * self.fa, st["a"])
        st["n"] = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        st["a"] = torch.where(down, torch.full_like(st["a"], self.astart), st["a"])
        st["dt"] = torch.where(down, st["dt"] * self.fdec, st["dt"])
        v = torch.where(lay.rows(live), v + lay.rows(st["dt"]) * z, v)
        st["v"] = v
        st["fresh"] = st["fresh"] & ~live
        dr = cap_norm(lay, lay.rows(st["dt"]) * v, self.maxstep) * lay.rows(live)
        return torch.where(lay.rows(probing), dr_probe, dr)
