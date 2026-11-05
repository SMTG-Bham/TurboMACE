"""Batched optimisers for :func:`turbomace.relax.relax`.

Every optimiser works on *rows*: one 3-vector per atom and, for a variable cell, three rows per
system for the cell variable (see :mod:`turbomace.relax.cell`). ``row_sys`` maps rows to systems.
All state is float64 and lives on the device; a system that is not ``live`` (converged, failed or
out of steps) takes a zero step and keeps its state. Nothing here synchronises with the host.

References
----------
* FIRE: E. Bitzek, P. Koskinen, F. Gaehler, M. Moseler and P. Gumbsch, Phys. Rev. Lett. 97,
  170201 (2006). Explicit Euler with the velocity mixed before the update, as in ASE's ``FIRE``.
* FIRE 2.0: J. Guenole, W. G. Noehring, A. Vaid, F. Houlle, Z. Xie, A. Prakash and E. Bitzek,
  Comput. Mater. Sci. 175, 109584 (2020). Semi-implicit Euler, initial delay, half step back on an
  uphill step. The step back is bounded by the step actually taken (the velocity can exceed the
  step cap). Forces are not re-evaluated after the step back.
* ABC-FIRE: S. Echeverri Restrepo and P. Andric, Comput. Mater. Sci. 218, 111978 (2023). FIRE 2.0
  with a bias-corrected mixing and a per-component velocity cap.
* L-BFGS: J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer 2006,
  Algorithm 7.4 (two-loop recursion) with the scaling of eq. 7.20.
* BFGS: same book, inverse-Hessian update eq. 6.17; a pair with ``s.y <= eps`` is skipped, which
  keeps the inverse Hessian positive definite.
* MDMin: the quick-min minimiser, molecular dynamics whose velocity is projected on the force and zeroed when it
  points uphill: H. Jonsson, G. Mills and K. W. Jacobsen, "Nudged elastic band method for finding minimum energy
  paths of transitions", in *Classical and Quantum Dynamics in Condensed Phase Simulations*, World Scientific
  1998, p. 385 (section 2.3).
* L-BFGS and BFGS with a strong-Wolfe line search: :mod:`turbomace.relax.linesearch`.

Default parameters follow the papers and the documented defaults of ASE's optimisers.

Optimisers are configured objects (``relax(..., optimizer=LBFGS(maxstep=0.2))``) with validated constructors, a
``repr`` and ``to_dict``/``Optimizer.from_dict``. The driver runs a copy of the object, so one instance can drive
several runs at once. A new optimiser subclasses :class:`Optimizer` (``params``, ``tags``, ``new_state``, ``step``).

An optimiser whose class sets ``needs_energy = True`` also receives the objective of every system (the energy, or
the enthalpy ``E + pV`` of a variable cell, whose gradient the forces are) as ``step(..., energy=)``. The driver
evaluates whatever point the returned displacement leads to and passes it to the next ``step``, so an optimiser
that needs more than one evaluation per iteration (a line search) returns the displacement to its next trial
point and keeps its own phase per system; ``RelaxResult.steps`` counts evaluations. ``uses_context = True`` instead hands ``step`` a :class:`StepContext` with the
geometry and the objective (``step(..., ctx=)``), for methods that need the atoms' positions.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch

# names of make_optimizer (internal)
OPTIMIZERS = ("fire", "fire2", "abc_fire", "lbfgs", "bfgs", "mdmin", "lbfgs_ls", "bfgs_ls")
CURVATURE_EPS = 1e-12
_REGISTRY: dict = {}


def _positive(name, value, integer=False, minimum=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if integer:
        if int(v) != v:
            raise ValueError(f"{name} must be an integer, got {value!r}")
        v = int(v)
    if minimum is None:
        if not v > 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    elif v < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return v


def _fraction(name, value, closed_top=True):
    v = _positive(name, value)
    if not (v < 1 or (closed_top and v == 1)):
        raise ValueError(f"{name} must be in (0, 1{']' if closed_top else ')'}, got {value!r}")
    return v


@dataclass
class Layout:
    """Row bookkeeping shared by the optimisers (rebuilt by the driver on every refill)."""

    row_sys: torch.Tensor   # [R] int64
    n_sys: int
    row_local: torch.Tensor  # [R] int64 index of the row within its system
    max_rows: int            # largest number of rows of one system

    def ssum(self, rowvals: torch.Tensor) -> torch.Tensor:
        """Per-system sum of a per-row value ``[R]``."""
        return rowvals.new_zeros(self.n_sys).index_add_(0, self.row_sys, rowvals)

    def sdot(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.ssum((a * b).sum(-1))

    def smax(self, rowvals: torch.Tensor) -> torch.Tensor:
        return rowvals.new_zeros(self.n_sys).scatter_reduce(0, self.row_sys, rowvals, "amax",
                                                            include_self=True)

    def rows(self, per_sys: torch.Tensor) -> torch.Tensor:
        """Broadcast a per-system value to rows as ``[R, 1]``."""
        return per_sys[self.row_sys].unsqueeze(-1)


@dataclass
class StepContext:
    """What an optimiser with ``uses_context = True`` receives besides the rows (built by the driver every step).

    The atom rows are the first ``n_atoms`` rows (in ``system`` order); a variable cell adds three rows per system
    after them, in system order.
    """

    positions: torch.Tensor  # (n_atoms, 3) Cartesian positions (Angstrom) of the atom rows' current geometry
    cell: torch.Tensor       # (S, 3, 3) row-vector cells (Angstrom)
    pbc: torch.Tensor        # (S, 3) bool
    system: torch.Tensor     # (n_atoms,) int64 system of every atom
    n_atoms: int
    energy: torch.Tensor     # (S,) the objective whose negative gradient is ``f``: E, or E + p V with a variable cell


def cap_norm(lay: Layout, dr: torch.Tensor, maxstep: float) -> torch.Tensor:
    """Scale each system's step so its total norm is at most ``maxstep``."""
    norm = lay.sdot(dr, dr).sqrt()
    return dr * lay.rows(torch.clamp(maxstep / norm.clamp_min(1e-300), max=1.0))


def cap_rows(lay: Layout, dr: torch.Tensor, maxstep: float) -> torch.Tensor:
    """Scale each system's step so its longest row is at most ``maxstep``."""
    longest = lay.smax(torch.linalg.vector_norm(dr, dim=-1))
    return dr * lay.rows(torch.clamp(maxstep / longest.clamp_min(1e-300), max=1.0))


class Optimizer:
    """Base of the optimisers.

    State layout: ``tags`` maps each state tensor to how it is repacked.
    ``"row"``: first dimension is rows; ``"sys"``: first dimension is systems; ``"hist_row"`` /
    ``"hist_sys"``: second dimension is rows / systems (history slots first); ``"dense"``: a per
    system ``[D, D]`` matrix over the system's padded rows.

    ``params``: the constructor's argument names, which are also attributes (``repr``, ``to_dict``).

    ``uses_context``: when True, the driver calls ``step(..., ctx=StepContext(...))`` with the geometry and the
    objective (line searches, geometry-based preconditioners); otherwise ``step`` sees only the rows.
    """

    tags: dict = {}
    params: tuple = ("maxstep",)
    needs_energy = False  # True: step() also takes energy= (per-system objective at x)
    uses_context: bool = False

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def __init__(self, maxstep: float = 0.2):
        self.maxstep = _positive("maxstep", maxstep)

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: getattr(self, p) for p in self.params}}

    @staticmethod
    def from_dict(d: dict) -> "Optimizer":
        d = dict(d)
        cls = _REGISTRY.get(d.pop("type", None))
        if cls is None:
            raise ValueError(f"unknown optimizer in {d!r}")
        return cls(**d)

    def fresh(self) -> "Optimizer":
        """A copy without run state (what a run uses)."""
        return copy.deepcopy(self)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))

    def new_state(self, n_rows: int, n_sys: int, max_rows: int, like: torch.Tensor) -> dict:
        raise NotImplementedError

    def step(self, st: dict, lay: Layout, x: torch.Tensor, f: torch.Tensor,
             live: torch.Tensor) -> torch.Tensor:
        """Return the displacement of every row (zero for systems that are not live). ``x`` and ``f`` are the rows
        and their forces at the point just evaluated; with ``needs_energy`` the call also gets ``energy=`` (per
        system, eV)."""
        raise NotImplementedError

    def retreat(self, st: dict, lay: Layout, x: torch.Tensor, stop: torch.Tensor, energy=None):
        """Where to report a system that the driver stops at the step limit.

        ``stop`` (per system) marks the systems stopped at the point ``x`` just evaluated, before :meth:`step` is
        called for the others; with ``needs_energy`` the call also gets ``energy=``. A method whose evaluated
        points are not all iterates (a line search evaluates trial points it may reject) returns ``(dx, back)``:
        the displacement of every row back to a better point it has already evaluated, and the per-system mask of
        the systems that move. The driver applies ``dx``, evaluates those systems once more and reports that
        point; the move is not counted in ``RelaxResult.steps``. The default, ``None``, reports ``x``.
        """
        return None

    def resize_dense(self, st: dict, max_rows: int) -> None:
        """Pad or crop dense per-system state to ``max_rows`` rows (BFGS only)."""


class FIRE(Optimizer):
    """FIRE (Bitzek et al. 2006): ``dt`` initial time step, ``maxstep`` largest step norm per system (Angstrom),
    ``dtmax`` largest time step, ``n_min`` downhill steps before the time step grows, ``finc``/``fdec`` time-step
    growth/shrink factors, ``astart`` initial mixing, ``fa`` mixing decay."""

    tags = {"v": "row", "dt": "sys", "a": "sys", "n": "sys", "fresh": "sys"}
    params = ("dt", "maxstep", "dtmax", "n_min", "finc", "fdec", "astart", "fa")

    def __init__(self, dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1,
                 fa=0.99):
        super().__init__(maxstep)
        self.dt, self.dtmax = _positive("dt", dt), _positive("dtmax", dtmax)
        self.n_min = _positive("n_min", n_min, integer=True, minimum=0)
        self.finc = _positive("finc", finc, minimum=1.0)
        self.fdec, self.astart, self.fa = _fraction("fdec", fdec), _fraction("astart", astart), _fraction("fa", fa)
        self.dt0 = self.dt

    def new_state(self, n_rows, n_sys, max_rows, like):
        return {"v": like.new_zeros((n_rows, 3)), "dt": like.new_full((n_sys,), self.dt0),
                "a": like.new_full((n_sys,), self.astart),
                "n": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "fresh": torch.ones(n_sys, dtype=torch.bool, device=like.device)}

    def step(self, st, lay, x, f, live):
        v = st["v"]
        p = lay.sdot(f, v)
        up = live & ~st["fresh"] & (p > 0)
        down = live & ~st["fresh"] & ~(p > 0)
        fn = lay.sdot(f, f).sqrt().clamp_min(1e-300)
        vn = lay.sdot(v, v).sqrt()
        mixed = (1 - lay.rows(st["a"])) * v + lay.rows(st["a"] * vn / fn) * f
        v = torch.where(lay.rows(up), mixed, v)
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        grow = up & (st["n"] > self.n_min)
        st["dt"] = torch.where(grow, torch.clamp(st["dt"] * self.finc, max=self.dtmax), st["dt"])
        st["a"] = torch.where(grow, st["a"] * self.fa, st["a"])
        st["n"] = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        st["a"] = torch.where(down, torch.full_like(st["a"], self.astart), st["a"])
        st["dt"] = torch.where(down, st["dt"] * self.fdec, st["dt"])
        v = torch.where(lay.rows(live), v + lay.rows(st["dt"]) * f, v)
        st["v"] = v
        st["fresh"] = st["fresh"] & ~live
        dr = cap_norm(lay, lay.rows(st["dt"]) * v, self.maxstep)
        return dr * lay.rows(live)


class FIRE2(Optimizer):
    """FIRE 2.0 (Guenole et al. 2020), or ABC-FIRE (Echeverri Restrepo and Andric 2023) with ``abc=True``:
    the parameters of :class:`FIRE` plus ``dtmin``, the smallest time step."""

    tags = {"v": "row", "dt": "sys", "a": "sys", "n": "sys", "fresh": "sys", "last": "row"}
    params = ("dt", "maxstep", "dtmax", "dtmin", "n_min", "finc", "fdec", "astart", "fa", "abc")

    def __init__(self, dt=0.1, maxstep=0.2, dtmax=1.0, dtmin=2e-3, n_min=20, finc=1.1, fdec=0.5,
                 astart=0.25, fa=0.99, abc=False):
        super().__init__(maxstep)
        self.dt, self.dtmax, self.dtmin = _positive("dt", dt), _positive("dtmax", dtmax), _positive("dtmin", dtmin)
        self.n_min = _positive("n_min", n_min, integer=True, minimum=0)
        self.finc = _positive("finc", finc, minimum=1.0)
        self.fdec, self.astart, self.fa = _fraction("fdec", fdec), _fraction("astart", astart), _fraction("fa", fa)
        if not isinstance(abc, bool):
            raise ValueError(f"abc must be True or False, got {abc!r}")
        self.abc = abc
        self.dt0 = self.dt

    def new_state(self, n_rows, n_sys, max_rows, like):
        return {"v": like.new_zeros((n_rows, 3)), "last": like.new_zeros((n_rows, 3)),
                "dt": like.new_full((n_sys,), self.dt0), "a": like.new_full((n_sys,), self.astart),
                "n": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "fresh": torch.ones(n_sys, dtype=torch.bool, device=like.device)}

    def step(self, st, lay, x, f, live):
        v = st["v"]
        p = lay.sdot(f, v)
        up = live & ~st["fresh"] & (p > 0)
        down = live & ~st["fresh"] & ~(p > 0)
        n = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        grow = up & (n > self.n_min)
        dt_old = st["dt"]
        dt = torch.where(grow, torch.clamp(dt_old * self.finc, max=self.dtmax), dt_old)
        dt = torch.where(down, torch.clamp(dt_old * self.fdec, min=self.dtmin), dt)
        a = torch.where(grow, st["a"] * self.fa, st["a"])
        a = torch.where(down, torch.full_like(a, self.astart), a)
        # half step back on an uphill step, bounded by the step that was actually taken
        back = -0.5 * lay.rows(dt / dt_old) * st["last"]
        back = torch.where(lay.rows(down), back, torch.zeros_like(back))
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        v = torch.where(lay.rows(live), v + lay.rows(dt) * f, v)  # semi-implicit Euler
        fn = lay.sdot(f, f).sqrt().clamp_min(1e-300)
        vn = lay.sdot(v, v).sqrt()
        mixed = (1 - lay.rows(a)) * v + lay.rows(a * vn / fn) * f
        if self.abc:
            a = a.clamp_min(1e-10)
            mixed = mixed * lay.rows(1.0 / (1.0 - (1.0 - a) ** (n + 1).to(a.dtype)))
            vmax = lay.rows(self.maxstep / dt)
            mixed = torch.maximum(torch.minimum(mixed, vmax), -vmax)
        v = torch.where(lay.rows(live), mixed, v)
        dr = lay.rows(dt) * v
        if not self.abc:
            dr = cap_norm(lay, dr, self.maxstep)
        dr = dr * lay.rows(live)
        st.update(v=v, dt=dt, a=a, n=n, fresh=st["fresh"] & ~live,
                  last=torch.where(lay.rows(live), dr, st["last"]))
        return dr + back


class LBFGS(Optimizer):
    """L-BFGS (Nocedal and Wright, Algorithm 7.4): ``maxstep`` longest row step (Angstrom), ``memory`` stored
    pairs, ``alpha`` the initial inverse-Hessian scale ``1/alpha`` (eV/Angstrom^2) before the first pair."""

    tags = {"s": "hist_row", "y": "hist_row", "rho": "hist_sys", "gamma": "hist_sys",
            "valid": "hist_sys", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    params = ("maxstep", "memory", "alpha")

    def __init__(self, maxstep=0.2, memory=20, alpha=70.0):
        super().__init__(maxstep)
        self.memory = _positive("memory", memory, integer=True, minimum=1)
        self.alpha = _positive("alpha", alpha)
        self.m, self.h0 = self.memory, 1.0 / self.alpha
        self.head = 0

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        return {"s": z((self.m, n_rows, 3)), "y": z((self.m, n_rows, 3)), "rho": z((self.m, n_sys)),
                "gamma": z((self.m, n_sys)),
                "valid": torch.zeros((self.m, n_sys), dtype=torch.bool, device=like.device),
                "prev_x": z((n_rows, 3)), "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def step(self, st, lay, x, f, live):
        g = -f
        s, y = x - st["prev_x"], g - st["prev_g"]
        sy, yy = lay.sdot(s, y), lay.sdot(y, y)
        ok = live & st["has_prev"] & (sy > CURVATURE_EPS)
        k = self.head
        st["s"][k], st["y"][k] = s, y
        st["rho"][k] = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), 0.0)
        st["gamma"][k] = torch.where(ok, sy / yy.clamp_min(1e-300), 0.0)
        st["valid"][k] = ok
        self.head = (k + 1) % self.m
        order = [(self.head - 1 - i) % self.m for i in range(self.m)]  # newest first
        q = g.clone()
        alphas = {}
        for j in order:
            a = torch.where(st["valid"][j], st["rho"][j] * lay.sdot(st["s"][j], q), 0.0)
            alphas[j] = a
            q = q - lay.rows(a) * st["y"][j]
        gamma = torch.full_like(sy, self.h0)
        for j in reversed(order):  # oldest to newest: the newest valid pair wins
            gamma = torch.where(st["valid"][j], st["gamma"][j], gamma)
        r = lay.rows(gamma) * q
        for j in reversed(order):
            b = torch.where(st["valid"][j], st["rho"][j] * lay.sdot(st["y"][j], r), 0.0)
            r = r + lay.rows(alphas[j] - b) * st["s"][j]
        dr = cap_rows(lay, -r, self.maxstep) * lay.rows(live)
        lv = lay.rows(live)
        st["prev_x"] = torch.where(lv, x, st["prev_x"])
        st["prev_g"] = torch.where(lv, g, st["prev_g"])
        st["has_prev"] = st["has_prev"] | live
        return dr


class BFGS(Optimizer):
    """BFGS (Nocedal and Wright, eq. 6.17) with a dense inverse Hessian per system: ``maxstep`` longest row step
    (Angstrom), ``alpha`` the initial inverse-Hessian scale ``1/alpha``."""

    tags = {"h": "dense", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    params = ("maxstep", "alpha")

    def __init__(self, maxstep=0.2, alpha=70.0):
        super().__init__(maxstep)
        self.alpha = _positive("alpha", alpha)
        self.h0 = 1.0 / self.alpha

    def _eye(self, n_sys, max_rows, like):
        d = 3 * max_rows
        return (torch.eye(d, dtype=like.dtype, device=like.device) * self.h0).expand(n_sys, d, d).clone()

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        return {"h": self._eye(n_sys, max_rows, like), "prev_x": z((n_rows, 3)),
                "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def resize_dense(self, st, max_rows):
        h = st["h"]
        d_new, d_old = 3 * max_rows, h.shape[-1]
        if d_new == d_old:
            return
        out = self._eye(h.shape[0], max_rows, h)
        d = min(d_new, d_old)
        out[:, :d, :d] = h[:, :d, :d]
        st["h"] = out

    @staticmethod
    def _dense(lay, v):
        out = v.new_zeros((lay.n_sys, lay.max_rows, 3))
        out[lay.row_sys, lay.row_local] = v
        return out.view(lay.n_sys, -1)

    def step(self, st, lay, x, f, live):
        g = -f
        s = self._dense(lay, x - st["prev_x"])
        y = self._dense(lay, g - st["prev_g"])
        sy = (s * y).sum(-1)
        ok = live & st["has_prev"] & (sy > CURVATURE_EPS)
        rho = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), 0.0)
        h = st["h"]
        hy = torch.einsum("sij,sj->si", h, y)
        yhy = (y * hy).sum(-1)
        upd = (-rho[:, None, None] * (hy[:, :, None] * s[:, None, :] + s[:, :, None] * hy[:, None, :])
               + (rho * rho * yhy + rho)[:, None, None] * s[:, :, None] * s[:, None, :])
        h = h + upd * ok[:, None, None]
        st["h"] = h
        d = torch.einsum("sij,sj->si", h, self._dense(lay, f)).view(lay.n_sys, lay.max_rows, 3)
        dr = d[lay.row_sys, lay.row_local]
        dr = cap_rows(lay, dr, self.maxstep) * lay.rows(live)
        lv = lay.rows(live)
        st["prev_x"] = torch.where(lv, x, st["prev_x"])
        st["prev_g"] = torch.where(lv, g, st["prev_g"])
        st["has_prev"] = st["has_prev"] | live
        return dr


class MDMin(Optimizer):
    """Quick-min (Jonsson, Mills and Jacobsen 1998, section 2.3): unit-mass molecular dynamics in which, before
    every step, the velocity of each system is replaced by its projection on the force, ``v <- (v.f) f / |f|^2``,
    or by zero when ``v.f <= 0`` (the system moves uphill). Then ``v <- v + dt f`` and ``x <- x + dt v``
    (semi-implicit Euler), with the longest row of a step capped at ``maxstep`` Angstrom (the velocity is scaled
    with the step).

    Parameters
    ----------
    dt : float
        Time step, in the units of :class:`FIRE`'s ``dt`` (unit masses; default 0.2).
    maxstep : float
        Longest row displacement per step (Angstrom, default 0.2).
    """

    tags = {"v": "row"}
    params = ("dt", "maxstep")

    def __init__(self, dt=0.2, maxstep=0.2):
        super().__init__(maxstep)
        self.dt = _positive("dt", dt)

    def new_state(self, n_rows, n_sys, max_rows, like):
        return {"v": like.new_zeros((n_rows, 3))}

    def step(self, st, lay, x, f, live):
        v = st["v"]
        vf, ff = lay.sdot(v, f), lay.sdot(f, f)
        proj = lay.rows(torch.where(vf > 0, vf / ff.clamp_min(1e-300), torch.zeros_like(vf))) * f
        v_new = proj + self.dt * f
        dr = cap_rows(lay, self.dt * v_new, self.maxstep)
        lv = lay.rows(live)
        st["v"] = torch.where(lv, dr / self.dt, v)
        return dr * lv


def make_optimizer(name: str, **kwargs) -> Optimizer:
    """Create an optimiser by name (one of :data:`OPTIMIZERS`; internal, e.g. for benchmark tables);
    ``kwargs`` override defaults."""
    name = name.lower()
    if name == "fire":
        return FIRE(**kwargs)
    if name == "fire2":
        return FIRE2(**kwargs)
    if name == "abc_fire":
        return FIRE2(abc=True, **kwargs)
    if name == "lbfgs":
        return LBFGS(**kwargs)
    if name == "bfgs":
        return BFGS(**kwargs)
    if name == "mdmin":
        return MDMin(**kwargs)
    if name in ("lbfgs_ls", "bfgs_ls"):
        from .linesearch import BFGSLineSearch, LBFGSLineSearch

        return (LBFGSLineSearch if name == "lbfgs_ls" else BFGSLineSearch)(**kwargs)
    raise ValueError(f"unknown optimizer {name!r}; choose one of {', '.join(OPTIMIZERS)}")
