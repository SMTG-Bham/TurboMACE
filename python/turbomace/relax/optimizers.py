"""Batched optimisers for :class:`turbomace.relax.Relaxation`.

Every optimiser works on *rows*: one 3-vector per atom and, for a variable cell, three rows per
system for the cell variable (see :mod:`turbomace.relax.cell`). ``row_sys`` maps rows to systems.
All state is float64 and lives on the device; a system that is not ``live`` (converged, failed or
out of steps) takes a zero step and keeps its state. Nothing here synchronises with the host.

References
----------
* FIRE: E. Bitzek, P. Koskinen, F. Gaehler, M. Moseler and P. Gumbsch, Phys. Rev. Lett. 97,
  170201 (2006), in the form of Algorithm 1 of the FIRE 2.0 paper below: the velocity is mixed at
  the start of a downhill step, the time step grows once ``N(P>0) > N_min`` counting the current
  step (Algorithm 1, lines 9-11), then a semi-implicit Euler step (velocity, then position). The
  first step is a plain MD step from rest (Bitzek et al.'s order: MD step, then the power check).
* FIRE 2.0: J. Guenole, W. G. Noehring, A. Vaid, F. Houlle, Z. Xie, A. Prakash and E. Bitzek,
  Comput. Mater. Sci. 175, 109584 (2020), Algorithm 2 with the semi-implicit Euler integrator of
  Algorithm 4 (mixing after the velocity update) and the defaults of its Table 1 (``N_delay`` 20,
  ``f_inc`` 1.1, ``f_dec`` 0.5, ``alpha_start`` 0.25, ``f_alpha`` 0.99, ``dt_max`` 10 ``dt``,
  ``dt_min`` 0.02 ``dt``, ``halfstepback`` and ``initialdelay`` on). On an uphill step the time step
  is cut only if ``dt f_dec >= dt_min`` (lines 23-25), and neither ``dt`` nor ``alpha`` is reset
  during the first ``N_delay`` iterations (line 22). The half step back (line 28) is bounded by the
  step actually taken (the velocity can exceed the step cap). The MD step after it (line 31, Algorithm 4)
  takes ``F(x(t))`` at the corrected positions, so the forces are evaluated there first (also the
  order of operations of the authors' LAMMPS ``min_style fire``): an uphill iteration costs two
  evaluations. The paper's stop after ``N(P<=0)_max`` (2000) consecutive uphill steps is not
  implemented: the driver's ``steps`` bounds a run.
* ABC-FIRE: S. Echeverri Restrepo and P. Andric, Comput. Mater. Sci. 218, 111978 (2023). FIRE 2.0
  with a bias-corrected mixing and a per-component velocity cap; by default without the evaluation after
  the half step back (as LAMMPS's ABC-FIRE; with it, ABC-FIRE usually took more evaluations).
* L-BFGS: J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer 2006,
  Algorithm 7.4 (two-loop recursion) with the scaling of eq. 7.20.
* BFGS: same book, inverse-Hessian update eq. 6.17; a pair with ``s.y <= eps`` is skipped, which
  keeps the inverse Hessian positive definite.
* MDMin: the quick-min minimiser, molecular dynamics whose velocity is projected on the force and zeroed when it
  points uphill: H. Jonsson, G. Mills and K. W. Jacobsen, "Nudged elastic band method for finding minimum energy
  paths of transitions", in *Classical and Quantum Dynamics in Condensed Phase Simulations*, World Scientific
  1998, p. 385 (section 2.3).
* L-BFGS and BFGS with a strong-Wolfe line search: :mod:`turbomace.relax.linesearch`.
* CellAwareBFGS: BFGS whose initial Hessian has an isotropic linear-elastic block for the cell rows
  (see :class:`CellAwareBFGS`); the idea and parameters (bulk modulus, Poisson ratio) follow the
  public documentation of ASE's ``CellAwareBFGS``, the elasticity is textbook (Landau and Lifshitz,
  *Theory of Elasticity*, 3rd ed., Secs. 4-5).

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
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from .._graphed import ROW_STEPS, SYS_STEPS, bucket, graphed, pad0, padding_on
from .._segsum import Segments
from .._validation import number
from . import _host

# names of make_optimizer (internal)
OPTIMIZERS = ("fire", "fire2", "abc_fire", "lbfgs", "bfgs", "mdmin", "lbfgs_ls", "bfgs_ls", "cellaware_bfgs")
CURVATURE_EPS = 1e-12
_REGISTRY: dict = {}


def _positive(name, value, integer=False, minimum=None):
    """``value`` as a float (int with ``integer``), or ``ValueError`` unless it is finite and positive (at least
    ``minimum`` when given; booleans are rejected)."""
    return number(name, value, positive=minimum is None, integer=integer, minimum=minimum,
                  bool_error="a finite number", error="a finite number")


def _fraction(name, value, closed_top=True):
    v = _positive(name, value)
    if not (v < 1 or (closed_top and v == 1)):
        raise ValueError(f"{name} must be in (0, 1{']' if closed_top else ')'}, got {value!r}")
    return v


@dataclass
class Layout:
    """Row bookkeeping shared by the optimisers (rebuilt by the driver on every refill).

    ``cell_sys``, ``cell_dense`` and ``cell_scale`` describe the cell variable for optimisers with a physical
    prior on it (:class:`CellAwareBFGS`); all are ``None`` at a fixed cell. ``cell_sys`` ``[Sc]`` lists the systems
    with a cell variable ``X`` and ``cell_dense`` ``[Sc, 9]`` the positions of ``vec(X)`` in each one's padded
    per-system vector of length ``3 * max_rows`` (the 3 rows of ``X``, in order, after the atom rows). Both are
    built from host data when the layout is built, so an optimiser can use them without a host sync.
    ``cell_scale`` (per system, Angstrom^3) is the filter's :meth:`~turbomace.relax.CellFilter.stiffness_scale`:
    the Hessian of the enthalpy in ``X`` at the start is ``cell_scale * C`` for a small-strain stiffness tensor
    ``C`` (eV/Angstrom^3).
    """

    _distributed = False  # a distributed layout communicates to finish its per-system reductions
    row_sys: torch.Tensor   # [R] int64
    n_sys: int
    row_local: torch.Tensor  # [R] int64 index of the row within its system
    max_rows: int            # largest number of rows of one system
    cell_sys: torch.Tensor = None    # [Sc] int64, or None (fixed cell)
    cell_dense: torch.Tensor = None  # [Sc, 9] int64, or None
    cell_scale: torch.Tensor = None  # [S] float64 Angstrom^3, or None
    step_scale: torch.Tensor = None  # [R, 1] dimensionless row weights for step limits only
    _seg: Segments = field(default=None, init=False, repr=False, compare=False)  # plan of ssum (lazy)
    _padded: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # padded plans

    @staticmethod
    def cell_index(atom_counts, device):
        """``(cell_sys, cell_dense)`` for systems with ``atom_counts`` atom rows each followed by 3 cell rows
        (host data in, no sync)."""
        counts = torch.as_tensor(np.asarray(atom_counts, dtype=np.int64).reshape(-1))
        dense = 3 * counts[:, None] + torch.arange(9)
        return torch.arange(len(counts)).to(device), dense.to(device)

    def _measure(self, step):
        """Apply a strain limit in maxstep units without changing the optimisation coordinates."""
        return step if self.step_scale is None else step * self.step_scale

    def ssum(self, rowvals: torch.Tensor) -> torch.Tensor:
        """Per-system sum of a per-row value ``[R]`` (deterministic on CUDA: :mod:`turbomace._segsum`)."""
        return self.segments.sum(rowvals)

    def scols(self, colvals: torch.Tensor) -> torch.Tensor:
        """Per-system sums ``[k, S]`` of ``k`` per-row values ``[k, R]`` (deterministic on CUDA, as :meth:`ssum`)."""
        return self._reduce_columns(self.segments.sum_columns(colvals))

    def _reduce_columns(self, local: torch.Tensor) -> torch.Tensor:
        """Finish a table of local sums ``[..., S]``. Only a distributed layout needs to communicate."""
        return local

    @property
    def segments(self) -> Segments:
        """The :class:`~turbomace._segsum.Segments` plan of ``row_sys`` (built on first use, no host sync)."""
        seg = self._seg
        if seg is None or seg.index is not self.row_sys or seg.n != self.n_sys:
            seg = self._seg = Segments(self.row_sys, self.n_sys)
        return seg

    def plan_sorted(self) -> "Layout":
        """Promise that ``row_sys`` is non-decreasing (the sum plan needs no sort); returns ``self``."""
        self._seg = Segments(self.row_sys, self.n_sys, sorted=True)
        return self

    def plan_from_host(self, host_row_sys) -> "Layout":
        """Set the sum plan from a host copy of ``row_sys`` (no device sort; the driver builds rows on the host)."""
        self._seg = Segments.from_host(self.row_sys, host_row_sys, self.n_sys)
        return self

    def padded_plan(self, R: int, Rb: int, Sb: int) -> tuple:
        """The plan tensors (:func:`_plan_args`) of ``row_sys`` padded to ``Rb`` rows, the padding rows forming system
        ``Sb - 1`` and systems ``n_sys .. Sb - 2`` empty (as :func:`_padded_call` pads); cached per shape."""
        key = (R, Rb, Sb)
        if key not in self._padded:
            seg = self.segments
            if not seg.deterministic:
                self._padded[key] = ()
            else:
                o = seg.offsets
                off = torch.cat([o, o.new_full((Sb - 1 - self.n_sys,), R), o.new_full((1,), Rb)])
                if seg.perm is None:
                    self._padded[key] = (off,)
                else:
                    pad = torch.arange(R, Rb, dtype=seg.perm.dtype, device=seg.perm.device)
                    self._padded[key] = (off, torch.cat([seg.perm, pad]))
        return self._padded[key]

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
    model: object = None     # the model being relaxed: a CPU model's ``num_threads`` also runs the preconditioner's searches


def cap_norm(lay: Layout, dr: torch.Tensor, maxstep: float) -> torch.Tensor:
    """Scale each system's step so its total norm is at most ``maxstep``."""
    measured = lay._measure(dr)
    norm = lay.sdot(measured, measured).sqrt()
    return dr * lay.rows(torch.clamp(maxstep / norm.clamp_min(1e-300), max=1.0))


def cap_rows(lay: Layout, dr: torch.Tensor, maxstep: float) -> torch.Tensor:
    """Scale each system's step so its longest row is at most ``maxstep``."""
    longest = lay.smax(torch.linalg.vector_norm(lay._measure(dr), dim=-1))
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
    uses_cell_scale = False  # True: reads Layout.cell_scale (the driver builds it only then)
    uses_context: bool = False
    mps_state = False  # runs on the float32 state of a Metal model on mps (others keep the float64 host state)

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


def _fire_moments(lay, f, v):
    """Pack raw and measured moments in one sum. Only rank zero may have a strain scale."""
    def products(a, b):
        # Match the local order of sdot without communicating or holding three row products at once.
        return tuple(lay.segments.sum((x * y).sum(-1)) for x, y in ((a, b), (a, a), (b, b)))

    raw = products(f, v)
    measured = raw if lay.step_scale is None else products(lay._measure(f), lay._measure(v))
    table = lay._reduce_columns(torch.stack(raw + measured))
    power, ff, vv = table[:3]
    # A different reduction tree could flip an almost-zero power. Replay the scalar path on all
    # ranks when the sign is sensitive or a product is nonfinite, before changing any state.
    near = (ff > 0) & (vv > 0) & (power.abs() <= 32 * torch.finfo(f.dtype).eps * ff.sqrt() * vv.sqrt())
    if bool((near | ~torch.isfinite(table).all(0)).any()):
        return None
    return table


def _fire_cap(lay, dr, maxstep, measured, dt, x, y):
    """Measure dt * (x v + y f) with the moments of the scaled rows. Clip only the displacement."""
    power, ff, vv = measured
    cross = 2 * x * y * power
    # A negative measured cross term can only shorten the step. Drop it to get an upper
    # bound without cancellation. If even that bound is below the cap, return the full step.
    norm = dt * (x.square() * vv + cross.clamp_min(0.0) + y.square() * ff).sqrt()
    fp = torch.finfo(norm.dtype)
    suspect = ((cross < 0) & (norm > maxstep)) | ~torch.isfinite(norm) | (norm < fp.tiny ** 0.5)
    if bool((suspect | ((norm - maxstep).abs() <= 32 * fp.eps * maxstep)).any()):
        return cap_norm(lay, dr, maxstep)
    return dr * lay.rows(torch.clamp(maxstep / norm.clamp_min(1e-300), max=1.0))


class FIRE(Optimizer):
    """FIRE (Bitzek et al. 2006; Algorithm 1 of Guenole et al. 2020): ``dt`` initial time step, ``maxstep`` largest
    step norm per system (Angstrom), ``dtmax`` largest time step, ``n_min`` (``N_min``) downhill steps, this one
    included, after which the time step grows, ``finc``/``fdec`` time-step growth/shrink factors, ``astart``
    initial mixing, ``fa`` mixing decay. Time in units of Angstrom (eV/Angstrom)^-1/2 amu^1/2 with unit masses, as
    ASE's optimisers."""

    mps_state = True
    _packed = False  # selected once by the domain driver on its own copy of this optimiser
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
        if type(lay) is Layout and not self._packed and _host.on_host(f, v):
            return _host.fire_step(self, st, lay, f, live)
        moments = _fire_moments(lay, f, v) if self._packed else None
        if moments is None:
            p, ff, vv = lay.sdot(f, v), lay.sdot(f, f), lay.sdot(v, v)
        else:
            p, ff, vv = moments[:3]
        up = live & ~st["fresh"] & (p > 0)
        down = live & ~st["fresh"] & ~(p > 0)
        fn, vn = ff.sqrt().clamp_min(1e-300), vv.sqrt()
        a = st["a"]  # mixing uses the old value, the kick uses the new time step
        mix = a * vn / fn
        mixed = (1 - lay.rows(a)) * v + lay.rows(mix) * f
        v = torch.where(lay.rows(up), mixed, v)
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        # Algorithm 1, lines 9-11: N(P>0) includes this step. PreconFIRE deliberately keeps ASE's timing (it grows
        # one step later); the difference is pinned by test_precon_fire_grows_dt_one_step_after_fire.
        grow = up & (st["n"] + 1 > self.n_min)
        st["dt"] = torch.where(grow, torch.clamp(st["dt"] * self.finc, max=self.dtmax), st["dt"])
        st["a"] = torch.where(grow, st["a"] * self.fa, st["a"])
        st["n"] = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        st["a"] = torch.where(down, torch.full_like(st["a"], self.astart), st["a"])
        st["dt"] = torch.where(down, st["dt"] * self.fdec, st["dt"])
        v = torch.where(lay.rows(live), v + lay.rows(st["dt"]) * f, v)
        st["v"] = v
        st["fresh"] = st["fresh"] & ~live
        dt = st["dt"]
        dr = lay.rows(dt) * v
        if moments is None:
            dr = cap_norm(lay, dr, self.maxstep)
        else:
            xv = torch.where(up, 1 - a, (~down).to(a))
            yf = torch.where(up, mix, 0.0) + dt * live
            dr = _fire_cap(lay, dr, self.maxstep, moments[3:], dt, xv, yf)
        return dr * lay.rows(live)


class FIRE2(Optimizer):
    """FIRE 2.0 (Guenole et al. 2020, Algorithm 2 with Algorithm 4), or ABC-FIRE (Echeverri Restrepo and Andric
    2023) with ``abc=True``: the parameters of :class:`FIRE` (``n_min`` is the paper's ``N_delay``) plus ``dtmin``,
    the smallest time step (an uphill step cuts ``dt`` only if ``dt * fdec >= dtmin``), and ``initial_delay``
    (the paper's ``initialdelay``: no cut of ``dt`` or reset of the mixing in the first ``n_min`` iterations).
    As in the paper, the first iteration starts from ``v = 0``, so ``P = 0`` and it takes the ``P <= 0`` branch:
    with ``initial_delay=False`` it already cuts ``dt`` (if ``dt * fdec >= dtmin``).
    The defaults are the paper's Table 1 with ``dt`` 0.1: ``dtmax = 10 dt``, ``dtmin = 0.02 dt``.

    ``reevaluate`` (default ``True`` for FIRE 2.0, ``False`` for ABC-FIRE): after the half step back of an uphill
    iteration, evaluate the forces at the corrected positions and take the MD step from rest with them (the
    step returns only the step back; the next call, with the new forces, takes the MD step and starts no new
    iteration). ``RelaxResult.steps`` counts evaluations, so an uphill iteration counts two; the first
    iteration (``v = 0``) has nothing to step back and costs one. ``False`` takes the MD step with the forces of
    the point before the step back, in the same displacement (one evaluation per iteration, bit for bit the earlier
    behaviour). The step back costs 2-12% more evaluations on bulk, vacancy and slab relaxations and saves 4-20% on
    molecules, whose stiff bonds otherwise turn uphill again after a step back; every structure converges to the same
    minimum either way."""

    mps_state = True
    tags = {"v": "row", "dt": "sys", "a": "sys", "n": "sys", "fresh": "sys", "last": "row", "i": "sys", "pend": "sys"}
    params = ("dt", "maxstep", "dtmax", "dtmin", "n_min", "finc", "fdec", "astart", "fa", "abc", "initial_delay",
              "reevaluate")

    def __init__(self, dt=0.1, maxstep=0.2, dtmax=1.0, dtmin=2e-3, n_min=20, finc=1.1, fdec=0.5,
                 astart=0.25, fa=0.99, abc=False, initial_delay=True, reevaluate=None):
        super().__init__(maxstep)
        self.dt, self.dtmax, self.dtmin = _positive("dt", dt), _positive("dtmax", dtmax), _positive("dtmin", dtmin)
        self.n_min = _positive("n_min", n_min, integer=True, minimum=0)
        self.finc = _positive("finc", finc, minimum=1.0)
        self.fdec, self.astart, self.fa = _fraction("fdec", fdec), _fraction("astart", astart), _fraction("fa", fa)
        if not isinstance(abc, bool):
            raise ValueError(f"abc must be True or False, got {abc!r}")
        self.abc = abc
        if not isinstance(initial_delay, bool):
            raise ValueError(f"initial_delay must be True or False, got {initial_delay!r}")
        self.initial_delay = initial_delay
        if reevaluate is None:
            reevaluate = not abc
        if not isinstance(reevaluate, bool):
            raise ValueError(f"reevaluate must be True, False or None, got {reevaluate!r}")
        self.reevaluate = reevaluate
        self.dt0 = self.dt

    def new_state(self, n_rows, n_sys, max_rows, like):
        return {"v": like.new_zeros((n_rows, 3)), "last": like.new_zeros((n_rows, 3)),
                "dt": like.new_full((n_sys,), self.dt0), "a": like.new_full((n_sys,), self.astart),
                "n": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "i": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "fresh": torch.ones(n_sys, dtype=torch.bool, device=like.device),
                "pend": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def step(self, st, lay, x, f, live):
        v = st["v"]
        # pend: stepped back on the previous call, so f is the force at the corrected point and this call only takes
        # the MD step of that iteration (v is 0 there); the others start an iteration with the power check
        act = live & ~st["pend"]
        p = lay.sdot(f, v)
        up = act & ~st["fresh"] & (p > 0)
        down = act & ~(p > 0)  # the first iteration too: v = 0, P = 0 (Algorithm 2, lines 2 and 16)
        n = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        it = st["i"] + act.to(torch.int64)  # the paper's iteration i (1-based; the first one is the fresh step)
        grow = up & (n > self.n_min)                                     # Algorithm 2, lines 12-15
        shrink = down & ~(it < self.n_min) if self.initial_delay else down  # line 22
        dt_old = st["dt"]
        dt = torch.where(grow, torch.clamp(dt_old * self.finc, max=self.dtmax), dt_old)
        dt = torch.where(shrink & (dt_old * self.fdec >= self.dtmin), dt_old * self.fdec, dt)  # lines 23-25
        a = torch.where(grow, st["a"] * self.fa, st["a"])
        a = torch.where(shrink, torch.full_like(a, self.astart), a)    # line 26
        # half step back on an uphill step, bounded by the step that was actually taken (line 28)
        back = -0.5 * lay.rows(dt / dt_old) * st["last"]
        back = torch.where(lay.rows(down), back, torch.zeros_like(back))
        # reevaluate: an uphill iteration (not the first, which has nothing to step back) stops at the step back,
        # to be evaluated there; the others take the MD step now
        stay = down & ~st["fresh"] if self.reevaluate else torch.zeros_like(live)
        move = live & ~stay
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        v = torch.where(lay.rows(move), v + lay.rows(dt) * f, v)  # semi-implicit Euler
        fn = lay.sdot(f, f).sqrt().clamp_min(1e-300)
        vn = lay.sdot(v, v).sqrt()
        mixed = (1 - lay.rows(a)) * v + lay.rows(a * vn / fn) * f
        if self.abc:
            a = a.clamp_min(1e-10)
            mixed = mixed * lay.rows(1.0 / (1.0 - (1.0 - a) ** (n + 1).to(a.dtype)))
            vmax = lay.rows(self.maxstep / dt)
            if lay.step_scale is not None:
                vmax = vmax / lay.step_scale
            mixed = torch.maximum(torch.minimum(mixed, vmax), -vmax)
        v = torch.where(lay.rows(move), mixed, v)
        dr = lay.rows(dt) * v
        if not self.abc:
            dr = cap_norm(lay, dr, self.maxstep)
        dr = dr * lay.rows(move)
        st.update(v=v, dt=dt, a=a, n=n, i=it, fresh=st["fresh"] & ~live, pend=stay,
                  last=torch.where(lay.rows(move), dr, st["last"]))
        return dr + back


class LBFGS(Optimizer):
    """L-BFGS (Nocedal and Wright, Algorithm 7.4): ``maxstep`` longest row step (Angstrom), ``memory`` stored
    pairs, ``alpha`` the initial inverse-Hessian scale ``1/alpha`` (eV/Angstrom^2) before the first pair.

    On a CUDA device the step is computed in the compact form of the same inverse Hessian (:func:`_lbfgs_compact`),
    whose number of kernels does not grow with ``memory``; elsewhere by the two-loop recursion."""

    mps_state = True
    tags = {"s": "hist_row", "y": "hist_row", "rho": "hist_sys", "gamma": "hist_sys",
            "valid": "hist_sys", "head": "sys", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    # the compact form's: sy = s.y of every pair, rinv and yy [m, S, m] the small matrices of every system
    compact_tags = {"s": "hist_row", "y": "hist_row", "sy": "hist_sys", "gamma": "hist_sys", "valid": "hist_sys",
                    "rinv": "hist_sys", "yy": "hist_sys", "head": "sys", "prev_x": "row", "prev_g": "row",
                    "has_prev": "sys"}
    params = ("maxstep", "memory", "alpha")

    def __init__(self, maxstep=0.2, memory=20, alpha=70.0):
        super().__init__(maxstep)
        self.memory = _positive("memory", memory, integer=True, minimum=1)
        self.alpha = _positive("alpha", alpha)
        self.m, self.h0 = self.memory, 1.0 / self.alpha

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        if _lbfgs_use_compact(like):
            self.tags = self.compact_tags  # (of this run's copy of the optimiser)
            small = {"sy": z((self.m, n_sys)), "rinv": z((self.m, n_sys, self.m)), "yy": z((self.m, n_sys, self.m))}
        else:
            self.tags = type(self).tags
            small = {"rho": z((self.m, n_sys))}
        return {"s": z((self.m, n_rows, 3)), "y": z((self.m, n_rows, 3)), **small, "gamma": z((self.m, n_sys)),
                "valid": torch.zeros((self.m, n_sys), dtype=torch.bool, device=like.device),
                "head": torch.zeros(n_sys, dtype=torch.int64, device=like.device),
                "prev_x": z((n_rows, 3)), "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def step(self, st, lay, x, f, live):
        # the history is a ring per system (slot head - 1 newest); every step writes its pair into the oldest slot,
        # so the step is the same computation every time and can replay as a CUDA graph (W4). Large batches
        # (_lbfgs_lean) write the ring in place and run directly: no graph copies of the history
        if "rinv" not in st and type(lay) is Layout and _host.on_host(x, f):
            return _host.lbfgs_step(self, st, lay, x, f, live, CURVATURE_EPS)
        tags = self.compact_tags if "rinv" in st else type(self).tags
        core = _lbfgs_compact if "rinv" in st else _lbfgs_ring
        state, p = tuple(st[k] for k in tags), (self.h0, self.maxstep)
        if _lbfgs_lean(x.shape[0]):
            out = core(lay, state, x, f, live, p, True)
        else:
            out = _layout_call(core, lay, tuple(tags.values()), state, x, f, live, p, False)
        st.update(zip(tags, out[:-1]))
        return out[-1]

    def work_vectors(self, rows):
        """Row vectors of device memory the state and a step take (:func:`turbomace._driver_graph.
        optimizer_work_bytes`), or ``None`` for the generic estimate: the lean step keeps the 2 m history
        vectors, prev_x and prev_g, and up to 16 vectors of temporaries and step inputs at its peak."""
        return 2 * self.m + 2 + _LBFGS_LEAN_TEMPS if _lbfgs_lean(rows) else None


# L-BFGS steps on this many rows or more write the history ring in place and run without a CUDA graph. The graph's static
# copies of the history, its outputs and their clones are ~130 row vectors per step beside the 2 m of history. With
# MACE-MPA-0 on a B200 that is 9,119 instead of 11,189 MiB for 135,000 atoms and 23,533 instead of 29,009 for 486,680, and
# the step's ~400 launches add 0.2 to its 52 ms and 1 to its 186 ms. With 40,000 atoms they take 0.4 of 16 ms for 464 MiB.
# TM_LBFGS_LEAN=0: never (the graphed path at every size), =1: at every size (tests).
_LBFGS_LEAN_ROWS = 100_000
_LBFGS_LEAN_TEMPS = 16  # peak of 58.5 row vectors at 2.16M rows, with the 42 of state


def _lbfgs_lean(rows):
    v = os.environ.get("TM_LBFGS_LEAN", "").strip()
    if v in ("0", "1"):
        return v == "1"
    return rows >= _LBFGS_LEAN_ROWS


def _lbfgs_use_compact(like):
    """Whether :class:`LBFGS` keeps the compact form's state for rows like ``like``: float64 on a CUDA device
    (``TM_LBFGS_COMPACT=0``: never, ``=1``: on every device)."""
    v = os.environ.get("TM_LBFGS_COMPACT", "").strip()
    return v == "1" or (v != "0" and like.is_cuda and like.dtype == torch.float64)


def _layout_call(core, lay, tags, *args):
    """``core(lay, *args)``; on a plain single-device :class:`Layout`, replayed as a CUDA graph per signature
    (:mod:`turbomace._graphed`; the same kernels, so the same bits). ``tags``: the kind of each tensor of the state,
    the first of ``args``. Distributed layouts reduce over the ranks and run directly."""
    if type(lay) is Layout:
        if padding_on(lay.row_sys):
            return _padded_call(core, lay, tags, *args)
        scale = () if lay.step_scale is None else (lay.step_scale,)
        return _graphed_core(core, lay.row_sys, lay.n_sys, _plan_args(lay.segments), scale, *args)
    return core(lay, *args)


def _plan_args(seg):
    """A plan's tensors for the graphed core (graph inputs, so no sort is replayed): ``()`` when the sums are not
    deterministic (``TM_DET_SUM=0``), else ``(offsets,)`` or ``(offsets, perm)``."""
    if not seg.deterministic:
        return ()
    return (seg.offsets,) if seg.perm is None else (seg.offsets, seg.perm)


def _padded_call(core, lay, tags, state, x, f, live, *rest):
    """``core`` on rows and systems padded to bucket sizes, so a refill that changes the batch's shape mostly reuses a
    captured graph instead of capturing a new one (W4). The padding rows (zeros) form one extra, never-live system,
    so every real system sees the same values and sums as unpadded; the outputs (the state, then the step) are cut
    back."""
    inputs, call = _padding(lay)
    st = inputs(tags, state)
    out = call(core, st, *inputs(("row", "row", "sys"), (x, f, live)), *rest)
    return _unpadded(lay, (*tags, "row"), out)


def _padding(lay):
    """How :func:`_padded_call` pads the batch of ``lay``: ``inputs(tags, tensors)`` pads tensors of these kinds and
    ``call(core, *args)`` replays ``core`` on the padded layout."""
    R, S = lay.row_sys.shape[0], lay.n_sys
    Rb, Sb = bucket(R, ROW_STEPS), bucket(S + 1, SYS_STEPS)

    def inputs(tags, tensors):
        return tuple(pad0(t, Rb if tag.endswith("row") else Sb, dim=1 if tag.startswith("hist") else 0)
                     for tag, t in zip(tags, tensors))

    def call(core, *args):
        row_sys = torch.cat([lay.row_sys, lay.row_sys.new_full((Rb - R,), Sb - 1)])
        scale = () if lay.step_scale is None else (pad0(lay.step_scale, Rb),)
        return _graphed_core(core, row_sys, Sb, lay.padded_plan(R, Rb, Sb), scale, *args)

    return inputs, call


def _unpadded(lay, tags, out):
    """The tensors ``out`` of kinds ``tags`` without the padding of :func:`_padding`."""
    R, S = lay.row_sys.shape[0], lay.n_sys
    return tuple(t.narrow(1 if tag.startswith("hist") else 0, 0, R if tag.endswith("row") else S)
                 for tag, t in zip(tags, out))


def _flat(args):
    for a in args:
        if isinstance(a, tuple):
            yield from _flat(a)
        else:
            yield a


@graphed
def _graphed_flat(core, row_sys, n_sys, shape, *flat):
    it = iter(flat)
    plan, scale, *args = [tuple(next(it) for _ in range(n)) if n >= 0 else next(it) for n in shape]
    lay = Layout(row_sys, n_sys, row_sys, 0, step_scale=scale[0] if scale else None)
    if plan:  # the caller's sum plan (see _plan_args)
        lay._seg = Segments(row_sys, n_sys, offsets=plan[0], perm=plan[1] if len(plan) > 1 else None)
    return core(lay, *args)


def _graphed_core(core, row_sys, n_sys, *args):
    shape = tuple(len(a) if isinstance(a, tuple) else -1 for a in args)
    return _graphed_flat(core, row_sys, n_sys, shape, *_flat(args))


def _lbfgs_ring(lay, state, x, f, live, p, inplace):
    """One L-BFGS step on per-system history rings: the new state and the step. The step's pair goes into each
    system's oldest slot (``head``) and the two-loop recursion (:func:`_two_loop`) reads the slots newest first, the
    same sums in the same order as a shifted history, so the same bits. ``inplace``: the ring is
    written in place (the write is the same on a retry of the same step, so a retry after running out of memory
    stays correct); otherwise the state is copied first and the function is pure (graph replay)."""
    hs, hy, hrho, hgamma, hvalid, head, prev_x, prev_g, has_prev = state
    h0, maxstep = p
    m = hs.shape[0]
    g = -f
    s, y = x - prev_x, g - prev_g
    sy, yy = lay.sdot(s, y), lay.sdot(y, y)
    ok = live & has_prev & (sy > CURVATURE_EPS)
    rho = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), 0.0)
    gam = torch.where(ok, sy / yy.clamp_min(1e-300), 0.0)
    if not inplace:
        hs, hy, hrho, hgamma, hvalid = (t.clone() for t in (hs, hy, hrho, hgamma, hvalid))
    rows = torch.arange(x.shape[0], device=x.device)
    sysi = torch.arange(head.shape[0], device=x.device)
    kr = head[lay.row_sys]
    hs[kr, rows] = s
    hy[kr, rows] = y
    del s, y, kr
    hrho[head, sysi] = rho
    hgamma[head, sysi] = gam
    hvalid[head, sysi] = ok
    head = (head + 1) % m
    gamma = torch.full_like(sy, h0)
    for i in reversed(range(m)):  # oldest to newest: the newest valid pair wins
        j = (head - 1 - i) % m
        gamma = torch.where(hvalid[j, sysi], hgamma[j, sysi], gamma)
    r = _two_loop(lay, hs, hy, hrho, hvalid, head, g, lambda q: lay.rows(gamma) * q, lean=inplace)
    dr = cap_rows(lay, -r, maxstep) * lay.rows(live)
    del r
    lv = lay.rows(live)
    prev_x = torch.where(lv, x, prev_x)
    prev_g = torch.where(lv, g, prev_g)
    has_prev = has_prev | live
    return hs, hy, hrho, hgamma, hvalid, head, prev_x, prev_g, has_prev, dr


def _lbfgs_compact(lay, state, x, f, live, p, inplace):
    """One L-BFGS step with the compact form of the inverse Hessian (Byrd, Nocedal and Schnabel, Math. Program. 63, 129
    (1994), eq. 3.1): the new state and the step, as :func:`_lbfgs_ring` up to rounding.

    With the pairs as columns of ``S`` and ``Y``, ``R`` the upper triangle (in time order) of ``S^T Y``, ``D`` its
    diagonal and ``H0 = gamma I``::

        H g = gamma g - gamma Y a + S b,   a = R^-1 S^T g,   b = R^-T (D a + gamma (Y^T Y a - Y^T g)).

    All products with the history are taken at once, and ``R^-1`` (``rinv``) and ``Y^T Y`` (``yy``) are kept per system
    in ring order: dropping the oldest pair deletes its row and column, which is exact for the inverse of a triangular
    matrix, and a new pair ``k`` adds the column ``-R^-1 (S^T y_k) / d_k`` and the diagonal entry ``1 / d_k``. Rows and
    columns of invalid pairs are zero, which skips them as the recursion does. ``inplace``: as in :func:`_lbfgs_ring`,
    the row history only, and slot by slot, for the memory."""
    hs, hy, hd, hgamma, hvalid, rinv, yy, head, prev_x, prev_g, has_prev = state
    h0, maxstep = p
    m, S = hvalid.shape
    g = -f
    s, y = x - prev_x, g - prev_g
    if not inplace:
        hs, hy = hs.clone(), hy.clone()
    rows = torch.arange(x.shape[0], device=x.device)
    kr = head[lay.row_sys]
    hs[kr, rows] = s
    hy[kr, rows] = y
    del s, kr, rows
    # [4, m, S]: s.y, y.y, s.g and y.g. The memory policy depends on the local row count, so some ranks
    # stream while others batch. Finish the same table on every rank before the one collective.
    local = lay.segments.sum_columns
    if inplace:
        dots = torch.stack([local(torch.stack([(h[j] * v).sum(-1) for v in (y, g) for h in (hs, hy)]))
                            for j in range(m)], 1)
    else:
        dots = local(torch.cat([(h * v).sum(-1) for v in (y, g) for h in (hs, hy)])).reshape(4, m, S)
    del y
    dots = lay._reduce_columns(dots)
    slot = torch.arange(m, device=x.device)[:, None]
    new = slot == head  # [m, S]
    d, y2 = (dots[:2] * new).sum(1)
    ok = live & has_prev & (d > CURVATURE_EPS)
    di = torch.where(ok, 1.0 / torch.where(ok, d, torch.ones_like(d)), 0.0)
    keep = hvalid & ~new
    hvalid = keep | (new & ok)
    hd = torch.where(new, torch.where(ok, d, 0.0), hd)
    hgamma = torch.where(new, torch.where(ok, d / y2.clamp_min(1e-300), 0.0), hgamma)
    head = (head + 1) % m
    # the newest valid pair's gamma
    age = torch.where(hvalid, m - (head - 1 - slot) % m, 0)
    newest = age.argmax(0, keepdim=True)
    gamma = torch.where(hvalid.any(0), hgamma.gather(0, newest)[0], h0)
    # small matrices as [S, m, m]; products as sums over a row, whose bits do not depend on the batch (bmm's do)
    mv = lambda mat, v: (mat * v[:, None, :]).sum(-1)  # noqa: E731
    kp, e = keep.t().to(g.dtype), new.t().to(g.dtype)
    both = kp[:, :, None] * kp[:, None, :]
    sy_, yy_, sg, yg = dots.permute(0, 2, 1)  # [S, m] each
    ri = rinv.permute(1, 0, 2) * both
    col = e * di[:, None] - mv(ri, sy_ * kp) * di[:, None]
    ri = ri + col[:, :, None] * e[:, None, :]
    on = torch.where(ok, 1.0, 0.0).to(g.dtype)[:, None]
    c = (yy_ * kp + 0.5 * y2[:, None] * e) * on
    ym = yy.permute(1, 0, 2) * both + c[:, :, None] * e[:, None, :] + e[:, :, None] * c[:, None, :]
    vd = hvalid.t().to(g.dtype)
    a = mv(ri, sg * vd)
    gm = gamma[:, None]
    b = mv(ri.transpose(1, 2), hd.t() * a + gm * (mv(ym, a) - yg * vd))
    ca, cb = (-gm * a).t()[:, lay.row_sys], b.t()[:, lay.row_sys]  # [m, R]
    r = lay.rows(gamma) * g
    if inplace:
        for j in range(m):
            r.addcmul_(hy[j], ca[j, :, None]).addcmul_(hs[j], cb[j, :, None])
    else:
        r = r + (hy * ca[:, :, None] + hs * cb[:, :, None]).sum(0)
    del ca, cb
    dr = cap_rows(lay, -r, maxstep) * lay.rows(live)
    del r
    lv = lay.rows(live)
    prev_x = torch.where(lv, x, prev_x)
    prev_g = torch.where(lv, g, prev_g)
    return (hs, hy, hd, hgamma, hvalid, ri.permute(1, 0, 2).contiguous(), ym.permute(1, 0, 2).contiguous(), head, prev_x,
            prev_g, has_prev | live, dr)


def _two_loop(lay, s, y, rho, valid, head, g, h0, lean=False, replay=False):
    """``H g`` by the L-BFGS two-loop recursion (Nocedal and Wright, Algorithm 7.4) over per-system ring buffers:
    ``s``, ``y`` ``[m, R, 3]`` and ``rho``, ``valid`` ``[m, S]`` hold the pairs of every system, its newest in slot
    ``head - 1`` (mod ``m``); invalid slots are skipped. ``h0(q)`` applies the initial inverse Hessian.

    ``lean``: the second loop gathers each slot's rows again instead of keeping the first loop's gathers (2 m row
    vectors of temporaries fewer; the same values, so the same bits). ``replay``: replay each of the two loops as a CUDA
    graph where that can pay off (the same bits, :func:`_replays_loops`); ``h0`` runs between them, so it may read the
    device or work on the host.

    Used by :class:`LBFGS`, :class:`~turbomace.relax.LBFGSLineSearch` and :class:`~turbomace.relax.PreconLBFGS`;
    GPMin keeps its own recursion."""
    if replay and _replays_loops(lay):
        inputs, call = _padding(lay)
        history = inputs(("hist_row", "hist_row", "hist_sys", "hist_sys", "sys"), (s, y, rho, valid, head))
        q, a = call(_first_loop, *history, *inputs(("row",), (g,)))
        r = h0(q[:g.shape[0]])
        return call(_second_loop, *history, a, *inputs(("row",), (r,)))[0][:g.shape[0]]
    q, a, kept = _first_loop(lay, s, y, rho, valid, head, g, keep=not lean)
    r = h0(q)
    del q
    return _second_loop(lay, s, y, rho, valid, head, a, r, kept)[0]


_REPLAY_LOOP_ROWS = 1 << 15  # each graph keeps its own copy of the history; a model call takes far longer beyond this


def _replays_loops(lay):
    return (type(lay) is Layout and padding_on(lay.row_sys) and lay.row_sys.shape[0] <= _REPLAY_LOOP_ROWS
            and not torch.cuda.is_current_stream_capturing())


def _first_loop(lay, s, y, rho, valid, head, g, keep=None):
    """The recursion's first loop, newest pair first: ``q`` and each pair's factor ``[m, S]`` in that order (with
    ``keep``, also what the second loop needs of every slot: a list, or ``None`` for ``keep=False``)."""
    m = s.shape[0]
    rows = torch.arange(g.shape[0], device=g.device)
    sysi = torch.arange(head.shape[0], device=g.device)
    q = g.clone()
    factors, kept = [], [] if keep else None
    for i in range(m):
        j = (head - 1 - i) % m
        jr = j[lay.row_sys]
        sj, yj = s[jr, rows], y[jr, rows]
        vj, rj = valid[j, sysi], rho[j, sysi]
        aj = torch.where(vj, rj * lay.sdot(sj, q), torch.zeros_like(rj))
        q = q - lay.rows(aj) * yj
        factors.append(aj)
        if keep:
            kept.append((sj, yj, vj, rj))
        del sj, yj
    a = torch.stack(factors)
    return (q, a) if keep is None else (q, a, kept)


def _second_loop(lay, s, y, rho, valid, head, a, r, kept=None):
    """The recursion's second loop, oldest pair first, from ``r = H0 q`` and the factors of :func:`_first_loop`."""
    m = s.shape[0]
    rows = torch.arange(r.shape[0], device=r.device)
    sysi = torch.arange(head.shape[0], device=r.device)
    for i in reversed(range(m)):
        if kept is None:
            j = (head - 1 - i) % m
            jr = j[lay.row_sys]
            sj, yj, vj, rj = s[jr, rows], y[jr, rows], valid[j, sysi], rho[j, sysi]
        else:
            sj, yj, vj, rj = kept.pop()
        b = torch.where(vj, rj * lay.sdot(yj, r), torch.zeros_like(rj))
        r = r + lay.rows(a[i] - b) * sj
    return (r,)


def _scaled_eye(scale, n_sys, max_rows, like):
    """``scale * I`` ``[n_sys, 3 max_rows, 3 max_rows]``: the initial dense matrix of every system (the inverse
    Hessian ``1/alpha I`` of :class:`BFGS`, the Hessian ``alpha I`` of :mod:`turbomace.relax.hessian`)."""
    d = 3 * max_rows
    return (torch.eye(d, dtype=like.dtype, device=like.device) * scale).expand(n_sys, d, d).clone()


def _resize_dense(st, key, scale, max_rows):
    """Pad or crop the dense matrices ``st[key]`` to ``max_rows`` rows; new rows and columns are those of
    ``scale * I``."""
    h = st[key]
    d_new, d_old = 3 * max_rows, h.shape[-1]
    if d_new == d_old:
        return
    out = _scaled_eye(scale, h.shape[0], max_rows, h)
    d = min(d_new, d_old)
    out[:, :d, :d] = h[:, :d, :d]
    st[key] = out


def _bfgs_update(h, s, y, sy, ok):
    """Dense inverse-Hessian update (Nocedal and Wright, eq. 6.17) for accepted pairs.

    ``h`` is ``(S, D, D)``, ``s`` and ``y`` are ``(S, D)``; callers choose curvature acceptance and any
    initial scaling. The expanded rank-two form avoids allocating an identity or multiplying dense matrices.
    """
    rho = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), 0.0)
    hy = torch.einsum("sij,sj->si", h, y)
    yhy = (y * hy).sum(-1)
    upd = (-rho[:, None, None] * (hy[:, :, None] * s[:, None, :] + s[:, :, None] * hy[:, None, :])
           + (rho * rho * yhy + rho)[:, None, None] * s[:, :, None] * s[:, None, :])
    return h + upd * ok[:, None, None]


class BFGS(Optimizer):
    """BFGS (Nocedal and Wright, eq. 6.17) with a dense inverse Hessian per system: ``maxstep`` longest row step
    (Angstrom), ``alpha`` the initial inverse-Hessian scale ``1/alpha``."""

    mps_state = True
    tags = {"h": "dense", "prev_x": "row", "prev_g": "row", "has_prev": "sys"}
    params = ("maxstep", "alpha")

    def __init__(self, maxstep=0.2, alpha=70.0):
        super().__init__(maxstep)
        self.alpha = _positive("alpha", alpha)
        self.h0 = 1.0 / self.alpha

    def _eye(self, n_sys, max_rows, like):
        return _scaled_eye(self.h0, n_sys, max_rows, like)

    def new_state(self, n_rows, n_sys, max_rows, like):
        z = like.new_zeros
        return {"h": self._eye(n_sys, max_rows, like), "prev_x": z((n_rows, 3)),
                "prev_g": z((n_rows, 3)),
                "has_prev": torch.zeros(n_sys, dtype=torch.bool, device=like.device)}

    def resize_dense(self, st, max_rows):
        _resize_dense(st, "h", self.h0, max_rows)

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
        h = _bfgs_update(st["h"], s, y, sy, ok)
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

    mps_state = True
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


def cell_row_mask(lay: Layout) -> torch.Tensor:
    """``[R]`` bool: the rows that are a system's cell variable (none at a fixed cell)."""
    if lay.cell_sys is None or lay.cell_dense is None:
        return torch.zeros_like(lay.row_local, dtype=torch.bool)
    start = torch.full((lay.n_sys,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=lay.row_local.device)
    start[lay.cell_sys] = lay.cell_dense[:, 0] // 3
    return lay.row_local >= start[lay.row_sys]


class GradientDescent(Optimizer):
    """Steepest descent with a fixed step, ``x <- x + lr f`` (the update of torch-sim's ``gradient_descent``, whose
    documented learning rates are ``pos_lr`` 0.01 and ``cell_lr`` 0.1).

    Parameters
    ----------
    lr : float
        Step per unit force for the atom rows, Angstrom^2/eV (default 0.01).
    cell_lr : float or None
        The same for the cell rows of a variable cell (in the filter's cell variable; default 0.1, torch-sim's).
        ``None`` uses ``lr``.
    maxstep : float
        Longest row displacement per step (Angstrom, default 0.2).
    """

    tags: dict = {}
    mps_state = True
    params = ("lr", "cell_lr", "maxstep")

    def __init__(self, lr=0.01, cell_lr=0.1, maxstep=0.2):
        super().__init__(maxstep)
        self.lr = _positive("lr", lr)
        self.cell_lr = None if cell_lr is None else _positive("cell_lr", cell_lr)

    def new_state(self, n_rows, n_sys, max_rows, like):
        return {}

    def step(self, st, lay, x, f, live):
        rate = torch.full((f.shape[0], 1), self.lr, dtype=f.dtype, device=f.device)
        if self.cell_lr is not None:
            rate = torch.where(cell_row_mask(lay)[:, None], torch.full_like(rate, self.cell_lr), rate)
        return cap_rows(lay, rate * f, self.maxstep) * lay.rows(live)


GPA_PER_EV_A3 = 160.21766208  # 1 eV/Angstrom^3 in GPa


class CellAwareBFGS(BFGS):
    """BFGS with a linear-elastic prior on the cell block of the initial Hessian, for variable-cell relaxation.

    Plain :class:`BFGS` starts from ``alpha * I`` for every row. A cell row moves the whole crystal, so its curvature
    is set by the elastic constants and the volume, not by ``alpha``: with ``alpha`` alone the first cell steps are
    far too long for stiff solids or far too short for soft ones, and BFGS spends its first updates learning the
    cell block. Here the atom block is ``alpha * I`` as in BFGS and the cell block is the small-strain Hessian of an
    isotropic solid with bulk modulus ``K`` and Poisson ratio ``nu``; the two blocks are uncoupled (in the cell
    filters the atoms are carried along with the cell, so a homogeneous strain does not move them).

    The idea and the two parameters come from the public documentation of ASE's ``CellAwareBFGS`` (a BFGS for
    unit-cell filters that uses the bulk modulus and Poisson ratio, defaults 145 GPa and 0.3, ``nu`` in (-1, 0.5));
    the construction below is derived here from linear elasticity, not taken from ASE.

    **Construction.** For an isotropic solid the stiffness is ``C_ijkl = lam d_ij d_kl + mu (d_ik d_jl + d_il d_jk)``
    with the Lame constants ``lam = 3 K nu / (1 + nu)`` and ``mu = 3 K (1 - 2 nu) / (2 (1 + nu))`` (Landau and
    Lifshitz, *Theory of Elasticity*, eqs. 4.3 and 5.3-5.4: ``K = lam + 2 mu / 3``, ``nu = lam / (2 (lam + mu))``).
    The enthalpy of a small strain ``eps`` is ``H = H0 + (V0 / 2) eps : C : eps``. The filter's cell variable ``X``
    (nine numbers per system) has, at the start, the Hessian ``s C`` with ``s`` the filter's
    :meth:`~turbomace.relax.CellFilter.stiffness_scale` (``V0 / n^2`` for :class:`~turbomace.relax.ExpCell`, whose
    ``X = n L`` for ``n`` atoms and log-strain ``L``). As a 9x9 matrix on ``vec(X)``::

        B = s (2 mu I_9 + lam v v^T),   v = vec(I_3),

    which is ``s C`` on symmetric strains and gives the antisymmetric (rotation) part, where the energy is flat and
    the gradient zero, the finite curvature ``2 mu s``. Its inverse, which seeds the inverse Hessian, is
    ``B^-1 = (1 / s) (I_9 / (2 mu) - lam / (2 mu (3 lam + 2 mu)) v v^T)`` (Sherman-Morrison); it is positive
    definite for ``K > 0`` and ``-1 < nu < 1/2``.

    The prior is set on each system's first step (also after a refill) from the reference cell, writing only the
    9x9 cell block in place (no host sync and no extra dense matrix), and the BFGS updates of eq. 6.17 then proceed
    as in :class:`BFGS`. At a fixed cell (``NoCell``) there are no cell rows and the optimiser is :class:`BFGS`.

    Parameters
    ----------
    maxstep : float
        Longest row step (Angstrom; for the cell rows, of ``X``), as :class:`BFGS` (default 0.2).
    alpha : float
        Initial Hessian of the atom rows, eV/Angstrom^2 (default 70, as :class:`BFGS`).
    bulk_modulus : float
        Bulk modulus ``K`` of the prior, GPa (default 145, ASE's documented default). The prior only has to be
        of the right order: a factor of a few off still beats ``alpha``.
    poisson_ratio : float
        Poisson ratio ``nu`` of the prior, in (-1, 0.5) (default 0.3).
    """

    mps_state = True
    params = ("maxstep", "alpha", "bulk_modulus", "poisson_ratio")
    uses_cell_scale = True

    def __init__(self, maxstep=0.2, alpha=70.0, bulk_modulus=145.0, poisson_ratio=0.3):
        super().__init__(maxstep, alpha)
        self.bulk_modulus = _positive("bulk_modulus", bulk_modulus)
        try:
            nu = float(poisson_ratio)
        except (TypeError, ValueError):
            raise ValueError(f"poisson_ratio must be a number, got {poisson_ratio!r}") from None
        if isinstance(poisson_ratio, bool) or not -1.0 < nu < 0.5:
            raise ValueError(f"poisson_ratio must be in (-1, 0.5), got {poisson_ratio!r}")
        self.poisson_ratio = nu

    def lame(self):
        """``(lam, mu)`` of the prior in eV/Angstrom^3."""
        k, nu = self.bulk_modulus / GPA_PER_EV_A3, self.poisson_ratio
        return 3 * k * nu / (1 + nu), 3 * k * (1 - 2 * nu) / (2 * (1 + nu))

    def cell_block_inverse(self, scale: torch.Tensor) -> torch.Tensor:
        """``B^-1`` of the class docstring for every system: ``[S] -> [S, 9, 9]``."""
        lam, mu = self.lame()
        eye = torch.eye(9, dtype=scale.dtype, device=scale.device)
        v = torch.eye(3, dtype=scale.dtype, device=scale.device).reshape(9)
        blk = eye / (2 * mu) - (lam / (2 * mu * (3 * lam + 2 * mu))) * v[:, None] * v[None, :]
        return blk / scale.view(-1, 1, 1)

    def seed_prior(self, h, lay, first):
        """Write the cell block ``B^-1`` into the inverse Hessians ``h`` ``[S, D, D]`` of the systems marked
        ``first`` (in place). Only the ``[Sc, 9, 9]`` cell blocks are read and written, from index tensors built on
        the host with the layout, so nothing synchronises with the host."""
        if lay.cell_sys is None or lay.cell_dense is None or lay.cell_scale is None:
            return h
        sys, idx = lay.cell_sys, lay.cell_dense
        at = (sys[:, None, None], idx[:, :, None], idx[:, None, :])
        blk = self.cell_block_inverse(lay.cell_scale[sys]).to(h.dtype)
        h[at] = torch.where(first[sys][:, None, None], blk, h[at])
        return h

    def step(self, st, lay, x, f, live):
        # until a system's first step, h is BFGS's alpha^-1 I (updates need has_prev): seed its cell block there
        self.seed_prior(st["h"], lay, live & ~st["has_prev"])
        return super().step(st, lay, x, f, live)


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
    if name == "cellaware_bfgs":
        return CellAwareBFGS(**kwargs)
    raise ValueError(f"unknown optimizer {name!r}; choose one of {', '.join(OPTIMIZERS)}")
