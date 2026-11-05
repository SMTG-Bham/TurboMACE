"""The extension point of :func:`turbomace.search.search`: global-search methods over many independent walkers.

A walker is one structure. :func:`search` relaxes every walker's start with :func:`turbomace.relax.relax`, then runs
``steps`` trials: in each trial every live walker proposes a new local minimum (:meth:`GlobalSearch.propose`, which
calls :func:`turbomace.relax.relax` and, for minima hopping, :func:`turbomace.md.md` once for all live walkers, so the
walkers share the batched engine calls), and the method decides per walker whether to move there
(:meth:`GlobalSearch.decide`). The driver keeps the archive of distinct minima each walker visited, the log and the
best minimum.

A new method is one subclass of :class:`GlobalSearch` with ``params`` (constructor arguments, also attributes),
``state_tags`` (per-walker state, one row per walker), :meth:`~GlobalSearch.init_state`,
:meth:`~GlobalSearch.propose` and :meth:`~GlobalSearch.decide`; :func:`search` does not change. Methods are
configuration only: a run keeps nothing on ``self``, so one object can drive several runs.

The per-walker state of a search is a few numbers per walker (step size, kinetic energy, energy threshold) held on
the host: every decision depends on the energies of minima that :func:`~turbomace.relax.relax` returns to the host
anyway, and all the per-atom work (the relaxations and the MD escapes) runs batched on the model's device inside
:func:`~turbomace.relax.relax` and :func:`~turbomace.md.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..relax.driver import _as_optimizer, _structure_list, _validate_batch_limits
from ..relax.filters import CellFilter, NoCell, as_cell_filter
from ..relax.optimizers import LBFGS, Optimizer

__all__ = ["GlobalSearch", "LOG_DTYPE", "SearchResult", "Walkers", "search"]

_REGISTRY: Dict[str, type] = {}

# outcome of a trial (``log["outcome"]``)
NEW, REVISITED, CURRENT, FAILED = 0, 1, 2, -1

LOG_DTYPE = np.dtype([("step", np.int64), ("energy", np.float64), ("current", np.float64), ("best", np.float64),
                      ("accepted", np.bool_), ("outcome", np.int8), ("step_size", np.float64),
                      ("temperature", np.float64), ("ediff", np.float64)])


def number(name, value, positive=True, integer=False, minimum=None, maximum=None, open_max=False):
    """``value`` as a float (int with ``integer``), or ``ValueError`` unless it is finite and in range."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if integer:
        if int(v) != v:
            raise ValueError(f"{name} must be an integer, got {value!r}")
        v = int(v)
    if positive and not v > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if minimum is not None and v < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    if maximum is not None and (v >= maximum if open_max else v > maximum):
        raise ValueError(f"{name} must be {'below' if open_max else 'at most'} {maximum}, got {value!r}")
    return v


def optional(name, value, **kw):
    return None if value is None else number(name, value, **kw)


class GlobalSearch:
    """Base of global-search methods (see the module docstring).

    Every method relaxes its trial structures with ``optimizer`` (a :class:`turbomace.relax.Optimizer`), ``cell``
    (a :class:`turbomace.relax.CellFilter`; ``NoCell()`` for clusters and molecules), ``fmax`` (eV/Angstrom) and
    at most ``relax_steps`` optimiser steps. Two minima are the same when their energies differ by less than
    ``energy_tol`` (eV) and, unless ``distance_tol`` is ``None``, their sorted interatomic distances (minimum
    image when periodic) differ by less than ``distance_tol`` (Angstrom) each. The fingerprint costs ``O(n^2)``
    host memory per minimum, so pass ``distance_tol=None`` for structures of more than a few thousand atoms.

    Subclasses set ``params`` (constructor arguments, also attributes, in the order of the ``repr``) and
    ``state_tags`` (``{name: "walker"}``: arrays with one row per walker, created by :meth:`init_state`), and
    implement :meth:`propose` and :meth:`decide`. Subclasses register by class name for :meth:`from_dict`.
    """

    params: tuple = ()
    state_tags: dict = {}
    common = ("optimizer", "cell", "fmax", "relax_steps", "energy_tol", "distance_tol")

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def _init_common(self, optimizer, cell, fmax, relax_steps, energy_tol, distance_tol):
        self.optimizer = _as_optimizer(optimizer)
        self.cell = as_cell_filter(cell)
        self.fmax = number("fmax", fmax)
        self.relax_steps = number("relax_steps", relax_steps, integer=True)
        self.energy_tol = number("energy_tol", energy_tol)
        self.distance_tol = optional("distance_tol", distance_tol)

    # ---------------------------------------------------------------- the extension point

    def init_state(self, walkers: "Walkers") -> dict:
        """Initial per-walker state (``{name: array with one row per walker}``, the layout of ``state_tags``)."""
        return {}

    def propose(self, run: "Walkers", active: np.ndarray, rngs: List[np.random.Generator]) -> list:
        """Trial minima of the walkers ``active`` (indices), one :class:`turbomace.relax.RelaxResult` each, from
        one batched call of :meth:`Walkers.relax` (and of :meth:`Walkers.md`). ``rngs[w]`` is walker ``w``'s
        random stream."""
        raise NotImplementedError

    def decide(self, run: "Walkers", w: int, energy: float, outcome: int, rng: np.random.Generator) -> bool:
        """Whether walker ``w`` moves to its trial minimum of ``energy`` (eV); ``outcome`` is ``NEW``,
        ``REVISITED`` (in its history), ``CURRENT`` (its current minimum) or ``FAILED``. Updates
        ``run.state`` for the walker."""
        raise NotImplementedError

    def log_fields(self, run: "Walkers", w: int) -> dict:
        """Method-specific log columns of walker ``w`` (``step_size``, ``temperature``, ``ediff``)."""
        return {}

    # ---------------------------------------------------------------- configuration

    def to_dict(self) -> dict:
        d = {"type": type(self).__name__}
        for p in self.params:
            v = getattr(self, p)
            d[p] = v.to_dict() if isinstance(v, (Optimizer, CellFilter)) else v
        return d

    @staticmethod
    def from_dict(d: dict) -> "GlobalSearch":
        d = dict(d)
        name = d.pop("type", None)
        cls = _REGISTRY.get(name)
        if cls is None:
            raise ValueError(f"unknown global search method {name!r}")
        if isinstance(d.get("optimizer"), dict):
            d["optimizer"] = Optimizer.from_dict(d["optimizer"])
        if isinstance(d.get("cell"), dict):
            d["cell"] = CellFilter.from_dict(d["cell"])
        return cls(**d)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


@dataclass
class SearchResult:
    """Outcome of one walker.

    Attributes
    ----------
    atoms : ase.Atoms
        The walker's current minimum at the end, with a ``SinglePointCalculator`` (energy, forces).
    best : ase.Atoms
        The lowest minimum the walker visited (accepted or not).
    energy : float
        Energy of ``best`` in eV.
    minima : list of ase.Atoms
        The distinct minima the walker visited, accepted or not, in the order first found (the start's minimum
        first); ``minima_energies`` holds their energies (eV).
    minima_energies : numpy.ndarray
    log : numpy.ndarray
        One row per trial (:data:`LOG_DTYPE`): ``step``, the trial minimum's ``energy``, the ``current`` and
        ``best`` energies after the trial, ``accepted``, ``outcome`` (0 new, 1 revisited, 2 the current minimum,
        -1 failed relaxation), and the method's controls: ``step_size`` (Angstrom, basin hopping), ``temperature``
        (K) and ``ediff`` (eV, minima hopping); NaN where a method has none.
    trials, accepted : int
        Trials made and trials accepted.
    failed : bool
        The start itself could not be relaxed (non-finite energy); nothing else was tried.
    """

    atoms: object
    best: object
    energy: float
    minima: list
    minima_energies: np.ndarray
    log: np.ndarray
    trials: int = 0
    accepted: int = 0
    failed: bool = False

    @property
    def acceptance(self) -> float:
        """Fraction of trials accepted (NaN before any trial)."""
        return self.accepted / self.trials if self.trials else float("nan")


def fingerprint(atoms) -> np.ndarray:
    """Sorted interatomic distances (minimum image when periodic): invariant to permutations, translations and
    rotations of the minimum."""
    n = len(atoms)
    if n < 2:
        return np.zeros(0)
    d = atoms.get_all_distances(mic=bool(np.any(atoms.pbc)))
    return np.sort(d[np.triu_indices(n, 1)])


@dataclass
class _Minimum:
    energy: float
    fp: Optional[np.ndarray]
    atoms: object


@dataclass
class _Archive:
    """The distinct minima of one walker."""

    items: List[_Minimum] = field(default_factory=list)

    def find(self, m: _Minimum, energy_tol, distance_tol) -> int:
        for k, o in enumerate(self.items):
            if same(m, o, energy_tol, distance_tol):
                return k
        return -1


def same(a: _Minimum, b: _Minimum, energy_tol, distance_tol) -> bool:
    if not abs(a.energy - b.energy) < energy_tol:
        return False
    if distance_tol is None:
        return True
    if a.fp.shape != b.fp.shape:
        return False
    return bool(np.all(np.abs(a.fp - b.fp) < distance_tol))


class Walkers:
    """One run of :func:`search`: the walkers' current minima, archives and per-walker method state, and the batched
    calls of :func:`turbomace.relax.relax` and :func:`turbomace.md.md` that methods use."""

    def __init__(self, method, model, structures, ids, seed, relax_kw, md_kw):
        self.method = method
        self.model = model
        self.ids = ids
        self.seed = seed
        self.relax_kw = relax_kw
        self.md_kw = md_kw
        self.n = len(structures)
        self.start = structures
        self.current: List[Optional[_Minimum]] = [None] * self.n
        self.current_x = [None] * self.n  # the configuration the current minimum was relaxed from
        self.history = [_Archive() for _ in range(self.n)]  # accepted minima
        self.visited = [_Archive() for _ in range(self.n)]  # every distinct minimum found
        self.best: List[Optional[_Minimum]] = [None] * self.n
        self.state: dict = {}
        self.trial_x: dict = {}  # walker -> the (unrelaxed) positions its trial minimum was relaxed from
        self.calls = 0

    def relax(self, structures: Sequence) -> list:
        """Relax ``structures`` in one batched :func:`turbomace.relax.relax` call with the method's settings."""
        from ..relax import relax

        m = self.method
        self.calls += 1
        return relax(list(structures), self.model, optimizer=m.optimizer, cell=m.cell, fmax=m.fmax,
                     steps=m.relax_steps, **self.relax_kw)

    def md(self, structures: Sequence, **kw) -> list:
        """Run :func:`turbomace.md.md` on ``structures`` in one batched call (the run's batch limits and skin)."""
        from ..md import md

        return md(list(structures), self.model, **self.md_kw, **kw)

    def minimum(self, result) -> _Minimum:
        return _Minimum(float(result.energy),
                        fingerprint(result.atoms) if self.method.distance_tol is not None else None, result.atoms)

    def classify(self, w: int, m: _Minimum) -> int:
        tol = self.method.energy_tol, self.method.distance_tol
        if same(m, self.current[w], *tol):
            return CURRENT
        return REVISITED if self.history[w].find(m, *tol) >= 0 else NEW


def search(structures, model, method: GlobalSearch, steps: int = 100, seed: int = 0,
           walker_ids: Optional[Sequence[int]] = None, stop_energy=None, skin: float = 0.5,
           max_atoms: Optional[int] = None, max_systems: Optional[int] = None,
           callback: Optional[Callable[[int, List[SearchResult]], None]] = None, domains=None):
    """Global minimum search for many independent walkers at once.

    Parameters
    ----------
    structures : ase.Atoms or sequence of ase.Atoms
        One start per walker (not modified). Pass several copies of a structure (or different starts) for
        independent walkers; a single ``ase.Atoms`` gives a single result.
    model : TurboMACE or str or path-like
        A loaded model or a ``.tmace`` path.
    method : GlobalSearch
        :class:`turbomace.search.BasinHopping` or :class:`turbomace.search.MinimaHopping` (configured with its
        own arguments; not changed by the run).
    steps : int
        Trials per walker (default 100). Each trial relaxes one trial structure per live walker, all walkers in
        one batched :func:`turbomace.relax.relax` call.
    seed : int
        Seed. Walker ``w`` draws from ``numpy.random.default_rng([seed, walker_ids[w]])``, so its trajectory does
        not depend on the other walkers or on the batching.
    walker_ids : sequence of int, optional
        Id of each walker's random stream (default ``0 .. n-1``).
    stop_energy : float or sequence of float, optional
        A walker stops once its best energy is at most this (eV), one value or one per walker.
    skin, max_atoms, max_systems :
        Passed to :func:`turbomace.relax.relax` and :func:`turbomace.md.md` (Verlet skin in Angstrom, batch
        limits).
    callback : callable, optional
        Called after every trial as ``callback(step, results)`` with the current :class:`SearchResult` of every
        walker.
    domains :
        Not supported (``NotImplementedError``): a search runs many small walkers batched on one device; one
        walker over many GPUs (``turbomace.dd``) is not implemented. Batches of walkers go to the device in
        one call per trial instead.

    Returns
    -------
    list of SearchResult or SearchResult
        One per walker, in input order.
    """
    if domains is not None:
        raise NotImplementedError("turbomace.search runs many walkers batched on one device; domains= (one walker "
                                  "over many GPUs) is not supported")
    if not isinstance(method, GlobalSearch):
        raise ValueError(f"method must be a turbomace.search method such as BasinHopping() or MinimaHopping(), "
                         f"got {method!r}")
    steps = number("steps", steps, positive=False, integer=True, minimum=0)
    seed = number("seed", seed, positive=False, integer=True, minimum=0)
    skin = number("skin", skin, positive=False, minimum=0)
    _validate_batch_limits(max_atoms=max_atoms, max_systems=max_systems)
    structures, single = _structure_list(structures)
    n = len(structures)
    ids = list(range(n)) if walker_ids is None else [number("walker_ids", k, positive=False, integer=True,
                                                            minimum=0) for k in walker_ids]
    if len(ids) != n:
        raise ValueError("walker_ids needs one id per structure")
    if stop_energy is None:
        stops = np.full(n, -np.inf)
    else:
        stops = np.broadcast_to(np.asarray(stop_energy, dtype=np.float64), (n,)).copy() \
            if np.ndim(stop_energy) == 0 else np.asarray(stop_energy, dtype=np.float64)
        if stops.shape != (n,) or not np.all(np.isfinite(stops)):
            raise ValueError("stop_energy must be finite, one value or one per walker")
    for i, at in enumerate(structures):
        method.cell.check_structure(i, at.pbc)
        if not np.isfinite(at.positions).all():
            raise ValueError(f"structure {i}: non-finite positions")
    from ..model import as_model

    tm = model if hasattr(model, "compute_torch") else as_model(model)
    limits = dict(skin=skin, max_atoms=max_atoms, max_systems=max_systems)
    run = Walkers(method, tm, structures, ids, seed, dict(limits), dict(limits))
    rngs = [np.random.default_rng([seed, k]) for k in ids]
    logs: List[list] = [[] for _ in range(n)]
    trials = np.zeros(n, dtype=np.int64)
    accepted = np.zeros(n, dtype=np.int64)
    failed = np.zeros(n, dtype=bool)

    for w, r in enumerate(run.relax([at.copy() for at in structures])):
        if r.failed or not math.isfinite(r.energy):
            failed[w] = True
            continue
        m = run.minimum(r)
        run.current[w] = run.best[w] = m
        run.current_x[w] = np.array(structures[w].positions)
        run.history[w].items.append(m)
        run.visited[w].items.append(m)
    run.state = method.init_state(run)

    def results():
        out = []
        for w in range(n):
            log = np.array([tuple(row) for row in logs[w]], dtype=LOG_DTYPE)
            if failed[w]:
                at = structures[w].copy()
                out.append(SearchResult(at, at, float("nan"), [], np.zeros(0), log, 0, 0, True))
                continue
            vis = run.visited[w].items
            out.append(SearchResult(run.current[w].atoms, run.best[w].atoms, run.best[w].energy,
                                    [v.atoms for v in vis], np.array([v.energy for v in vis]), log,
                                    int(trials[w]), int(accepted[w]), False))
        return out

    for step in range(1, steps + 1):
        active = np.array([w for w in range(n) if not failed[w] and run.best[w].energy > stops[w]], dtype=np.int64)
        if len(active) == 0:
            break
        proposals = method.propose(run, active, rngs)
        for w, r in zip(active.tolist(), proposals):
            trials[w] += 1
            ok = not r.failed and math.isfinite(r.energy)
            if ok:
                m = run.minimum(r)
                outcome = run.classify(w, m)
            else:
                m, outcome = None, FAILED
            acc = method.decide(run, w, m.energy if ok else float("nan"), outcome, rngs[w])
            if ok:
                tol = method.energy_tol, method.distance_tol
                if run.visited[w].find(m, *tol) < 0:
                    run.visited[w].items.append(m)
                if m.energy < run.best[w].energy:
                    run.best[w] = m
            if acc and ok:
                accepted[w] += 1
                run.current[w] = m
                run.current_x[w] = run.trial_x.get(w, np.array(m.atoms.positions))
                if outcome != CURRENT and run.history[w].find(m, *tol) < 0:
                    run.history[w].items.append(m)
            extra = {"step_size": np.nan, "temperature": np.nan, "ediff": np.nan, **method.log_fields(run, w)}
            logs[w].append((step, m.energy if ok else np.nan, run.current[w].energy, run.best[w].energy,
                            bool(acc and ok), outcome, extra["step_size"], extra["temperature"], extra["ediff"]))
        run.trial_x = {}
        if callback is not None:
            callback(step, results())
    out = results()
    return out[0] if single else out
