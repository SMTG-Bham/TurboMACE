"""Batched path-integral molecular dynamics (#59).

:func:`pimd` runs ``W`` independent walkers (structures) as ring polymers of ``P`` beads at their physical
temperatures. Each step is the PILE-L splitting

``O(dt/2) B(dt/2) A(dt) [forces] B(dt/2) O(dt/2)``

where A is the exact free ring-polymer flow (:mod:`turbomace.pimd.normal_modes`), B the kick by the physical force
on each bead (the springs are in A, not in B) and O the normal-mode Langevin step (:class:`PILE`). With P = 1 it is
classical Langevin dynamics (velocity Verlet without a thermostat). All of it runs on the model's device; the host
synchronises twice per step (the neighbour-list check and the non-finite check).

Every bead of every walker is one system of one batched force call (:class:`turbomace.pimd.forces.BeadForces`).
Random numbers are counter-based and keyed by walker id (:mod:`turbomace.pimd.noise`), so a walker's trajectory does
not depend on which walkers run beside it, and a checkpoint restores the generator exactly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .. import units
from .._batching import _dispersion_charges, _structure_list
from . import checkpoint as ckpt
from .config import PIMDConfig, array_digest, model_identity
from .estimators import FIELDS, estimators, radius_of_gyration
from .bias import CentroidBias
from .forces import BeadForces
from .noise import INIT_MOMENTA, INIT_POSITIONS, THERMOSTAT, hashed_keys, mode_keys, normals
from .normal_modes import free_ring_coefficients, free_ring_step, from_modes, to_modes, transform
from .state import RingPolymerState, resolve_masses
from .thermostats import PILE, check_thermostat, mode_frequencies

__all__ = ["LOG_DTYPE", "PIMDResult", "PIMDStats", "pimd", "read_log"]

LOG_DTYPE = np.dtype([("step", "i8"), ("time", "f8")] + [(f, "f8") for f in FIELDS])
_DEFAULT_THERMOSTAT = PILE(tau=100.0)
_LOG_NAME = "log.csv"


@dataclass
class PIMDResult:
    """Outcome of one walker.

    Attributes
    ----------
    atoms : ase.Atoms
        The input structure at the final centroid positions, with the masses used and the centroid momenta.
    beads, bead_momenta : numpy.ndarray
        Final bead positions and momenta ``[P, n, 3]`` (continuous paths, not wrapped).
    log : numpy.ndarray
        One row per log step (:data:`LOG_DTYPE`); with a checkpoint directory, the whole run's log across restarts.
    trajectory, trajectory_steps : numpy.ndarray
        Centroid positions ``[frames, n, 3]`` (bead positions ``[frames, P, n, 3]`` with ``beads_in_trajectory``)
        and their steps, every ``trajectory_interval`` steps of this call.
    rgyr : numpy.ndarray
        Per-atom radius of gyration ``[frames, n]`` (Angstrom) at the trajectory frames.
    steps : int
        Steps completed.
    failed : bool
        A non-finite energy or force stopped this walker (its state is the one before that step).
    config : dict
        The run's configuration record.
    """

    atoms: object
    beads: np.ndarray
    bead_momenta: np.ndarray
    log: np.ndarray
    trajectory: np.ndarray
    trajectory_steps: np.ndarray
    rgyr: np.ndarray
    steps: int
    failed: bool
    config: dict

    def mean(self, name: str, discard: int = 0):
        """``(mean, standard error, statistical inefficiency)`` of a log field over rows ``discard:``."""
        from .statistics import mean_and_error

        return mean_and_error(self.log[name], discard)


@dataclass
class PIMDStats:
    """Counters and wall times (s) of a run (``return_stats=True``); stage times include a device sync each."""

    steps: int = 0
    rebuilds: int = 0
    force_retries: int = 0
    force_batches: int = 1
    restarted_from: Optional[int] = None
    times: dict = field(default_factory=lambda: {k: 0.0 for k in
                                                 ("forces", "neighbours", "propagation", "bias", "io", "total")})


def _validate(beads, steps, timestep, log_interval, trajectory_interval, checkpoint_interval, keep, init, seed):
    from .._validation import count, number

    count("beads", beads)
    number("steps", steps, positive=False, integer=True, minimum=0, bool_error="an integer")
    number("timestep", timestep)
    for name, v in (("log_interval", log_interval), ("trajectory_interval", trajectory_interval),
                    ("checkpoint_interval", checkpoint_interval)):
        number(name, v, positive=False, integer=True, minimum=0, bool_error="an integer")
    count("keep", keep)
    number("seed", seed, positive=False, integer=True, minimum=0, bool_error="an integer")
    if init not in ("classical", "free"):
        raise ValueError(f"init must be 'classical' or 'free', got {init!r}")


def pimd(structures, model, beads: int, temperature=300.0, timestep: float = 0.5, steps: int = 1000,
         thermostat=_DEFAULT_THERMOSTAT, masses=None, seed: int = 0, init: str = "classical", skin: float = 0.5,
         max_atoms=None, log_interval: int = 10, trajectory_interval: int = 0, beads_in_trajectory: bool = False,
         checkpoint_dir=None, checkpoint_interval: int = 0, keep: int = 1, walker_ids=None, bias=None,
         return_stats: bool = False):
    """Path-integral MD of one structure or many, each a ring polymer of ``beads`` beads.

    Parameters
    ----------
    structures : ase.Atoms or sequence of ase.Atoms
        The walkers: isolated (no periodic direction) or fully periodic, at a fixed cell.
    model : TurboMACE or path
        The potential (a ``.tmace`` path is loaded on the CPU).
    beads : int
        ``P``, the same for every walker (1 is classical dynamics).
    temperature : float or sequence of float
        Physical temperature (K), one or one per walker.
    timestep : float
        fs.
    steps : int
        Total steps; a restart continues up to this step.
    thermostat : PILE or None
        PILE-L (default ``PILE(tau=100)``, tau in fs) or ``None`` for constant ``H_P``.
    masses : None, dict or sequence of arrays
        ``None``: ``atoms.get_masses()`` (honours ``atoms.set_masses``); ``{symbol or Z: amu}``: isotope masses by
        element (for every walker); one array per walker: every atom's mass. The atomic numbers, and so the
        potential, are unchanged.
    seed : int
        Seed of the initial momenta and the thermostat noise.
    init : str
        ``"classical"``: all beads on the input positions; ``"free"``: internal modes drawn from the free ring
        polymer at the walker's temperature.
    skin : float
        Verlet skin (Angstrom).
    max_atoms : int, optional
        Atoms per force call (default: every bead of every walker in one call; a CUDA out-of-memory error halves
        it); larger runs are split into microbatches of whole beads.
    log_interval, trajectory_interval : int
        Log every this many steps (and at the start and the end; 0: never) and keep centroids every this many steps
        (0: none).
    beads_in_trajectory : bool
        Keep every bead in the trajectory instead of the centroids.
    checkpoint_dir : path, optional
        Write checkpoints and per-walker logs here; if it holds a checkpoint the run resumes from it.
    checkpoint_interval : int
        Checkpoint every this many steps (and at the end) when ``checkpoint_dir`` is set.
    keep : int
        Checkpoints kept.
    walker_ids : sequence of int, optional
        Stable walker ids (default ``0 .. W-1``); the noise of a walker depends on its id, not its position.
    bias : CentroidBias, optional
        A bias on the centroids (:class:`~turbomace.pimd.plumed.PlumedBias`,
        :class:`~turbomace.pimd.bias.DistanceRestraint`): ``H_P + P B(centroid)``, the full centroid force on every
        bead. It is evaluated once per step after the model and committed once the step is complete.
    return_stats : bool
        Also return :class:`PIMDStats`.

    Returns
    -------
    PIMDResult or list of PIMDResult
        One per structure, in input order (one for a single ``ase.Atoms``); with ``return_stats``, ``(results,
        stats)``.
    """
    import torch

    from ..model import as_model

    items, single = _structure_list(structures)
    if not items:
        raise ValueError("no structures")
    _validate(beads, steps, timestep, log_interval, trajectory_interval, checkpoint_interval, keep, init, seed)
    thermostat = check_thermostat(thermostat)
    if bias is not None and not isinstance(bias, CentroidBias):
        raise TypeError(f"bias must be a turbomace.pimd CentroidBias, got {bias!r}")
    tm = model if hasattr(model, "compute_torch") else as_model(model)
    dev = torch.device(tm.device) if tm.is_cuda else torch.device("cpu")
    W = len(items)
    temps = np.broadcast_to(np.asarray(temperature, dtype=np.float64), (W,)).copy()
    if not (np.isfinite(temps).all() and (temps > 0).all()):
        raise ValueError("temperature must be positive and finite")
    ids = np.arange(W) if walker_ids is None else np.asarray(walker_ids, dtype=np.int64)
    pbc = []
    for i, at in enumerate(items):
        if at.pbc.any() and not at.pbc.all():
            raise ValueError(f"structure {i} is periodic along some directions only; path-integral runs support "
                             "isolated or fully periodic structures")
        if at.pbc.all() and abs(np.linalg.det(at.cell.array)) < 1e-12:
            raise ValueError(f"structure {i} is periodic with a singular cell")
        pbc.append(bool(at.pbc.all()))
    mlist = [resolve_masses(at, masses if isinstance(masses, dict) or masses is None else masses[i])
             for i, at in enumerate(items)]
    state = RingPolymerState.build([at.positions for at in items], [at.numbers for at in items], mlist,
                                   np.array([at.cell.array for at in items]), pbc, ids, temps, int(beads), dev)
    config = PIMDConfig(
        beads=int(beads), temperature=temps.tolist(), timestep=float(timestep),
        thermostat=None if thermostat is None else thermostat.to_dict(), seed=int(seed),
        walker_ids=[int(i) for i in ids], numbers=array_digest(state.numbers), masses=array_digest(np.concatenate(mlist)),
        cells=array_digest(np.array([at.cell.array for at in items])), pbc=pbc, n_atoms=[len(at) for at in items],
        model=model_identity(tm), init=init, skin=float(skin), steps=int(steps), log_interval=int(log_interval),
        trajectory_interval=int(trajectory_interval), beads_in_trajectory=bool(beads_in_trajectory),
        checkpoint_interval=int(checkpoint_interval), bias=None if bias is None else bias.describe())
    run = _Run(tm, state, config, thermostat, items, mlist, skin=float(skin), max_atoms=max_atoms,
               checkpoint_dir=checkpoint_dir, keep=int(keep), stats=PIMDStats() if return_stats else None, bias=bias)
    try:
        results = run.execute()
    finally:
        if bias is not None:
            bias.close()
    out = results[0] if single else results
    return (out, run.stats) if return_stats else out


class _Run:
    """One call of :func:`pimd`: the state, the force adapter and the integrator's coefficients."""

    def __init__(self, tm, state, config, thermostat, items, masses, skin, max_atoms, checkpoint_dir, keep, stats,
                 bias=None):
        import torch

        self.tm, self.state, self.config, self.thermostat, self.items = tm, state, config, thermostat, items
        self.masses, self.bias = masses, bias
        self.skin, self.max_atoms, self.keep, self.stats = skin, max_atoms, keep, stats
        self.dir = None if checkpoint_dir is None else Path(checkpoint_dir).absolute()
        self.P = state.P
        self.dt = config.timestep * units.fs
        self.C = torch.as_tensor(transform(self.P), device=state.device)
        self.charges = _dispersion_charges(tm, items)
        self.all_ids = [int(i) for i in state.walker_ids]
        self.failed = {}  # walker id -> (step, q [P, n, 3], p)
        self.logs = {i: [] for i in self.all_ids}
        self.frames = {i: [] for i in self.all_ids}
        self.rg_frames = {i: [] for i in self.all_ids}
        self.frame_steps = {i: [] for i in self.all_ids}
        self.heat = torch.zeros(state.W, dtype=torch.float64, device=state.device)
        self.B = torch.zeros(state.W, dtype=torch.float64, device=state.device)  # physical bias per walker
        self.Fb = torch.zeros((state.A, 3), dtype=torch.float64, device=state.device)  # its force on each centroid
        self._setup()

    # ------------------------------------------------------------------ derived tensors
    def _setup(self):
        st = self.state
        self.forces = BeadForces(self.tm, st, skin=self.skin, max_atoms=self.max_atoms,
                                 charges=None if self.charges is None else
                                 [self.charges[self.all_ids.index(int(i))] for i in st.walker_ids])
        self.omega = mode_frequencies(self.P, st.temperature, st.walker)
        self.coeff = free_ring_coefficients(self.omega, st.masses, self.dt)
        self.keys = hashed_keys(mode_keys(_atom_ids(st), st.local, self.P, st.device))
        self.ocoeff = None if self.thermostat is None else self.thermostat.coefficients(
            self.omega, st.masses, st.kt_atom(), self.P, 0.5 * self.dt)
        self.half_inv_mass = 0.5 / st.masses

    def _drop(self, bad_walkers, snapshot):
        """Stop the walkers ``bad_walkers`` (indices) at ``snapshot`` and continue with the others."""
        st = self.state
        q0, p0 = snapshot
        for w in bad_walkers:
            a0, a1 = st.offsets[w], st.offsets[w + 1]
            wid = int(st.walker_ids[w])
            self.failed[wid] = (st.step - 1, q0[:, a0:a1].cpu().numpy(), p0[:, a0:a1].cpu().numpy())
        keep = [w for w in range(st.W) if w not in set(bad_walkers)]
        import torch

        widx = torch.as_tensor(keep, dtype=torch.int64, device=st.device)
        heat = self.heat[widx]
        self.E = self.E[:, widx] if self.E is not None else None
        aidx = torch.as_tensor(np.concatenate([np.arange(st.offsets[w], st.offsets[w + 1]) for w in keep])
                               if keep else np.zeros(0, dtype=np.int64), dtype=torch.int64, device=st.device)
        self.F = self.F[:, aidx] if self.F is not None else None
        self.B, self.Fb = self.B[widx], self.Fb[aidx]
        if self.bias is not None:
            self.bias.drop(bad_walkers)
        self.state = st.select(keep)
        self.heat = heat
        if keep:
            self._setup()

    # ------------------------------------------------------------------ integrator pieces
    def _o_step(self, counter):
        if self.ocoeff is None:
            return
        st = self.state
        c, sigma = self.ocoeff
        Pm = to_modes(self.C, st.p)
        self.heat_atom.addcmul_((Pm * Pm).sum(-1).sum(0), self.half_inv_mass)  # kinetic energy before ...
        Pm.mul_(c).addcmul_(normals(self.keys, self.config.seed, THERMOSTAT, counter, hashed=True), sigma)
        self.heat_atom.addcmul_((Pm * Pm).sum(-1).sum(0), self.half_inv_mass, value=-1.0)  # ... minus after
        st.p.copy_(from_modes(self.C, Pm))

    @property
    def heat(self):
        """Energy the thermostat removed, per walker [W] (eV)."""
        return self.heat_atom_base + self.state.walker_sum(self.heat_atom)

    @heat.setter
    def heat(self, value):
        self.heat_atom_base = value
        self.heat_atom = self.state.q.new_zeros(self.state.A)

    def _kick(self, h):
        self.state.p.add_(self.F, alpha=h)
        if self.bias is not None:
            self.state.p.add_(self.Fb[None], alpha=h)  # the full centroid force on every bead

    def _bias_eval(self, step, checkpoint):
        if self.bias is None:
            return
        t0 = self._tick()
        B, Fb, _ = self.bias.evaluate(step, self.state, checkpoint)
        self.B, self.Fb = B, Fb
        self._tock("bias", t0)

    def _bias_commit(self, step):
        if self.bias is not None:
            t0 = self._tick()
            self.bias.commit(step)
            self._tock("bias", t0)

    def _checkpoint_due(self, n):
        cfg = self.config
        return self.dir is not None and ((cfg.checkpoint_interval and n % cfg.checkpoint_interval == 0)
                                         or n == cfg.steps)

    def _evaluate(self, rebuild):
        t0 = self._tick()
        E, F, _ = self.forces(self.state, rebuild=rebuild)
        self.E, self.F = E, F
        self._tock("forces", t0)

    # ------------------------------------------------------------------ timing
    def _tick(self):
        if self.stats is None:
            return 0.0
        if self.state.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.state.device)
        return time.perf_counter()

    def _tock(self, key, t0):
        if self.stats is not None:
            self.stats.times[key] += self._tick() - t0

    # ------------------------------------------------------------------ start
    def _fresh_start(self):
        import torch

        st = self.state
        kt = st.kt_atom()
        m = st.masses
        if self.config.init == "free" and self.P > 1:
            Q = to_modes(self.C, st.q)
            xi = normals(self.keys, self.config.seed, INIT_POSITIONS, 0, hashed=True)
            w = torch.where(self.omega > 0, self.omega, torch.ones_like(self.omega))
            sd = torch.sqrt(self.P * kt[None, :] / (m[None, :] * w * w))
            sd[0] = 0.0
            Q.addcmul_(xi, sd[..., None])
            st.q.copy_(from_modes(self.C, Q))
        Pm = normals(self.keys, self.config.seed, INIT_MOMENTA, 0, hashed=True) * \
            torch.sqrt(m * self.P * kt)[None, :, None]
        st.p.copy_(from_modes(self.C, Pm))
        st.step = 0
        self._evaluate(rebuild=True)
        if self.bias is not None:  # startup: one evaluation and one update at step 0
            self.bias.setup(st, self.config.timestep, restart=False)
            self._bias_eval(0, checkpoint=False)
        self._check_finite(None, startup=True)
        self._bias_commit(0)

    def _restore(self, path):
        import torch

        arrays, meta = ckpt.load(path)
        saved = PIMDConfig.from_dict(meta["config"])
        bad = saved.mismatches(self.config)
        if bad:
            raise ValueError(f"the checkpoint in {path.parent} was written with a different {', '.join(bad)}; "
                             "use a new checkpoint_dir for a different run")
        failed = {int(k): int(v) for k, v in meta.get("failed", {}).items()}
        alive = [w for w, i in enumerate(self.all_ids) if i not in failed]
        st = self.state.select(alive)
        dev = st.device
        if not np.array_equal(arrays["walker_ids"], st.walker_ids):
            raise ValueError("the checkpoint's walkers do not match this run's")
        for name in ("q", "p"):
            getattr(st, name).copy_(torch.as_tensor(arrays[name], device=dev))
        st.image = torch.as_tensor(arrays["image"], device=dev)
        st.step = int(meta["step"])
        self.state = st
        for wid, step in failed.items():
            self.failed[wid] = (step, None, None)
        self._setup()
        self.heat_atom_base = torch.as_tensor(arrays["heat_base"], device=dev)
        self.heat_atom = torch.as_tensor(arrays["heat_atom"], device=dev)
        self.E = torch.as_tensor(arrays["energy"], device=dev)
        self.F = torch.as_tensor(arrays["forces"], device=dev)
        ckpt.truncate_outputs({str(self.dir / k): v for k, v in meta.get("outputs", {}).items()})
        if self.bias is not None:
            files = {f.name: f for f in (path / "files").iterdir()} if (path / "files").is_dir() else {}
            self.bias.restore(files, meta.get("bias_outputs", {}), st.step, st, self.config.timestep)
            self.B = torch.as_tensor(arrays["bias_energy"], device=dev)  # the bootstrap's forces are discarded
            self.Fb = torch.as_tensor(arrays["bias_forces"], device=dev)
        self.forces.rebuild(st, wrap=False)
        if self.stats is not None:
            self.stats.restarted_from = st.step

    # ------------------------------------------------------------------ checks and output
    def _check_finite(self, snapshot, startup=False):
        import torch

        st = self.state
        bad_atom = ~torch.isfinite(self.F).all(-1).all(0) | ~torch.isfinite(self.Fb).all(-1)
        bad = st.walker_sum(bad_atom.to(torch.float64)) > 0
        bad |= ~torch.isfinite(self.E).all(0) | ~torch.isfinite(self.B)
        if not bool(bad.any()):
            return
        walkers = torch.nonzero(bad).flatten().tolist()
        if startup:
            raise ValueError(f"non-finite energy or forces at the start for walker ids "
                             f"{[int(st.walker_ids[w]) for w in walkers]}")
        self._drop(walkers, snapshot)

    def _log(self):
        st = self.state
        est = estimators(st, self.E, self.F, self.heat, None if self.bias is None else self.B)
        rows = np.zeros(st.W, dtype=LOG_DTYPE)
        rows["step"] = st.step
        rows["time"] = st.step * self.config.timestep
        host = {k: v.detach().cpu().numpy() for k, v in est.items()}
        for k in FIELDS:
            rows[k] = host[k]
        for w in range(st.W):
            wid = int(st.walker_ids[w])
            self.logs[wid].append(rows[w])
            if self.dir is not None:
                self._append_log(wid, rows[w])

    def _log_path(self, wid):
        return self.dir / f"walker_{wid}" / _LOG_NAME

    def _append_log(self, wid, row):
        path = self._log_path(wid)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# " + " ".join(LOG_DTYPE.names) + "\n")
        with open(path, "a") as f:
            f.write(" ".join(str(int(row[n])) if n == "step" else repr(float(row[n])) for n in LOG_DTYPE.names) + "\n")

    def _frame(self):
        st = self.state
        rg = radius_of_gyration(st).cpu().numpy()
        x = (st.q if self.config.beads_in_trajectory else st.centroid()[None]).cpu().numpy()
        for w in range(st.W):
            a0, a1 = st.offsets[w], st.offsets[w + 1]
            wid = int(st.walker_ids[w])
            self.frames[wid].append(x[:, a0:a1] if self.config.beads_in_trajectory else x[0, a0:a1])
            self.rg_frames[wid].append(rg[a0:a1])
            self.frame_steps[wid].append(st.step)

    def _checkpoint(self):
        st = self.state
        outputs = {}
        for wid in self.all_ids:
            p = self._log_path(wid)
            if p.exists():
                outputs[str(p.relative_to(self.dir))] = p.stat().st_size
        arrays = {"q": st.q, "p": st.p, "masses": st.masses, "image": st.image, "cells": st.cells,
                  "temperature": st.temperature, "energy": self.E, "forces": self.F, "heat": self.heat,
                  "heat_base": self.heat_atom_base, "heat_atom": self.heat_atom,
                  "bias_energy": self.B, "bias_forces": self.Fb}
        arrays = {k: v.detach().cpu().numpy() for k, v in arrays.items()}
        arrays.update(numbers=st.numbers, pbc=st.pbc, walker_ids=st.walker_ids, offsets=st.offsets)
        meta = {"config": self.config.to_dict(), "outputs": outputs,
                "failed": {str(k): int(v[0]) for k, v in self.failed.items()}}
        files = None
        if self.bias is not None:
            meta["bias_outputs"] = self.bias.outputs()
            meta["bias_last_update"] = st.step
            files = self.bias.snapshots()
        ckpt.save(self.dir, st.step, arrays, meta, files=files, keep=self.keep)

    # ------------------------------------------------------------------ main loop
    def execute(self):
        cfg = self.config
        t_start = time.perf_counter()
        self.E = self.F = None
        path = None if self.dir is None else ckpt.latest(self.dir)
        if path is not None:
            self._restore(path)
        else:
            self._fresh_start()
            if cfg.log_interval:
                self._log()
            if cfg.trajectory_interval:
                self._frame()
        h = 0.5 * self.dt
        while self.state.step < cfg.steps and self.state.W:
            st = self.state
            n = st.step + 1
            snapshot = (st.q.clone(), st.p.clone())
            t0 = self._tick()
            self._o_step(2 * n)
            self._kick(h)
            free_ring_step(self.C, st.q, st.p, self.coeff)
            self._tock("propagation", t0)
            t0 = self._tick()
            rebuild = bool(self.forces.skin_bound(st) >= self.skin)
            self._tock("neighbours", t0)
            self._evaluate(rebuild)
            self._bias_eval(n, self._checkpoint_due(n))
            t0 = self._tick()
            self._kick(h)
            self._o_step(2 * n + 1)
            st.step = n
            self._tock("propagation", t0)
            self._check_finite(snapshot)
            if not self.state.W:
                break
            self._bias_commit(n)
            t0 = self._tick()
            last = n == cfg.steps
            if cfg.log_interval and (n % cfg.log_interval == 0 or last):
                self._log()
            if cfg.trajectory_interval and n % cfg.trajectory_interval == 0:
                self._frame()
            if self._checkpoint_due(n):
                self._checkpoint()
            self._tock("io", t0)
            if self.stats is not None:
                self.stats.steps += 1
        if self.stats is not None:
            self.stats.rebuilds = self.forces.rebuilds
            self.stats.force_retries = self.forces.retries
            self.stats.force_batches = self.forces.n_parts
            self.stats.times["total"] = time.perf_counter() - t_start
        return self._results()

    def _results(self):
        from ase import Atoms  # noqa: F401 - ASE is required by the structure inputs anyway

        st = self.state
        q = st.q.detach().cpu().numpy()
        p = st.p.detach().cpu().numpy()
        out = []
        for i, at in enumerate(self.items):
            wid = self.all_ids[i]
            a = at.copy()
            a.calc = None
            failed = wid in self.failed
            if failed:
                step, qb, pb = self.failed[wid]
            else:
                w = int(np.nonzero(st.walker_ids == wid)[0][0])
                a0, a1 = st.offsets[w], st.offsets[w + 1]
                step, qb, pb = st.step, q[:, a0:a1], p[:, a0:a1]
            if qb is not None:
                a.set_masses(self.masses[i])
                a.positions = qb.mean(0)
                a.set_momenta(pb.mean(0))
            log = np.array(self.logs[wid], dtype=LOG_DTYPE)
            if self.dir is not None and self._log_path(wid).exists():
                log = read_log(self.dir, wid)
            n = len(at)
            shape = (0, self.P, n, 3) if self.config.beads_in_trajectory else (0, n, 3)
            out.append(PIMDResult(
                atoms=a, beads=qb if qb is not None else np.repeat(at.positions[None], self.P, 0),
                bead_momenta=pb if pb is not None else np.zeros((self.P, n, 3)), log=log,
                trajectory=np.array(self.frames[wid]) if self.frames[wid] else np.zeros(shape),
                trajectory_steps=np.array(self.frame_steps[wid], dtype=np.int64),
                rgyr=np.array(self.rg_frames[wid]) if self.rg_frames[wid] else np.zeros((0, n)),
                steps=int(step), failed=failed, config=self.config.to_dict()))
        return out


def _atom_ids(st):
    """Walker id of every atom ``[A]`` (int64 tensor)."""
    import torch

    return torch.as_tensor(st.walker_ids, dtype=torch.int64, device=st.device)[st.walker]


def read_log(checkpoint_dir, walker_id) -> np.ndarray:
    """The whole log of walker ``walker_id`` of a checkpointed run (:data:`LOG_DTYPE`), across restarts."""
    path = Path(checkpoint_dir) / f"walker_{int(walker_id)}" / _LOG_NAME
    rows = [line.split() for line in path.read_text().splitlines() if line and not line.startswith("#")]
    out = np.zeros(len(rows), dtype=LOG_DTYPE)
    for j, r in enumerate(rows):
        out[j] = tuple(int(r[0]) if k == 0 else float(r[k]) for k in range(len(LOG_DTYPE.names)))
    return out

