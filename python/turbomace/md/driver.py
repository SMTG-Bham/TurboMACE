"""Batched molecular dynamics driving the TurboMACE engine directly.

Structures (or replicas of one structure) are packed into batches on the model's device and every
step evaluates a whole batch in one engine call. Unlike a relaxation, every structure runs the same
number of steps, so a batch never changes while it runs: structures wait in a host-side queue, a
batch is filled up to the atom budget, runs to the end and is returned, then the next one starts.

The host needs a step's results only to decide whether the Verlet-skin neighbour list must be rebuilt
(:func:`turbomace.neighbors.skin_bound`, TurboMACE's own lists) and whether the previous evaluation produced a
non-finite energy or force. On CUDA, steps run ahead in speculative chunks with one sync per chunk (``TM_MD_SYNC``,
see ``_run``); a chunk in which a check fails is undone and taken again one sync per step, with the same integrator.
The selective stretch check can change neighbour rebuilds and hence rounding. Logged quantities and frames go to the host
asynchronously and become valid at the next sync.

The dynamics is an ensemble object (:mod:`turbomace.md.ensembles`: ``NVE()``, ``NVT(thermostat)``,
``NPT(thermostat, barostat)``) whose components act at fixed stages of the velocity-Verlet step
(:mod:`turbomace.md.stepper`, shared with the multi-GPU path); the formulas are in
:mod:`turbomace.md.integrators`, written from the papers cited there.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

from .. import _core
from .._batching import (_atom_budget, _element_groups, _halved_budget,
                         _is_device_oom, _set_present_elements, _structure_list, _validate_batch_limits)
from .._host_tiling import HostModel, before_offload, may_cut, starts_cut
from .._driver_graph import EngineReserve
from .._env import env_off, env_set
from .._evaluation import BatchedEvaluator, make_evaluator
from .._segsum import Segments
from .._threads import omp_threads
from .._simulation import BatchGeometry, _SimulationConfig, driver_kind, has_constraints, state_device, sync_interval
from .._stress import voigt6
from ..neighbors import AUTO_SKIN_ATOMS, _mp_program, call_atoms, check_skin, packed_skin, resolve_skin, skin_bound
from ..neighbors import skin_bound_host
from . import integrators as integ
from .ensembles import NVE, NVT, as_ensemble
from . import _multistep
from .stepper import MDState, MDStepper
from .schedule import KtSchedule, resolve as resolve_schedule, target_at, warn_unfollowed
from ._stepgraph import StepGraph, fused_max_atoms, md_backend, split_blocks
from .thermostats import Bussi, Langevin
from .qtb import AdaptiveQTB, BathState, QTB
from .component import RestartableBath

LOG_DTYPE = np.dtype([("step", np.int64), ("energy", np.float64), ("kinetic", np.float64),
                      ("temperature", np.float64), ("pressure", np.float64), ("volume", np.float64),
                      ("conserved", np.float64), ("target_temperature", np.float64)])

# with MD(model, log_stress=True).run(...): also the stress tensor (GPa, kinetic plus virial, -trace/3 = pressure)
LOG_STRESS_DTYPE = np.dtype(LOG_DTYPE.descr + [("stress", np.float64, (3, 3))])


def _is_committee(model):
    """Whether the run's potential is a :class:`turbomace.committee.Committee` (its log has ``force_dev``)."""
    # A plain model cannot add committee diagnostics. Keep the lazy
    # committee import for composites, subclasses and user adapters.
    from ..model import TurboMACE

    if type(model) is TurboMACE:
        return False
    from ..committee import Committee

    return isinstance(model, Committee)


def _log_array(rows, stress, hma=False, qtb=False, force_dev=False, bias=False, bias_fields=(), fast=False):
    """Restore the stress tensor and optional estimator columns in the structured log."""
    dtype = LOG_STRESS_DTYPE if stress else LOG_DTYPE
    if hma:
        from .hma import HMA_FIELDS

        dtype = np.dtype(dtype.descr + list(HMA_FIELDS))
    if qtb:
        dtype = np.dtype(dtype.descr + [("qtb_fdt", np.float64)])
    if force_dev:  # a Committee: the largest per-atom force deviation of the members
        dtype = np.dtype(dtype.descr + [("force_dev", np.float64)])
    if fast:  # MD(..., fast_model=...): the relative error of the fast model's forces
        dtype = np.dtype(dtype.descr + [("fast_error", np.float64)])
    if bias:  # a PLUMED bias: its energy (the energy column is the model's; conserved includes both)
        dtype = np.dtype(dtype.descr + [("bias", np.float64)])
    if bias_fields:
        dtype = np.dtype(dtype.descr + [(f, np.float64) for f in bias_fields])
    if stress:
        return np.array([tuple(r[:8]) + (np.reshape(np.asarray(r[8:17], dtype=np.float64), (3, 3)),)
                         + tuple(r[17:]) for r in rows], dtype=dtype)
    return np.array([tuple(r) for r in rows], dtype=dtype)


@dataclass
class MDResult:
    """Outcome of one structure.

    Attributes
    ----------
    atoms : ase.Atoms
        Final structure with velocities and a ``SinglePointCalculator`` holding the final energy,
        forces and (fully periodic structures) the potential stress. Positions are not wrapped
        into the cell. A failed structure is returned with its input geometry and velocities.
    energy : float
        Final potential energy in eV (NaN if ``failed``). After ``CRescale`` or ``BerendsenBarostat``
        rescales the cell, the calculator uses the resulting geometry. The last log row still
        reports the energy used for integration, which can differ from this value.
    failed : bool
        The structure blew up: a non-finite energy or force, positions non-finite or beyond 1e7 Angstrom,
        or an atom moving more than 10 Angstrom in one step (``|v| dt``; finite energies do not save such
        a run). Also set when it alone did not fit in device memory. A warning names the reason.
    steps : int
        Steps completed (the number of the last step completed: with ``run(..., first_step=N)`` it counts the
        earlier call's ``N`` too, as after a ``domains=`` resume).
    log : numpy.ndarray
        Structured array with fields ``step``, ``energy`` (potential, eV), ``kinetic`` (eV),
        ``temperature`` (K) and ``pressure`` (GPa, with the kinetic term; NaN unless the
        structure is periodic in all three directions), ``volume`` (Angstrom^3, NaN unless periodic) and
        ``conserved`` (eV: potential plus kinetic energy plus the thermostat's and barostat's extended-system
        energy, :meth:`turbomace.md.component.Component.energy`; constant up to integration error for NVE and
        Nose-Hoover chains. With ``track_heat=True`` the stochastic thermostat also contributes its accumulated
        heat, starting at zero on a fresh call), every ``log_interval``
        steps and at the last step (and step 0 of a fresh start). With ``MD(model, log_stress=True).run(...)`` also
        ``stress`` (3x3, GPa: ``(W - sum m v v^T)/V`` with ``W = dE/dstrain``, the bond constraints' virial included
        under a barostat; ``-trace/3`` is ``pressure``; NaN where the pressure is). With ``MD(model, hma=HMA(...))``
        also ``energy_hma`` (eV), ``pressure_hma`` (GPa) and ``hma_fdr`` (eV), the harmonically mapped averaging
        estimators for crystals (:class:`turbomace.md.HMA`). With :class:`turbomace.md.AdaptiveQTB`,
        ``qtb_fdt`` is the RMS fluctuation-dissipation residual of the latest completed noise segment. With a
        :class:`turbomace.committee.Committee` as the model, ``force_dev`` (eV/Angstrom) is the largest per-atom
        deviation of the members' forces. With ``MD(model, fast_model=...)``, ``fast_error`` is
        ``|F_model - F_fast| / |F_model|`` over the structure's mass-weighted forces at this step.
    trajectory : numpy.ndarray or None
        Positions ``(frames, n, 3)`` every ``trajectory_interval`` steps, or ``None``.
    trajectory_steps : numpy.ndarray or None
        The step of every frame.
    domain : turbomace.domain_decomposition.DomainSystem or None
        With ``domains``: this rank's part of the run (its atoms in ``domain.atoms``), also when nothing is
        gathered.
    symmetry_kept : bool or None
        Only for a structure run with :class:`turbomace.constraints.FixSymmetry`: whether its operations still map
        the final structure within ``symprec`` (``None`` otherwise, or for a failed structure).
    space_group_start, space_group_end : tuple or None
        Only with ``FixSymmetry`` and moyopy installed: ``(number, symbol)`` of the start and the final structure
        (:func:`turbomace.constraints.space_group`).
    exchange : dict or None
        Only for a member of a replica-exchange group (``run(..., exchange=ReplicaExchange(...))``): ``group`` (its
        index in the groups), ``members`` (structure indices), ``temperatures`` (the ladder in K, ascending) and,
        per neighbouring pair of the ladder, ``attempts``, ``accepted`` and ``acceptance``, and the exchange balance
        (:mod:`turbomace.md.exchange`): ``downhill`` (attempts with ``D > 0``), ``uphill_acceptance`` (the summed
        ``exp(D)`` of the attempts with ``D < 0``, equal to ``downhill`` within error at equilibrium) and
        ``balance_z`` (their difference over its standard error from block sums; ``nan`` before two whole blocks).
        The same dict for every member of the group.
    stopped : bool
        Its PLUMED input asked to stop (a ``COMMITTOR`` reaching its basin) at step ``steps``, which ended this
        structure there, not failed: ``atoms``, ``energy``, ``bias`` and the log are its state at that step (#850).
    """

    atoms: object
    energy: float
    failed: bool
    steps: int
    log: np.ndarray
    trajectory: Optional[np.ndarray] = None
    trajectory_steps: Optional[np.ndarray] = None
    domain: Optional[object] = None
    symmetry_kept: Optional[bool] = None
    space_group_start: Optional[tuple] = None
    space_group_end: Optional[tuple] = None
    exchange: Optional[dict] = None  # replica exchange: the structure's group, ladder and acceptances
    bias: Optional[float] = None  # run(..., bias=PlumedBias(...)): the bias energy (eV) at the last step
    stopped: bool = False  # its PLUMED input asked to stop (COMMITTOR) at step `steps`, which ended it there (#850)


@dataclass
class MDStats:
    """Performance counters from one :meth:`MD.run` call."""

    steps: int = 0
    atom_steps: int = 0
    rebuilds: int = 0
    skin: float = 0.0  # the Verlet skin of the last batch in Angstrom: the one given, or what "auto" chose
    host_syncs: int = 0
    oom_retries: int = 0
    replays: int = 0  # speculative chunks undone and taken again one sync per step (TM_MD_SYNC)
    graph_chunks: int = 0  # speculative chunks run on the captured step graphs (TM_MD_GRAPH)
    batches: int = 0
    wall: float = 0.0
    max_atoms: int = 0
    batch_atoms: List[int] = field(default_factory=list)
    graph_captures: int = 0  # successful integrator graph sets, including after re-batching
    graph_fallbacks: int = 0
    graph_setup_seconds: float = 0.0  # first begin, including warm-up and failed attempts
    graph_steps: int = 0  # pre-half launches, including later rollback
    graph_undone_steps: int = 0  # individual steps discarded from the snapshot ring
    graph_post_steps: int = 0  # a failed pre-step check can skip the post half
    fused_pre_steps: int = 0  # launches in replay, excluding capture and warm-up
    fused_post_steps: int = 0
    full_evaluations: int = 0  # with fast_model: evaluations of the model itself, including undone steps

    @property
    def atom_steps_per_s(self) -> float:
        return self.atom_steps / self.wall if self.wall > 0 else float("nan")


@dataclass
class MDFrame:
    """What ``callback`` receives at a log step: host arrays over the structures of one batch."""

    step: int
    indices: List[int]
    energy: np.ndarray
    kinetic: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    volume: Optional[np.ndarray] = None
    conserved: Optional[np.ndarray] = None
    target_temperature: Optional[np.ndarray] = None  # the thermostat target (K) of this step
    bias: Optional[np.ndarray] = None  # run(..., bias=...): the bias energy (eV); energy is the model's


@dataclass
class _Item:
    index: int
    numbers: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    kt: float
    dof: int
    sid: int = 0  # structure id: initial-velocity stream and noise keys
    cell_ref: Optional[np.ndarray] = None  # the input cell (anisotropic NpT keeps the box's orientation to it)
    steps_done: int = 0
    comp_state: Optional[list] = None  # per ensemble component: {name: this structure's rows} (state_tags)
    rng_state: Optional[torch.Tensor] = None  # generator before an interrupted single-structure step
    eval_state: Optional[tuple] = None  # retained host energy/forces/virial/volume for NpT retry
    final_only: bool = False  # the last step committed, retry just its calculator readout
    schedule: Optional[tuple] = None  # (start kt, end kt (eV), hold, length) of a moving target temperature
    cons: list = field(default_factory=list)  # [(constraint, data)] (turbomace.constraints)
    com: bool = True  # fix_com applies (no constraint anchors the structure)
    hma_ref: Optional[np.ndarray] = None  # lattice sites (n, 3) with hma=HMA(...)
    log: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    frame_steps: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.numbers)


class _Batch(MDState):
    """Packed state of a batch on the device; atoms grouped by system, in system order."""

    native_com = False  # whether remove_com_velocity runs the native CPU loop

    def __init__(self, items, dev, species_of, cfg):
        fix_com = cfg["fix_com"]
        real = self.real = cfg.get("real", torch.float64)  # float32 on mps (Metal)
        geometry = BatchGeometry(items, dev, species_of, real)
        self.items, self.counts = geometry.items, geometry.counts
        self.S = S = geometry.S
        self.n_atoms = geometry.n_atoms
        self.species, self.pos = geometry.species, geometry.pos
        self.md_backend = md_backend(self.pos.device)
        cat = np.concatenate
        t = lambda a, dt=real: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
        counts = np.asarray(self.counts, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        # A single CUDA NVE system starts with host-resident masses and a
        # constant zero system index. Upload each final dtype directly to
        # avoid initialising torch conversion and reciprocal kernels.
        host_setup = (S == 1 and self.pos.is_cuda and torch.version.hip is None
                      and real == torch.float64 and type(cfg.get("ensemble")) is NVE
                      and 0 < self.n_atoms <= 32768 and not env_off("TM_MD_FUSED")
                      and torch.cuda.get_device_capability(dev) == (10, 0))
        if host_setup:
            self.system = t(np.zeros(self.n_atoms, dtype=np.int64), torch.int64)
            self.system32 = t(np.zeros(self.n_atoms, dtype=np.int32), torch.int32)
        else:
            self.system, self.system32 = geometry.system_indices(counts, dev)
        if real != torch.float64:  # float32 positions carry their rounding (stepper.compensated_drift)
            host = cat([it.positions for it in items])
            self.pos_lo = t(host - self.pos.cpu().numpy().astype(np.float64))
            self.pos_ver = self.pos._version
        self.vel = t(cat([it.velocities for it in items]))
        self.native_com = integ.on_host(self.vel)
        mass = cat([it.masses for it in items])
        self.mass = t(mass)
        if host_setup:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                self.inv_mass = t(np.reciprocal(mass, dtype=np.float64))
        else:
            self.inv_mass = 1.0 / self.mass
        # atoms are sorted by system: the segments come from the host offsets (no sort)
        self._segments = Segments(self.system, S, offsets=t(self.offsets, torch.int64))
        self.md_reduction = None
        if host_setup and self.segments.offsets is not None:
            from .. import _core

            if hasattr(_core, "md_sum"):
                self.md_reduction = torch.empty(256, dtype=torch.uint8, device=dev)
        self.total_mass = _nve_sum(self, self.mass)
        self.cell = geometry.cell
        self.cell_ref = t(np.stack([it.cell if it.cell_ref is None else it.cell_ref for it in items]))
        pbc = np.stack([it.pbc for it in items])
        self.pbc = geometry.pbc
        periodic = pbc.all(1)
        self.any_periodic = bool(periodic.any())
        vol = np.array([abs(np.linalg.det(it.cell)) if p else np.nan for it, p in zip(items, periodic)])
        self.volume = t(vol)
        self.kt = t([it.kt for it in items])
        if any(it.schedule is not None for it in items):  # a moving target temperature
            sch = [it.schedule if it.schedule is not None else (it.kt, it.kt, 0, 1) for it in items]
            self.kt_schedule = KtSchedule(*([s[q] for s in sch] for q in range(4)), dev, real)
        self.dof = t([it.dof for it in items])
        self.chi_mask = t(integ.chi_square_mask(self.counts, [it.dof for it in items]))
        self.fix_com = fix_com
        self.dt, self.timestep, self.seed = cfg["dt"], cfg["timestep"], cfg["seed"]
        self.hash_noise, self.gen = cfg["hash_noise"], None
        # counter-based noise (noise="hash"): per-atom keys, the atom's index in its structure, its structure's
        # size and degrees of freedom, and each system's key
        idx = np.concatenate([np.arange(n) for n in counts]) if S else np.zeros(0, dtype=np.int64)
        sid = np.repeat([it.sid for it in items], counts)
        self.keys = t((sid.astype(np.int64) << 32) + idx, torch.int64)
        self.flat = t(idx, torch.int64)
        self.n_per_atom = t(np.repeat(counts, counts), torch.int64)
        self.dof_per_atom = t(np.repeat([it.dof for it in items], counts), torch.int64)
        self.sys_keys = t([it.sid for it in items], torch.int64)
        self.step = items[0].steps_done
        self.energy = t([np.nan]) if host_setup else torch.full((S,), float("nan"), dtype=real, device=dev)
        self.node_energy = None  # float32 state: the per-atom energies of a log step (summed on the host, record)
        self.forces = torch.zeros_like(self.pos)
        self.W = None
        self.bad = torch.zeros(S, dtype=torch.bool, device=dev)
        self.none_bad = self.bad  # the answer of _bad_of for finite results on the CPU: never written in place
        self.x0, self.v0 = torch.empty_like(self.pos), torch.empty_like(self.vel)
        self.x0_lo = None if self.pos_lo is None else torch.zeros_like(self.pos_lo)
        self.nl = None
        self.logs: list = []    # (step, host tensor (S, 4)) valid after the next sync
        self.frames: list = []  # (step, host tensor (N, 3))
        # Plain NVE with fix_com=False has no COM projection. A zero mask
        # would needlessly exclude the fused CUDA pre-step.
        if not (host_setup and not fix_com) and any(not it.com for it in items):
            self.com_mask = t([1.0 if it.com else 0.0 for it in items])
        if cfg.get("hma") is not None:  # harmonically mapped averaging: lattice sites, N and 3 (N - 1)
            self.hma_ref = t(cat([it.hma_ref for it in items]))
            self.hma_n = t(counts)
            self.hma_dims = t(3.0 * np.maximum(counts - 1, 0))
        from ..constraints import BatchConstraints

        self.constraints = BatchConstraints.build([it.cons for it in items], self.offsets, S, dev, self.inv_mass,
                                                  self.mass)
        if self.constraints is not None:  # start on the constraint surface with tangent velocities
            self.constraints.adjust_positions(self, self.pos.clone(), self.pos)
            self.constraints.project(self, self.vel, self.pos)
        self.comps = cfg["ensemble"].components
        self.native_bias = None
        if cfg.get("native_bias") is not None:
            native = cfg["native_bias"]
            self.native_bias = native.bind(self)
            self.comps = [*self.comps, native]
        self.comp_state = [c.init_state(self) for c in self.comps]
        for k, c in enumerate(self.comps):  # requeued structures bring their rows back
            for j, it in enumerate(items):
                if it.comp_state is None:
                    continue
                for name, tag in c.state_tags.items():
                    if tag == "step":  # scratch inside one step: made again by init_state
                        continue
                    rows = self.offsets[j], self.offsets[j + 1]
                    dst = self.comp_state[k][name]
                    src = torch.as_tensor(it.comp_state[k][name], device=dev, dtype=dst.dtype)
                    if tag == "sys":
                        dst[j] = src
                    else:
                        dst[rows[0]:rows[1]] = src
        if cfg.get("exchange_index") is not None:  # replica exchange: targets from the exchanger's state
            from .exchange import _ExchangeTargets

            self.kt_schedule = _ExchangeTargets(cfg["exchange_index"])

    def remove_com_velocity(self):
        """Use the fused step's summation order for eligible eager projections, and the native loop on the CPU."""
        core = self.md_backend
        if core is None and self.native_com:
            _core._md_remove_com(self.vel.numpy(), self.mass.numpy(), self.system.numpy(), self.total_mass.numpy(),
                                 None if self.com_mask is None else self.com_mask.numpy())
            return
        offs = self.segments.offsets
        if (self.com_mask is not None or offs is None or self.segments.perm is not None
                or self.real != torch.float64 or not hasattr(core, "md_com")):
            return super().remove_com_velocity()
        stream = torch.cuda.current_stream(self.pos.device).cuda_stream
        mass, total, vel = self.mass.data_ptr(), self.total_mass.data_ptr(), self.vel.data_ptr()
        blocks = split_blocks(self)
        if blocks > 1:
            sums = self.vel.new_empty(3 * blocks)
            core.md_com_split(self.n_atoms, mass, total, vel, sums.data_ptr(), stream)
        elif max(self.counts) <= fused_max_atoms(self.pos.device):
            core.md_com(self.S, offs.data_ptr(), mass, total, vel, stream)
        else:
            super().remove_com_velocity()

    def set_cell(self, cell, volume):
        self.cell.copy_(cell)
        if self.static_cell:  # the volume is a step graph's static buffer
            self.volume.copy_(volume)
        else:
            self.volume = volume

    def trial_energy(self, pos, cell):
        return self._trial(self, pos, cell)  # set by the driver (_BatchedMDRun.run_batch)

    def trial_derivatives(self, pos, cell):
        return self._trial(self, pos, cell, derivatives=True)

    def request_forces(self, which):
        pend = getattr(self, "forces_pending", None)
        self.forces_pending = which if pend is None else pend | which

    def save_comp_state(self, j):
        """Host copies of system ``j``'s rows of the components' state."""
        out = []
        for c, st in zip(self.comps, self.comp_state):
            sl = slice(self.offsets[j], self.offsets[j + 1])
            out.append({name: (st[name][j] if tag == "sys" else st[name][sl]).cpu().numpy().copy()
                        for name, tag in c.state_tags.items() if tag != "step"})
        return out


DEFAULT_ENSEMBLE = NVT(Langevin(friction=0.01))


class MD(_SimulationConfig):
    """Reusable molecular dynamics configuration for batched or distributed execution.

    Construct once and call ``run`` for independent inputs. Options are read-only;
    model paths load lazily once. Calls sharing a native model run sequentially.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded model or a ``.tmace`` path (loaded with the load options below: CPU fp64 by default).
    ensemble : turbomace.md.Ensemble, optional
        The dynamics, built from the classes of :mod:`turbomace.md`: ``NVE()`` (velocity Verlet),
        ``NVT(thermostat)`` with ``Langevin(friction)`` (BAOAB; the default is ``NVT(Langevin(friction=0.01))``),
        ``Bussi(tau)`` (stochastic velocity rescaling), ``Berendsen(tau)`` or ``Andersen(collision_frequency)``,
        and ``NPT(thermostat, CRescale(pressure, compressibility, tau, anisotropic))`` (stochastic cell rescaling)
        or ``NPT(thermostat, BerendsenBarostat(pressure, compressibility, tau, mode))`` (weak coupling, for
        equilibration; fully periodic structures). Each class documents its parameters and units.
    timestep : float, optional
        Time step in fs (default 1).
    seed : int, optional
        Seed of the initial velocities (per structure) and of the thermostat noise (per batch).
    fix_com : bool, optional
        Remove each system's centre-of-mass momentum from the initial velocities and after every
        Langevin noise step, and keep it zero through Andersen collisions (default ``True``); the
        temperature then uses ``3n - 3`` degrees of freedom instead of ``3n``. It does not act on a structure anchored
        by a constraint (fixed atoms, lines, planes, a spring to a point).
    constraints : "auto", None, list or list of lists, optional
        Constraints and restraints (:mod:`turbomace.constraints`: ``FixAtoms``, ``FixCom``, ``FixCartesian``,
        ``FixedLine``, ``FixedPlane``, ``FixBondLengths`` and ``FixInternals`` (RATTLE), ``Hookean``,
        ``ExternalForce``): ``"auto"``
        (default) converts each structure's ``atoms.constraints`` (``ValueError`` for one without an equivalent),
        ``None`` or ``[]`` uses none, a list applies to every structure, and a list of lists (one per structure)
        gives each its own. The temperature and the thermostats count ``3n`` minus the constrained degrees of
        freedom (with ``fix_com``, minus the translations the constraints leave free). Position and bond
        constraints work with supported barostats and ``domains``; see the constraints guide for exclusions.
    skin : float or "auto", optional
        Verlet skin in Angstrom: the neighbour list reaches ``r_max + skin`` and is rebuilt when an atom
        has moved half of it. The default ``"auto"`` is 1.0 on a CUDA model when an engine call of the run
        has under 1024 atoms, and 0.5 otherwise (larger batches, other devices, ``domains``). Eligible
        sparse-output NVE runs on SM100 can select 0.64 for slower systems of 256 to 1023 atoms.
        Periodic runs of most spline models use up to 2.0 on SM80 and SM100, where the skin costs little
        (see the MD guide), and CUDA runs in tiles of 100,000 atoms or more use 0.1. The returned ``stats.skin`` reports
        the value used.
    max_atoms : int, optional
        Atom budget of a batch. Default: from free device memory on CUDA (halved and retried after
        an out-of-memory error), 4096 on the CPU.
    max_systems : int, optional
        Cap on the number of structures in a batch (default unlimited; 1 runs them one at a time).
    log_interval : int, optional
        Log every this many steps (default 10); see :class:`MDResult`.
    log_stress : bool, optional
        Include the kinetic-plus-virial stress tensor in GPa in ``result.log["stress"]`` (default False).
    hma : turbomace.md.HMA, optional
        Also log the harmonically mapped averaging estimators of the potential energy and pressure of a crystal
        (``energy_hma``, ``pressure_hma``, ``hma_fdr``; :class:`turbomace.md.HMA`). Fixed-cell ``NVT`` at a constant
        temperature only, without constraints or ``domains``; not for liquids, diffusing atoms or a crystal near
        melting. Default ``None``: the log and its cost are unchanged.
    fast_model : TurboMACE or Program or str or path-like, optional
        Multiple time stepping: integrate this inexpensive model at every step and add the difference to ``model``
        as an impulse every ``full_every`` steps, the only steps at which ``model`` is evaluated.
        :func:`turbomace.md.fit_fast_model` makes one. The file or program of ``model`` itself leaves out its dispersion
        correction alone, and then no second copy is loaded. The trajectory differs from the ordinary one and depends on
        ``full_every``; check it as you would a time step of ``full_every * timestep`` (see the MD guide). NVE and
        NVT (``Langevin``, ``Bussi``, ``Berendsen``, ``Andersen``, ``NoseHooverChain``) at a fixed cell on one CPU
        or CUDA device, without ``hma``, ``bias``, ``exchange`` or ``domains``. The log, whose energies, pressure
        and forces are those of ``model``, gains ``fast_error`` (:class:`MDResult`).
    full_every : int, optional
        With ``fast_model``: steps from one evaluation of ``model`` to the next (default 1). ``steps``,
        ``first_step`` and ``log_interval`` must be multiples of it.
    trajectory_interval : int, optional
        Keep the positions every this many steps (default 0: none).
    noise : str, optional
        Thermostat random numbers: ``"torch"`` (one ``torch.Generator`` per batch: depends on the batching),
        ``"hash"`` (counter-based, from the seed, the atom and the step: the same on one GPU and over many with
        ``domains``) or ``"auto"`` (default: ``"torch"``, and ``"hash"`` with ``domains``).
    domains : None, "auto", tuple or turbomace.domain_decomposition.Grid, optional
        Run one structure over the ranks of a ``torch.distributed`` job with
        :mod:`turbomace.domain_decomposition` (one GPU per rank, the model loaded on it): ``"auto"`` picks a grid
        of domains, ``(px, py, pz)`` sets it. Every rank calls ``md`` with the same arguments. ``structures`` is
        one fully periodic ``ase.Atoms`` (the same on every rank) or a
        :class:`turbomace.domain_decomposition.DistributedAtoms` (each rank's part, for systems too large to
        replicate). Integrators, logs and results are those of the single-GPU path, and with ``noise="hash"``
        (the default here) the trajectory is the single-GPU one to rounding. See the MD guide (``docs/guide/md.md``).
    gather : bool or "auto", optional
        With ``domains``: gather the final structure (and trajectory frames) on every rank (``True``), keep
        per-rank results only (``False``: ``result.atoms`` is ``None``, ``result.domain`` holds this rank's
        atoms), or gather up to 20 million atoms (``"auto"``).
    halo_buffer_mb : float, optional
        With ``domains``: size of each per-layer exchange buffer (see
        :class:`turbomace.domain_decomposition.DomainSystem`).
    balance : float, optional
        With ``domains``: balance the domains by work
        (:meth:`turbomace.domain_decomposition.DomainSystem.rebalance`) at the start and whenever the measured
        imbalance passes this threshold at a neighbour-list rebuild (e.g. 1.1).
    device, precision, radial, spline_tol, dispersion, elements, spline_mem_budget, num_threads, head : optional
        Options of :func:`turbomace.load` for a model given as a path (``head`` picks one head of a multi-head
        file; ``precision`` defaults to ``"fp32"``
        on Metal, ``"fp64"`` elsewhere). With a loaded model an option that differs from its configuration raises
        ``ValueError``, and with another potential (``SumModel``, ``Electrostatics``, ``MultiGPU``) any option does.
    """

    def __init__(
        self,
        model,
        *,
        ensemble=DEFAULT_ENSEMBLE,
        timestep=1.0,
        seed=0,
        fix_com=True,
        skin="auto",
        max_atoms=None,
        max_systems=None,
        log_interval=10,
        trajectory_interval=0,
        noise="auto",
        domains=None,
        gather="auto",
        halo_buffer_mb=256.0,
        balance=None,
        constraints="auto",
        log_stress=False,
        hma=None,
        fast_model=None,
        full_every=1,
        device=None,
        precision=None,
        radial=None,
        spline_tol=None,
        dispersion=None,
        elements=None,
        spline_mem_budget=None,
        num_threads=None,
        head=None,
    ):
        ensemble = as_ensemble(ensemble)
        if not math.isfinite(full_every) or int(full_every) != full_every or full_every < 1:
            raise ValueError("full_every must be a positive integer")
        if fast_model is None and full_every != 1:
            raise ValueError("full_every needs a fast_model for the steps in between")
        if fast_model is not None:
            _multistep.check_ensemble(ensemble)
            if domains is not None or hma is not None or type(model).__name__ == "MultiGPU":
                raise NotImplementedError("fast_model runs on one device, without domains, MultiGPU or hma")
            _multistep.check_steps(int(full_every), log_interval=log_interval)
        if hma is not None:
            from .hma import HMA

            if not isinstance(hma, HMA):
                raise TypeError("hma must be a turbomace.md.HMA or None")
        if noise not in ("auto", "torch", "hash"):
            raise ValueError("noise must be 'auto', 'torch' or 'hash'")
        if not (math.isfinite(timestep) and timestep > 0):
            raise ValueError("timestep must be positive and finite")
        check_skin(skin)
        if not math.isfinite(log_interval) or int(log_interval) != log_interval or log_interval < 1:
            raise ValueError("log_interval must be a positive integer")
        if (
            not math.isfinite(trajectory_interval)
            or int(trajectory_interval) != trajectory_interval
            or trajectory_interval < 0
        ):
            raise ValueError("trajectory_interval must be a nonnegative integer")
        _validate_batch_limits(max_atoms=max_atoms, max_systems=max_systems)
        options = dict(
            ensemble=ensemble,
            timestep=timestep,
            seed=seed,
            fix_com=fix_com,
            skin=skin,
            max_atoms=max_atoms,
            max_systems=max_systems,
            log_interval=log_interval,
            trajectory_interval=trajectory_interval,
            noise=noise,
            domains=domains,
            gather=gather,
            halo_buffer_mb=halo_buffer_mb,
            balance=balance,
            constraints=constraints,
            log_stress=bool(log_stress),
            hma=hma,
            fast_model=fast_model,
            full_every=int(full_every),
            device=device,
            precision=precision,
            radial=radial,
            spline_tol=spline_tol,
            dispersion=dispersion,
            elements=elements,
            spline_mem_budget=spline_mem_budget,
            num_threads=num_threads,
            head=head,
        )
        self._configure(model, options)

    _run_options = frozenset(
        (
            "steps",
            "temperature",
            "structure_ids",
            "callback",
            "return_stats",
            "checkpoint_dir",
            "checkpoint_interval",
            "trajectory_dir",
            "exchange",
            "first_step",
            "bias",
        )
    )

    def run(
        self,
        structures,
        *,
        steps=1000,
        temperature=300.0,
        structure_ids=None,
        callback=None,
        return_stats=False,
        checkpoint_dir=None,
        checkpoint_interval=0,
        trajectory_dir=None,
        exchange=None,
        first_step=0,
        bias=None,
    ):
        """Run dynamics on fresh inputs using this configuration.

        Every call creates independent velocities, component state, random streams,
        graphs and statistics. ASE inputs are never modified; distributed owned
        buffers retain their existing in-place execution semantics.
        An explicit existing checkpoint directory resumes saved state. Reusing the object
        never resumes the preceding call implicitly.

        Parameters
        ----------
        structures : ase.Atoms or sequence of ase.Atoms
            Structures to run (not modified), at fixed cells; periodic, partially periodic or not.
            Results come back in the same order; a single ``ase.Atoms`` gives a single result. Pass
            copies of one structure for independent replicas.
        temperature : float, Ramp, or a sequence of either, optional
            Target temperature in K (default 300), one value or one per structure. It also sets the
            Maxwell-Boltzmann velocities of structures that carry none. A :class:`~turbomace.md.Ramp`
            (``Ramp(start, end, steps=None, hold=0)``) moves every thermostat's and barostat's target linearly from
            ``start`` to ``end`` with the step number (velocities drawn at ``start``); the log's
            ``target_temperature`` records it. ``conserved`` is not conserved while the target moves.
            ``NoseHooverChain`` and the MTK barostats need a positive ``start`` and ``end``; ``NVE`` has nothing
            that follows a ramp (warns). The target is a function of the step number: a call with ``first_step``
            continues the ramp, and a ``domains=`` run resumed from a checkpoint continues it (the checkpoint
            stores the schedule and refuses another moving one).
        steps : int, optional
            Number of steps (default 1000).
        bias : turbomace.md.NativeBias or turbomace.pimd.PlumedBias, optional
            A NativeBias adds restraints and walls on device collective variables, includes their
            virial in pressure and adds their named columns to the run log. Static restraint and
            wall parameters accept a scalar or one value per structure in input order.

            A PLUMED bias with one input per structure (see :mod:`turbomace.md.plumed`): evaluated on the host at
            every step and updated once per accepted step. The log gains a ``bias`` column (``energy`` is then the
            potential without it, ``conserved`` includes it) and each result a ``bias``. Independent structures
            on one device, without Monte Carlo moves other than ``MonteCarloBarostat``; with ``exchange`` only
            managed inputs (with METAD: parallel-tempering metadynamics, each bias at its temperature); with ``first_step`` only a passthrough bias with ``continuation=True``.
            The rest is refused.
        first_step : int, optional
            Single device: continue a run that has completed ``first_step`` steps (default 0, a fresh run). Steps
            are numbered from ``first_step + 1``, so a :class:`~turbomace.md.Ramp`, counter-based noise
            (``noise="hash"``), log and trajectory steps and step-interval components continue where the earlier
            call stopped; ``result.steps`` and the log count from 0 as in one unbroken run (no row for
            ``first_step`` itself, the earlier call logged it). Pass the earlier call's ``result.atoms``: their
            velocities are taken as they are (no centre-of-mass removal); structures without velocities get them at
            the target temperature of step ``first_step``. A ramp continued this way needs its ``steps`` (not
            ``None``). Use ``noise="hash"``: the ``noise="torch"`` generator is seeded from ``seed`` in each call,
            so a continued call would draw the first call's noise again. Component state (Nose-Hoover chains,
            barostat momenta, Monte Carlo step sizes) starts again with each call. Single-device NVT with GLE, QTB or
            AdaptiveQTB retains the bath state in the endpoint atoms when using counter-based noise. With ``noise="hash"`` and the
            stateless thermostats (Langevin, Bussi, Berendsen, Andersen, GJF, VEC Langevin) two calls give the
            trajectory of one: bit for bit on the CPU engine when the velocities pass through ``ase.Atoms`` unchanged, which stores
            momenta (mass times velocity; for most masses a velocity can change in the last bit, and the runs then
            agree to rounding) and the batch has fewer than 3072 atoms or ``TM_MORTON=0`` is set (larger CPU graphs
            order their atoms by the positions at each neighbour-list build, and the runs then agree to rounding).
            The logged pressure may differ in the last bit (its virial is summed over the second
            call's fresh neighbour list). Not with ``exchange`` or ``domains`` (which resume from ``checkpoint_dir``).
        structure_ids : sequence of int, optional
            The id of each structure's initial-velocity stream (``default_rng([seed, id])``); default
            ``0 .. n-1``. Pass the same ids to give a structure the same velocities in another call or
            another batch split (``turbomace.MultiGPU.md`` does).
        callback : callable, optional
            Called with an :class:`MDFrame` at every log step (one extra host sync per call).
        return_stats : bool, optional
            Also return an :class:`MDStats`.
        checkpoint_dir, checkpoint_interval : optional
            With ``domains``: checkpoint every ``checkpoint_interval`` steps and at the end
            (:func:`turbomace.domain_decomposition.checkpoint`, one file per rank, with ``ensemble.to_dict()`` and
            the components' per-system state and the temperature schedule in ``ensemble.json``). If
            ``checkpoint_dir`` already holds a checkpoint the run resumes from it (any number of ranks) and runs to
            ``steps`` in total, so the same call can be repeated in a chain of jobs (``ValueError`` if the saved or
            the given temperature is a moving ``Ramp`` and they differ); :func:`turbomace.md.checkpoint_ensemble`
            reads the saved ensemble.
        trajectory_dir : str, optional
            With ``domains``: write trajectory frames (every ``trajectory_interval`` steps) to one file per rank
            (:mod:`turbomace.domain_decomposition.traj`) instead of gathering them.
        exchange : turbomace.md.ReplicaExchange, optional
            Temperature replica exchange between the structures: ``ReplicaExchange(interval, groups)``. Each
            group's ladder is its members' ``temperature`` values (constant and positive); a group always runs in
            one batch (and on one device of a ``MultiGPU``), even beyond ``max_atoms`` or ``max_systems``. The log's
            ``target_temperature`` records the temperature each structure holds, ``result.exchange`` the attempts
            and acceptances per ladder pair. Needs a thermostat; under NpT only with ``CRescale`` or
            ``BerendsenBarostat``; not with ``domains``. See the MD guide.

        Returns
        -------
        list of MDResult or MDResult
            One per input structure, in input order, or one for a single ``ase.Atoms`` (and the stats if
            ``return_stats``). The final structure of each is ``result.atoms``.

        Raises
        ------
        ValueError
            For an ensemble that is not an :class:`turbomace.md.Ensemble` (the old strings included), an NpT ensemble
            with a structure that is not fully periodic, a non-positive or non-finite ``timestep``, negative
            ``steps``, a negative temperature, a ``temperature`` sequence of the wrong length, a negative or
            non-finite ``skin``, a ``log_interval`` below 1, invalid batch limits, or a structure with non-finite
            positions, velocities or cell (invalid thermostat or barostat parameters fail in their constructors).
            Batch limits must be positive integers or ``None``.
        """
        if not math.isfinite(steps) or int(steps) != steps or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if not math.isfinite(first_step) or int(first_step) != first_step or first_step < 0:
            raise ValueError("first_step must be a nonnegative integer")
        first_step = int(first_step)
        if self.fast_model is not None:
            _multistep.check_steps(self.full_every, steps=steps, first_step=first_step)
            if bias is not None or exchange is not None:
                raise NotImplementedError("fast_model does not support bias or exchange")
        native = None
        if bias is not None:
            from .montecarlo import MonteCarloBarostat

            barostat = self.ensemble.barostat
            if isinstance(barostat, MonteCarloBarostat) and (barostat.anisotropic or barostat.aimed):
                raise NotImplementedError("anisotropic or aimed MonteCarloBarostat does not support PLUMED "
                                          "or native biases")
            from .bias import NativeBias
            if isinstance(bias, NativeBias):
                if self.domains is not None or type(self.model).__name__ == "MultiGPU":
                    raise NotImplementedError("native biases require one device per run")
                native, bias = bias, None
        if bias is not None:
            from . import plumed as plumed_mod

            plumed_mod.check_run(self, bias, first_step, exchange)
        if first_step and exchange is not None:
            raise ValueError("first_step is not supported with exchange (the replicas' ladder would start again)")
        if exchange is not None:
            from .exchange import ReplicaExchange

            if not isinstance(exchange, ReplicaExchange):
                raise ValueError(f"exchange must be a turbomace.md.ReplicaExchange, got {exchange!r}")
        if self.hma is not None and self.hma.per_structure and type(self.model).__name__ == "MultiGPU":
            raise NotImplementedError("HMA with one reference per structure is not implemented with MultiGPU; "
                                      "use reference=None (the starting positions) or one reference for all")
        dispatched, result = self._multi_gpu(
            structures,
            dict(
                steps=steps,
                temperature=temperature,
                structure_ids=structure_ids,
                callback=callback,
                return_stats=return_stats,
                checkpoint_dir=checkpoint_dir,
                checkpoint_interval=checkpoint_interval,
                trajectory_dir=trajectory_dir,
                exchange=exchange,
                first_step=first_step,
                bias=bias,
            ),
        )
        if dispatched:
            return result
        if exchange is not None:
            if self.domains is not None:
                raise NotImplementedError("replica exchange with domains= is not implemented (one structure over "
                                          "many GPUs); run the replicas as a batch")
        ensemble = self.ensemble
        timestep = self.timestep
        seed = self.seed
        fix_com = self.fix_com
        skin = self.skin
        max_atoms = self.max_atoms
        max_systems = self.max_systems
        log_interval = self.log_interval
        trajectory_interval = self.trajectory_interval
        noise = self.noise
        domains = self.domains
        gather = self.gather
        halo_buffer_mb = self.halo_buffer_mb
        balance = self.balance
        constraints = self.constraints

        from ase import units

        from .. import constraints as cons_mod

        if isinstance(ensemble.thermostat, QTB):
            if len(ensemble.components) != 1 or exchange is not None:
                raise ValueError("QTB supports constant-temperature NVT without replica exchange")
            if noise == "torch":
                raise ValueError("QTB requires counter-based noise; use noise='auto' or 'hash'")
            noise = "hash"
        elif isinstance(ensemble.thermostat, RestartableBath):
            if first_step and (len(ensemble.components) != 1 or noise == "torch"):
                raise ValueError("continued GLE needs single-device NVT and counter-based noise")
            if noise == "auto":
                noise = "hash"
        if domains is not None and self.hma is not None:
            raise NotImplementedError("hma with domains= is not implemented (single device and MultiGPU only)")
        if domains is not None:
            from ..domain_decomposition.md import _DomainMDRun

            if first_step:
                raise ValueError("first_step is for single-device runs; a domains= run continues from its "
                                 "checkpoint_dir (the same call resumes it)")

            return _DomainMDRun(
                structures,
                self,
                ensemble=ensemble,
                temperature=temperature,
                timestep=timestep,
                steps=steps,
                seed=seed,
                fix_com=fix_com,
                skin=resolve_skin(skin, AUTO_SKIN_ATOMS, False),  # many atoms per rank: "auto" is 0.5
                log_interval=log_interval,
                trajectory_interval=trajectory_interval,
                callback=callback,
                return_stats=return_stats,
                structure_ids=structure_ids,
                noise="hash" if noise == "auto" else noise,
                domains=domains,
                gather=gather,
                halo_buffer_mb=halo_buffer_mb,
                max_atoms=max_atoms,
                max_systems=max_systems,
                checkpoint_dir=checkpoint_dir,
                checkpoint_interval=checkpoint_interval,
                trajectory_dir=trajectory_dir,
                balance=balance,
                log_stress=self.log_stress,
                constraints=constraints if has_constraints(constraints, structures) else None,
            ).run()
        if checkpoint_dir is not None or trajectory_dir is not None or balance is not None:
            raise ValueError(
                "checkpoint_dir, trajectory_dir and balance need domains= (one structure over many GPUs)"
            )
        structures, single = _structure_list(structures)
        # a float, a Ramp, or one of either per structure: (start, end, hold, length) per structure
        sched, ramps = resolve_schedule(temperature, len(structures), int(steps), first_step)
        warn_unfollowed(ramps, ensemble)
        if native is not None:
            native.check_count(len(structures))
            from .sampling import SamplingBias
            if isinstance(native, SamplingBias):
                if exchange is not None or any(hasattr(c, "moves_at") for c in ensemble.components):
                    raise ValueError("history biases do not support exchange or Monte Carlo moves")
                if hasattr(native, "check_ensemble"):
                    native.check_ensemble(ensemble, sched, ramps)
                native.start(len(structures), first_step, first_step + int(steps), timestep)
            reserved = set(LOG_STRESS_DTYPE.names) | {"bias", "force_dev", "qtb_fdt", "time"}
            if self.hma is not None:
                from .hma import HMA_FIELDS
                reserved.update(k for k, _ in HMA_FIELDS)
            if reserved.intersection(native.fields):
                raise ValueError("bias field names must differ from standard log fields")
        if bias is not None:
            plumed_mod.check_structures(bias, structures, ramps)
        temps = np.array([s[0] for s in sched], dtype=np.float64)
        if isinstance(ensemble.thermostat, QTB):
            ensemble.thermostat._check_segment(timestep, temps)
        ids = list(range(len(structures))) if structure_ids is None else [int(k) for k in structure_ids]
        if len(ids) != len(structures):
            raise ValueError("structure_ids needs one id per structure")
        bound = cons_mod.bind_all(cons_mod.per_structure(constraints, structures), structures, "md")
        check_npt_constraints(ensemble, bound)
        hma_refs = [None] * len(structures)
        if self.hma is not None:
            from .hma import check_hma

            check_hma(self.hma, ensemble, ramps, bound, domains)
            hma_refs = self.hma.references(structures)
        tm = self._resolve_model()
        if self.fast_model is not None:
            split = self.__dict__.get("_split_model")
            if split is None:  # a path loads once, as the model's own
                split = _multistep.split_model(tm, self.fast_model, self.full_every)
                object.__setattr__(self, "_split_model", split)
            tm = split
        items = []
        for i, at in enumerate(structures):
            masses = np.asarray(at.get_masses(), dtype=np.float64)
            kt = float(units.kB * temps[i])
            s0, s1, hold, length = sched[i]
            schedule = (kt, float(units.kB * s1), hold, length) if s1 != s0 else None
            if schedule is not None and first_step:  # a continued ramp: the target of step first_step
                kt = float(units.kB * target_at(sched[i], first_step))
            n = len(at)
            dof, com = degrees_of_freedom(n, bound[i], masses, fix_com)
            if at.has("momenta"):
                vel = np.array(at.get_velocities(), dtype=np.float64)
                if first_step and hasattr(native, "initial_velocity"):
                    vel = native.initial_velocity(i, at, vel)
                if com and n and not first_step:  # (a continued run takes them as they are)
                    vel -= (masses[:, None] * vel).sum(0) / masses.sum()
            else:
                vel = integ.maxwell_boltzmann(masses, kt, np.random.default_rng([int(seed), ids[i]]), com)
            if not (
                np.isfinite(at.positions).all()
                and np.isfinite(vel).all()
                and np.isfinite(at.cell.array).all()
            ):
                raise ValueError(f"structure {i}: non-finite positions, velocities or cell")
            ensemble.check_structure(i, at.pbc)
            items.append(
                _Item(
                    i,
                    np.asarray(at.numbers, dtype=np.int64),
                    np.array(at.positions, dtype=np.float64),
                    vel,
                    masses,
                    np.array(at.cell.array, dtype=np.float64),
                    np.asarray(at.pbc, dtype=bool).reshape(3),
                    kt,
                    dof,
                    ids[i],
                    np.array(at.cell.array, dtype=np.float64),
                    steps_done=first_step,
                    cons=bound[i],
                    com=com,
                    schedule=schedule,
                    hma_ref=hma_refs[i],
                )
            )
            if first_step and isinstance(ensemble.thermostat, RestartableBath):
                ensemble.thermostat.restore(items[-1], at, timestep, seed, fix_com)
        walker_units = None
        if getattr(native, "walkers", None) is not None:
            walker_units = native.group_of
            items = [items[i] for group in native.groups for i in group]
        rex = None
        if exchange is not None:  # replica exchange: groups in one batch, the exchanger in the ensemble
            from . import exchange as rex_mod

            members = exchange.plan(structures, sched, ids, ensemble)
            exchanger = exchange.component(members, ids, ensemble)
            ensemble, rex_index = rex_mod.with_exchange(ensemble, exchanger)
            rex_units = exchange._units(len(items))
            unit_of = {k: q for q, u in enumerate(rex_units) if len(u) > 1 for k in u}
            items = [items[k] for u in rex_units for k in u]  # each group contiguous in the queue
            rex = (members, rex_index, exchange._groups_of(len(items)), unit_of)
        n_call = max([call_atoms((it.n for it in items), _atom_budget(max_atoms, None, "cpu", tm), max_systems),
                      *(it.n for it in items)])  # (a structure beyond the budget is one call of its own)
        dev, real = state_device(tm, _mps_unsupported(tm, ensemble, bound, self.hma, rex), n_call, MPS_STATE_ATOMS)
        kind = driver_kind(tm, dev)
        if bias is not None and real != torch.float64:
            raise NotImplementedError("a PLUMED bias needs float64 MD state (not Metal's float32 state)")
        session = None if bias is None else plumed_mod.Session(bias, len(items), timestep, units.kB, first_step)
        if session is not None and rex is not None and any(d["metad"] for d in bias._validate()[1]):
            exchanger.plumed = session  # parallel-tempering metadynamics: the biases stay at their temperatures
        if native is not None and real != torch.float64:
            raise NotImplementedError("native biases require float64 MD state")
        cfg = dict(
            native_bias=native, has_bias=session is not None or native is not None,
            plumed=session,
            real=real,
            exchange_index=None if rex is None else rex[1],
            units=walker_units if rex is None else rex[3],
            ensemble=ensemble,
            dt=float(timestep) * units.fs,
            timestep=float(timestep),
            steps=first_step + int(steps),  # the last step's number: steps run from first_step + 1
            seed=int(seed),
            fix_com=fix_com,
            skin=skin,  # (a number, or "auto": settled per batch in _BatchedMDRun.run)
            log_interval=int(log_interval),
            traj_interval=int(trajectory_interval),
            callback=callback,
            kB=units.kB,
            GPa=units.GPa,
            hash_noise=noise == "hash",
            log_stress=self.log_stress,
            hma=self.hma,
            force_dev=_is_committee(tm if self.fast_model is None else tm.models[1]),
            split=self.fast_model is not None,
        )
        stats = MDStats()
        results: list = [None] * len(items)
        t0 = time.perf_counter()
        try:
            parts = _element_groups(tm, dev, items)
            if walker_units and len(parts) > 1:
                raise ValueError("shared bias walkers require one element partition")
            for elements, part in parts:
                _set_present_elements(tm, elements)  # spline tables for the group's elements, built once
                cut = [] if cfg["units"] else [it for it in part if starts_cut(tm, it.n)]  # (see TurboMACE.host_tiling)
                if cut:
                    part = [it for it in part if not starts_cut(tm, it.n)]
                if part:
                    run = _BatchedMDRun(part, tm, dev, kind, cfg, max_atoms, max_systems, structures, results, stats)
                    run.run()
                    cut += run.cut
                if cut:  # state in host memory, no list to keep
                    EngineReserve(tm, dev).close()  # (of a run on the device that did not fit)
                    _BatchedMDRun(cut, HostModel(tm), torch.device("cpu"), "cpu", dict(cfg, skin=0.0), None, 1,
                                  structures, results, stats).run()
        finally:
            EngineReserve(tm, dev).close()
            if session is not None:
                session.close()
        stats.wall = time.perf_counter() - t0
        cons_mod.annotate_symmetry(results, structures, bound)
        if rex is not None:
            for k, info in rex_mod.summary(items, rex[0], rex[1], rex[2], temps).items():
                results[k].exchange = info
        out = results[0] if single else results
        return (out, stats) if return_stats else out


# Metal: from this many atoms per engine call the float32 state on mps is faster than the host state;
# TM_METAL_STATE=mps uses it at any size
MPS_STATE_ATOMS = 1024


def _mps_unsupported(tm, ensemble, bound, hma, exchange):
    """Why a Metal run keeps its state on the CPU instead of ``mps`` (:func:`turbomace._simulation.state_device`),
    or ``None``. The float32 device state covers the components marked ``mps_state`` (NVE; the Langevin, Bussi,
    Berendsen, Andersen, GJF and VEC thermostats; the CRescale and Berendsen barostats); components with extended
    coordinates whose integrals enter the conserved energy (Nose-Hoover chains, MTK, the Langevin piston,
    Melchionna), trial evaluations (MonteCarloBarostat), constraints, replica exchange, HMA, polar and MACELES models
    keep the float64 host state."""
    bad = [type(c).__name__ for c in ensemble.components if not getattr(c, "mps_state", False)]
    if bad:
        return ", ".join(dict.fromkeys(bad))
    if any(bound):
        return "constraints"
    if exchange is not None:
        return "replica exchange"
    if hma is not None:
        return "hma"
    if getattr(tm, "is_polar", False):
        return "polar models"
    if getattr(tm, "is_les", False):  # its latent Ewald op runs on the host in float64, as the polar ops
        return "MACELES models"
    return None


def _admit(queue, budget, max_systems, units=None):
    """Pop the next batch: queued items in order with the same completed step count, up to the atom
    budget and ``max_systems`` (always at least one). ``units`` (``{index: unit}``, replica groups): the
    consecutive queued items of one unit are taken together or not at all (a unit alone is taken whatever its
    size)."""
    taken, atoms = [], 0
    while queue:
        it = queue[0]
        k = 1
        if units is not None and it.index in units:
            u = units[it.index]
            while k < len(queue) and units.get(queue[k].index) == u:
                k += 1
        block = [queue[q] for q in range(k)]
        n = sum(b.n for b in block)
        # A first-step failure can requeue a survivor with a step-zero log before
        # untouched windows. Keep them separate so each initial row is emitted once.
        if taken and (it.steps_done != taken[0].steps_done or it.final_only != taken[0].final_only
                      or atoms + n > budget
                      or (it.steps_done == 0 and bool(it.log) != bool(taken[0].log))
                      or (max_systems is not None and len(taken) + k > max_systems)):
            break
        for _ in range(k):
            taken.append(queue.popleft())
        atoms += n
    return taken


def _packed_skin(cfg, items, dev, model, n_call=None):
    """The automatic skin of a run whose lists have the active edges first, or 0 for the usual width. ``n_call``: the
    most atoms of an engine call (default: all of them)."""
    if cfg["skin"] != "auto" or dev.type != "cuda":
        return 0.0
    if isinstance(model, _multistep.SplitModel):  # rebuilds cost two searches: as wide as the full model's own runs
        model = model.models[1]
    atoms = np.array([item.n for item in items])
    return packed_skin(model, int(atoms.sum()) if n_call is None else n_call, np.array([item.cell for item in items]),
                       np.array([item.pbc for item in items]), dev, atoms,
                       np.concatenate([item.numbers for item in items]))


def _fixed_cell_tuning(cfg, items, dev, model):
    """Choose a skin and sparse virial schedule for eligible SM100 runs."""
    ensemble = cfg["ensemble"]
    if type(ensemble) is NVE:
        if cfg["fix_com"] or cfg["log_interval"] < 32 or env_off("TM_MD_NVE_TUNE"):
            return None
    elif type(ensemble) is NVT and type(ensemble.thermostat) in (Langevin, Bussi):
        # These fixed-cell thermostats never consume stress. Keep the normal
        # thermostat, noise, COM projection and replay paths in both cases.
        if cfg["log_interval"] < 10 or cfg.get("exchange_index") is not None or env_off("TM_MD_NVT_TUNE"):
            return None
    else:
        return None
    if (dev.type != "cuda" or torch.version.hip is not None
            or (env_set("TM_DETERMINISTIC") and not env_off("TM_DETERMINISTIC"))
            or len(items) != 1
            or cfg["traj_interval"] or cfg["callback"] is not None
            or cfg["steps"] < 128 or cfg["force_dev"] or cfg["hma"] is not None
            or cfg["timestep"] != 1. or torch.cuda.get_device_capability(dev) != (10, 0)):
        return None
    item = items[0]
    if (not 256 <= item.n <= 32768 or item.cons or item.steps_done or not item.pbc.all()
            or item.schedule is not None or model.r_max != 6. or not _mp_program(model)):
        return None
    if cfg["skin"] != "auto":  # a given width stays: NVT runs still leave out the virials they do not use
        return float(cfg["skin"]) if type(ensemble) is NVT and cfg["skin"] > 0 else None
    if item.n >= AUTO_SKIN_ATOMS:
        return resolve_skin("auto", item.n, True)
    # The narrow NVT skin pays off only in fp64. In fp32 and mixed a 0.64 Å list is no cheaper per call than the
    # usual one, so its extra rebuilds and replays cost 6-17% on B200 (#1025).
    if type(ensemble) is NVT and getattr(model, "precision", "fp64") != "fp64":
        return resolve_skin("auto", item.n, True)
    # The initial displacement predicts cost only. Every step still checks the Verlet bound.
    step = np.linalg.norm(item.velocities, axis=1).max() * cfg["dt"]
    if step < .019:
        return .64
    # Fast small NVT cells saw no gain even with the original width.
    return None if type(ensemble) is NVT else resolve_skin("auto", item.n, True)


@dataclass(eq=False, repr=False)
class _BatchedMDRun:
    """State of one execution; never retained by its configuration object."""

    items: list
    tm: object
    dev: torch.device
    kind: str
    cfg: dict
    max_atoms: int | None
    max_systems: int | None
    structures: object
    results: list
    stats: MDStats
    cut: list = field(default_factory=list)  # structures that do not fit on the device and go on in host tiles

    def run(self):
        self.sync_kind = "mps" if self.dev.type == "mps" else self.kind  # the Metal state speculates too
        self.queue = deque(self.items)
        self.budget = _atom_budget(self.max_atoms, self.dev, self.kind, self.tm)
        self.stats.max_atoms = self.budget
        # skin="auto": by the atoms of an engine call of this run (all of them, or a batch within the limits)
        n_call = call_atoms((it.n for it in self.items), self.budget, self.max_systems)
        units = self.cfg.get("units")
        if units:  # a replica group is one call whatever the limits
            group = {}
            for it in self.items:
                if it.index in units:
                    group[units[it.index]] = group.get(units[it.index], 0) + it.n
            n_call = max([n_call, *group.values()])
        tuned = _fixed_cell_tuning(self.cfg, self.items, self.dev, self.tm) if len(self.structures) == 1 else None
        self.tuned_fixed_cell = tuned is not None
        width = tuned if self.tuned_fixed_cell else resolve_skin(self.cfg["skin"], n_call, self.kind in ("cuda", "hip"))
        width = max(width, _packed_skin(self.cfg, self.items, self.dev, self.tm, n_call))
        self.auto_skin = self.cfg["skin"] == "auto"
        self.cfg = dict(self.cfg, skin=width)
        self.stats.skin = self.cfg["skin"]
        self.r_list = self.tm.r_max + self.cfg["skin"]
        self.stepper = MDStepper(self.cfg["ensemble"])
        self.varies_cell = self.stepper.varies_cell
        self.stateful = self.cfg.get("native_bias") is not None or any(
            tag != "step" for c in self.cfg["ensemble"].components for tag in c.state_tags.values()
        )
        # components that evaluate trial geometries inside a step (MonteCarloBarostat): one sync per step,
        # or speculative chunks that end before each of their move steps, which run alone
        self.evaluates = any(getattr(c, "evaluates", False) for c in self.cfg["ensemble"].components)
        self.movers = [c for c in self.cfg["ensemble"].components if getattr(c, "evaluates", False)]
        if not self.movers or not all(hasattr(c, "next_move") for c in self.movers) or env_off("TM_MD_MC_CHUNKS"):
            self.movers = None
        self.traj_every = self.cfg["traj_interval"]
        sync_max = _sync_interval(self.sync_kind)
        # Outside tuned fixed-cell runs, CUDA asks for the virial on every step so the captured
        # graph keeps one key (the virial is a few small kernels; switching it every log step re-captured the graph).
        # Trial-evaluating components already switch to energy-only calls; honour their virial requirement so the
        # Monte-Carlo barostat only computes stress for logging and the final result.
        self.virial_always = self.kind == "cuda" and not self.evaluates and not self.tuned_fixed_cell
        self.rb_cache = not self.varies_cell and _rebuild_cache_on()
        self.evaluator = make_evaluator(
            self.tm, self.structures, self.r_list, self.stats, fixed_cell=not self.varies_cell
        )

        self.reserve = EngineReserve(self.tm, self.dev)
        self.res_steps = _reserve_steps(sync_max)
        self.auto_skin = self.auto_skin and type(self.evaluator) is BatchedEvaluator and self.evaluator.model is self.tm
        self.oom_at = {}
        while self.queue:
            if self.run_batch(_admit(self.queue, self.budget, self.max_systems, self.cfg.get("units"))):
                # Release cached blocks after the failed batch and its graphs leave the stack.
                if self.kind == "hip":
                    from .._hip_sim import release_for_retry

                    release_for_retry(self.tm)
                torch.cuda.empty_cache()

    def retry_alone(self, it, rng_state, eval_state=None):
        """A batch of one structure ran out of memory: free the engine's workspace and torch's cache and take the
        structure again from its last completed step, once per step. The retry
        replays from the stored state, so the trajectory is the one without the interruption."""
        if self.oom_at.get(it.index) == it.steps_done:
            return False
        self.oom_at[it.index] = it.steps_done
        it.rng_state = rng_state
        if eval_state is not None:
            it.eval_state = tuple(None if t is None else t.cpu().numpy().copy() for t in eval_state)
        if self.kind != "hip" and hasattr(self.tm, "engine") and hasattr(self.tm.engine, "release_workspace"):
            self.tm.engine.release_workspace()
        self.queue.appendleft(it)
        return True

    def give_up(self, it):
        """A structure alone does not fit on the device: it goes on in host tiles from its last completed step, or
        finishes as failed."""
        if not self.cfg.get("units") and may_cut(self.tm, it.n):
            it.rng_state = None  # (of the device's generator; noise="hash" needs none)
            self.cut.append(it)
        else:
            self.finish(it, True)

    def run_batch(self, items):
        # Explicit pointers and PyTorch's current stream must refer to the same HIP device.
        if self.kind == "hip" and self.dev.type == "cuda":
            with torch.cuda.device(self.dev):
                return self._run_batch(items)
        with before_offload(self.tm, 0 if len(items) > 1 or self.cfg.get("units") else items[0].n):
            return self._run_batch(items)

    def _run_batch(self, items):
        steps = self.cfg["steps"]
        log_every = self.cfg["log_interval"]
        needs_virial = self.stepper.needs_virial
        # A separate frame releases the batch, step graphs and snapshots before the next batch is allocated.
        b = _Batch(items, self.dev, self.tm.species_of, self.cfg)
        b.md_core = _nve_core(b, self.cfg, self.tm)
        b._trial = self.trial  # state.trial_energy for components that evaluate trial geometries
        sync_max = _sync_interval(self.sync_kind, b.n_atoms)
        self.stats.batches += 1
        self.stats.batch_atoms.append(b.n_atoms)
        gen = torch.Generator(device=self.dev)
        gen.manual_seed(self.cfg["seed"] * 1_000_003 + self.stats.batches)
        if b.S == 1 and b.items[0].rng_state is not None:
            gen.set_state(b.items[0].rng_state)
            b.items[0].rng_state = None
        b.gen = gen
        rng_before_step, eval_before_step = gen.get_state(), None
        b.rb_cache = {"nl": {}, "ref": {}}  # host preparation of the rebuilds of a fixed cell (build_graph)
        # No affine transport is needed in fixed-cell CUDA MD. Keep Cartesian
        # anchors on rebuilds and reject any changed cell in trial energies.
        if self.rb_cache and self.kind == "cuda" and torch.version.hip is None:
            b.rb_cache["ref"] = {"system": b.system, "ref": ("cell_must_match", b.cell.clone(), None)}
        self.cfg["plan_safety"] = _plan_safety(b.n_atoms, b.pos.device)
        if self.tuned_fixed_cell and b.n_atoms < AUTO_SKIN_ATOMS and not env_set("TM_MD_PLAN_SAFETY"):
            self.cfg["plan_safety"] = 1.15
        b.x0.copy_(b.pos)
        _keep_lo(b)
        b.v0.copy_(b.vel)
        b.c0 = b.cell.clone()
        b.cs0 = _clone_state(b.comp_state) if self.stateful else None
        plumed = self.cfg.get("plumed")
        if plumed is not None:
            plumed.start(b, self.results)
        try:
            self.evaluate(b, True, b.any_periodic, log=True, initial=True, final=items[0].final_only)
            if plumed is not None:
                plumed.started(b.step)
        except _Runaway:  # a structure came in already blown up: it finishes as failed, the rest start again
            self.drop_bad(b)
            return False
        except RuntimeError as exc:
            if not _is_device_oom(self.kind, exc):
                raise
            self.stats.oom_retries += 1
            if b.S == 1:
                it0 = self.to_items(b, b.x0, b.v0, b.c0, b.cs0)[0]
                if not self.retry_alone(it0, rng_before_step):
                    self.give_up(it0)
                return True
            if self.one_unit(b):
                self.fail_unit(b)
                return True
            self.requeue(b, _halved_budget(b.n_atoms))
            return True
        if self.varies_cell and any(it.eval_state is not None for it in b.items):
            # A post-step barostat retains the kick at the old cell. Rebuilding
            # the graph after splitting a batch must preserve each retained row.
            for j, it in enumerate(b.items):
                if it.eval_state is None:
                    continue
                rows = slice(b.offsets[j], b.offsets[j + 1])
                for dst, src in zip((b.energy, b.forces, b.W, b.volume), it.eval_state):
                    if dst is not None and src is not None:
                        target = dst[rows] if dst is b.forces else dst[j:j + 1]
                        target.copy_(torch.from_numpy(src))
                it.eval_state = None
            b.bad = _bad_of(b)
        if b.step == 0 and not any(it.log for it in b.items):  # a fresh start (not a requeued batch)
            self.record(b)
        resident = getattr(self.tm, "_try_resident_md", None)
        if resident is not None and resident(self, b):
            return False
        if plumed is not None and plumed.stops():  # a structure that starts in its COMMITTOR basin (#850)
            self.harvest(b, plumed.stops())
            return False
        outcome = "done"
        # Host syncs (TM_MD_SYNC, _sync_interval): a step needs the host only for the skin rule's rebuild decision and
        # the non-finite check. A *speculative chunk* of k steps runs without a sync: it keeps each step's skin bound
        # and a non-finite probe of the evaluation before it on the device, and a copy of the state before each step,
        # and syncs once, right after the last step's skin bound (where a single step syncs). If step j needed a
        # rebuild or met a non-finite value, the state before step j comes back and step j is taken again as a single
        # step (the rebuild or the drop of a non-finite structure happens there), so trajectories are those of one
        # sync per step bit for bit. k is planned from the margin left to the skin (_plan_chunk).
        speculate = (sync_max > 1 and self.cfg["skin"] > 0 and plumed is None
                     and (b.constraints is None or _replays_constraints(self.kind, b))
                     and (not self.evaluates or self.movers is not None))
        single = True   # the next step syncs on its own (the first step, and a step that undid a chunk)
        plan_k = 1      # chunk length planned at the last sync
        last_sync = (b.step, 0.0, b.step)  # (step, bound) at the last sync, and the last rebuild step
        # chunk length limited by the device memory its snapshots need (large systems: 16M atoms had 1 GiB free)
        kcap = _snapshot_cap(b, sync_max, self.res_steps if self.reserve.active(b.n_atoms) else 0) if speculate else 1
        graph_single = _graph_single_on()
        # callbacks see verified steps only, so their chunks are checked before the last evaluation
        overlap = (self.cfg["callback"] is None and b.n_atoms <= _OVERLAP_MAX_ATOMS
                   and not env_off("TM_MD_OVERLAP"))
        # a moving cell (TM_MD_GRAPH_NPT) and components with state (TM_MD_GRAPH_STATE) on the step graphs too
        sg, sg_on = None, (speculate and _step_graph_on(self.kind)
                           and (not self.varies_cell or not env_off("TM_MD_GRAPH_NPT"))
                           and (not self.stateful or not env_off("TM_MD_GRAPH_STATE"))
                           and all(c.graph_safe for c in self.cfg["ensemble"].components))
        sg_on = sg_on and kcap > 1 and (self.kind != "hip" or b.native_bias is None)
        # an atom faster than _RUNAWAY_STEP per step, read with the skin check at each sync (vmax). A chunk whose
        # last step shows one goes back to its start and takes single steps to its end, so the failing step is found
        # as with one sync per step.
        dt = self.cfg["dt"]
        replay_to = 0
        # An automatically sized expansion needs the accepted observation window
        # before capturing its production graph.
        boundary = getattr(b.native_bias, "observation_end", None)
        while b.step < steps:
            if boundary is not None and b.step == boundary:
                b.native_bias.initialize(b)
                boundary = sg = None
            k = 1
            # a step with a Monte-Carlo move is taken alone and eagerly (it evaluates trial geometries)
            move = self.movers is not None and any(c.moves_at(b.step + 1) for c in self.movers)
            if speculate and not single and b.step >= replay_to and not move:
                k = min(plan_k, sync_max, steps - b.step)
                k = min(k, kcap)
                if self.cfg["callback"] is not None:  # callbacks sync anyway: end chunks there, on verified steps
                    k = min(k, log_every - b.step % log_every)
                if self.movers is not None:  # end the chunk before the next move
                    k = min(k, min(c.next_move(b.step + 1) for c in self.movers) - b.step - 1)
            if boundary is not None:
                k = min(k, boundary - b.step)
            single = False
            if k == 1 and sg_on and graph_single and not move:
                # one step on the captured graphs, the sync before its evaluation as in the eager single step below,
                # but with the whole integrator half in a graph launch; a rebuild (the step's skin bound is out) is
                # done right here from the positions the graph just produced (no undo, no second integrator half)
                try:
                    if sg is None:
                        sg = self.start_step_graph(b, kcap)
                    else:
                        sg.begin(b)
                except Exception as exc:  # the capture failed: this run takes the eager steps
                    import warnings

                    warnings.warn(f"MD step graph not used ({type(exc).__name__}: {exc}); TM_MD_GRAPH=0 silences this")
                    self.stats.graph_fallbacks += 1
                    sg_on = False
                    sg = None
                    continue
                rng_before_step = b.gen.get_state()
                gst0 = rng_before_step
                sg.pre()
                self.stats.fused_pre_steps += int(sg.fused_pre)
                self.stats.graph_steps += 1
                nxt = b.step + 1
                log_now = nxt % log_every == 0 or nxt == steps
                status = _step_status(b, sg.checks(1))  # the step's one sync
                self.stats.host_syncs += 1
                if math.isfinite(status[1]) and not _too_fast(float(status[2]), dt):
                    rebuild = not status[0] < self.cfg["skin"]
                    try:
                        self.evaluate(b, rebuild, b.any_periodic and (log_now or needs_virial), exact=False, probe=False,
                                 out=sg.outputs, step=nxt)
                    except _Runaway:  # structures blew up in this step: from before it, without them
                        outcome = "bad"
                    except RuntimeError as exc:
                        if not _is_device_oom(self.kind, exc):
                            raise
                        outcome = "oom"
                    if outcome in ("oom", "bad"):
                        bad_now = b.bad
                        sg.restore(b, 0)  # requeue from the state before this step
                        self.stats.graph_undone_steps += 1
                        b.cs0 = b.comp_state if self.stateful else None
                        if self.varies_cell:
                            eval_before_step = (b.energy, b.forces, b.W, b.volume)
                        b.x0.copy_(b.pos)
                        b.v0.copy_(b.vel)
                        b.c0.copy_(b.cell)
                        b.bad = bad_now if outcome == "bad" else None
                        if gst0 is not None:
                            b.gen.set_state(gst0)
                        break
                    sg.post()
                    self.stats.graph_post_steps += 1
                    self.stats.fused_post_steps += int(sg.fused_post)
                    self.finish_step(b, nxt, log_now)
                    last_sync, plan_k = _plan_chunk(last_sync, nxt, 0.0 if rebuild else float(status[0]),
                                                    float(status[2]), self.cfg)
                    continue
                # the evaluation before this step was not finite, or an atom moves too fast: back to before it, the
                # eager step below drops the structures that went bad
                sg.restore(b, 0)
                self.stats.graph_undone_steps += 1
                if gst0 is not None:
                    b.gen.set_state(gst0)
                b.bad = None
            if k == 1:  # one step, one sync
                rng_before_step = b.gen.get_state()
                eval_before_step = (b.energy, b.forces, b.W, b.volume.clone()) if self.varies_cell else None
                b.x0.copy_(b.pos)
                _keep_lo(b)
                b.v0.copy_(b.vel)
                b.c0.copy_(b.cell)
                if self.stateful:
                    b.cs0 = _clone_state(b.comp_state)
                b.nstep = b.step + 1
                try:
                    self.before_forces(b)
                except _Runaway:  # a component failed on structures that blew up: drop them, the rest from before
                    outcome = "bad"
                    break
                if b.bad is None:
                    b.bad = _bad_of(b)
                if integ.on_host(b.pos):  # CPU: the same four numbers without tensors
                    bound = self.bound_of(b, host=True) if self.cfg["skin"] > 0 else math.inf
                    status = (not bound < self.cfg["skin"], 0 if b.bad is b.none_bad else int(b.bad.sum()), bound,
                              _core._md_max_norm(b.vel.numpy()))
                else:
                    if self.cfg["skin"] > 0:
                        bound = self.bound_of(b)
                        flag = ~(bound < self.cfg["skin"])
                    else:
                        flag = torch.ones((), dtype=torch.bool, device=self.dev)
                    parts = [flag.to(b.real), b.bad.sum().to(b.real)]
                    if speculate:
                        parts.append(bound)
                    parts.append(_vmax(b))
                    status = torch.stack(parts).cpu()  # the one sync per step
                self.stats.host_syncs += 1
                self.settle(b)
                if status[1] > 0:  # the last evaluation was not finite: drop those structures, go on
                    outcome = "bad"
                    break
                if _too_fast(float(status[-1]), dt):  # an atom outruns any integrator: drop, go on
                    b.bad = b.bad | _fast_of(b, dt)
                    b.runaway_error = _fast_reason(float(status[-1]), dt)
                    outcome = "bad"
                    break
                nxt = b.step + 1
                log_now = nxt % log_every == 0 or nxt == steps
                try:
                    self.evaluate(b, bool(status[0]), b.any_periodic and (log_now or needs_virial), log=log_now,
                                  step=nxt)
                    # Include trial moves and their accepted-force evaluations in the same retry boundary. Keep
                    # the pre-step outputs until these finish; a retry must replay the entire step, including RNG.
                    self.after_forces(b, log_now)
                except _Runaway:  # structures blew up in this step: finish them as failed, the rest from before it
                    outcome = "bad"
                    break
                except RuntimeError as exc:
                    if not _is_device_oom(self.kind, exc):
                        raise
                    outcome = "oom"
                    break
                eval_before_step = None
                self.finish_step(b, nxt, log_now)
                if plumed is not None and plumed.stops():  # PLUMED asked structures to stop at this step (#850)
                    outcome = "stopped"
                    break
                if speculate:
                    last_sync, plan_k = _plan_chunk(last_sync, nxt, 0.0 if status[0] else float(status[2]),
                                                    float(status[3]), self.cfg)
                continue
            if sg_on and k > 1:  # a speculative chunk on the captured step graphs (_stepgraph.StepGraph)
                try:
                    if sg is None:
                        sg = self.start_step_graph(b, kcap)
                    else:
                        sg.begin(b)
                except Exception as exc:  # the capture failed: this run takes the eager chunks
                    import warnings

                    warnings.warn(f"MD step graph not used ({type(exc).__name__}: {exc}); TM_MD_GRAPH=0 silences this")
                    self.stats.graph_fallbacks += 1
                    sg_on = False
                    sg = None
                    continue
                # Read the status while the device computes the last forces, unless the skin may run out by then: a
                # failed chunk would waste that evaluation. A shorter chunk leaves the margin for it.
                early = int(_OVERLAP_PLAN * plan_k) if overlap else 0
                if early > 1:
                    k = min(k, early)
                pending = None
                step0 = b.step
                self.stats.graph_chunks += 1
                gst, n_logs, n_frames = [], [], []
                fail, fast = None, False
                try:
                    for i in range(k):
                        gst.append(b.gen.get_state() if b.gen is not None else None)
                        n_logs.append(len(b.logs))
                        n_frames.append(len(b.frames))
                        nxt = b.step + 1
                        log_now = nxt % log_every == 0 or nxt == steps
                        sg.pre()
                        self.stats.fused_pre_steps += int(sg.fused_pre)
                        self.stats.graph_steps += 1
                        if i == k - 1:  # the chunk's one sync
                            self.stats.host_syncs += 1
                            if early > 1:
                                pending = _queue_status(b, sg.checks(k))
                            else:
                                status = _step_status(b, sg.checks(k))
                                fail, fast = _failed_step(status, k, self.cfg["skin"], dt)
                                if fail is not None:
                                    break
                        self.evaluate(b, False, b.any_periodic and (log_now or needs_virial), exact=False, probe=False,
                                 out=sg.outputs, step=nxt)
                        sg.post()
                        self.stats.graph_post_steps += 1
                        self.stats.fused_post_steps += int(sg.fused_post)
                        b.step = nxt
                        self.stats.steps += 1
                        self.stats.atom_steps += b.n_atoms
                        if log_now:
                            self.record(b)
                        if self.traj_every and nxt % self.traj_every == 0:
                            b.frames.append((nxt, b.pos.to("cpu", non_blocking=True, copy=True)))
                    if pending is not None:
                        status = pending()
                        fail, fast = _failed_step(status, k, self.cfg["skin"], dt)
                    if fast:
                        replay_to = step0 + k
                except _Runaway:  # a structure blew up inside the chunk: back to its start, single steps drop it
                    fail = 0
                    b.runaway_error = None
                except RuntimeError as exc:
                    if not _is_device_oom(self.kind, exc):
                        raise
                    fail = 0  # back to the chunk's start
                    outcome = "oom"
                if fail is not None:
                    self.stats.steps -= b.step - (step0 + fail)
                    self.stats.atom_steps -= (b.step - (step0 + fail)) * b.n_atoms
                    sg.restore(b, fail)
                    self.stats.graph_undone_steps += len(gst) - fail
                    if hasattr(b.native_bias, "restore_grid"):
                        b.native_bias.restore_grid()
                    b.x0.copy_(b.pos)
                    b.v0.copy_(b.vel)
                    b.c0.copy_(b.cell)
                    b.step = step0 + fail
                    b.bad = None
                    if gst[fail] is not None:
                        b.gen.set_state(gst[fail])
                    del b.logs[n_logs[fail]:]
                    del b.frames[n_frames[fail]:]
                    if outcome == "oom":
                        # The ring now holds the last committed kick. An earlier
                        # eager step's component snapshot may be many steps old.
                        b.cs0 = b.comp_state if self.stateful else None
                        if self.varies_cell:
                            eval_before_step = (b.energy, b.forces, b.W, b.volume)
                        rng_before_step = b.gen.get_state()
                        break
                    self.stats.replays += 1
                    single = True
                    continue
                last_sync, plan_k = _plan_chunk(last_sync, b.step, float(status[2 * k - 2]), float(status[2 * k]), self.cfg)
                continue
            # a speculative chunk of k steps
            snaps, checks = [], []
            probe = b.energy.sum() + b.forces.sum()  # the evaluation before the chunk, checked at its first step
            fail = None
            step0 = b.step
            try:
                for i in range(k):
                    snaps.append(self.snap_of(b))
                    b.nstep = b.step + 1
                    self.before_forces(b)
                    checks += [self.bound_of(b), probe]
                    nxt = b.step + 1
                    log_now = nxt % log_every == 0 or nxt == steps
                    if i == k - 1:
                        checks.append(torch.linalg.vector_norm(b.vel, dim=1).amax())
                        status = torch.stack(checks).cpu().numpy()  # the chunk's one sync
                        self.stats.host_syncs += 1
                        self.settle(b)
                        fail = next((j for j in range(k) if not (status[2 * j] < self.cfg["skin"]
                                                                  and math.isfinite(status[2 * j + 1]))), None)
                        if fail is None and _too_fast(float(status[2 * k]), dt):
                            fail, replay_to = 0, step0 + k
                        if fail is not None:
                            break
                    probe = self.evaluate(b, False, b.any_periodic and (log_now or needs_virial), exact=False,
                                          log=log_now, step=nxt)
                    self.after_forces(b, log_now)
                    self.finish_step(b, nxt, log_now)
            except _Runaway:  # a structure blew up inside the chunk: back to its start, single steps drop it
                self.undo(b, snaps[0])
                b.runaway_error = None
                self.stats.replays += 1
                single = True
                continue
            except RuntimeError as exc:
                if not _is_device_oom(self.kind, exc):
                    raise
                self.undo(b, snaps[0])  # requeue from the chunk's start
                if len(snaps) > 1 or k > 1:  # the snapshots did not fit: shorter chunks from here, the same trajectory
                    kcap = max(1, len(snaps) // 2)
                    sg_on = sg_on and kcap > 1
                    single = True
                    torch.cuda.empty_cache()
                    continue
                outcome = "oom"
                break
            if fail is not None:  # step `fail` needs a rebuild or met a non-finite value: back to before it
                self.undo(b, snaps[fail])
                self.stats.replays += 1
                single = True
                continue
            last_sync, plan_k = _plan_chunk(last_sync, b.step, float(status[2 * k - 2]), float(status[2 * k]), self.cfg)
        if b.constraints is not None:
            b.constraints.check()
        if (steps and outcome in ("done", "stopped") and not items[0].final_only
                and getattr(self.cfg["ensemble"].barostat, "refresh_final", False)):
            # A post-step cell rescaling deliberately retains the kick forces for
            # integration. The returned ASE calculator belongs to the new geometry.
            # Leave queued rows and frames for to_items. Even the final log
            # copy can still be in flight here after a single eager step.
            previous_bad = _bad_of(b) if b.bad is None else b.bad
            try:
                rebuild = self.cfg["skin"] <= 0
                if not rebuild:
                    self.stats.host_syncs += 1
                    rebuild = not bool(self.bound_of(b) < self.cfg["skin"])
                self.evaluate(b, rebuild, b.any_periodic, log=True, step=b.step, final=True)
                b.bad = b.bad | previous_bad
            except _Runaway:
                # Failed geometry at the endpoint. Preserve completed neighbours
                # at the current step, never rewind the already committed step.
                return self.requeue_final(b, bad=b.bad | previous_bad)
            except RuntimeError as exc:
                if not _is_device_oom(self.kind, exc):
                    raise
                self.stats.oom_retries += 1
                return self.requeue_final(b, bad=previous_bad, oom=True)
        if outcome == "done":
            self.harvest(b)
        elif outcome == "stopped":
            self.harvest(b, plumed.stops())
        elif outcome == "bad":
            self.drop_bad(b)
        else:  # out of memory in the middle of the run: smaller batches from the last completed step
            self.stats.oom_retries += 1
            if b.S == 1:
                it0 = self.to_items(b, b.x0, b.v0, b.c0, b.cs0)[0]
                if not self.retry_alone(it0, rng_before_step, eval_before_step):
                    self.give_up(it0)
            elif self.one_unit(b):
                self.fail_unit(b)
            else:
                self.requeue(b, _halved_budget(b.n_atoms), eval_before_step)
        return outcome == "oom"

    def start_step_graph(self, b, kcap):
        """Limit the snapshot ring to the planned capacity, including after an eager first step."""
        start = time.perf_counter()
        try:
            sg = StepGraph(b, self.stepper, kcap, self.r_list)
            sg.begin(b)
            self.stats.graph_captures += 1
            return sg
        finally:
            self.stats.graph_setup_seconds += time.perf_counter() - start

    def requeue_final(self, b, *, bad, oom=False):
        """Only final results remain, so a retry starts at the committed geometry."""
        if oom:
            if b.S > 1:
                self.budget = _halved_budget(b.n_atoms)
            else:
                self.oom_at[b.items[0].index] = b.step  # one retry per step, also for readout
            if (self.kind != "hip" and hasattr(self.tm, "engine")
                    and hasattr(self.tm.engine, "release_workspace")):
                self.tm.engine.release_workspace()
        items = self.to_items(b, b.pos, b.vel)
        if oom and self.one_unit(b):
            self.fail_unit(b, items)
        else:
            plumed = self.cfg.get("plumed")
            stopped = plumed.stops() if plumed is not None else ()
            for j, it in enumerate(items):
                it.final_only = b.step == self.cfg["steps"] or j in stopped
            self.requeue_good(b, items, bad)
        return oom

    def one_unit(self, b):
        """The batch is one replica group, which cannot be split into smaller batches."""
        units = self.cfg.get("units")
        return bool(units) and len({units.get(it.index) for it in b.items}) == 1 and b.items[0].index in units

    def fail_unit(self, b, items=None):
        """A replica group alone did not fit in device memory: its structures finish as failed."""
        import warnings

        if items is None:
            items = self.to_items(b, b.x0, b.v0, b.c0, b.cs0)
        warnings.warn(f"MD: replica group of structures {[it.index for it in items]} does not fit in device memory "
                      "as one batch; its structures finish as failed")
        for it in items:
            self.finish(it, True)

    def evaluate(self, b, rebuild, virial, exact=True, probe=True, out=None, log=False, step=None, initial=False,
                 final=False):
        """Forces at the current positions. ``exact=False`` (inside a speculative chunk) leaves ``b.bad`` to
        :func:`_bad_of` and returns a cheap non-finite probe instead (a 0-d tensor that is non-finite if the energy
        or a force is; it may also overflow for huge finite values, which only costs a replay). ``out``: the step
        graphs' static output buffers (energy, forces, virial), which the engine then writes directly. ``log``: a log
        step; float32 state (Metal) also takes the per-atom energies then, which the log row sums in float64.
        ``step``: the number of the step these positions end (default ``b.step``), for a PLUMED bias and the
        multiple-time-step split."""
        virial = virial or (self.virial_always and b.any_periodic)
        node = log and b.pos_lo is not None
        b.force_step = b.step if step is None else step
        plumed = self.cfg.get("plumed")
        if plumed is not None:  # the positions to the host before the model's launch: PLUMED overlaps the model
            plumed.stage(b)
        if rebuild and self.auto_skin:
            self.thin_skin(b)
        try:
            res = self.evaluator.evaluate(
                b,
                b.pos,
                b.cell,
                rebuild=rebuild,
                virial=virial,
                cache=b.rb_cache if self.rb_cache else None,
                out=out,
                reserve=self.reserve,
                reserve_bytes=_SNAP_BYTES * b.n_atoms * self.res_steps,
                node_energy=node,
            )
        except (RuntimeError, ValueError, OverflowError) as exc:
            # A structure that blew up makes the neighbour search (or the engine's geometry check) fail before any
            # energy exists. blew_up() marks those systems in ``b.bad`` and raises _Runaway: a single step is
            # abandoned and the batch goes on from before it without them (they finish as failed, with a warning
            # quoting ``exc``); a speculative chunk goes back to its start and takes single steps up to the failing
            # one. Any other error is raised as before.
            self.blew_up(b, b.pos, b.cell, exc)
            raise
        b.energy, b.forces = res["energy"], res["forces"]
        b.W = res.get("dE_dstrain") if virial else None
        b.node_energy = res.get("node_energy") if node else None
        if plumed is not None:  # (eager steps only: a host bias turns speculation off)
            plumed.apply(b, b.step if step is None else step)
            if final:
                plumed.discard_readout()
        if b.native_bias is not None and out is None:
            # Graphed steps add this same bias to the static outputs inside the post graph.
            b.energy, b.forces = b.energy.clone(), b.forces.clone()
            if b.W is not None:
                b.W = b.W.clone()
            number = b.step if initial else b.nstep if step is None else step
            if final:
                b.final_bias = b.native_bias.readout(b, b.energy, b.forces, b.W)
            else:
                b.native_bias.apply(b, number, b.energy, b.forces, b.W, initial=initial)
        if b.constraints is not None and out is None:
            # A captured post half projects the static outputs itself.
            b.energy, b.forces = b.energy.clone(), b.forces.clone()
            self.stepper.constrain_forces(b)
        if not exact:
            b.bad = None
            return b.energy.sum() + b.forces.sum() if probe else None
        b.bad = _bad_of(b)
        return None

    def thin_skin(self, b):
        """Before a new list with ``skin="auto"``: in tiles the lists reach ``_TILE_SKIN`` from here on. The engine's choice
        of tiles is known after the first evaluation, or before it where the user set ``tile_rows``."""
        if self.cfg["skin"] <= _TILE_SKIN or b.n_atoms < _CHECK_ATOMS or self.kind != "cuda" or env_set("TM_MD_SYNC"):
            return
        engine = self.tm.engine
        if not (0 < engine.tile_rows < b.n_atoms or (b.nl is not None and engine.memory_report()["tile_rows_active"])):
            return
        self.cfg["skin"] = self.stats.skin = _TILE_SKIN
        self.r_list = self.evaluator.r_list = self.tm.r_max + _TILE_SKIN
        if b.rb_cache is not None:
            b.rb_cache["nl"] = {}

    def blew_up(self, b, pos, cell, exc):
        """An evaluation at ``pos``/``cell`` raised ``exc``. If structures blew up, mark them in ``b.bad`` with the
        reason in ``b.runaway_error`` and raise :class:`_Runaway`; otherwise return (the caller raises ``exc``).

        A structure blew up when its positions are non-finite or beyond ``_RUNAWAY_DIST`` (any error), or, for an error
        of the neighbour search or of the engine's geometry check, when its cell collapsed so far that the list
        cutoff spans more periodic images than the search takes, or when a search of that structure alone rejects
        its geometry (a singular cell, a periodic wrap or image shift beyond int32, coincident atoms) or finds atoms
        closer than ``_CLOSE_DIST``. When a polar model's k-space sum or D4's charge model refused a cell
        (``_CELL_ERRORS``), the structures periodic in some directions only with a singular cell are blamed (the
        searches take those cells, so a search alone would clear them). Runs only on this failure path (no per-step
        cost): one host copy of the cells and, if needed, one small search per structure."""
        runaway = _runaway_of(b, pos)
        if bool(runaway.any()):
            b.bad = runaway
            b.runaway_error = (f"positions non-finite or beyond {_RUNAWAY_DIST:g} A; the neighbour search raised "
                               f"{type(exc).__name__}: {exc}")
            raise _Runaway("structures ran away (positions non-finite or beyond 1e7 A)") from exc
        if _is_device_oom(self.kind, exc) or not any(s in str(exc) for s in _GEOMETRY_ERRORS + _CELL_ERRORS):
            return
        bad = None
        if any(s in str(exc) for s in _CELL_ERRORS):  # polar or D4 refused an open singular cell
            bad, reason = _cell_refused_of(b, cell)
        if bad is None:
            bad, reason = _rejected_of(b, pos, cell, self.r_list, self.tm)
        if bad is None:
            return
        b.bad = bad
        if str(exc) not in reason:
            reason = f"{reason}; the evaluation raised {type(exc).__name__}: {exc}"
        b.runaway_error = reason
        raise _Runaway("structures blew up (their geometry was rejected)") from exc

    def drop_bad(self, b):
        """Finish the structures ``b.bad`` marks as failed and put the others back at the front of the queue from
        the state before the abandoned step (``b.x0``, ``b.v0``, ``b.c0``, ``b.cs0``)."""
        self.requeue_good(b, self.to_items(b, b.x0, b.v0, b.c0, b.cs0), b.bad)

    def requeue_good(self, b, items_now, bad):
        """Finish failed rows and retry the others from the supplied state."""
        bad = bad.cpu().numpy()
        self.stats.host_syncs += 1
        keep, failed = [], []
        for j, it in enumerate(items_now):
            if bad[j]:
                self.finish(it, True)
                failed.append(it.index)
            else:
                keep.append(it)
        reason = getattr(b, "runaway_error", None)
        if reason is not None and failed:
            import warnings

            warnings.warn(f"MD: structure(s) {failed} blew up ({reason}) and finish as failed")
        for it in reversed(keep):
            self.queue.appendleft(it)

    def bound_of(self, b, host=False):
        """The skin rule's bound at the current positions (0-d tensor, no sync; ``host``: a float); infinite (a
        rebuild) when the last rebuild failed on runaway structures and left no list."""
        if host:
            return math.inf if b.nl is None else skin_bound_host(b.pos, b.cell, b.nl["ref"], self.r_list,
                                                                 fixed_cell=not self.varies_cell)
        if b.nl is None:
            return torch.full((), float("inf"), dtype=b.pos.dtype, device=b.pos.device)
        return skin_bound(b.pos, b.cell, b.nl["ref"], self.r_list, fixed_cell=not self.varies_cell)

    def trial(self, b, pos, cell, derivatives=False):
        """Trial energies, optionally with forces and virials for a guided move without constraints or biases.
        The batch's list serves when the trial geometry is within its skin (a scaled cell moves the bound
        by the strain term); otherwise the batch's list is rebuilt at the trial geometry (one sync for the decision),
        as a list for the trial alone would leave the engine's own graph (CUDA) unprepared for the next evaluation.
        A rejected move then meets the usual skin test."""
        ok = self.cfg["skin"] > 0 and bool(skin_bound(pos, cell, b.nl["ref"], self.r_list, fixed_cell=False) < self.cfg["skin"])
        res = self.evaluator.evaluate(b, pos, cell, rebuild=not ok, virial=derivatives, forces=derivatives)
        if derivatives:
            return res["energy"], res["forces"], res["dE_dstrain"]
        energy = res["energy"]
        if self.cfg.get("plumed") is not None:  # the bias at the trial geometry (no PLUMED update)
            energy = energy + self.cfg["plumed"].trial_energy(b, pos, cell, int(b.nstep))
        if b.native_bias is not None:
            energy = energy + b.native_bias.energy(pos, cell, b.nstep)
        if b.constraints is not None:  # the restraints' energy at the trial geometry
            return energy + b.constraints.restraint_energy(b, pos, cell)
        return energy

    def record(self, b):
        """Queue a log row (and run the callback) for the current step."""
        native = self.cfg.get("native_bias")
        bias_energy = b.comp_state[-1]["energy"] if native is not None else getattr(b, "bias_energy", None)
        if b.md_core is not None and b.W is not None:
            row = _nve_row(b, self.cfg)
            if native is not None:
                row[:, 0] -= bias_energy
        else:
            k = integ.kinetic_energy(b.vel, b.mass, b.segments, b.S)
            temp = integ.temperature(k, b.dof, self.cfg["kB"])
            if b.W is not None:
                km = b.kinetic_molecular() if self.stepper.molecular else k  # the molecular virial pairs with the centres'
                pressure = integ.pressure(km, b.W.diagonal(dim1=1, dim2=2).sum(1), b.volume) / self.cfg["GPa"]
            else:
                pressure = torch.full_like(k, float("nan"))
            ext = self.stepper.extended_energy(b)
            # a PLUMED bias has its own column: energy is the potential without it, conserved includes it
            pot = b.energy if bias_energy is None else b.energy - bias_energy
            row = torch.stack(
                [pot, k, temp, pressure, b.volume, b.energy + k + (0 if ext is None else ext), b.kt / self.cfg["kB"]], 1
            )
        if self.cfg["log_stress"]:
            if b.W is not None:
                kt_ = b.kinetic_tensor_molecular() if self.stepper.molecular else b.kinetic_tensor()
                stress = integ.stress(b.W, kt_, b.volume[:, None, None]) / self.cfg["GPa"]
            else:
                stress = torch.full((b.S, 3, 3), float("nan"), dtype=row.dtype, device=row.device)
            row = torch.cat([row, stress.reshape(b.S, 9)], 1)
        if self.cfg.get("hma") is not None:
            row = torch.cat([row, self.cfg["hma"].columns(b, self.cfg["kB"], self.cfg["GPa"])], 1)
        bath = self.cfg["ensemble"].thermostat
        if isinstance(bath, AdaptiveQTB):
            row = torch.cat([row, bath.deviation(b)[:, None]], 1)
        if self.cfg.get("force_dev"):  # a Committee: kept on the batch by its evaluator at the last evaluation
            row = torch.cat([row, b.force_dev.to(row.dtype)[:, None]], 1)
        if self.cfg.get("split"):
            row = torch.cat([row, _multistep.fast_error(b).to(row.dtype)[:, None]], 1)
        if bias_energy is not None:
            row = torch.cat([row, bias_energy.to(row.dtype)[:, None]], 1)
        if native is not None:
            row = torch.cat([row, torch.stack([b.comp_state[-1][f] for f in native.fields], 1)], 1)
        if b.pos_lo is not None:  # float32 state (Metal): the energy columns are summed in float64 on the host
            ke = 0.5 * b.mass * (b.vel * b.vel).sum(1)
            atoms = ke[None] if b.node_energy is None else torch.stack([ke, b.node_energy])
            row = (row.clone(), atoms, None if ext is None else ext.clone())  # host row at the next sync (settle)
        if self.cfg["callback"] is not None:
            host = (_host_row(b, *row, self.cfg["kB"]) if isinstance(row, tuple) else row.cpu()).numpy()
            self.stats.host_syncs += 1
            b.logs.append((b.step, torch.from_numpy(host)))
            self.cfg["callback"](
                MDFrame(
                    b.step,
                    [it.index for it in b.items],
                    host[:, 0].copy(),
                    host[:, 1].copy(),
                    host[:, 2].copy(),
                    host[:, 3].copy(),
                    host[:, 4].copy(),
                    host[:, 5].copy(),
                    host[:, 6].copy(),
                    host[:, -1 - (len(native.fields) if native else 0)].copy() if bias_energy is not None else None,
                )
            )
        elif isinstance(row, tuple):
            b.logs.append((b.step, row))
        else:
            b.logs.append((b.step, row.to("cpu", non_blocking=True)))

    def settle(self, b):
        """Host log rows for the entries the float32 state queued on the device (:meth:`record`). Called right after
        a sync, when their values are ready: copies, no wait."""
        if b.pos_lo is None:
            return
        done = min(getattr(b, "settled", 0), len(b.logs))  # (an undo may have dropped settled entries)
        for i in range(done, len(b.logs)):
            step, row = b.logs[i]
            if isinstance(row, tuple):
                b.logs[i] = (step, _host_row(b, *row, self.cfg["kB"]))
        b.settled = len(b.logs)

    def flush(self, b):
        """Move the queued log rows and frames to the items (after a sync)."""
        self.settle(b)
        for step, row in b.logs:
            row = row.numpy()
            for j, it in enumerate(b.items):
                it.log.append((step, *row[j]))
        for step, pos in b.frames:
            pos = np.asarray(pos.cpu().numpy(), dtype=np.float64)
            for j, it in enumerate(b.items):
                it.frames.append(pos[b.offsets[j] : b.offsets[j + 1]].copy())
                it.frame_steps.append(step)
        b.logs, b.frames, b.settled = [], [], 0

    def to_items(self, b, pos, vel, cell=None, comp_state=None):
        """Host items of the batch at ``pos``/``vel``/``cell`` (its state after ``b.step`` steps)."""
        lo = None if b.pos_lo is None else (_lo_of(b) if pos is b.pos else b.x0_lo if pos is b.x0 else None)
        pos, vel = np.asarray(pos.cpu().numpy(), dtype=np.float64), np.asarray(vel.cpu().numpy(), dtype=np.float64)
        # These blocking transfers complete earlier asynchronous log and
        # trajectory copies on the same stream, including on an OOM retry.
        self.flush(b)
        if lo is not None:  # float32 state: the positions are pos + pos_lo
            pos = pos + lo.cpu().numpy()
        cells = np.asarray((b.cell if cell is None else cell).cpu().numpy(), dtype=np.float64)
        if comp_state is not None:
            b.comp_state = comp_state
        if hasattr(b.native_bias, "save"):
            b.native_bias.save(b, endpoint=comp_state is None)
        out = []
        for j, it in enumerate(b.items):
            sl = slice(b.offsets[j], b.offsets[j + 1])
            it.positions, it.velocities, it.steps_done = pos[sl].copy(), vel[sl].copy(), b.step
            it.cell = cells[j].copy()
            if self.stateful:
                it.comp_state = b.save_comp_state(j)
            out.append(it)
        return out

    def finish(self, it, failed, energy=None, forces=None, stress=None, bias=None, stopped=False):
        from ase.calculators.singlepoint import SinglePointCalculator

        at = self.structures[it.index].copy()
        if not failed:
            at.set_cell(it.cell)  # NpT: the final cell (positions are set as they are, not scaled)
            at.positions = it.positions
            at.set_velocities(it.velocities)
            props = {"energy": energy, "forces": forces}
            if stress is not None:
                props["stress"] = stress
            at.calc = SinglePointCalculator(at, **props)
        bath = self.cfg["ensemble"].thermostat
        if isinstance(bath, RestartableBath):
            at.info.pop(bath.restart_key, None)
            if not failed and self.cfg["hash_noise"] and len(self.cfg["ensemble"].components) == 1:
                at.info[bath.restart_key] = bath.restart_record(it, self.cfg["timestep"], self.cfg["seed"],
                                                               self.cfg["fix_com"])
        native = self.cfg.get("native_bias")
        log = _log_array(it.log, self.cfg["log_stress"], self.cfg.get("hma") is not None,
                         isinstance(bath, AdaptiveQTB), self.cfg.get("force_dev", False),
                         self.cfg["has_bias"], native.fields if native else (), self.cfg.get("split", False))
        if not failed and hasattr(native, "write"):
            native.velocities[it.index] = it.velocities.copy()
            native.write(it.index)
        if native is not None and native.paths is not None:
            names = [*native.fields, "bias"]
            data = np.column_stack([log["step"] * self.cfg["timestep"], *[log[f] for f in names]])
            np.savetxt(native.paths[it.index], data, header="time " + " ".join(names), comments="#! FIELDS ")
        traj = np.stack(it.frames) if it.frames else None
        self.results[it.index] = MDResult(
            at,
            float("nan") if failed else float(energy),
            bool(failed),
            int(it.steps_done),
            log,
            traj,
            np.asarray(it.frame_steps, dtype=np.int64) if it.frames else None,
            bias=None if failed or bias is None else float(bias),
            stopped=bool(stopped),
        )

    def harvest(self, b, stopped=()):
        """Finish the batch's structures at its current step. ``stopped`` (#850): rows whose PLUMED asked to stop at
        this step. They finish as stopped; before the last step the others go back to the front of the queue at this
        step, and a new batch continues them (their PLUMED is not updated twice at it)."""
        stopped = set(stopped)
        cont = bool(stopped) and b.step < self.cfg["steps"]
        # Include the last half kick and complete queued host copies at this sync.
        if b.md_core is not None and b.bad is None:
            flags = _nve_flags(b, final=True).cpu().numpy()
        else:
            if b.bad is None:
                b.bad = _bad_of(b)
            flags = torch.stack([b.bad, _fast_of(b, self.cfg["dt"])]).cpu().numpy()
        self.stats.host_syncs += 1
        bad = flags[0] | flags[1]
        # the structures finishing here (the others are checked again in their new batch)
        ending = np.array([not cont or j in stopped for j in range(b.S)])
        if (flags[1] & ending).any():
            import warnings

            fast = [it.index for j, it in enumerate(b.items) if flags[1][j] and ending[j]]
            warnings.warn(f"MD: structure(s) {fast} blew up "
                          f"(an atom moves more than {_RUNAWAY_STEP:g} A per step at the last step, with finite "
                          "energies and forces: the time step is too large for this system) and finish as failed")
        items_now = self.to_items(b, b.pos, b.vel)
        e = b.energy.cpu().numpy().astype(np.float64)
        f = _multistep.model_forces(b) if self.cfg.get("split") else b.forces.cpu().numpy().astype(np.float64)
        # a PLUMED bias: the results are those of the biased run, result.bias the bias's part of the energy
        if b.native_bias is not None:
            bias_e = getattr(b, "final_bias", b.comp_state[-1]["energy"]).cpu().numpy()
        else:
            bias_e = b.bias_energy.cpu().numpy() if self.cfg.get("plumed") is not None else [None] * b.S
        if b.node_energy is not None:  # float32 state: the last (log) step's energies summed in float64
            e = _system_sums(b, b.node_energy)
        W = b.W.cpu().numpy().astype(np.float64) if b.W is not None else None
        vol = b.volume.cpu().numpy().astype(np.float64)
        keep = []
        for j, it in enumerate(items_now):
            if not ending[j]:
                keep.append(it)
                continue
            stress = None
            if W is not None and np.isfinite(vol[j]):
                s = W[j] / vol[j]
                stress = voigt6(s)
            self.finish(it, bool(bad[j]), float(e[j]), f[b.offsets[j] : b.offsets[j + 1]], stress, bias_e[j],
                        stopped=j in stopped and not bad[j])
        for it in reversed(keep):
            self.queue.appendleft(it)

    def requeue(self, b, budget_now, eval_state=None):
        """Return the batch's structures to the front of the queue at their last completed step."""
        if eval_state is not None:
            saved = [None if t is None else t.cpu().numpy() for t in eval_state]
            for j, it in enumerate(b.items):
                rows = slice(b.offsets[j], b.offsets[j + 1])
                it.eval_state = tuple(None if t is None else (t[rows] if k == 1 else t[j:j + 1]).copy()
                                      for k, t in enumerate(saved))
        for it in reversed(self.to_items(b, b.x0, b.v0, b.c0, b.cs0)):
            self.queue.appendleft(it)
        self.budget = budget_now

    def before_forces(self, b):
        """Pre-step components, half kick and drift (:meth:`MDStepper.before_forces`, see :meth:`components_failed`)."""
        try:
            self.stepper.before_forces(b)
        except (RuntimeError, ValueError) as exc:
            self.components_failed(b, exc)
            raise

    def components_failed(self, b, exc):
        """A thermostat or barostat raised ``exc`` inside a step (a linear-algebra call of an anisotropic
        barostat on a non-finite virial or cell, an inverse of a singular cell). If structures blew up (a non-finite
        position, velocity, energy, force or virial, or a periodic cell that is not finite or is singular), mark them
        in ``b.bad`` and raise :class:`_Runaway`, as :meth:`blew_up` does; otherwise return (the caller raises
        ``exc``). Failure path only."""
        if isinstance(exc, _Runaway) or _is_device_oom(self.kind, exc):
            return
        bad = _broken_of(b)
        if not bool(bad.any()):
            return
        b.bad = bad
        b.runaway_error = (f"its state is non-finite or its cell singular, and a thermostat or barostat raised "
                           f"{type(exc).__name__}: {exc}")
        raise _Runaway("structures blew up (a component failed on their state)") from exc

    def after_forces(self, b, log_now):
        """Second half kick and post-step components, including any evaluations they request."""
        try:
            self.stepper.after_forces(b)
        except (RuntimeError, ValueError) as exc:
            self.components_failed(b, exc)
            raise
        pend = getattr(b, "forces_pending", None)
        if pend is not None:  # a component moved some systems (an accepted Monte-Carlo volume move): new forces
            b.forces_pending = None
            if bool(pend.any()):
                rebuild = self.cfg["skin"] <= 0 or not bool(self.bound_of(b) < self.cfg["skin"])
                self.evaluate(b, rebuild, b.any_periodic and (log_now or self.stepper.needs_virial), step=b.nstep)

    def finish_step(self, b, nxt, log_now):
        """Commit the completed step's counters, log row and trajectory frame (and update a PLUMED bias)."""
        if self.cfg.get("plumed") is not None:
            self.cfg["plumed"].commit(nxt, b)
        b.step = nxt
        self.stats.steps += 1
        self.stats.atom_steps += b.n_atoms
        if log_now:
            self.record(b)
        if self.traj_every and nxt % self.traj_every == 0:
            b.frames.append((nxt, b.pos.to("cpu", non_blocking=True) if b.pos.is_cuda else b.pos.clone()))

    def snap_of(self, b):
        """What a step of a speculative chunk may change (device copies, no sync)."""
        return (
            b.step,
            b.pos.clone(),
            b.vel.clone(),
            b.cell.clone(),
            _clone_state(b.comp_state) if self.stateful else None,
            b.energy,
            b.forces.clone(),
            None if b.W is None else b.W.clone(),
            b.bad,
            b.volume.clone(),
            b.gen.get_state() if b.gen is not None else None,
            len(b.logs),
            len(b.frames),
            None if b.pos_lo is None else _lo_of(b).clone(),
        )

    def undo(self, b, snap):
        """Back to ``snap`` (:func:`snap_of`), with ``b.x0``... set to it, as at the start of a single step."""
        step, pos, vel, cell, cs, energy, forces, W, bad, volume, gen_state, n_logs, n_frames, lo = snap
        self.stats.steps -= b.step - step
        self.stats.atom_steps -= (b.step - step) * b.n_atoms
        for dst, src in ((b.pos, pos), (b.vel, vel), (b.cell, cell), (b.x0, pos), (b.v0, vel), (b.c0, cell)):
            dst.copy_(src)
        if lo is not None:  # float32 state: the carried rounding of those positions too
            b.pos_lo.copy_(lo)
            b.x0_lo.copy_(lo)
            b.pos_ver = b.pos._version
        b.volume = volume
        if self.stateful:
            b.comp_state, b.cs0 = cs, _clone_state(cs)
            if hasattr(b.native_bias, "restore_grid"):
                b.native_bias.restore_grid()
        b.energy, b.forces, b.W, b.bad = energy, forces, W, bad
        b.node_energy = None
        if gen_state is not None:
            b.gen.set_state(gen_state)
        b.step = step
        del b.logs[n_logs:]
        del b.frames[n_frames:]


def _lo_of(b):
    """The carried rounding of the float32 positions (:func:`~turbomace.md.stepper.compensated_drift`), zeroed when
    something else moved ``b.pos`` since the last compensated drift (the drift would drop it then)."""
    if b.pos._version != b.pos_ver:
        b.pos_lo.zero_()
        b.pos_ver = b.pos._version
    return b.pos_lo


def _keep_lo(b):
    """``b.x0_lo``: the carried rounding of the positions ``b.x0`` was just copied from (float32 state)."""
    if b.x0_lo is not None:
        b.x0_lo.copy_(_lo_of(b))


def _system_sums(b, values):
    """Float64 per-system sums of per-atom values (a device tensor or a float64 host array) on the host (float32
    state: log rows, final energies)."""
    sys_h = getattr(b, "system_host", None)
    if sys_h is None:
        sys_h = b.system_host = np.repeat(np.arange(b.S), np.asarray(b.counts, dtype=np.int64))
    if torch.is_tensor(values):
        values = np.asarray(values.cpu().numpy(), dtype=np.float64)
    return np.bincount(sys_h, weights=values, minlength=b.S)


def _host_row(b, row, atoms, ext, kB):
    """A log row of the float32 state (:meth:`_BatchedMDRun.record`) on the host: the device row, with the kinetic
    energy (and the potential energy, when the step's per-atom energies were taken) summed in float64 from the atoms,
    the temperature from that kinetic energy and ``conserved = potential + kinetic + extended`` in float64. The
    engine's float32 system energy is a correctly rounded compensated sum, but its spacing (1 meV at 9000 eV) would
    quantise the conserved energy; per-atom values summed in float64 are within about 1e-5 eV of the float64 path."""
    host = np.asarray(row.cpu().numpy(), dtype=np.float64)
    a = np.asarray(atoms.cpu().numpy(), dtype=np.float64)
    k = _system_sums(b, a[0])
    if a.shape[0] > 1:
        host[:, 0] = _system_sums(b, a[1])
    dof = np.array([it.dof for it in b.items], dtype=np.float64)
    host[:, 1] = k
    host[:, 2] = integ.temperature(k, dof, kB)
    host[:, 5] = host[:, 0] + k + (0.0 if ext is None else np.asarray(ext.cpu().numpy(), dtype=np.float64))
    return torch.from_numpy(host)


def _clone_state(comp_state):
    return [BathState(st) if isinstance(st, BathState) else {k: v.clone() for k, v in st.items()}
            for st in comp_state]


class _Runaway(RuntimeError):
    """An evaluation failed because structures ran away; ``b.bad`` marks them (caught by the step loop)."""


# positions farther than this from the origin (Angstrom) mark a structure that blew up, before the neighbour search's
# int32 wrap limit is reached
_RUNAWAY_DIST = 1.0e7


def _runaway_of(b, pos=None):
    """Per system: a position (``b.pos`` or ``pos``) is non-finite or beyond ``_RUNAWAY_DIST``."""
    p = b.pos if pos is None else pos
    far = (~torch.isfinite(p)).any(1) | (p.abs().amax(1) > _RUNAWAY_DIST)
    return integ.system_sum(far.to(p.dtype), b.segments, b.S) > 0


# Errors of the neighbour searches ("neighbour list: ...") and of the engines' geometry checks ("geometry: coincident
# atoms...", "polar: system 3 has a singular cell"): only these are traced to a structure by _rejected_of.
_GEOMETRY_ERRORS = ("neighbour list", "geometry:", "singular cell")
# Two atoms of one structure closer than this (Angstrom) mark it as blown up when an evaluation failed on its geometry
# (the engines reject a zero or unrepresentably small distance; no stable structure comes near it).
_CLOSE_DIST = 1.0e-6
# The most periodic images along a direction (ceil(list cutoff / plane spacing)) that the searches take: the GPU
# searches' bin table (CUDA, Metal) and the CPU list (int32 repeat counts)
_IMAGE_LIMIT = {"cpu": 2**31 - 2}
_IMAGE_LIMIT_GPU = 2**20
# Errors of the sums that take images along all three cell vectors and so refuse a partially periodic cell that is
# singular along its open directions, which the searches accept: polar k-space ("polar: system 3 has a singular
# cell") and D4's charge model ("... needs a cell of non-zero volume"). _cell_refused_of traces them to structures.
_CELL_ERRORS = ("has a singular cell", "needs a cell of non-zero volume")


def _cell_refused_of(b, cell):
    """``(bad, reason)``: the structures periodic in some directions only whose cell is finite and singular
    (``|det| <= 1e-12``), after an evaluation raised one of ``_CELL_ERRORS``; ``(None, None)`` if there are none. One
    host copy of the cells, failure path only."""
    cell_h = np.asarray(cell.detach().to("cpu").numpy(), dtype=np.float64).reshape(b.S, 3, 3)
    pbc_h = np.stack([np.asarray(it.pbc, dtype=bool) for it in b.items])
    with np.errstate(all="ignore"):
        bad = (pbc_h.any(1) & ~pbc_h.all(1) & np.isfinite(cell_h).all((1, 2))
               & ~(np.abs(np.linalg.det(cell_h)) > 1e-12))
    if not bad.any():
        return None, None
    return (torch.as_tensor(bad, device=cell.device),
            "a cell singular along its non-periodic directions, which the neighbour searches take but this model's "
            "sums over images along all three cell vectors (polar k-space, D4 charges) do not: give each non-periodic "
            "direction a cell vector with vacuum beyond the atoms (in ASE, for example atoms.center(vacuum=10.0, "
            "axis=2) for a slab periodic along x and y)")


def _cpu_point_limit(thin: bool = False) -> int:
    """The CPU list's admission limit on image points per structure (images x atoms; ``_core.nl_point_limit``),
    the lower one for a thin cell (a periodic direction needs more than one image on each side)."""
    from .. import _core

    return int(_core.nl_point_limit(thin)) if hasattr(_core, "nl_point_limit") else (2**28 if thin else 2**31 - 1)


def _rejected_of(b, pos, cell, r_list, model=None):
    """``(bad, reason)`` after an evaluation of the batch at ``pos``/``cell`` failed in the neighbour search or the
    engine's geometry check, or ``(None, None)`` when no structure is to blame.

    First, from one host copy of the cells: structures whose cell collapsed so far that the list cutoff spans more
    periodic images than the search on this device takes (it raises "periodic image count exceeds integer range"
    then; a search of such a cell with a smaller cutoff could not tell), or, on the CPU, more image points (images x
    atoms) than its admission limit ("... exceeds the enumeration limit"). Otherwise every structure is searched
    alone with the cutoff ``_CLOSE_DIST``, on the batch's device and with the batch's own search: one that raises
    (a singular or non-finite cell, a periodic wrap or image shift beyond int32, coincident atoms, also through a
    periodic image) or finds a pair (atoms closer than ``_CLOSE_DIST``, a distance the engines may refuse) is
    marked. The searches raise only for the first failing system of a batch, without naming it; alone, each
    structure answers for itself. Failure path only."""
    from ..neighbors import _open_frames, batched_neighbor_list

    S, dev = b.S, pos.device
    cell_h = np.asarray(cell.detach().to("cpu").numpy(), dtype=np.float64).reshape(S, 3, 3)
    pbc_h = np.stack([np.asarray(it.pbc, dtype=bool) for it in b.items])
    cell_h = _open_frames(cell_h, pbc_h)  # the frames the searches invert (a slab's zero c vector)
    limit = _IMAGE_LIMIT.get(dev.type, _IMAGE_LIMIT_GPU)
    with np.errstate(all="ignore"):
        det = np.linalg.det(cell_h)
        ok = np.isfinite(cell_h).all((1, 2)) & (np.abs(det) > 1e-12)  # else the search names the cell itself
        cinv = np.zeros_like(cell_h)
        if ok.any():
            cinv[ok] = np.linalg.inv(cell_h[ok])
        reach = r_list * np.linalg.norm(cinv, axis=1)  # list cutoff / plane spacing, per lattice direction
    collapsed = ok & (pbc_h & ~(reach <= limit)).any(1)
    if dev.type != "cpu":  # the GPU table also refuses more than 2^31 - 1 bin offsets per atom (a lower bound here)
        with np.errstate(all="ignore"):
            scan = np.where(pbc_h, 2.0 * np.maximum(np.ceil(reach), 1.0) + 1.0, 3.0).prod(axis=1)
        collapsed |= ok & (scan > 2**31 - 1)
    if collapsed.any():
        bad = torch.as_tensor(collapsed, device=dev)
        gpu = "" if dev.type == "cpu" else ", or more than 2^31 - 1 bin offsets in all"
        return bad, (f"the cell collapsed: the list cutoff spans more than {limit} periodic images (a plane spacing "
                     f"below {r_list / limit:.3g} A){gpu}")
    if dev.type == "cpu":  # the CPU list also admits at most _cpu_point_limit() image points (images x atoms)
        n_at = np.diff(np.asarray(b.offsets, dtype=np.float64))
        with np.errstate(all="ignore"):
            images = np.where(pbc_h, 2.0 * np.ceil(reach) + 1.0, 1.0).prod(axis=1)
            thin = (pbc_h & (np.ceil(reach) > 1)).any(1)
        point_limit = np.where(thin, float(_cpu_point_limit(True)), float(_cpu_point_limit(False)))
        over = ok & (n_at > 0) & ((images > 2**31 - 1) | (images * n_at > point_limit))
        if over.any():
            j = int(np.argmax(over))
            return torch.as_tensor(over, device=dev), (
                f"the cell collapsed: the list cutoff spans {images[j]:.3g} periodic images of {int(n_at[j])} atoms, "
                f"more than the CPU search admits ({int(point_limit[j])} image points)")
    bad = np.zeros(S, dtype=bool)
    reasons = []
    pbc = torch.as_tensor(pbc_h, device=dev)
    for j in range(S):
        lo, hi = int(b.offsets[j]), int(b.offsets[j + 1])
        if hi == lo:
            continue
        try:
            with omp_threads(model):  # a CPU model's num_threads
                snd, rcv, _, _ = batched_neighbor_list(pos[lo:hi], cell[j:j + 1], pbc[j:j + 1], _CLOSE_DIST,
                                                       torch.zeros(hi - lo, dtype=torch.int64, device=dev), 1,
                                                       compact=True)
        except (RuntimeError, ValueError) as exc:
            if any(s in str(exc) for s in _GEOMETRY_ERRORS):  # (anything else: not this structure's geometry)
                bad[j] = True
                reasons.append(str(exc))
            continue
        if snd.numel():
            bad[j] = True
            reasons.append(f"atoms {int(snd[0])} and {int(rcv[0])} closer than {_CLOSE_DIST:g} A")
    if not bad.any():
        return None, None
    return torch.as_tensor(bad, device=dev), "; ".join(dict.fromkeys(reasons))


# An atom that moves farther than this (Angstrom) in one step, |v| dt at a step's check, marks a structure that blew up
# although its energies and forces stay finite. Stable water moves no atom more than about 0.16 A per step, and a
# displacement larger than any MACE cutoff in one step is beyond what an integrator follows.
_RUNAWAY_STEP = 10.0


def _vmax(b):
    """The largest atom speed of the batch (0-d device tensor; 0 for a batch without atoms)."""
    v = torch.linalg.vector_norm(b.vel, dim=1)
    return v.amax() if v.numel() else v.new_zeros(())


def _too_fast(vmax, dt):
    """Host test of a synced ``vmax``: some atom moves farther than ``_RUNAWAY_STEP`` per step (or is not finite)."""
    return not (vmax * dt <= _RUNAWAY_STEP)


def _fast_of(b, dt):
    """Per system: an atom moves farther than ``_RUNAWAY_STEP`` per step (``|v| dt``) or its velocity is not finite."""
    fast = ~(torch.linalg.vector_norm(b.vel, dim=1) * dt <= _RUNAWAY_STEP)
    return integ.system_sum(fast.to(b.vel.dtype), b.segments, b.S) > 0


def _fast_reason(vmax, dt):
    return (f"an atom moved {vmax * dt:.3g} A in one step, more than {_RUNAWAY_STEP:g} A, with finite energies and "
            "forces: the time step is too large for this system")


def _nve_core(b, cfg, model):
    """Fused status and log kernels for one ordinary periodic NVE system."""
    if (b.S != 1 or b.pos.device.type != "cuda" or b.real != torch.float64
            or not b.any_periodic or not 0 < b.n_atoms <= 32768 or type(cfg["ensemble"]) is not NVE
            or b.constraints is not None or b.kt_schedule is not None or cfg["log_stress"]
            or cfg.get("hma") is not None or cfg.get("force_dev") or cfg.get("plumed") is not None
            or env_off("TM_MD_FUSED")):
        return None
    from ..model import TurboMACE

    if type(model) is not TurboMACE or not hasattr(b.md_backend, "md_status"):
        return None
    if torch.version.hip is not None:
        return b.md_backend if model.is_hip else None
    return b.md_backend if torch.cuda.get_device_capability(b.pos.device) == (10, 0) else None


def _step_status(b, checks):
    """Return all bound/probe pairs and the maximum speed in one host transfer."""
    return _device_status(b, checks).cpu().numpy()


def _device_status(b, checks):
    if b.md_core is None:
        vmax = torch.linalg.vector_norm(b.vel, dim=1).amax()
        return torch.cat([checks, vmax[None]])
    status = b.vel.new_empty(checks.numel() + 1)
    b.md_core.md_status(b.n_atoms, b.vel.data_ptr(), checks.numel(), checks.data_ptr(),
                        status.data_ptr(), torch.cuda.current_stream(b.pos.device).cuda_stream)
    return status


def _queue_status(b, checks):
    """Start the host copy of :func:`_step_status`; the function returned waits for it."""
    status = _device_status(b, checks)
    host = torch.empty(status.shape, dtype=status.dtype, pin_memory=True)
    host.copy_(status, non_blocking=True)
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream(status.device))

    def wait():
        done.synchronize()
        return host.numpy()

    return wait


def _failed_step(status, k, skin, dt):
    """``(step, fast)``: the first of a chunk's ``k`` steps whose skin bound or probe failed (``None``: all passed).
    ``fast``: only the speed after the last one failed, so the chunk is taken again from step 0 in single steps."""
    for j in range(k):
        if not (status[2 * j] < skin and math.isfinite(status[2 * j + 1])):
            return j, False
    return (0, True) if _too_fast(float(status[2 * k]), dt) else (None, False)


def _nve_flags(b, final=False):
    flags = b.vel.new_empty((2 if final else 1, 1), dtype=torch.bool)
    b.md_core.md_flags(b.n_atoms, b.energy.data_ptr(), b.forces.data_ptr(),
                       b.vel.data_ptr() if final else 0, b.dt, _RUNAWAY_STEP,
                       flags.data_ptr(), torch.cuda.current_stream(b.pos.device).cuda_stream)
    return flags if final else flags[0]


def _nve_sum(b, values):
    """Reduce one contiguous double vector on the same stream as the MD state."""
    scratch = getattr(b, "md_reduction", None)
    if scratch is not None:
        from .. import _core

        total = values.new_empty(1)
        with torch.cuda.device(values.device):
            if _core.md_sum(values.data_ptr(), b.segments.offsets.data_ptr(), total.data_ptr(),
                            scratch.data_ptr(), scratch.numel(), torch.cuda.current_stream().cuda_stream):
                return total
    return integ.system_sum(values, b.segments, b.segments.n)


def _nve_row(b, cfg):
    """Keep the same per-system reduction and asynchronously queue the seven NVE observables."""
    stream = torch.cuda.current_stream(b.pos.device).cuda_stream
    terms = torch.empty_like(b.mass)
    b.md_core.md_twice_ke(b.n_atoms, b.vel.data_ptr(), b.mass.data_ptr(), terms.data_ptr(), stream)
    twice_ke = _nve_sum(b, terms)
    row = b.vel.new_empty((1, 7))
    b.md_core.md_log(twice_ke.data_ptr(), b.energy.data_ptr(), b.W.data_ptr(), b.volume.data_ptr(),
                     b.items[0].dof, cfg["kB"], cfg["GPa"], b.items[0].kt, row.data_ptr(), stream)
    return row


def _bad_of(b):
    """Per system: the last evaluation gave a non-finite energy or force."""
    if getattr(b, "md_core", None) is not None:
        return _nve_flags(b)
    if (integ.on_host(b.energy) and integ.on_host(b.forces) and _core._md_all_finite(b.energy.numpy())
            and _core._md_all_finite(b.forces.numpy())):
        return b.none_bad
    bad_atom = (~torch.isfinite(b.forces)).any(1).to(b.forces.dtype)
    return ~torch.isfinite(b.energy) | (integ.system_sum(bad_atom, b.segments, b.S) > 0)


def _broken_of(b):
    """Per system (after a thermostat or barostat raised): a non-finite position, velocity, energy, force or
    virial, or a periodic cell that is not finite or is singular (``|det| <= 1e-12``, the searches' test; a partially
    periodic cell is judged by the frame the searches invert). The cells' determinants are taken on the host
    (failure path only)."""
    from ..neighbors import _open_frames

    atom = ((~torch.isfinite(b.pos)) | (~torch.isfinite(b.vel)) | (~torch.isfinite(b.forces))).any(1)
    bad = (integ.system_sum(atom.to(b.pos.dtype), b.segments, b.S) > 0) | ~torch.isfinite(b.energy)
    if b.W is not None:
        bad = bad | (~torch.isfinite(b.W)).reshape(b.S, -1).any(1)
    pbc = np.stack([np.asarray(it.pbc, dtype=bool) for it in b.items])
    cell = _open_frames(np.asarray(b.cell.detach().to("cpu").numpy(), dtype=np.float64).reshape(b.S, 3, 3), pbc)
    periodic = pbc.any(1)
    with np.errstate(all="ignore"):
        degenerate = periodic & ~(np.isfinite(cell).all((1, 2)) & (np.abs(np.linalg.det(cell)) > 1e-12))
    return bad | torch.as_tensor(degenerate, device=bad.device)


SYNC_DEFAULT = {"cuda": 16, "mps": 16}  # most steps between host syncs (TM_MD_SYNC); 1 = every step


# CUDA batches of this many atoms or more sync at every step. What the other steps keep for an undo and a step graph takes
# 282 MiB of MD with 135,000 atoms and 762 with 486,680 (MACE-MPA-0, fp32, on a B200), and a step takes the same time.
_CHECK_ATOMS = 100_000
# skin="auto" of such batches when the engine runs them in tiles. Steps take 1% less time than with 0.5 A there, as the
# edges of a tile are made again in every pass, and a list costs so little that one for every step would take 1% more.
_TILE_SKIN = 0.1


def _sync_interval(kind, n_atoms=0):
    """Most MD steps between host syncs: ``TM_MD_SYNC`` if set (any device), else 16 on CUDA below ``_CHECK_ATOMS`` and on
    the Metal state (``kind`` ``"mps"``; eager chunks, no step graphs) and 1 on the CPU, where tensor operations finish
    before they return and a sync costs nothing."""
    if kind == "cuda" and n_atoms >= _CHECK_ATOMS and not env_set("TM_MD_SYNC"):
        return 1
    return sync_interval("TM_MD_SYNC", SYNC_DEFAULT, kind)


# The part of a planned chunk whose status is read during its last evaluation (TM_MD_OVERLAP)
_OVERLAP_PLAN = 0.7
# and the most atoms it is used for: the shorter chunks cost more than the wait they hide at 13,720 on a B200
_OVERLAP_MAX_ATOMS = 8192


def _plan_chunk(last_sync, step, bound, vmax, cfg):
    """``((step, bound, rebuild step, rebuild interval), k)``: steps the next speculative chunk may take before the
    skin rule is expected to ask for a rebuild.

    The bound's growth per step is extrapolated linearly from the larger of its growth since the last sync and half
    its mean growth since the last rebuild, times the safety factor (``cfg["plan_safety"]``, see :func:`_plan_safety`:
    1.0 for small batches, else 1.5; ``2 vmax dt``, twice the largest displacement per step, when no growth is
    seen). After a rebuild (``bound`` 0) the chunk is half the last rebuild interval, or the margin
    over ``2 vmax dt`` if larger. A wrong guess costs the steps after the failing one and a sync, not the
    trajectory: those steps are taken again."""
    s0, b0, s_reb = last_sync[:3]
    interval = last_sync[3] if len(last_sync) > 3 else 0  # steps between the last two rebuilds
    if bound == 0.0:  # a rebuild at this step: the bound starts again from its reference
        interval = step - s_reb
        k = int(cfg["skin"] / (1.5 * 2.0 * vmax * cfg["dt"])) if vmax > 0 else 1
        return (step, 0.0, step, interval), max(1, k, interval // 2)
    growth = 0.0
    if step > s0:  # the recent slope; the mean since the rebuild overstates it once vibrations saturate
        growth = (bound - b0) / (step - s0)
    if step > s_reb:
        growth = max(growth, 0.5 * bound / (step - s_reb))
    if growth <= 0.0:
        growth = 2.0 * vmax * cfg["dt"]
    margin = cfg["skin"] - bound
    if not (math.isfinite(growth) and math.isfinite(margin)) or margin <= 0:
        return (step, bound, s_reb, interval), 1
    k = int(margin / (cfg.get("plan_safety", 1.5) * growth)) if growth > 0 else 1 << 30
    return (step, bound, s_reb, interval), max(1, k)


def _rebuild_cache_on():
    """``TM_MD_REBUILD_CACHE``: a fixed-cell run keeps the host-side preparation of its neighbour searches and skin
    references between rebuilds (default on; ``0`` for A/B). CUDA then checks displacements directly in Cartesian
    coordinates. Avoiding the fractional round trip can change rounding at a skin threshold."""
    import os

    return not os.environ.get("TM_MD_REBUILD_CACHE", "").strip().startswith("0")


def _replays_constraints(kind, b):
    """Whether steps with the batch's constraints need no host."""
    return kind == "cuda" and b.constraints.graph_safe


def _graph_single_on():
    """``TM_MD_GRAPH_SINGLE``: the single steps between speculative chunks (the first step, the steps after an undone
    chunk or a short plan, rebuild steps) also replay the step graphs (default on; ``0`` for the eager single step,
    A/B; trajectories are the same bit for bit)."""
    import os

    return not os.environ.get("TM_MD_GRAPH_SINGLE", "").strip().startswith("0")


def _step_graph_on(kind):
    """Replay integrator halves by default on CUDA, or by explicit opt-in on ROCm."""
    enabled = kind == "cuda" or (kind == "hip" and os.environ.get("TM_HIP_MD_GRAPH") == "1")
    return enabled and not os.environ.get("TM_MD_GRAPH", "").strip().startswith("0")


def _snapshot_cap(b, sync_max, reserved=0):
    """Most steps a speculative chunk (and the step graphs' snapshot ring) may take for batch ``b``: each step keeps a
    copy of positions, velocities and forces (9 float64 per atom), and a quarter of the device's free memory (counting
    torch's cached blocks) is what the copies may use. 16.1M atoms had 1 GiB free beside the engine's workspace: a
    chunk of 3 steps ran out of memory (the 'third md() call' of the W1 close-out was the first call with more than 2
    steps), where the chunk length makes no difference to the trajectory (``TM_MD_SYNC``). With an engine reservation
    (``reserved`` steps) the chunk may also use what the engine left free for it, less 512 MiB."""
    if b.pos.device.type != "cuda":
        return sync_max
    free = _free_device_bytes(b.pos.device)
    k = int(0.25 * free // (_SNAP_BYTES * b.n_atoms))
    if reserved:
        k = max(k, min(reserved, int((free - (512 << 20)) // (_SNAP_BYTES * b.n_atoms))))
    return max(1, min(sync_max, k))


_SNAP_BYTES = 72  # device bytes per atom and step of a speculative chunk's snapshots (positions, velocities, forces)


def _reserve_steps(sync_max):
    """Chunk length the engine keeps room for on large batches, ``TM_MD_RESERVE_STEPS=n``, at most ``sync_max``.
    Default 0 (no reservation: the chunk takes what the engine leaves). Reserving room makes the engine's tiles smaller
    (about 10% slower at 15.9M atoms) and the first skin rebuild can still run out of memory; at tens of seconds per
    step a chunk saves nothing worth that."""
    v = os.environ.get("TM_MD_RESERVE_STEPS", "").strip()
    n = int(v) if v else 0
    return max(0, min(n, sync_max)) if sync_max > 1 else 0


def _free_device_bytes(device):
    """Free device memory, counting torch's cached blocks."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


# batches up to this many atoms plan chunks with the small-batch safety factor (the second on SM100)
_SMALL_PLAN_ATOMS, _SMALL_PLAN_ATOMS_SM100 = 256, 8192


def _plan_safety(n_atoms, device):
    """The factor of :func:`_plan_chunk`: the chunk stops where the bound's extrapolated growth (times the factor) reaches the
    skin. A chunk cut short costs a synchronisation (the GPU idles ~0.1 ms while the host reads the status and launches the
    next step), an undone step costs a whole step of the engine; up to ``_SMALL_PLAN_ATOMS`` atoms a step is 0.4-0.8 ms,
    so the factor is 1.0 there (Si 64 -2.5%, SrTiO3 135 -1.1%, 8 x 60 atoms 0; trajectories are the same bit for bit) and
    1.5 beyond. On SM100 5,000 atoms take 2 ms and the bound is ``_SMALL_PLAN_ATOMS_SM100`` (SrTiO3 at 1000 K on B200:
    1080 atoms -1.4%, 5000 -0.5%, 13720 +0.4%). ``TM_MD_PLAN_SAFETY=f`` sets it (A/B)."""
    import os

    v = os.environ.get("TM_MD_PLAN_SAFETY", "").strip()
    if v:
        return float(v)
    sm100 = (device.type == "cuda" and torch.version.hip is None
             and torch.cuda.get_device_capability(device) == (10, 0))
    return 1.0 if n_atoms <= (_SMALL_PLAN_ATOMS_SM100 if sm100 else _SMALL_PLAN_ATOMS) else 1.5


def degrees_of_freedom(n, bound, masses, fix_com):
    """``(dof, com)`` of a structure of ``n`` atoms with bound constraints ``bound`` (``[]`` for none): ``3 n`` less
    what the constraints remove and, when the centre-of-mass motion is removed (``com``: ``fix_com`` unless a
    constraint anchors the structure), the translations the constraints leave free; at least 0."""
    from .. import constraints as cons_mod

    com = fix_com and not cons_mod.anchors(bound)
    dof = 3 * n - cons_mod.removed_dof(bound, masses)
    if com and not cons_mod.fixes_com(bound):
        dof -= cons_mod.free_translations(bound)
    return max(dof, 0), com


def check_npt_constraints(ensemble, bound, domains=False):
    """Refuse the constraint and barostat combinations a barostat cannot handle (``NotImplementedError``):
    a spring to a point (it does not move with the cell, so it has no virial), bond-length and internal-coordinate
    constraints with ``MonteCarloBarostat`` (scaling the atoms stretches the bonds), and FixSymmetry with barostats
    whose own per-axis state the group average of the cell would not keep consistent. Atom-pair restraints add their
    virial and position constraints hold in the reference frame of the cell."""
    if not ensemble.varies_cell or not any(bound):
        return
    from ..constraints import ExternalForce, FixBondLengths, FixInternals, FixSymmetry, Hookean
    from .barostats import LangevinPiston
    from .melchionna import Melchionna

    from .montecarlo import MonteCarloBarostat

    if isinstance(ensemble.barostat, MonteCarloBarostat) and (ensemble.barostat.anisotropic or ensemble.barostat.aimed):
        raise NotImplementedError("anisotropic or aimed MonteCarloBarostat needs unconstrained atoms "
                                  "without restraints")

    # barostats that scale the bonded clusters as rigid bodies: the Monte-Carlo move and the time-stepping barostats
    # with molecular=True
    scaling = [type(c).__name__ for c in ensemble.components
               if isinstance(c, MonteCarloBarostat) or getattr(c, "molecular", False)]
    if scaling:
        from ..constraints import FixAtoms, FixCartesian, FixCom, FixedLine, FixedPlane

        name = scaling[0]
        for cons in bound:
            kinds = {type(c) for c, _ in cons}
            if kinds & {FixBondLengths, FixInternals} and kinds & {FixAtoms, FixCartesian, FixCom, FixedLine,
                                                                    FixedPlane}:
                raise NotImplementedError(
                    "bond or internal-coordinate constraints with fixed atoms, lines, planes or FixCom and "
                    f"{name} (molecular scaling) are not implemented: the cell move scales the centres of the "
                    "bonded clusters, which a fixed atom inside a cluster would contradict; use another barostat "
                    "(without molecular=True)")
            if domains and kinds & {FixBondLengths, FixInternals}:
                raise NotImplementedError(f"bond constraints with {name} (molecular scaling) and domains= are not "
                                          "implemented")
            for c, _ in cons:
                if isinstance(c, FixSymmetry):
                    if name == "MonteCarloBarostat":
                        raise NotImplementedError("FixSymmetry with MonteCarloBarostat is not implemented (not tested "
                                                  "with the volume move); use another barostat")
                    raise NotImplementedError(f"FixSymmetry with {name}(molecular=True) is not implemented; use "
                                              "atomic scaling")
    for cons in bound:
        for c, _ in cons:
            if domains and isinstance(c, (Hookean, ExternalForce)):
                raise NotImplementedError(f"{type(c).__name__} with a barostat and domains= is not implemented (its "
                                          "virial is added on one device only)")
            if isinstance(c, Hookean) and c.to_point:
                raise NotImplementedError("Hookean to a point with a barostat is not implemented: the point does not "
                                          "move with the cell, so its virial depends on the origin; spring two atoms "
                                          "instead")
    kinds = {type(c) for cons in bound for c, _ in cons}
    if FixSymmetry in kinds:
        for comp in ensemble.components:
            if (isinstance(comp, LangevinPiston) and comp.anisotropic) or \
                    (isinstance(comp, Melchionna) and comp.mask is not None):
                raise NotImplementedError(f"FixSymmetry with {comp!r} is not implemented: its per-axis state would "
                                          "break the symmetry; use CRescale, BerendsenBarostat, MTK, MaskedMTK with "
                                          "a mask the space group leaves invariant, an isotropic barostat or "
                                          "Melchionna without a mask")
