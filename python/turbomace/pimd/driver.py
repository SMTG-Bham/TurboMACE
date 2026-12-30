"""Batched path-integral molecular dynamics.

:func:`pimd` runs ``W`` independent walkers (structures) as ring polymers of ``P`` beads at their physical
temperatures. Each step is the PILE-L splitting

``O(dt/2) B(dt/2) A(dt) [forces] B(dt/2) O(dt/2)``

where A is the exact free ring-polymer flow (:mod:`turbomace.pimd.normal_modes`), B the kick by the physical force
on each bead (the springs are in A, not in B) and O the normal-mode Langevin step (:class:`PILE`). With P = 1 it is
classical Langevin dynamics (velocity Verlet without a thermostat). All of it runs on the model's device. On CUDA
the half steps replay as CUDA graphs and, without a host-side bias, steps run in speculative chunks with one host
synchronisation each (``TM_PIMD_SYNC``, ``TM_PIMD_GRAPH``; see :class:`_Run`).

Every bead of every walker is one system of one batched force call (:class:`turbomace.pimd.forces.BeadForces`).
Random numbers are counter-based and keyed by walker id (:mod:`turbomace.pimd.noise`), so a walker's trajectory does
not depend on which walkers run beside it, and a checkpoint restores the generator exactly.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Callable, List, Optional

import numpy as np

from .. import units
from .._batching import _structure_list
from .._env import env_off
from .._simulation import sync_interval
from ..neighbors import call_atoms, check_skin, packed_skin
from . import checkpoint as ckpt
from .config import PIMDConfig, array_digest, dispersion_identity, model_identity
from .estimators import FIELDS, STRESS_LOG_FIELDS, estimators, kinetic_cv_atoms, kinetic_cv_tensors, radius_of_gyration
from .barostat import CentroidBarostat
from .bias import CentroidBias, DistanceRestraint
from .exchange import ReplicaExchange
from .forces import (Contraction, _bead_device, _has_dipole, bead_input_identity, bead_inputs, path_forces,
                     resolve_contraction)
from .hma import HMA, HarmonicEstimates
from ._ring import native_ring
from .parallel import dispatch_pimd
from .noise import (BAROSTAT, INIT_MOMENTA, INIT_POSITIONS, THERMOSTAT, counter_tag, hashed_keys, mode_keys,
                    normals, normals_tagged, seed_tag)
from .normal_modes import (FREE_RING_SCHEMES, free_ring_coefficients, free_ring_step, from_modes, to_modes,
                           transform)
from .state import RingPolymerState, resolve_masses, resolve_pbc
from .suzuki_chin import SuzukiChinForces
from .gle import ModeGLE, PIGLET
from .thermostats import PILE, check_thermostat, mode_frequencies

__all__ = ["LOG_DTYPE", "LOG_NPT_DTYPE", "LOG_STRESS_DTYPE", "PIMDFrame", "PIMDResult", "PIMDStats", "pimd", "read_log",
           "read_trajectory"]

#: Below this effective sample fraction of the Takahashi-Imada weights, ``PIMDResult.mean(..., reweight="ti")``
#: warns (32 waters at P = 8 and 300 K give 0.003, at P = 16 0.17).
TI_MIN_SAMPLE_FRACTION = 0.1
LOG_DTYPE = np.dtype([("step", "i8"), ("time", "f8")] + [(f, "f8") for f in FIELDS])
#: The log of a run with ``log_stress=True``: :data:`LOG_DTYPE` and the pressure and stress fields.
LOG_STRESS_DTYPE = np.dtype(LOG_DTYPE.descr + [(f, "f8") for f in STRESS_LOG_FIELDS])
LOG_SC_DTYPE = np.dtype(LOG_DTYPE.descr + [("potential_td", "f8"), ("kinetic_op", "f8")])
#: The log of a run with a barostat: :data:`LOG_STRESS_DTYPE` and the volume (A^3).
LOG_NPT_DTYPE = np.dtype(LOG_STRESS_DTYPE.descr + [("volume", "f8")])
_DEFAULT_THERMOSTAT = PILE(tau=100.0)
#: The skin that ``skin="auto"`` (the default) gives a path-integral run unless its calls can leave the skin out: twice
#: the MD skin of large calls, since beads move about ``sqrt(P)`` times faster than atoms.
PIMD_AUTO_SKIN = 1.0
# half circles the fastest ring mode may turn per exact step: a 3700 cm^-1 vibration makes the step unstable from 0.99
# at 0.5 fs and from 0.95 at 1 fs, for both splittings and any friction
_RESONANCE = 0.95
_LOG_NAME = "log.csv"
_TRAJ_DIR = "trajectory"
_TRAJ_SHAPE = "shape.json"
# per-frame fields on disk: raw little-endian arrays appended frame by frame
_TRAJ_FIELDS = (("steps", "<i8"), ("positions", "<f8"), ("rgyr", "<f8"), ("kinetic_cv_atoms", "<f8"),
                ("centroid_momenta", "<f8"), ("centroid_forces", "<f8"))
_TRAJ_TENSORS = ("kinetic_cv_tensors", "<f8")  # with kinetic_cv_tensors=True only
_TRAJ_DIPOLE = ("centroid_dipole", "<f8")
_TRAJ_CELLS = ("cells", "<f8")  # with a barostat only


@dataclass
class PIMDResult:
    """Outcome of one walker.

    Attributes
    ----------
    atoms : ase.Atoms
        The input structure at the final centroid positions, with the masses used and the centroid momenta (after a
        run with ``sampling_masses`` scaled to the physical masses at the same temperature).
        ``atoms.calc`` is ``None``: the potential is evaluated at the beads, not at the centroid (use
        ``energy``). A failed walker is returned with its input geometry, as in :class:`turbomace.md.MDResult`.
    energy : float
        Final potential energy estimator ``(1/P) sum_s V(q_s)`` (eV, the log's ``potential``; NaN if ``failed``).
    beads, bead_momenta : numpy.ndarray
        Final bead positions and momenta ``[P, n, 3]`` (continuous paths, not wrapped); for a failed walker, the
        positions at which the model (or the bias) returned a non-finite value.
    log : numpy.ndarray
        One row per log step (:data:`LOG_DTYPE`, or :data:`LOG_STRESS_DTYPE` with ``log_stress=True``); with a
        checkpoint directory, the whole run's log across restarts.
    trajectory, trajectory_steps : numpy.ndarray or None
        Centroid positions ``[frames, n, 3]`` (bead positions ``[frames, P, n, 3]`` with ``beads_in_trajectory``)
        and their steps, every ``trajectory_interval`` steps; ``None`` without frames, as in
        :class:`turbomace.md.MDResult`. The per-frame arrays below are ``None`` then as well. With a checkpoint
        directory the frames cover the whole run across restarts: they are kept on disk during the run and read
        at the end (:func:`read_trajectory` with ``mmap=True`` reads them without loading).
    rgyr : numpy.ndarray or None
        Per-atom radius of gyration ``[frames, n]`` (Angstrom) at the trajectory frames.
    kinetic_cv_atoms : numpy.ndarray or None
        Per-atom centroid-virial kinetic energy ``[frames, n]`` (eV) at the trajectory frames; a frame's row sums
        to the walker's ``kinetic_cv`` at that step. Its mean gives ``dF/dm_i = -<K_i>/m_i`` (isotope effects).
    centroid_momenta : numpy.ndarray or None
        Centroid momenta ``[frames, n, 3]`` (ASE units, as ``atoms.get_momenta()``) at the trajectory frames: the
        bead average of the momenta, so the centroid velocity is ``centroid_momenta / mass``. These and
        ``bead_momenta`` belong to the ``sampling_masses`` of a run that has them.
    centroid_forces : numpy.ndarray or None
        Bead average of the potential's forces ``[frames, n, 3]`` (eV/A, no bias) at the trajectory frames: the
        force on the centroid (its mean along a frozen centroid coordinate is minus the centroid free-energy
        gradient).
    kinetic_cv_tensors : numpy.ndarray or None
        Per-atom centroid-virial kinetic-energy tensors ``[frames, n, 3, 3]`` (eV, symmetric) at the trajectory
        frames, with ``kinetic_cv_tensors=True`` (``None`` otherwise): their traces are ``kinetic_cv_atoms``.
        :func:`~turbomace.pimd.estimators.bond_frame` turns them into a frame that moves with a bond.
    centroid_dipole : numpy.ndarray or None
        For PolarMACE and MACEField, the bead-averaged total dipole at each frame, shape ``[frames, 3]`` in e Angstrom.
        The charge-position term uses continuous bead positions, including across periodic image changes.
    trajectory_cells : numpy.ndarray or None
        With a barostat, the cell ``[frames, 3, 3]`` at the trajectory frames (``None`` otherwise); ``atoms`` then
        has the final cell.
    hma : HarmonicEstimates or None
        Harmonic-mapping estimates on the production frames when requested.
    exchanges : tuple of int or None
        With replica exchange, ``(attempts, accepted)`` of the swaps between this walker and the next one up its
        group (by temperature or window centre; ``(0, 0)`` for the last), across restarts.
    exchange_balance : dict or None
        With replica exchange, the exchange balance of the same pair (:mod:`turbomace.md.exchange`): ``downhill``
        (attempts with ``D > 0``), ``uphill_acceptance`` (the summed ``exp(D)`` of the attempts with ``D < 0``, equal to
        ``downhill`` within error when both walkers are at equilibrium) and ``balance_z`` (their difference over its
        standard error from block sums; ``nan`` before two whole blocks), across restarts from checkpoints that hold
        it. A :class:`~turbomace.TurboMACEWarning` names a pair beyond ``|z| > 6``. ``None`` for the last walker.
    steps : int
        Steps completed.
    failed : bool
        A non-finite energy or force stopped this walker; ``steps`` are the steps completed before. A restart
        from a checkpoint returns the same result for it.
    stopped : bool
        Its PLUMED input asked the run to stop (``COMMITTOR``) at step ``steps``, which ended this walker there, not
        failed: ``atoms``, ``energy``, ``beads`` and the log are its state at that step. The other walkers went on.
    config : dict
        The run's configuration record.
    structure_id : int or None
        This walker's identifier in the configuration record.
    """

    atoms: object
    energy: float
    beads: np.ndarray
    bead_momenta: np.ndarray
    log: np.ndarray
    trajectory: Optional[np.ndarray]
    trajectory_steps: Optional[np.ndarray]
    rgyr: Optional[np.ndarray]
    kinetic_cv_atoms: Optional[np.ndarray]
    centroid_momenta: Optional[np.ndarray]
    centroid_forces: Optional[np.ndarray]
    steps: int
    failed: bool
    config: dict
    structure_id: Optional[int] = None
    kinetic_cv_tensors: Optional[np.ndarray] = None
    trajectory_cells: Optional[np.ndarray] = None
    exchanges: Optional[tuple] = None
    centroid_dipole: Optional[np.ndarray] = None
    hma: Optional[HarmonicEstimates] = None
    exchange_balance: Optional[dict] = None
    stopped: bool = False

    def mean(self, name: str, discard: float = 0.0, reweight: Optional[str] = None,
             temperature: Optional[float] = None):
        """``(mean, standard error, statistical inefficiency)`` of a log field over the rows at times of at least
        ``discard`` fs (the equilibration left out, as in :func:`~turbomace.pimd.umbrella_pmf`).

        ``reweight="ti"`` gives the Takahashi-Imada potential, kinetic (``kinetic_cv`` or ``kinetic_prim``)
        and total energy (``energy``), or the mean radius of gyration of the finite-P TI paths (``rgyr``).
        The total uses the same centroid-virial correction as ``kinetic_cv`` and includes its covariance
        with the potential in the error.
        ``temperature`` (K) defaults to the walker's sampling temperature. Applies to unbiased, unconstrained
        runs with full-bead forces. Warns
        (:class:`~turbomace.TurboMACEWarning`) when the weights' effective sample fraction is below
        :data:`TI_MIN_SAMPLE_FRACTION`."""
        from .statistics import mean_and_error, reweighted_mean

        rows = self.log[self.log["time"] >= discard]
        if reweight is None:
            return mean_and_error(rows[name])
        if reweight != "ti":
            raise ValueError(f"reweight is None or 'ti', not {reweight!r}")
        if (self.config.get("thermostat") or {}).get("type") == "PIGLET":
            raise ValueError("Takahashi-Imada reweighting needs canonical path sampling")
        scheme = self.config.get("path_integral", "trotter")
        if scheme != "trotter":
            raise ValueError(f"Takahashi-Imada reweighting is derived for the Trotter path integral; this run used "
                             f"path_integral={scheme!r}")
        if self.config.get("bias") is not None:
            raise ValueError("Takahashi-Imada reweighting needs an unbiased run")
        if self.config.get("fixed") is not None or self.config.get("fix_com") is not None:
            raise ValueError("Takahashi-Imada reweighting is not validated with fixed atoms (FixAtoms, FixCartesian) "
                             "or a fixed centre of mass (FixCom)")
        if self.config.get("barostat") is not None:
            raise ValueError("Takahashi-Imada reweighting is derived at constant volume; this run had a barostat")
        if self.config.get("freeze_centroid") is not None or self.config.get("constrain_centroid") is not None:
            raise ValueError("Takahashi-Imada reweighting needs unconstrained centroids")
        correction = self.config.get("contraction")
        if correction and correction["beads"] != self.config["beads"]:
            raise ValueError("Takahashi-Imada reweighting needs full-bead forces")
        temps = self.config["temperature"]
        if self.structure_id is not None:
            temps = [temps[self.config["structure_ids"].index(self.structure_id)]]
        if temperature is None:
            if len(set(temps)) != 1:
                raise ValueError("pass the sampling temperature of this walker")
            temperature = temps[0]
        if temperature not in temps:
            raise ValueError("temperature must match the walker's sampling temperature")
        from .estimators import takahashi_imada
        from .statistics import effective_sample_fraction

        # Eq. 22 of doi:10.1021/ct400911m adds the primitive TI correction to the ordinary virial mean.
        offset = None
        if name in ("kinetic_cv", "energy"):
            offset = rows["kinetic_cv"] - rows["kinetic_prim"]
            if name == "kinetic_cv":
                name = "kinetic_prim"
        values, log_w = takahashi_imada(rows, name, temperature)
        frac = effective_sample_fraction(log_w)
        if frac < TI_MIN_SAMPLE_FRACTION:
            import warnings

            from .._warn import TurboMACEWarning

            warnings.warn(f"Takahashi-Imada weights are uneven (effective sample fraction {frac:.3g} < "
                          f"{TI_MIN_SAMPLE_FRACTION}): few samples carry the average, so the reweighted mean and its "
                          f"error are unreliable; use more beads or fewer atoms per walker", TurboMACEWarning,
                          stacklevel=2)
        return reweighted_mean(values, log_w, offset=offset)


@dataclass
class PIMDFrame:
    """What ``callback`` receives at a log step: host arrays over the walkers still running.

    ``indices`` are their positions in the input, ``structure_ids`` their ids, ``log`` their log rows
    (:data:`LOG_DTYPE`) and ``centroids`` their centroid positions ``[n, 3]`` (Angstrom)."""

    step: int
    indices: List[int]
    structure_ids: List[int]
    log: np.ndarray
    centroids: List[np.ndarray]


@dataclass
class PIMDStats:
    """Counters and wall times (s) of a run (``return_stats=True``).

    ``host_syncs`` counts the driver's synchronisations (skin and non-finite checks, chunk ends, centroid copies for a
    host-side bias), ``chunks`` the speculative chunks, ``replays`` those undone and ``replayed_steps`` the steps
    taken again. ``step_graph_captures`` and ``step_graph_replays`` count successful CUDA half-step
    recordings and launches, including speculative work. ``step_graph_setup_s`` is host time inside the
    capture calls, already included in propagation. Stage times sync the device at every stage, so they
    profile a run but slow it."""

    steps: int = 0
    rebuilds: int = 0
    force_retries: int = 0
    force_batches: int = 1
    restarted_from: Optional[int] = None
    host_syncs: int = 0
    chunks: int = 0
    replays: int = 0
    replayed_steps: int = 0
    times: dict = field(default_factory=lambda: {k: 0.0 for k in
                                                 ("forces", "neighbours", "propagation", "bias", "io", "total")})
    step_graph_captures: int = 0
    step_graph_replays: int = 0
    step_graph_setup_s: float = 0.0


def _validate(beads, steps, timestep, log_interval, trajectory_interval, checkpoint_interval, keep, init, seed,
              max_atoms, checkpoint_dir, beads_in_trajectory, return_stats, free_ring, kinetic_tensors=False,
              log_stress=False):
    from .._batching import _validate_batch_limits
    from .._validation import count, number

    count("beads", beads)
    number("steps", steps, positive=False, integer=True, minimum=0, bool_error="an integer")
    number("timestep", timestep)
    number("log_interval", log_interval, positive=True, integer=True, bool_error="an integer")
    for name, v in (("trajectory_interval", trajectory_interval), ("checkpoint_interval", checkpoint_interval)):
        number(name, v, positive=False, integer=True, minimum=0, bool_error="an integer")
    count("keep", keep)
    number("seed", seed, positive=False, integer=True, minimum=0, bool_error="an integer")
    if init not in ("classical", "free"):
        raise ValueError(f"init must be 'classical' or 'free', got {init!r}")
    if free_ring not in FREE_RING_SCHEMES:
        raise ValueError(f"free_ring must be one of {', '.join(map(repr, FREE_RING_SCHEMES))}, got {free_ring!r}")
    _validate_batch_limits(max_atoms=max_atoms)
    if checkpoint_dir is None and (checkpoint_interval or keep != 1):
        raise ValueError("checkpoint_interval and keep need checkpoint_dir")
    for name, v in (("beads_in_trajectory", beads_in_trajectory), ("return_stats", return_stats),
                    ("kinetic_cv_tensors", kinetic_tensors), ("log_stress", log_stress)):
        if not isinstance(v, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean, got {v!r}")
    if kinetic_tensors and not trajectory_interval:
        raise ValueError("kinetic_cv_tensors are kept at the trajectory frames: they need trajectory_interval")


PATH_INTEGRALS = ("trotter", "eco", "suzuki-chin")


def _path_integral(path_integral, omega_max):
    """The checked ``omega_max`` (cm^-1; ``None`` for Trotter springs) of ``pimd``'s ``path_integral``."""
    from .._validation import number

    if path_integral not in PATH_INTEGRALS:
        raise ValueError(f"path_integral must be one of {', '.join(map(repr, PATH_INTEGRALS))}, got {path_integral!r}")
    if path_integral != "eco":
        if omega_max is not None:
            raise ValueError("omega_max applies to path_integral='eco' only")
        return None
    if omega_max is None:
        raise ValueError("path_integral='eco' needs omega_max, the highest vibrational wavenumber (cm^-1) to fit up to")
    return number("omega_max", omega_max)


def _exchange_inputs(models, at):
    """Identity of the physical Hamiltonian inputs that travel with a window's model call."""
    record = {}
    for role, model in models:
        if model is None:
            continue
        record.update({f"{role}.{key}": digest for key, digest in bead_input_identity(model, at).items()})
    return record


def _centroid_surfaces(state, mlist, freeze, constraint, fix_com):
    """Masks and target values the two incoming centroids and their tangent momenta must share."""
    surfaces = {}
    if freeze is not None or fix_com is not None:
        qc = np.split(state.centroid().cpu().numpy(), state.offsets[1:-1])
        if freeze is not None:
            masks = [freeze[int(w)] for w in state.walker_ids]
            surfaces["frozen centroid mask"] = masks
            surfaces["frozen centroid positions"] = [q[m] for q, m in zip(qc, masks)]
        if fix_com is not None:
            surfaces["centroid centre of mass"] = [np.average(q, axis=0, weights=m) for q, m in zip(qc, mlist)]
    if constraint is not None:
        surfaces["centroid constraint target"] = [constraint[1][int(w)] for w in state.walker_ids]
    return surfaces


def _exchange_plan(exchange, items, mlist, temps, ids, bias, models, fixed, barostat, surfaces, slist=None):
    """Record the groups in ladder order and the physical inputs that exchange must preserve."""
    from .umbrella import _PlumedWindowBias

    if not isinstance(exchange, ReplicaExchange):
        raise TypeError(f"exchange must be a turbomace.pimd.ReplicaExchange or None, got {exchange!r}")
    W = len(items)
    groups = exchange.groups if exchange._group_ids is not None else (exchange.groups or [list(range(W))])
    if any(not 0 <= i < W for g in groups for i in g):
        raise ValueError(f"exchange groups must index the {W} structures")
    window = bias is not None
    if window and not isinstance(bias, (DistanceRestraint, _PlumedWindowBias)):
        raise ValueError("replica exchange needs a DistanceRestraint or generated UmbrellaWindows.proton_transfer bias")
    if any(len(g) < 2 for g in groups):
        raise ValueError("replica exchange groups need at least two walkers")
    inputs = [_exchange_inputs(models, at) for at in items]
    centres = np.broadcast_to(bias.at, (W,)) if window else None
    cells = np.array([at.cell.array for at in items])
    if barostat is not None:  # the volume moves, while the normalized cell shape is fixed
        cells = cells / np.cbrt(np.abs(np.linalg.det(cells)))[:, None, None]
    out = []
    for g in groups:
        ref = items[g[0]]
        for i in g[1:]:
            a = items[i]
            if (len(a) != len(ref) or not np.array_equal(a.numbers, ref.numbers)
                    or not np.array_equal(mlist[i], mlist[g[0]]) or not np.array_equal(a.pbc, ref.pbc)):
                raise ValueError("replica exchange needs walkers with the same atoms, masses and cell in a group")
            if slist is not None and not np.array_equal(slist[i], slist[g[0]]):
                raise ValueError("replica exchange needs walkers with the same sampling_masses in a group")
            if barostat is not None and not np.allclose(cells[i], cells[g[0]], rtol=1e-12, atol=1e-12):
                raise ValueError("replica exchange with an isotropic barostat needs the same normalized cell shape")
            if barostat is None and not np.array_equal(cells[i], cells[g[0]]):
                raise ValueError("replica exchange needs walkers with the same atoms, masses and cell in a group")
            if inputs[i] != inputs[g[0]]:
                raise ValueError("replica exchange needs identical model inputs (charge, spin, field, head and "
                                 "embedding features) within each group")
            if fixed is not None and (not np.array_equal(fixed[i], fixed[g[0]])
                                      or not np.array_equal(a.positions[fixed[i]], ref.positions[fixed[g[0]]])):
                raise ValueError("replica exchange needs identical fixed coordinate masks and positions in a group")
            for name, values in surfaces.items():
                if not np.allclose(values[i], values[g[0]], rtol=0, atol=1e-12):
                    raise ValueError(f"replica exchange needs the same {name} within each group")
        t = temps[list(g)]
        if window:
            if not np.all(t == t[0]):
                raise ValueError("umbrella windows exchange at one temperature")
            order = sorted(g, key=lambda i: centres[i])
        else:
            if len(set(t.tolist())) != len(g):
                raise ValueError("a temperature ladder needs a different temperature for every walker of a group")
            order = sorted(g, key=lambda i: temps[i])
        out.append([int(ids[i]) for i in order])
    record = {"interval": exchange.interval, "kind": "window" if window else "temperature", "groups": out}
    if exchange._group_ids is not None and exchange._group_ids != list(range(len(out))):
        record["group_ids"] = exchange._group_ids  # the RNG ordinals must also match on restart
    if any(inputs):
        record["model_inputs"] = inputs
    if "frozen centroid positions" in surfaces:
        record["frozen_centroid_positions"] = array_digest(*surfaces["frozen centroid positions"])
    if fixed is not None:
        record["fixed_positions"] = array_digest(*[at.positions[mask] for at, mask in zip(items, fixed)])
    return record


def _temperatures(temperature, W):
    """One temperature (K) per structure, as :meth:`turbomace.md.MD.run` checks them (positive here)."""
    temps = np.asarray(temperature, dtype=np.float64)
    if temps.ndim == 0:
        temps = np.full(W, float(temps))
    if temps.shape != (W,):
        raise ValueError("temperature must be one value or one per structure")
    if not (np.isfinite(temps).all() and (temps > 0).all()):
        raise ValueError("temperature must be positive and finite")
    return temps


def _per_structure_masses(masses, items, single, name="masses"):
    """``masses`` as one entry per structure: ``None``, a dict (its elements checked against the structures), one
    array per structure, or one array for all of them. ``name`` is the argument's."""
    from .state import check_mass_elements

    W = len(items)
    if masses is None:
        return [None] * W
    if isinstance(masses, dict):
        check_mass_elements(masses, items, name)
        return [masses] * W
    if not isinstance(masses, (str, bytes)) and hasattr(masses, "__len__") and len(masses) and \
            np.ndim(masses[0]) == 0 and (single or all(len(at) == len(masses) for at in items)):
        return [masses] * W
    if isinstance(masses, (str, bytes)) or not hasattr(masses, "__len__") or len(masses) != W or \
            any(np.ndim(m) != 1 for m in masses):
        raise ValueError(f"{name} must be None, a dict, or one array of atom masses per structure ({W})")
    return list(masses)


def _ase_constraints(items):
    """``(fixed, com)`` of :func:`fixed_coordinates` and :func:`com_fixed` from one conversion of every structure's
    ASE constraints."""
    from ..constraints import FixAtoms, FixCartesian, FixCom, constraints_from_ase

    fixed = [None] * len(items)
    com = [False] * len(items)
    for i, at in enumerate(items):
        if not at.constraints:
            continue
        names = ", ".join(sorted({type(c).__name__ for c in at.constraints}))
        refusal = (f"structure {i} has ASE constraints ({names}); path-integral runs support FixAtoms, FixCartesian "
                   "and FixCom only (remove the others with atoms.set_constraint())")
        try:
            converted = constraints_from_ase(at, i)
        except ValueError:
            raise NotImplementedError(refusal) from None
        mask = np.zeros((len(at), 3), dtype=bool)
        for c in converted:
            if isinstance(c, FixCom):
                com[i] = True
                continue
            if not isinstance(c, (FixAtoms, FixCartesian)):
                raise NotImplementedError(refusal)
            data = c.bind(at)
            mask[data["idx"]] |= True if isinstance(c, FixAtoms) else np.asarray(c.mask, dtype=bool)
            fixed[i] = mask
    if all(m is None for m in fixed):
        fixed = None
    else:
        fixed = [np.zeros((len(at), 3), dtype=bool) if m is None else m for m, at in zip(fixed, items)]
    return fixed, (com if any(com) else None)


def fixed_coordinates(items):
    """The fixed coordinates of every structure (``[n, 3]`` booleans, or ``None`` if no structure fixes any): ASE's
    ``FixAtoms`` and ``FixCartesian``; ``FixCom`` is reported by :func:`com_fixed`, and other constraints raise
    ``NotImplementedError``."""
    return _ase_constraints(items)[0]


def com_fixed(items):
    """Which structures carry ASE's ``FixCom`` (each walker's centroid centre of mass stays put), as a list of
    booleans, or ``None`` if none does."""
    return _ase_constraints(items)[1]


def _check_inputs(items):
    """``(fixed, com)`` (:func:`fixed_coordinates`, :func:`com_fixed`), after warning once about input momenta."""
    import warnings

    from .._warn import TurboMACEWarning

    if any(at.has("momenta") and np.any(at.get_momenta() != 0) for at in items):
        warnings.warn("pimd ignores the input momenta: the bead momenta are drawn at P T from the seed (use "
                      "checkpoint_dir to continue a path-integral run)", TurboMACEWarning, stacklevel=3)
    return _ase_constraints(items)


def _constraint(constrain_centroid, freeze_centroid, items, ids):
    """``(cv, {walker id: value})`` from ``pimd``'s ``constrain_centroid=(cv, at)``."""
    from .cv import CentroidCV

    if freeze_centroid is not None:
        raise ValueError("freeze_centroid and constrain_centroid cannot be combined")
    try:
        cv, at = constrain_centroid
    except (TypeError, ValueError):
        raise ValueError("constrain_centroid must be a pair (cv, at)") from None
    if not isinstance(cv, CentroidCV):
        raise TypeError(f"constrain_centroid needs a turbomace.pimd CartesianCV or DistanceCV, got {cv!r}")
    at = np.atleast_1d(np.asarray(at, dtype=np.float64))
    if at.ndim != 1 or len(at) not in (1, len(items)) or not np.isfinite(at).all():
        raise ValueError(f"constrain_centroid's at must be finite, one value or one per structure ({len(items)})")
    for i, a in enumerate(items):
        cv.check(len(a))
        if a.pbc.any():
            raise ValueError(f"constrain_centroid needs isolated structures; structure {i} is periodic")
    at = np.broadcast_to(at, (len(items),))
    return cv, {int(ids[i]): float(at[i]) for i in range(len(items))}


def _place_on_surface(state, cons, masses):
    """Move each walker's starting paths rigidly so that the centroid is on ``xi = at`` (along ``M^-1 grad xi``)."""
    import torch

    cv, at = cons
    q = state.q.cpu().numpy()
    for w in range(state.W):
        a0, a1 = state.offsets[w], state.offsets[w + 1]
        qc = q[:, a0:a1].mean(0)
        q[:, a0:a1] += (cv.place(qc, masses[w], at[int(state.walker_ids[w])]) - qc)[None]
    state.q.copy_(torch.as_tensor(q, device=state.device))


def _packed_skin(tm, items, pbc, beads, max_atoms, dev):
    """The skin of a CUDA run whose calls can leave the skin's edges out, or 0 for :data:`PIMD_AUTO_SKIN`."""
    if dev.type != "cuda":
        return 0.0
    sizes = [len(at) for at in items]
    n = call_atoms(sizes * beads, sum(sizes) * beads if max_atoms is None else int(max_atoms))
    return packed_skin(tm, n, np.array([at.cell.array for at in items]), np.array(pbc), dev, np.array(sizes),
                       np.concatenate([at.numbers for at in items]))


@dispatch_pimd
def pimd(structures, model, beads: int, temperature=300.0, timestep: float = 0.5, steps: int = 1000,
         thermostat=_DEFAULT_THERMOSTAT, masses=None, seed: int = 0, init: str = "classical", skin="auto",
         free_ring: str = "exact",
         max_atoms=None, log_interval: int = 10, trajectory_interval: int = 0, beads_in_trajectory: bool = False,
         checkpoint_dir=None, checkpoint_interval: int = 0, keep: int = 1, structure_ids=None, bias=None,
         return_stats: bool = False, initial_beads=None, freeze_centroid=None,
         callback: Optional[Callable[[PIMDFrame], None]] = None, constrain_centroid=None, splitting: str = "obabo",
         contraction=None, path_integral: str = "trotter", omega_max=None, kinetic_cv_tensors: bool = False,
         log_stress: bool = False, barostat=None, exchange=None, fd_epsilon=None, hma=None,
         sampling_masses=None, device=None,
         precision=None, radial=None, spline_tol=None, dispersion=None, elements=None, spline_mem_budget=None,
         num_threads=None, head=None, *, split_beads=False, mode_state=False, combine_thermostat=False):
    """Path-integral MD of one structure or many, each a ring polymer of ``beads`` beads.

    Parameters
    ----------
    structures : ase.Atoms or sequence of ase.Atoms
        The walkers: isolated (no periodic direction) or fully periodic, at a fixed cell. Of ASE's constraints,
        ``FixAtoms`` and ``FixCartesian`` (fixed coordinates) and ``FixCom`` (a fixed centroid centre of mass) are
        supported.
        Input momenta are ignored (with a :class:`~turbomace.TurboMACEWarning`): the bead momenta are drawn at
        ``P T`` from ``seed``, since classical momenta do not give the internal modes.
    model : TurboMACE, str or os.PathLike
        The potential (a ``.tmace`` path is loaded with the load options below: CPU fp64 by default).
    beads : int
        ``P``, the same for every walker (1 is classical dynamics).
    split_beads : bool
        With a CUDA :class:`~turbomace.multi_gpu.MultiGPU` pool, divide the bead forces of each ring among
        its devices. The first device owns the complete path, bias and exchange decisions. Uses a single
        flat checkpoint and reports aggregate stats under the first device. Full-bead Trotter or Eco
        forces only. By default the pool assigns whole walkers and keeps exchange groups together.
    temperature : float or sequence of float
        Physical temperature (K), one or one per walker.
    timestep : float
        fs.
    steps : int
        Total steps; a restart continues up to this step.
    thermostat : PILE, PIGLET or None
        PILE-L (default ``PILE(tau=100)``, tau in fs) or ``None`` for constant ``H_P``.
    masses : None, dict or sequence of arrays
        ``None``: ``atoms.get_masses()`` (honours ``atoms.set_masses``); ``{symbol or Z: amu}``: isotope masses by
        element (for every walker; every element must occur in some walker); one array per walker, or one array
        for all of them: every atom's mass. The atomic numbers, and so the potential, are unchanged.
    sampling_masses : None, dict or sequence of arrays
        Masses of the momenta (amu), given as in ``masses``; atoms that a dict leaves out keep their mass. The
        springs and the estimators keep the physical masses, so averages of positions, potential energy and
        ``kinetic_cv`` stay the same, while heavier hydrogens allow longer timesteps. The motion in time has no
        physical meaning then. ``kinetic_md``, ``temperature``, ``bead_momenta`` and ``centroid_momenta`` belong to
        these masses.
    seed : int
        Seed of the initial momenta and the thermostat noise.
    init : str
        ``"classical"``: all beads on the input positions; ``"free"``: internal modes drawn from the free ring
        polymer at the walker's temperature.
    free_ring : str
        The free ring-polymer step: ``"exact"`` (default) or ``"cayley"``, the Cayley-modified step that stays
        stable at timesteps where the exact one resonates with the highest internal modes (
        :func:`~turbomace.pimd.normal_modes.free_ring_coefficients`). The exact step resonates when the fastest mode
        turns half a circle per step, at ``beads * temperature * timestep`` of about 12,000 K fs, and warns from 95%
        of that.
    skin : float or "auto"
        Verlet skin (Angstrom). The default ``"auto"`` is 1.0, twice :class:`turbomace.md.MD`'s large-call skin: bead
        momenta have variance ``m P kB T``, so beads move about ``sqrt(P)`` times faster than atoms and a 0.5 A skin
        is used up in a few steps. Runs whose CUDA calls can leave the skin out take up to 2.0, as MD does
        (:func:`~turbomace.neighbors.packed_skin`), except with a ``contraction``.
    contraction : Contraction, optional
        Evaluate the difference between the full model and the supplied model on fewer beads, and with its
        ``interval`` at every few steps only (see :class:`~turbomace.pimd.forces.Contraction`).
        With PIGLET the difference must act on every bead of a multibead ring. A longer force interval
        can bias the fitted static averages. Compare with interval one at the same timestep.
    path_integral : str
        The ring-polymer springs: ``"trotter"`` (default; ``omega_k = 2 omega_P sin(pi k/P)``) or ``"eco"``, the
        economised path integral of Zeng and Manolopoulos (2026): internal-mode frequencies fitted to the exact
        harmonic radius of gyration up to ``omega_max`` (:mod:`turbomace.pimd.eco`), with the same normal modes and
        estimators. One fit per walker temperature; the configuration records the tables and a restart reuses them.
        The Takahashi-Imada reweighting (``PIMDResult.mean(..., reweight="ti")``) is Trotter's only.
        ``"suzuki-chin"`` samples the fourth-order Suzuki–Chin action (even bead count, fixed cell). It uses
        the ordinary free-ring springs and two displaced force evaluations on each odd bead. See
        :mod:`turbomace.pimd.suzuki_chin`.
    fd_epsilon : float, optional
        Maximum atomic displacement (Angstrom) in each Suzuki–Chin central force difference. Defaults to
        0.001 Angstrom. Check sensitivity to this displacement for the model and precision in use.
    omega_max : float, optional
        The highest physical vibrational wavenumber (cm^-1) Eco fits up to; required with ``path_integral="eco"``,
        not accepted otherwise. Take it at or above the highest frequency of the system (about 4000 for O-H
        stretches), not at a band centre.
    max_atoms : int, optional
        Atoms per force call (default: every bead of every walker in one call; a CUDA or HIP allocation error halves
        it); larger runs are split into microbatches of whole beads.
    log_interval : int
        Log every this many steps (at least 1), and at the start and the end, as :meth:`turbomace.md.MD.run`.
    trajectory_interval : int
        Keep centroids every this many steps (0: none).
    beads_in_trajectory : bool
        Keep every bead in the trajectory instead of the centroids.
    kinetic_cv_tensors : bool
        Also keep each atom's centroid-virial kinetic-energy tensor at the trajectory frames
        (``PIMDResult.kinetic_cv_tensors``); needs ``trajectory_interval``.
    hma : turbomace.pimd.hma.HMA, optional
        Harmonic mapping for a fixed-cell crystal. Keep all beads at the trajectory interval (the log interval
        by default) and evaluate mapped energy, kinetic energy and heat capacity on the production frames.
        The estimates are available as ``result.hma``.
    log_stress : bool
        Also log the centroid-virial pressure and stress tensor (GPa) of fully periodic walkers (``pressure_cv``,
        ``stress_cv_xx``... ``stress_cv_xy``, in :data:`LOG_STRESS_DTYPE`; NaN for isolated walkers). The
        model's strain derivative is then evaluated at every step. Not with fixed atoms, ``freeze_centroid`` or
        ``constrain_centroid``.
    barostat : CentroidBarostat, optional
        Isotropic constant pressure by stochastic cell rescaling of the centroids (
        :mod:`turbomace.pimd.barostat`): the cells change, the log gets the pressure, stress and ``volume``
        (:data:`LOG_NPT_DTYPE`) and the frames their cells. With a ``bias``, the barostat's pressure adds the bias's
        ``dB/dstrain`` once (the logged ``pressure_cv`` stays the model's). Fully periodic walkers only; not with
        fixed atoms, ``freeze_centroid``, ``constrain_centroid`` or ``contraction``.
    exchange : ReplicaExchange, optional
        Replica exchange between walkers of one structure (:mod:`turbomace.pimd.exchange`): a temperature
        ladder (walkers at different temperatures, no bias), or umbrella windows (one temperature, a
        :class:`~turbomace.pimd.bias.DistanceRestraint` with one centre per walker). Every ``interval`` steps
        neighbours swap their paths. Generated PLUMED proton-transfer windows support this through
        :func:`~turbomace.pimd.umbrella`. Exchange supports contraction and identical fixed coordinates within a
        group, including identical centroid constraints. An isotropic barostat swaps the cell with the path and
        includes the pressure-volume work in temperature exchange. :class:`~turbomace.pimd.PlumedReplicas` exchanges
        windows between MPI ranks.
    checkpoint_dir : str or os.PathLike, optional
        Write checkpoints and per-walker logs here; if it holds a checkpoint the run resumes from it.
    checkpoint_interval : int
        Checkpoint every this many steps (and at the end); needs ``checkpoint_dir``.
    keep : int
        Checkpoints kept; a value other than 1 needs ``checkpoint_dir``.
    structure_ids : sequence of int, optional
        Stable ids, one per structure (default ``0 .. W-1``), as in :meth:`turbomace.md.MD.run`: the noise of a walker
        depends on its id, not on its position in the call, and checkpoint logs are filed under it.
    bias : CentroidBias, optional
        A bias on the centroids (:class:`~turbomace.pimd.plumed.PlumedBias`,
        :class:`~turbomace.pimd.bias.DistanceRestraint`): ``H_P + P B(centroid)``, the full centroid force on every
        bead. It is evaluated once per step after the model and committed once the step is complete.
    return_stats : bool
        Also return :class:`PIMDStats`.
    callback : callable, optional
        Called with a :class:`PIMDFrame` at every log step, in step order, as :meth:`turbomace.md.MD.run`'s
        ``callback``. It adds no host synchronisation: on CUDA the frames of a speculative chunk arrive when the
        chunk is verified.
    initial_beads : sequence of arrays, optional
        Bead positions ``[P, n, 3]`` (Angstrom, continuous paths) to start each walker from, for example the final
        ``beads`` of a thermostatted run (RPMD starting points). They replace ``init``; the momenta are drawn fresh
        from the Maxwell-Boltzmann distribution at ``P T`` with the physical masses (or the ``sampling_masses``),
        keyed by ``seed``. A run that resumes from a checkpoint continues from it instead, after checking (by a digest
        in the configuration) that these are the paths it started from.
    freeze_centroid : sequence of arrays, optional
        One boolean ``[n, 3]`` mask per walker: these centroid coordinates stay at their initial values. The centroid
        momentum along them is removed after every kick and thermostat step, so the ring polymer samples (or moves
        in) the ensemble constrained to that centroid position, with the internal modes free (an RPMD dividing
        surface, or a point of a centroid free-energy profile by thermodynamic integration of
        ``centroid_forces``). The thermostat's ``heat`` and the conserved quantity then include the removed
        centroid kinetic energy. The configuration records the masks, so a restart refuses other ones.
    splitting : str
        Order of the parts of a step: ``"obabo"`` (default; O(dt/2) B(dt/2) A(dt) B(dt/2) O(dt/2)) or ``"bcocb"``
        (B(dt/2) C O(dt) C B(dt/2), with C the square root of the free ring-polymer step of ``free_ring``, so that
        two make one step; Korol et al. 2020, Rosa-Raices et al. 2021). BCOCB, BAOAB-like, has a much smaller
        timestep error in configurational averages (``potential``, ``kinetic_cv``, the radius of gyration); without a
        thermostat the two are the same velocity Verlet (to rounding). The configuration records it.
    mode_state : bool
        Retain positions, momenta and forces in normal modes between calls. Only transform the new positions
        and forces at each step, plus momenta at observations. For unbiased, unconstrained fixed-cell runs.
        Changes the last bits of the path. Keep the same setting on restart.
    combine_thermostat : bool
        In OBABO with ``mode_state=True``, local PILE and no exchanges, combine consecutive thermostat
        half-steps. Draw the intermediate momentum only for output. The output frequency does not affect
        the path. This changes the noise for a given seed. Keep the same setting on restart.
    constrain_centroid : (CartesianCV or DistanceCV, float or sequence of float), optional
        A pair ``(cv, at)``: the collective variable ``cv`` of every walker's centroid stays at ``at`` (one value or
        one per structure), by RATTLE on the centroid. The centroid momentum along ``M^-1 grad xi`` is removed after
        every kick and thermostat step, and after each free ring-polymer step the centroid moves back onto the
        surface along that direction (three Newton steps, no host synchronisation); the internal modes are free.
        The starting paths are moved rigidly onto the surface. The sampled ensemble carries the blue-moon weight
        ``Z^(1/2)``, ``Z = sum_i |grad_i xi|^2 / m_i`` with the ``sampling_masses`` if set, relative to the surface (see
        :mod:`turbomace.pimd.cv`; :func:`~turbomace.pimd.rpmd_rate` reweights by it). Isolated structures only, not
        with ``freeze_centroid``; the configuration records ``cv`` and ``at``, so a restart refuses other ones.
    device, precision, radial, spline_tol, dispersion, elements, spline_mem_budget, num_threads, head : optional
        Options of :func:`turbomace.load` for a model given as a path (``head`` picks one head of a multi-head
        file; ``precision`` defaults to ``"fp32"``
        on Metal, ``"fp64"`` elsewhere). With a loaded model an option that differs from its configuration raises
        ``ValueError``, and with another potential any option does.

    Returns
    -------
    PIMDResult or list of PIMDResult
        One per structure, in input order (one for a single ``ase.Atoms``); with ``return_stats``, ``(results,
        stats)``.

    Raises
    ------
    ValueError
        For no structures, a structure periodic along some directions only or with a singular cell, a ``beads``,
        ``keep`` or ``max_atoms`` that is not a positive integer, negative or non-integer ``steps``, a ``timestep``
        that is not positive and finite, a ``log_interval`` below 1, negative intervals, a ``temperature`` that is
        not positive and finite or not one value or one per structure, ``masses`` that are not ``None``, a dict of
        element symbols or atomic numbers present in the structures, or one positive array per structure (nor
        ``sampling_masses``, which PIGLET refuses),
        ``checkpoint_interval`` or ``keep`` without ``checkpoint_dir``, a checkpoint beyond ``steps`` or written
        with a different configuration, repeated ``structure_ids``, malformed ``initial_beads``,
        ``freeze_centroid`` or ``constrain_centroid``, or both of the last two, a ``path_integral`` other than
        ``"trotter"``, ``"eco"`` or ``"suzuki-chin"``, ``"eco"`` without a positive finite ``omega_max``, ``omega_max`` with
        ``"trotter"``, ``kinetic_cv_tensors`` without ``trajectory_interval``, ``log_stress`` with fixed atoms,
        ``freeze_centroid`` or ``constrain_centroid``, or a barostat with an isolated walker, fixed atoms,
        ``freeze_centroid``, ``constrain_centroid`` or ``contraction`` (or a bias that returns no ``dB/dstrain``),
        ``steps`` or an interval that is not a multiple of the contraction's ``interval``, or replica exchange between
        walkers that differ in atoms, masses or cell, with repeated temperatures (or windows at different
        temperatures), with a bias other than a ``DistanceRestraint``, or with the features it refuses, or
        ``FixCom`` on a single atom, with fixed atoms, a barostat, ``freeze_centroid`` or ``constrain_centroid``,
        or on some walkers of a replica exchange only.
    TypeError
        For an unsupported ``thermostat``, a ``bias`` that is not a
        :class:`~turbomace.pimd.bias.CentroidBias`, a ``barostat`` that is not a
        :class:`~turbomace.pimd.CentroidBarostat`, a ``beads_in_trajectory``, ``return_stats``,
        ``kinetic_cv_tensors`` or ``log_stress`` that is not a boolean, or a ``constrain_centroid`` variable that is
        not a :class:`~turbomace.pimd.CartesianCV` or :class:`~turbomace.pimd.DistanceCV`.
    NotImplementedError
        For a structure with unsupported ASE constraints, or a HIP model.
    """
    import torch

    from ..model import resolve_potential
    from .replicas import _RankBias, _WindowBias

    items, single = _structure_list(structures)
    if not items:
        raise ValueError("no structures")
    _validate(beads, steps, timestep, log_interval, trajectory_interval, checkpoint_interval, keep, init, seed,
              max_atoms, checkpoint_dir, beads_in_trajectory, return_stats, free_ring, kinetic_cv_tensors, log_stress)
    if hma is not None:
        if not isinstance(hma, HMA):
            raise TypeError("hma must be a turbomace.pimd.hma.HMA")
        trajectory_interval = trajectory_interval or log_interval
        last_frame = (steps // trajectory_interval) * trajectory_interval
        if not last_frame or hma.discard > last_frame * timestep:
            raise ValueError("no HMA production frames remain after discard")
        beads_in_trajectory = True
    omega_max = _path_integral(path_integral, omega_max)
    shared = None
    if not isinstance(split_beads, (bool, np.bool_)):
        raise TypeError("split_beads must be a boolean")
    if split_beads:
        from .parallel import _bead_models

        if contraction is not None or path_integral == "suzuki-chin":
            raise ValueError("split_beads requires full-bead Trotter or Eco forces")
        shared = _bead_models(model, int(beads), checkpoint_dir=checkpoint_dir)
        model = shared[0]
    fixed_list, com_list = _check_inputs(items)
    if not isinstance(mode_state, (bool, np.bool_)):
        raise TypeError("mode_state must be a boolean")
    if mode_state and any(v is not None for v in (barostat, bias, fixed_list, com_list, freeze_centroid,
                                                  constrain_centroid)):
        raise ValueError("mode_state requires unbiased, unconstrained fixed-cell runs")
    if path_integral == "suzuki-chin":
        from .._validation import number

        if beads % 2:
            raise ValueError("Suzuki-Chin path integrals need an even bead count")
        fd_epsilon = number("fd_epsilon", 0.001 if fd_epsilon is None else fd_epsilon)
        if (log_stress or barostat is not None or contraction is not None or exchange is not None
                or fixed_list is not None or com_list is not None or freeze_centroid is not None
                or constrain_centroid is not None or bias is not None):
            raise ValueError("Suzuki-Chin sampling supports unbiased, unconstrained fixed-cell runs with "
                             "full-bead forces, without stress logging or replica exchange")
    elif fd_epsilon is not None:
        raise ValueError("fd_epsilon applies to path_integral='suzuki-chin' only")
    thermostat = check_thermostat(thermostat)
    if not isinstance(combine_thermostat, (bool, np.bool_)):
        raise TypeError("combine_thermostat must be a boolean")
    if combine_thermostat and (not mode_state or splitting != "obabo" or not isinstance(thermostat, PILE)
                               or thermostat.rescales or exchange is not None):
        raise ValueError("combine_thermostat requires mode_state=True, OBABO and local PILE without exchanges")
    if bias is not None and not isinstance(bias, CentroidBias):
        raise TypeError(f"bias must be a turbomace.pimd CentroidBias, got {bias!r}")
    check_skin(skin)
    tm = resolve_potential(model, "pimd", needs=(("compute_torch", "engine"),), device=device, precision=precision,
                           radial=radial, spline_tol=spline_tol, dispersion=dispersion, elements=elements, spline_mem_budget=spline_mem_budget,
                           num_threads=num_threads, head=head)
    dev = _bead_device(tm)
    W = len(items)
    temps = _temperatures(temperature, W)
    if isinstance(thermostat, PIGLET):
        if thermostat.A.shape[0] != beads or not np.all(temps == thermostat.temperature):
            raise ValueError("PIGLET fit must match the number of beads and physical temperature of every walker")
        if (path_integral != "trotter" or fixed_list is not None or com_list is not None or freeze_centroid is not None
                or constrain_centroid is not None or barostat is not None or exchange is not None or bias is not None
                or hma is not None):
            raise ValueError("PIGLET fits apply to unconstrained, unbiased fixed-cell Trotter static sampling")
        if isinstance(contraction, Contraction) and (beads < 2 or contraction.beads != beads):
            raise ValueError("PIGLET needs the correction on every bead of a multibead ring")
    ids = np.arange(W) if structure_ids is None else np.asarray(structure_ids, dtype=np.int64)
    pbc = [resolve_pbc(at, f"structure {i}") for i, at in enumerate(items)]
    if isinstance(skin, str):
        skin = PIMD_AUTO_SKIN
        if contraction is None:  # (the lists of a contraction serve a second model)
            local = -(-int(beads) // (1 if shared is None else len(shared)))  # beads per GPU
            skin = max(skin, _packed_skin(tm, items, pbc, local, max_atoms, dev))
    mlist = [resolve_masses(at, m) for at, m in zip(items, _per_structure_masses(masses, items, single))]
    state = RingPolymerState.build([at.positions for at in items], [at.numbers for at in items], mlist,
                                   np.array([at.cell.array for at in items]), pbc, ids, temps, int(beads), dev)
    slist = None
    if sampling_masses is not None:
        if isinstance(thermostat, PIGLET):
            raise ValueError("sampling_masses change the frequencies of the ring, which a PIGLET fit depends on")
        slist = [resolve_masses(at, s, base=m, name="sampling_masses") for at, m, s in
                 zip(items, mlist, _per_structure_masses(sampling_masses, items, single, "sampling_masses"))]
        state.sampling_masses = torch.as_tensor(np.concatenate(slist), dtype=torch.float64, device=dev)
    if initial_beads is not None:
        if len(initial_beads) != W:
            raise ValueError(f"initial_beads needs one [P, n, 3] array per structure ({W}), got {len(initial_beads)}")
        q0 = []
        for i, (x, at) in enumerate(zip(initial_beads, items)):
            x = np.asarray(x, dtype=np.float64)
            if x.shape != (int(beads), len(at), 3) or not np.isfinite(x).all():
                raise ValueError(f"initial_beads[{i}] must be finite with shape ({int(beads)}, {len(at)}, 3), "
                                 f"got {x.shape}")
            if fixed_list is not None and not np.array_equal(x[:, fixed_list[i]],
                                                             np.broadcast_to(at.positions, x.shape)[:, fixed_list[i]]):
                raise ValueError(f"initial_beads[{i}] moves fixed atoms: every bead of a fixed coordinate must be at "
                                 "its input position")
            q0.append(x)
        state.q.copy_(torch.as_tensor(np.concatenate(q0, axis=1), device=dev))
        init = "beads"
    freeze = None
    if freeze_centroid is not None:
        if len(freeze_centroid) != W:
            raise ValueError(f"freeze_centroid needs one [n, 3] mask per structure ({W}), got {len(freeze_centroid)}")
        freeze = {}
        for i, (mk, at) in enumerate(zip(freeze_centroid, items)):
            mk = np.asarray(mk, dtype=bool)
            if mk.shape != (len(at), 3):
                raise ValueError(f"freeze_centroid[{i}] must have shape ({len(at)}, 3), got {mk.shape}")
            freeze[int(ids[i])] = mk
    if splitting not in ("obabo", "bcocb"):
        raise ValueError(f"splitting must be 'obabo' or 'bcocb', got {splitting!r}")
    fixed = None if fixed_list is None else {int(ids[i]): m for i, m in enumerate(fixed_list)}
    fix_com = None
    if com_list is not None:  # FixCom
        for i, (c, at) in enumerate(zip(com_list, items)):
            if c and len(at) < 2:
                raise ValueError(f"structure {i} has FixCom on a single atom, which leaves it no degree of freedom")
            if c and fixed_list is not None and fixed_list[i].any():
                raise ValueError(f"structure {i} combines FixCom with fixed atoms (FixAtoms, FixCartesian); "
                                 "path-integral runs support one or the other")
        refused = [name for name, v in (("freeze_centroid", freeze_centroid),
                                        ("constrain_centroid", constrain_centroid), ("a barostat", barostat))
                   if v is not None]
        if refused:
            raise ValueError(f"FixCom is not supported with {', '.join(refused)}")
        if exchange is not None and not all(com_list):
            raise ValueError("replica exchange needs FixCom on every structure or on none")
        fix_com = {int(ids[i]): bool(c) for i, c in enumerate(com_list)}
    if log_stress and (fixed is not None or freeze_centroid is not None or constrain_centroid is not None):
        raise ValueError("log_stress is derived for free atoms: not with fixed atoms (FixAtoms, FixCartesian), "
                         "freeze_centroid or constrain_centroid")
    if barostat is not None:
        if not isinstance(barostat, CentroidBarostat):
            raise TypeError(f"barostat must be a turbomace.pimd.CentroidBarostat or None, got {barostat!r}")
        if not all(pbc):
            raise ValueError("a barostat needs every structure periodic in all three directions")
        if getattr(tm, "is_metal", False):  # its graph search keeps the cell it was built with
            raise NotImplementedError("a barostat is not supported with Metal models yet")
        refused = [name for name, v in (("fixed atoms", fixed), ("freeze_centroid", freeze_centroid),
                                        ("constrain_centroid", constrain_centroid),
                                        ("contraction", contraction)) if v is not None]
        if refused:
            raise ValueError(f"a barostat is not supported with {', '.join(refused)}")
    cons = None
    if constrain_centroid is not None:
        if fixed is not None:
            raise ValueError("constrain_centroid cannot be combined with fixed atoms (FixAtoms, FixCartesian)")
        if thermostat is not None and thermostat.rescales:
            raise ValueError("constrain_centroid cannot be combined with PILE(centroid='global'): the constraint's "
                             "degree of freedom is not along the Cartesian centroid coordinates")
        cons = _constraint(constrain_centroid, freeze_centroid, items, ids)
        _place_on_surface(state, cons, mlist)
    correction = resolve_contraction(tm, contraction, beads)
    full_tm = None if correction is None else correction[0]
    if correction is not None and correction[2] > 1:
        every = correction[2]
        for name, value in (("steps", steps), ("log_interval", log_interval),
                            ("trajectory_interval", trajectory_interval),
                            ("the exchange interval", 0 if exchange is None else exchange.interval)):
            if value % every:
                raise ValueError(f"{name} must be a multiple of the contraction's interval ({every}), since energies "
                                 f"are complete at those steps only; got {value}")
        if (beads == 1 and bias is not None
                and type(bias).evaluate_with_model is not CentroidBias.evaluate_with_model):
            raise ValueError("a contraction interval above 1 is not supported for one bead with a bias that can read "
                             "the potential energy at every step (a PLUMED bias)")
        if isinstance(thermostat, PIGLET):
            import warnings

            from .._warn import TurboMACEWarning

            warnings.warn(f"PIGLET with a force correction every {every} steps can bias the fitted averages "
                          "even when stable. Compare with interval=1 at the same timestep and fit.",
                          TurboMACEWarning, stacklevel=2)
    ex_plan = None
    if isinstance(bias, _WindowBias):  # the other walkers are on other ranks
        ex_plan = bias.plan(exchange)
    elif exchange is not None:
        surfaces = _centroid_surfaces(state, mlist, freeze, cons, fix_com)
        ex_plan = _exchange_plan(exchange, items, mlist, temps, ids, bias, (("base", tm), ("full", full_tm)),
                                 fixed_list, barostat, surfaces, slist)
    model_record = model_identity(tm)
    if _has_dipole(tm):
        from ..polar import inputs_from_atoms

        model_record["polar_inputs"] = {k: array_digest(v) for k, v in inputs_from_atoms(items).items()}
    walker_inputs = [bead_input_identity(tm, at) for at in items]
    config = PIMDConfig(
        beads=int(beads), temperature=temps.tolist(), timestep=float(timestep),
        thermostat=None if thermostat is None else thermostat.to_dict(), seed=int(seed),
        structure_ids=[int(i) for i in ids], numbers=array_digest(state.numbers),
        masses=array_digest(np.concatenate(mlist)),
        cells=array_digest(np.array([at.cell.array for at in items])), pbc=pbc, n_atoms=[len(at) for at in items],
        model=model_record, dispersion=dispersion_identity(tm), walker_inputs=walker_inputs if any(walker_inputs) else None,
        init=init, skin=float(skin), steps=int(steps), log_interval=int(log_interval),
        trajectory_interval=int(trajectory_interval), beads_in_trajectory=bool(beads_in_trajectory),
        checkpoint_interval=int(checkpoint_interval), bias=None if bias is None else bias.describe_run(items),
        free_ring=str(free_ring), splitting=str(splitting), mode_state=bool(mode_state),
        combine_thermostat=bool(combine_thermostat),
        cayley_half_step="square root" if free_ring == "cayley" and splitting == "bcocb" else None,
        sampling_masses=None if slist is None else array_digest(np.concatenate(slist)),
        initial_beads=None if initial_beads is None else array_digest(*q0),
        freeze_centroid=None if freeze is None else array_digest(*[freeze[int(i)] for i in ids]),
        constrain_centroid=None if cons is None else
        {"cv": cons[0].to_dict(), "at": array_digest(np.array([cons[1][int(i)] for i in ids]))},
        contraction=None if contraction is None else contraction.describe(tm, full_tm, items),
        path_integral=str(path_integral), omega_max=omega_max, fd_epsilon=fd_epsilon,
        kinetic_cv_tensors=bool(kinetic_cv_tensors),
        fixed=None if fixed is None else array_digest(*[fixed[int(i)] for i in ids]), log_stress=bool(log_stress),
        barostat=None if barostat is None else barostat.to_dict(),
        exchange=ex_plan,
        fix_com=None if fix_com is None else [int(ids[i]) for i, c in enumerate(com_list) if c])
    if isinstance(bias, _RankBias):
        bias.check_config(config)
    if hma is not None:
        hma._check_ensemble(config.to_dict())
        for at, m in zip(items, mlist):
            hma._check_structure(at, m)
    run = _Run(tm, state, config, thermostat, items, mlist, skin=float(skin), max_atoms=max_atoms,
               checkpoint_dir=checkpoint_dir, keep=int(keep), stats=PIMDStats() if return_stats else None, bias=bias,
               freeze=freeze, callback=callback, constraint=cons, fixed=fixed, fix_com=fix_com, barostat=barostat,
               exchange=None if exchange is None else (exchange.interval, ex_plan["kind"], ex_plan["groups"]),
               contraction=correction, sampling=slist, shared=shared)
    try:
        results = run.execute()
    finally:
        if bias is not None:
            bias.close()
    if hma is not None:
        for result in results:
            if not result.failed:
                result.hma = hma.analyze(result, tm, max_atoms=max_atoms)
    out = results[0] if single else results
    if shared is not None and return_stats:
        return out, {str(tm.device): run.stats}
    return (out, run.stats) if return_stats else out


RESTORED_BIAS_RTOL = 1e-10  # the bias re-evaluated at a checkpoint against the energy the checkpoint saved


def _check_restored_bias(again, saved, step, walker_ids, *, allow_nan=True):
    """Raise unless a restarted bias reproduces, at the checkpoint's coordinates, the bias energy the checkpoint
    saved (by default NaN entries of ``again`` are not compared): a history lost, repeated or taken from another walker at the
    restart shows up here, before the run continues on it."""
    import torch

    if again.shape != saved.shape:
        raise ValueError(f"wrong checkpoint bias energy shape at step {step}")
    ok = torch.isfinite(again) & torch.isfinite(saved)
    ok &= (again - saved).abs() <= RESTORED_BIAS_RTOL * torch.clamp(saved.abs(), min=1.0)
    if allow_nan:
        ok |= torch.isnan(again)
    if not bool(ok.all()):
        bad = [i for i, good in enumerate(ok.tolist()) if not good]
        detail = ", ".join(f"walker {walker_ids[i]}: {float(again[i]):.12g} eV against {float(saved[i]):.12g} eV"
                           for i in bad[:4])
        raise RuntimeError(f"the restarted bias does not reproduce the checkpoint's bias energy at step {step} "
                           f"({detail}); its restored history differs from the one the run had at that step")

class _StepGraphs:
    """CUDA-graph replay of the propagation between force calls.

    The half steps before and after the force call (O, B, A; B, O) are about a hundred small kernels each. On CUDA
    each is captured once into a graph that reads and writes the run's persistent tensors in place (positions,
    momenta, the force buffers, the thermostat heat and the device step counter, which sets the noise), and replayed
    every later step: the same kernels on the same memory, so the same bits, for one launch. The first call of each
    half step runs directly and is captured for the next; a new set of tensors (walkers dropped, a restart) captures
    again. ``extra`` are tensors the half step also writes in place without taking them as arguments (a barostat's
    cells): they are part of the key, and the warm-up before a capture restores them, since it runs the step on
    copies of the arguments only. ``TM_PIMD_GRAPH=0`` runs everything directly (A/B)."""

    def __init__(self, device, stats=None):
        import os

        import torch

        self.stats = stats
        self.enabled = (device.type == "cuda" and not torch.version.hip
                        and not os.environ.get("TM_PIMD_GRAPH", "").strip().startswith("0"))
        self.entries = {}
        self.warm = set()
        self.pool = None

    def clear(self):
        self.entries = {}

    def run(self, name, fn, tensors, extra=()):
        if not self.enabled:
            fn(*tensors)
            return
        key = tuple(t.data_ptr() for t in tensors + tuple(extra))
        entry = self.entries.get(name)
        if entry is not None and entry[0] == key:
            entry[1].replay()
            if self.stats is not None:
                self.stats.step_graph_replays += 1
            return
        fn(*tensors)  # this step runs directly, the graph serves the next ones
        if self.stats is not None:
            start = time.perf_counter()
        self.entries[name] = (key, self._capture(name, fn, tensors, extra))
        if self.stats is not None:
            self.stats.step_graph_setup_s += time.perf_counter() - start
            self.stats.step_graph_captures += 1

    def _capture(self, name, fn, tensors, extra=()):
        from .._graphed import run_pool

        if self.pool is None:
            self.pool = run_pool(self, tensors[0].device)
        warm = None
        if name not in self.warm:  # lazy per-stream state (cuBLAS workspaces) on copies, not the run's tensors
            def warm():
                kept = [t.clone() for t in extra]
                fn(*[t.clone() for t in tensors])
                for t, k in zip(extra, kept):
                    t.copy_(k)
                self.warm.add(name)
        return self.pool.capture(lambda: fn(*tensors), warm=warm)


# A bead force (eV/A) beyond any physical one: the walker has run away (for example a bead on top of another atom)
# and stops as if its forces were non-finite, instead of breaking the whole run in the neighbour list.
RUNAWAY_FORCE = 1.0e4
SYNC_DEFAULT = {"cuda": 16}  # most steps between host syncs (TM_PIMD_SYNC); 1 = every step


def _sync_interval(kind):
    """Most steps between host syncs: ``TM_PIMD_SYNC`` if set, else 16 on CUDA and 1 on the CPU (where operations
    finish before they return and a sync costs nothing)."""
    return sync_interval("TM_PIMD_SYNC", SYNC_DEFAULT, kind)


class _Run:
    """One call of :func:`pimd`: the state, the force adapter and the integrator's coefficients.

    Host synchronisation. A single step syncs twice: the neighbour-list check before the force call and the
    non-finite check after it (a PLUMED bias adds its centroid copy). On CUDA, runs without a host-side bias take
    speculative chunks of up to ``TM_PIMD_SYNC`` steps instead: every step's skin bound and a non-finite probe stay
    on the device and are read once at the end of the chunk. A chunk keeps one copy of the state from its start;
    if step j needed a rebuild or met a non-finite value, the state goes back to the start, steps 1 .. j-1 are taken
    again (the same numbers: counter-based noise, the same neighbour list, the same engine) and step j runs as a
    single checked step. Trajectories are those of single steps bit for bit where the engine's runs are identical (on
    CUDA with ``TM_DETERMINISTIC=1``; by default its atomic sums vary the last bits, and they agree to rounding); the
    chunk length is planned from the skin margin and the bound's growth."""

    def __init__(self, tm, state, config, thermostat, items, masses, skin, max_atoms, checkpoint_dir, keep, stats,
                 bias=None, freeze=None, callback=None, constraint=None, contraction=None, fixed=None,
                 barostat=None, exchange=None, fix_com=None, sampling=None, shared=None):
        import torch

        self.freeze = freeze  # walker id -> [n, 3] bool, or None
        self.fixed = fixed  # walker id -> [n, 3] bool (fixed coordinates), or None
        self.fix_com = fix_com  # walker id -> bool (FixCom), or None
        self.baro = barostat  # CentroidBarostat or None
        self.virial = bool(config.log_stress) or barostat is not None  # the strain derivative at every step
        self.log_dtype = LOG_NPT_DTYPE if barostat is not None else LOG_STRESS_DTYPE if self.virial else LOG_DTYPE
        if config.path_integral == "suzuki-chin":
            self.log_dtype = LOG_SC_DTYPE
        self.Wv = None  # its last value, dE/dstrain [P, W, 3, 3] (a buffer of the run's own, set in _setup)
        self.cell_frames = {i: [] for i in [int(w) for w in state.walker_ids]}
        self.exchange = exchange  # (interval, kind, [[walker ids in group order],...]) or None
        if exchange is not None:
            self.ex_row = {int(w): i for i, w in enumerate(state.walker_ids)}
            self.ex_counts = torch.zeros((state.W, 2), dtype=torch.int64, device=state.device)
            from ..md.exchange import balance_rows

            self.ex_balance = balance_rows(state.W, state.device)  # turbomace.md.exchange's balance, per pair
        self.constraint = constraint  # (cv, walker id -> value), or None
        self.shared = shared
        self.contraction = contraction  # (full model, P2, interval) of a contracted run, or None
        # The correction acts at multiples of this step (there is none when both models are the same object).
        self.every = 1 if contraction is None or contraction[0] is tm else contraction[2]
        self.callback = callback

        self.tm, self.state, self.config, self.thermostat, self.items = tm, state, config, thermostat, items
        self.masses, self.sampling, self.bias = masses, sampling, bias  # sampling: the momenta's masses, or None
        self._bias_virial = bias is not None and "virial" in inspect.signature(bias.evaluate_with_model).parameters
        self.skin, self.max_atoms, self.keep, self.stats = skin, max_atoms, keep, stats
        self.dir = None if checkpoint_dir is None else Path(checkpoint_dir).absolute()
        self.P = state.P
        self.dt = config.timestep * units.fs
        self.h = 0.5 * self.dt
        self.C = torch.as_tensor(transform(self.P), device=state.device)
        self.all_ids = [int(i) for i in state.walker_ids]
        self.failed = {}  # walker id -> (steps completed, q [P, n, 3], p)
        self.stopped = {}  # walker id -> (step, q, p, potential, cell): PLUMED asked it to stop there (#850)
        self.logs = {i: [] for i in self.all_ids}
        self.frames = {i: [] for i in self.all_ids}
        self.rg_frames = {i: [] for i in self.all_ids}
        self.kcv_frames = {i: [] for i in self.all_ids}
        self.pc_frames = {i: [] for i in self.all_ids}
        self.dipole_frames = {}
        self.fc_frames = {i: [] for i in self.all_ids}
        self.kct_frames = {i: [] for i in self.all_ids}
        self.frame_steps = {i: [] for i in self.all_ids}
        self.seedtag = seed_tag(config.seed)
        self.n_t = torch.zeros((), dtype=torch.int64, device=state.device)  # steps completed, on the device
        self.graphs = _StepGraphs(state.device, stats)
        self.kmax = _sync_interval("hip" if getattr(tm, "is_hip", False) else state.device.type)
        self.chunks_ok = (self.kmax > 1 and skin > 0
                          and (bias is None or (bias.on_device and bias.chunk_safe)))
        self.plan = {"s": 0, "b": 0.0, "reb": 0, "iv": 0, "g": 0.0}
        self.syncs = self.n_chunks = self.replays = self.replayed = 0
        self.snap = None
        self.heat = torch.zeros(state.W, dtype=torch.float64, device=state.device)
        self.B = torch.zeros(state.W, dtype=torch.float64, device=state.device)  # physical bias per walker
        self.springs = self._eco_springs()
        self._setup()
        turn = float(self.omega_ring.max()) * self.dt / math.pi  # of the fastest ring mode, half circles per step
        if config.free_ring == "exact" and turn > _RESONANCE:
            import warnings

            from .._warn import TurboMACEWarning

            warnings.warn(f"the fastest ring mode turns {turn:.2f} half circles per step. Near one or more the exact "
                          "ring step resonates with the vibrations and becomes unstable. Use free_ring='cayley', which "
                          "has no such limit, with splitting='bcocb' for static averages, or a shorter timestep",
                          TurboMACEWarning, stacklevel=3)

    def _eco_springs(self):
        """The Eco tables of an Eco run (``None`` for Trotter springs), seeded from the latest checkpoint when it was
        written with the same springs: a restart runs on the tables it started with, without fitting again."""
        from .eco import EcoSprings

        cfg = self.config
        if cfg.path_integral != "eco":
            return None
        springs = EcoSprings(self.P, cfg.omega_max)
        path = None if self.dir is None else ckpt.latest(self.dir)
        if path is not None:
            saved = ckpt.read_meta(path)["config"]
            if (saved.get("path_integral") == cfg.path_integral and saved.get("omega_max") == cfg.omega_max
                    and saved.get("beads") == cfg.beads):
                springs.seed(saved.get("frequencies"))
        cfg.frequencies = springs.describe(cfg.temperature)
        return springs

    # ------------------------------------------------------------------ derived tensors
    def _setup(self):
        import torch

        st = self.state
        indices = [self.all_ids.index(int(i)) for i in st.walker_ids]
        options = dict(skin=self.skin, max_atoms=self.max_atoms)
        items = [self.items[i] for i in indices]
        self.sc = None
        if self.config.path_integral == "suzuki-chin":
            self.sc = SuzukiChinForces(self.tm, st, self.config.fd_epsilon, **options, **bead_inputs(self.tm, items))
            self.forces = self.sc
        elif self.shared is not None:
            from .parallel import _BeadShards

            self.forces = _BeadShards(self.shared, st, items, **options, fixed_cell=self.baro is None)
        else:
            self.forces = path_forces(self.tm, st, items, self.contraction, **options, fixed_cell=self.baro is None)
        self.E = self.forces.energy.view(self.P, st.W)  # the adapter's buffers, rewritten by every force call
        self.F = self.forces.forces.view(self.P, st.A, 3)
        # The forces of the kicks: the same buffer, unless a contracted correction acts every few steps.
        self.Fk = getattr(self.forces, "kicks", self.forces.forces).view(self.P, st.A, 3)
        self.Fb = torch.zeros((st.A, 3), dtype=torch.float64, device=st.device)  # bias force on each centroid
        # dB/dstrain of each walker's bias, which the barostat's pressure adds once
        self.Sb = (torch.zeros((st.W, 3, 3), dtype=torch.float64, device=st.device)
                   if self.baro is not None and self.bias is not None else None)
        self.fmask = None if self.freeze is None else torch.as_tensor(
            np.concatenate([self.freeze[int(i)] for i in st.walker_ids]).astype(np.float64), device=st.device)
        self.free = self.qfix = None  # fixed atoms: 1 for free coordinates, and the fixed ones' positions
        if self.fixed is not None:
            mask = np.concatenate([self.fixed[int(i)] for i in st.walker_ids])
            x0 = np.concatenate([self.items[self.all_ids.index(int(i))].positions for i in st.walker_ids])
            self.free = torch.as_tensor((~mask).astype(np.float64), device=st.device)
            self.qfix = torch.as_tensor(np.where(mask, x0, 0.0), device=st.device)
        moving = st.momentum_masses
        self.com_w = None  # FixCom: m_i / M of each atom of a walker with it, 0 elsewhere [A]
        self.com_p = None  # its projection of the momenta, (com_p, m / m'), with masses m' of the momenta
        if self.fix_com is not None and any(self.fix_com[int(i)] for i in st.walker_ids):
            on = torch.as_tensor([float(self.fix_com[int(i)]) for i in st.walker_ids], dtype=torch.float64,
                                 device=st.device)
            self.com_w = (st.masses / st.walker_sum(st.masses)[st.walker]) * on[st.walker]
            if st.sampling_masses is not None:
                ratio = st.masses / moving
                self.com_p = (st.masses / st.walker_sum(st.masses * ratio)[st.walker] * on[st.walker], ratio)
        self.cv = None if self.constraint is None else self.constraint[0]
        if self.cv is not None:
            self.cv_base = torch.as_tensor(st.offsets[:-1], dtype=torch.int64, device=st.device)
            self.cv_at = torch.as_tensor([self.constraint[1][int(i)] for i in st.walker_ids], dtype=torch.float64,
                                         device=st.device)
            self.inv_mass = (1.0 / moving)[:, None]
            self.cv.torch_terms(st.q.mean(0), self.cv_base)  # device copies of its indices, before any graph capture
        ratios = None if self.springs is None else torch.as_tensor(
            self.springs.ratios(st.temperature.cpu().numpy()), dtype=torch.float64, device=st.device)
        self.omega = mode_frequencies(self.P, st.temperature, st.walker, ratios)
        # The springs m omega^2 are physical; with masses m' of the momenta the modes turn at omega sqrt(m/m').
        self.omega_ring = self.omega if st.sampling_masses is None else self.omega * torch.sqrt(st.masses / moving)
        self.coeff = free_ring_coefficients(self.omega_ring, moving, self.dt, self.config.free_ring)
        self.bcocb = self.config.splitting == "bcocb"
        self.ring_dt = 0.5 * self.dt if self.bcocb else self.dt  # duration of the centroid drift in one ring step
        self.coeff_half = free_ring_coefficients(self.omega_ring, moving, self.dt, self.config.free_ring, half=True) \
            if self.bcocb else None
        self.keys = hashed_keys(mode_keys(_atom_ids(st), st.local, self.P, st.device))
        delta = self.dt if self.bcocb else 0.5 * self.dt
        self.gle = None
        self.ocoeff = None
        if isinstance(self.thermostat, PIGLET):
            self.gle = ModeGLE(self.thermostat, st, delta / units.fs)
        elif self.thermostat is not None:
            self.ocoeff = self.thermostat.coefficients(self.omega_ring, moving, st.kt_atom(), self.P, delta)
        self.joined = None
        if self.config.combine_thermostat:
            from ._mode_state import JoinedPILE

            self.joined = JoinedPILE(*self.ocoeff)
        self.half_inv_mass = 0.5 / moving
        self.gterms = None  # PILE-G
        if self.thermostat is not None and self.thermostat.rescales:
            gmask = torch.ones((st.A, 3), dtype=torch.float64, device=st.device)
            if self.free is not None:
                gmask = gmask * self.free
            if self.fmask is not None:
                gmask = gmask * (1.0 - self.fmask)
            flat = gmask.reshape(-1).cpu().numpy()
            first = [3 * int(st.offsets[w]) + (int(np.argmax(flat[3 * st.offsets[w]:3 * st.offsets[w + 1]]))
                                               if flat[3 * st.offsets[w]:3 * st.offsets[w + 1]].any() else 0)
                     for w in range(st.W)]
            delta = self.dt if self.bcocb else 0.5 * self.dt
            nf, cmask = st.walker_sum(gmask.sum(1)), gmask
            if self.com_w is not None:  # FixCom: 3 fewer centroid degrees of freedom, and chi-square variates
                last = torch.as_tensor(st.offsets[1:], dtype=torch.int64, device=st.device) - 1
                on = (st.walker_sum(self.com_w) > 0.5).to(torch.float64)
                nf = nf - 3.0 * on
                cmask = gmask.clone()
                cmask[last] *= (1.0 - on)[:, None]  # the last atom's normals (never the first coordinate's)
            self.gterms = (gmask, nf, torch.as_tensor(first, device=st.device),
                           math.exp(-delta / (self.thermostat.tau * units.fs)), self.P * st.kt(), cmask)
        # normal-mode transforms per walker, so that a walker's bits do not depend on the others (normal_modes.py)
        self.blocks = [(int(st.offsets[w]), int(st.offsets[w + 1])) for w in range(st.W)]
        self.modes = None
        if self.config.mode_state:
            from ._mode_state import ModeState

            self.modes = ModeState(st, self.C, self.blocks)
        self.spring_terms = None if self.springs is None else (self.C, self.omega, self.blocks)  # estimators' springs
        self.Wv = torch.zeros((self.P, st.W, 3, 3), dtype=torch.float64, device=st.device) if self.virial else None
        self.wkeys = None if self.baro is None else hashed_keys(
            torch.as_tensor(st.walker_ids, dtype=torch.int64, device=st.device) << 40)  # one barostat key per walker
        self.ring = native_ring(self)
        self.graphs.clear()
        self.snap = None

    def _drop(self, bad_walkers):
        """Stop the walkers ``bad_walkers`` (indices) where the model failed and continue with the others."""
        st = self.state
        if self.modes is not None:
            st.p.copy_(self.modes.momenta())
        q, p = st.q.cpu().numpy(), st.p.cpu().numpy()
        for w in bad_walkers:
            a0, a1 = st.offsets[w], st.offsets[w + 1]
            self.failed[int(st.walker_ids[w])] = (st.step - 1, q[:, a0:a1], p[:, a0:a1])
        self._remove(bad_walkers)

    def _stop_requests_after(self, n, records):
        """:meth:`_stop_requests` at step ``n``, writing step ``n``'s ``records`` first if a walker stops (they hold
        rows of the walkers before the stop). Returns whether it wrote them."""
        if self.bias is None or not self.bias.stopped():
            return False
        self._emit(records)
        return self._stop_requests(n)

    def _stop_requests(self, n):
        """End the walkers whose bias asked to stop at step ``n``'s commit (PLUMED's ``COMMITTOR``, #850) as finished
        walkers, after their last rows and frames are written; the others go on. Returns whether any stopped."""
        stops = [] if self.bias is None else self.bias.stopped()
        if not stops:
            return False
        st = self.state
        ids = [int(st.walker_ids[w]) for w in stops]
        if self.exchange is not None:
            raise NotImplementedError(f"PLUMED asked walker(s) {ids} to stop at step {n}, which replica exchange does "
                                      "not support (its groups would lose a member): remove the stop request "
                                      "(COMMITTOR ... NOSTOP) or run the walkers without exchange")
        q, p = st.q.cpu().numpy(), st.p.cpu().numpy()
        if n % self.every:  # the step left a contracted correction out of the energy
            self.forces(st)
        potential = (self.E.mean(0) if self.sc is None else self.sc.potential(self.E)).detach().cpu().numpy()
        cells = st.cells.detach().cpu().numpy()
        for w, wid in zip(stops, ids):
            a0, a1 = st.offsets[w], st.offsets[w + 1]
            self.stopped[wid] = (n, q[:, a0:a1].copy(), p[:, a0:a1].copy(), float(potential[w]), cells[w].copy())
        self._remove(stops)
        return True

    def _remove(self, walkers):
        """Take the walkers ``walkers`` (indices) out of the run, closing their bias; the others continue."""
        import torch

        st = self.state
        keep = [w for w in range(st.W) if w not in set(walkers)]
        widx = torch.as_tensor(keep, dtype=torch.int64, device=st.device)
        aidx = torch.as_tensor(np.concatenate([np.arange(st.offsets[w], st.offsets[w + 1]) for w in keep])
                               if keep else np.zeros(0, dtype=np.int64), dtype=torch.int64, device=st.device)
        # both parts of the heat, as adding them up here would round the logs of the others in another way
        heat = self.heat_atom_base[widx], self.heat_atom[aidx]
        E, F, Fb, B = self.E[:, widx], self.F[:, aidx], self.Fb[aidx], self.B[widx]
        Fk = self.Fk[:, aidx]
        Wv = None if self.Wv is None else self.Wv[:, widx]
        Sb = None if self.Sb is None else self.Sb[widx]
        sc_odd = None if self.sc is None else self.sc.odd_force[:, aidx]
        aux = None if self.gle is None else self.gle.aux[:, aidx]
        mode_data = None if self.modes is None else [t[:, aidx] for t in self.modes.tensors]
        if self.bias is not None:
            self.bias.drop(walkers)
        self.state = st.select(keep)
        self.heat_atom_base, self.heat_atom = heat
        if not keep and self.gle is not None:
            self.gle.aux = aux
        if keep:
            self._setup()
            if mode_data is not None:
                for target, source in zip(self.modes.tensors, mode_data, strict=True):
                    target.copy_(source)
            if self.forces.polar:
                # A new adapter has empty multipole buffers, including every level of a contraction.
                # This step may write a surviving walker's dipole before its next force evaluation.
                self._evaluate(False, self.state.step)
            self.E.copy_(E)
            self.F.copy_(F)
            self.Fk.copy_(Fk)
            self.Fb.copy_(Fb)
            self.B = B
            if aux is not None:
                self.gle.aux.copy_(aux)
            if sc_odd is not None:
                self.sc.odd_force.copy_(sc_odd)
            if Wv is not None:
                self.Wv.copy_(Wv)
            if Sb is not None:
                self.Sb.copy_(Sb)

    # ------------------------------------------------------------------ the half steps (captured on CUDA)
    def _o_fn(self, p, heat, counter):
        Pm = self._o_modes(to_modes(self.C, p, self.blocks), heat, counter)
        p.copy_(from_modes(self.C, Pm, self.blocks))

    def _o_modes(self, Pm, heat, counter):
        # Plain multiply then add, not torch's fused add_(alpha=)/addcmul_/lerp: on arm64 those round differently in
        # their vector loop and scalar tail, so an atom's bits would depend on the batch it runs in.
        heat.add_((Pm * Pm).sum(-1).sum(0) * self.half_inv_mass)  # kinetic energy before ...
        tag = counter_tag(self.seedtag, counter)
        xi = normals_tagged(self.keys, tag, THERMOSTAT)
        if self.gle is None:
            c, sigma = self.ocoeff if self.joined is None else self.joined.coefficients(counter)
            Pm.mul_(c).add_(xi * sigma)
        else:
            heat.add_(self.gle.aux_kinetic())
            Pm = self.gle.apply(Pm, xi, self.keys, tag)
            heat.sub_(self.gle.aux_kinetic())
        if self.gterms is not None:
            self._rescale_centroid(Pm, xi)
        if self.free is not None:
            Pm.mul_(self.free)  # the fixed coordinates' noise is drawn and discarded
        if self.com_w is not None:  # FixCom: the centroid mode's total momentum (its noise) is removed
            Pm[0].sub_(self._com_momentum(Pm[0]))
        heat.sub_((Pm * Pm).sum(-1).sum(0) * self.half_inv_mass)  # ... minus after
        return Pm

    def _rescale_centroid(self, Pm, xi):
        """PILE-G: each walker's centroid momenta ``Pm[0]`` scaled by the stochastic velocity rescaling
        factor of its centroid kinetic energy (target ``N_f P kB T/2`` in normal-mode momenta), with the normal
        ``R1`` and the chi-square variate from the centroid mode's normals ``xi[0]`` of this O step (a local
        thermostat's, unused by PILE-G)."""
        from ..md.integrators import bussi_alpha

        st = self.state
        gmask, nf, first, c, kt, cmask = self.gterms
        p0, x0 = Pm[0], xi[0]
        k = st.walker_sum((p0 * p0 * gmask).sum(1) * self.half_inv_mass)
        r1 = x0.reshape(-1)[first]
        chi = st.walker_sum((x0 * x0 * cmask).sum(1)) - r1 * r1
        p0.mul_(bussi_alpha(k, nf, kt, c, chi, r1)[st.walker][:, None])

    def _pre_fn(self, q, p, F, Fb, heat, n_t):
        """O(dt/2) B(dt/2) A(dt) of step ``n_t + 1`` (BCOCB: B(dt/2) C O(dt) C, with C the square root of A(dt))."""
        n_t.add_(1)
        if self.modes is not None:
            modes = self.modes
            if self.bcocb:
                modes.kick(self.h)
                modes.drift(self.coeff_half)
            if self.thermostat is not None:
                modes.p.copy_(self._o_modes(modes.p, heat, 2 * n_t))
            if self.bcocb:
                modes.drift(self.coeff_half)
            else:
                modes.kick(self.h)
                modes.drift(self.coeff)
            q.copy_(modes.positions())
            return
        if self.baro is not None:
            self._rescale_cells(q, n_t)
        if self.bcocb:
            self._kick(q, p, F, Fb)
            mg = None if self.cv is None else self._cv_project(q, p)
            free_ring_step(self.C, q, p, self.coeff_half, self.blocks)
            self._hold(q, p)
            if mg is not None:
                self._cv_shake(q, p, mg)
            if self.thermostat is not None:
                self._o_fn(p, heat, 2 * n_t)
            if self.fmask is not None:
                p.sub_(self.fmask * p.mean(0))
            mg = None if self.cv is None else self._cv_project(q, p)
            free_ring_step(self.C, q, p, self.coeff_half, self.blocks)
            self._hold(q, p)
            if mg is not None:
                self._cv_shake(q, p, mg)
            return
        if self.thermostat is not None:
            self._o_fn(p, heat, 2 * n_t)
        p.add_(F * self.h)
        if self.bias is not None:
            p.add_(Fb[None] * self.h)  # the full centroid force on every bead
        self._no_com(p)
        if self.fmask is not None:
            p.sub_(self.fmask * p.mean(0))  # no centroid momentum along frozen coordinates
        mg = None if self.cv is None else self._cv_project(q, p)
        free_ring_step(self.C, q, p, self.coeff, self.blocks)
        self._hold(q, p)
        if mg is not None:
            self._cv_shake(q, p, mg)

    def _rescale_cells(self, q, n_t):
        """The barostat's step (:mod:`turbomace.pimd.barostat`): ``d eps`` of every walker from its
        centroid-virial pressure at the configuration of the last force call (still the current one), with a bias's
        ``dB/dstrain`` added once, then the cell and the centroids (every bead of an atom by the same vector) scaled by
        ``exp(d eps / 3)``."""
        import torch

        st = self.state
        volume = st.cells.det().abs()  # every walker is periodic: no host mask inside a captured graph
        k = st.walker_sum(kinetic_cv_tensors(st, self.F)).diagonal(dim1=1, dim2=2).sum(1)
        w = self.Wv.mean(0) if self.Sb is None else self.Wv.mean(0) + self.Sb
        p_cv = (2.0 * k - w.diagonal(dim1=1, dim2=2).sum(1)) / (3.0 * volume)
        xi = normals_tagged(self.wkeys, counter_tag(self.seedtag, n_t), BAROSTAT)[:, 0]
        mu = torch.exp(self.baro.deps(p_cv, volume, st.kt(), self.dt, xi) / 3.0)
        q.add_(((mu[st.walker] - 1.0)[:, None] * q.mean(0))[None])
        st.cells.mul_(mu[:, None, None])
        self.forces.set_cells(st.cells)

    def _hold(self, q, p):
        """Fixed coordinates back at their input positions on every bead, with zero momenta: the free ring
        step leaves them in place up to rounding (and moves them by any kick they got since the last hold)."""
        if self.free is not None:
            q.mul_(self.free).add_(self.qfix)
            p.mul_(self.free)

    def _no_com(self, p):
        """FixCom: each walker's total centroid momentum removed, ``m_i/M`` of it from every bead of atom
        ``i`` (the same shift on every bead, so the internal modes are untouched)."""
        if self.com_w is not None:
            p.sub_(self._com_momentum(p.mean(0))[None])

    def _com_momentum(self, p):
        """The part of centroid momenta ``p`` [A, 3] that moves the centre of mass: ``m_i/M`` of their sum for atom
        ``i``. With masses ``m'`` of the momenta it is ``m_i sum_j (m_j/m'_j) p_j / sum_j (m_j^2/m'_j)``, so that the
        centre of the physical masses stays."""
        st = self.state
        if self.com_p is None:
            return self.com_w[:, None] * st.walker_sum(p)[st.walker]
        along, ratio = self.com_p
        return along[:, None] * st.walker_sum(ratio[:, None] * p)[st.walker]

    def _kick(self, q, p, F, Fb):
        """B(dt/2), then no momentum along fixed coordinates, no centroid centre-of-mass momentum (FixCom) and no
        centroid momentum along frozen coordinates."""
        p.add_(F * self.h)
        if self.bias is not None:
            p.add_(Fb[None] * self.h)
        if self.free is not None:
            p.mul_(self.free)
        self._no_com(p)
        if self.fmask is not None:
            p.sub_(self.fmask * p.mean(0))

    def _post_fn(self, q, p, F, Fb, heat, n_t):
        """B(dt/2) O(dt/2) of step ``n_t`` (BCOCB: B(dt/2))."""
        if self.modes is not None:
            self.modes.kick(self.h, F)
            if not self.bcocb and self.thermostat is not None and self.joined is None:
                self.modes.p.copy_(self._o_modes(self.modes.p, heat, 2 * n_t + 1))
            return
        if self.bcocb:
            self._kick(q, p, F, Fb)
            if self.cv is not None:
                self._cv_project(q, p)
            return
        p.add_(F * self.h)
        if self.bias is not None:
            p.add_(Fb[None] * self.h)
        if self.free is not None:
            p.mul_(self.free)  # before the O step counts the kinetic energy
        self._no_com(p)
        if self.thermostat is not None:
            self._o_fn(p, heat, 2 * n_t + 1)
        if self.fmask is not None:
            p.sub_(self.fmask * p.mean(0))
        if self.cv is not None:
            self._cv_project(q, p)

    def _cv_project(self, q, p):
        """RATTLE's momentum stage on the centroid: remove the centroid momentum along ``M^-1 grad xi`` so that
        ``d xi / dt = 0`` (the same shift on every bead, so the internal modes are untouched). Returns
        ``M^-1 grad xi`` for :meth:`_cv_shake`."""
        st = self.state
        _, g = self.cv.torch_terms(q.mean(0), self.cv_base)
        mg = g * self.inv_mass
        lam = st.walker_sum((mg * p.mean(0)).sum(-1)) / st.walker_sum((g * mg).sum(-1))
        p.sub_((lam[st.walker][:, None] * g)[None])
        return mg

    def _cv_shake(self, q, p, mg):
        """RATTLE's position stage on the centroid: move it along ``mg`` (``M^-1 grad xi`` before the free ring
        step) back onto ``xi = at``, by a fixed number of Newton steps (no host sync), with the matching impulse."""
        st = self.state
        qc = q.mean(0)
        mu = self.cv_at.new_zeros(st.W)
        for _ in range(3):  # the drift off the surface is O(dt^2); Newton converges quadratically
            x, g = self.cv.torch_terms(qc + mu[st.walker][:, None] * mg, self.cv_base)
            mu = mu - (x - self.cv_at) / st.walker_sum((g * mg).sum(-1))
        d = mu[st.walker][:, None] * mg
        q.add_(d[None])
        p.add_((d * st.momentum_masses[:, None] / self.ring_dt)[None])

    def _tensors(self):
        st = self.state
        return (st.q, st.p, self.Fk, self.Fb, self.heat_atom, self.n_t)

    def _written(self):
        """What the half steps write besides their arguments: a barostat's cells and the force adapter's copy."""
        if self.modes is not None:
            return self.modes.tensors + ((self.gle.aux,) if self.gle is not None else ())
        if self.gle is not None:
            return (self.gle.aux,)
        return () if self.baro is None else (self.state.cells, self.forces.cells)

    def _force_modes(self):
        if self.ring is not None:
            self.ring.force_modes()

    def _pre(self):
        t0 = self._tick()
        if self.ring is None:
            self.graphs.run("pre", self._pre_fn, self._tensors(), self._written())
        else:
            if self.baro is not None:
                self.n_t.fill_(self.state.step + 1)
                self.graphs.run("cells", self._rescale_cells, (self.state.q, self.n_t), self._written())
            self.ring.pre(self.state.step + 1, self.heat_atom)
        self._step_n = self.state.step + 1
        self._tock("propagation", t0)

    def _post(self):
        t0 = self._tick()
        if self.ring is None:
            self.graphs.run("post", self._post_fn, self._tensors(), self._written())
        else:
            self.ring.post(self._step_n, self.heat_atom)
        self._tock("propagation", t0)

    @property
    def heat(self):
        """Energy the thermostat removed, per walker [W] (eV)."""
        return self.heat_atom_base + self.state.walker_sum(self.heat_atom)

    @heat.setter
    def heat(self, value):
        self.heat_atom_base = value
        self.heat_atom = self.state.q.new_zeros(self.state.A)

    def _bias_eval(self, step, checkpoint, centroids=None):
        if self.bias is None:
            return
        t0 = self._tick()
        kw = {"virial": self.Wv} if self._bias_virial else {}
        B, Fb, Sb = self.bias.evaluate_with_model(step, self.state, self.E, self.F, checkpoint, centroids=centroids,
                                                  **kw)
        self.B = B
        self.Fb.copy_(Fb)
        if self.Sb is not None:
            if Sb is None:
                raise ValueError(f"{type(self.bias).__name__} returned no dB/dstrain, which a barostat needs")
            self.Sb.copy_(Sb)
        self._tock("bias", t0)

    def _bias_host(self, step, checkpoint, view, centroids):
        """:meth:`_bias_eval` on the host (``view``: the state with host cells and a CPU device), not uploaded."""
        t0 = self._tick()
        kw = {"virial": self.Wv} if self._bias_virial else {}
        out = self.bias.evaluate_with_model(step, view, self.E, self.F, checkpoint, centroids=centroids, **kw)
        self._tock("bias", t0)
        return out

    def _bias_upload(self, B, Fb, Sb):
        dev = self.state.device
        self.B = B.to(dev)
        self.Fb.copy_(Fb)
        if self.Sb is not None:
            if Sb is None:
                raise ValueError(f"{type(self.bias).__name__} returned no dB/dstrain, which a barostat needs")
            self.Sb.copy_(Sb)

    def _bias_commit(self, step):
        if self.bias is not None:
            t0 = self._tick()
            self.bias.commit(step)
            self._tock("bias", t0)

    def _checkpoint_due(self, n):
        cfg = self.config
        return self.dir is not None and ((cfg.checkpoint_interval and n % cfg.checkpoint_interval == 0)
                                         or n == cfg.steps)

    def _evaluate(self, rebuild, n):
        """The forces of step ``n`` at the current positions, into ``self.E``, ``self.F`` and ``self.Fk``."""
        t0 = self._tick()
        if rebuild:
            self._note_rebuild(self.state.step + 1)
        kw = {} if self.every == 1 else {"step": n}
        out = self.forces(self.state, virial=self.virial, rebuild=rebuild, **kw)
        if self.virial:
            self.Wv.copy_(out[2])
        self._tock("forces", t0)

    def _probe(self):
        """0-d tensor that is non-finite when the last evaluation (model or bias) gave a non-finite value or a
        runaway force (above ``RUNAWAY_FORCE``)."""

        x = self._model_probe()
        if self.bias is not None:
            x = x + self.B.sum() + self.Fb.sum()
            if self.Sb is not None:
                x = x + self.Sb.sum()
        return x

    def _model_probe(self):
        """0-d tensor that is non-finite when the last model evaluation gave a non-finite value or a runaway force."""
        import torch

        runaway = torch.where(self.F.abs().amax() > RUNAWAY_FORCE, float("nan"), 0.0)
        return self.E.sum() + self.F.sum() + runaway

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
            Q = to_modes(self.C, st.q, self.blocks)
            xi = normals(self.keys, self.config.seed, INIT_POSITIONS, 0, hashed=True)
            w = torch.where(self.omega > 0, self.omega, torch.ones_like(self.omega))
            sd = torch.sqrt(self.P * kt[None, :] / (m[None, :] * w * w))
            sd[0] = 0.0
            Q.add_(xi * sd[..., None])
            st.q.copy_(from_modes(self.C, Q, self.blocks))
        xi = normals(self.keys, self.config.seed, INIT_MOMENTA, 0, hashed=True)
        if self.gle is None:
            Pm = xi * torch.sqrt(st.momentum_masses * self.P * kt)[None, :, None]
        else:
            Pm = self.gle.initialise(xi, self.keys, counter_tag(self.seedtag, self.n_t - 1))
        st.p.copy_(from_modes(self.C, Pm, self.blocks))
        self._hold(st.q, st.p)
        self._no_com(st.p)
        if self.fmask is not None:
            st.p.sub_(self.fmask * st.p.mean(0))
        if self.cv is not None:
            self._cv_project(st.q, st.p)
        st.step = 0
        self.n_t.fill_(0)
        self._evaluate(True, 0)
        if self.modes is not None:
            self.modes.reset(st, self.Fk)
            self._force_modes()
        if self.bias is not None:  # startup: one evaluation and one update at step 0
            self.bias.setup(st, self.config.timestep, restart=False)
            self._bias_eval(0, checkpoint=False)
        bad = self._non_finite()
        if bad:
            raise ValueError(f"non-finite energy or forces, or a bead force above {RUNAWAY_FORCE:g} eV/A, at the "
                             f"start for structure ids {[int(st.walker_ids[w]) for w in bad]} (init='free' can put a "
                             "light atom's bead onto another atom: try init='classical')")
        self._bias_commit(0)

    def _restore(self, path):
        import torch

        arrays, meta = ckpt.load(path)
        saved = PIMDConfig.from_dict(meta["config"])
        bad, replay = saved._restart_checks(self.config)
        if bad:
            why = (" (the half steps of earlier versions were unstable for stiff rings)" if bad == ["cayley_half_step"]
                   else "")
            raise ValueError(f"the checkpoint in {path.parent} was written with a different {', '.join(bad)}{why}; "
                             "use a new checkpoint_dir for a different run")
        failed = {int(k): int(v) for k, v in meta.get("failed", {}).items()}
        stopped = {int(k): v for k, v in meta.get("stopped", {}).items()}  # (none before #850)
        alive = [w for w, i in enumerate(self.all_ids) if i not in failed and i not in stopped]
        st = self.state.select(alive)
        dev = st.device
        if not np.array_equal(arrays["walker_ids"], st.walker_ids):
            raise ValueError("the checkpoint's walkers do not match this run's")
        for name in ("q", "p"):
            getattr(st, name).copy_(torch.as_tensor(arrays[name], device=dev))
        st.image = torch.as_tensor(arrays["image"], device=dev)
        if self.baro is not None:  # the cells the barostat had reached
            st.cells.copy_(torch.as_tensor(arrays["cells"], device=dev))
        st.step = int(meta["step"])
        if st.step > self.config.steps:
            raise ValueError(f"the checkpoint in {path.parent} is at step {st.step}, beyond steps={self.config.steps}; "
                             "pass at least that many steps to continue, or use a new checkpoint_dir")
        self.state = st
        self.n_t.fill_(st.step)
        for wid, step in failed.items():  # their last paths, if the checkpoint has them
            self.failed[wid] = (step, arrays.get(f"failed_q_{wid}"), arrays.get(f"failed_p_{wid}"))
        for wid, (step, energy) in stopped.items():
            self.stopped[wid] = (int(step), arrays[f"stopped_q_{wid}"], arrays[f"stopped_p_{wid}"], float(energy),
                                 arrays[f"stopped_cell_{wid}"])
        if not st.W:  # every walker had ended (the run's last checkpoint): only the results are left
            ckpt.truncate_outputs({str(self.dir / k): v for k, v in meta.get("outputs", {}).items()})
            return
        self._setup()
        if replay:
            if st.step % self.every:
                raise ValueError("cannot verify the legacy potential between contracted corrections; "
                                 "use a checkpoint at a correction step or a new checkpoint_dir")
            self.forces.rebuild(st, wrap=False)
            self._evaluate(rebuild=False, n=st.step)
            fresh = {"energy": self.E, "forces": self.F}
            if self.every > 1:
                fresh["kick_forces"] = self.Fk
            if self.virial and "strain" in arrays:
                fresh["strain"] = self.Wv
            # Compare absolute differences: an arbitrary energy offset must not hide a changed correction.
            atol = 1e-5 if getattr(self.tm, "precision", "fp64") in ("fp32", "mixed") else 1e-9
            if any(not np.allclose(got.detach().cpu().numpy(), arrays[key], atol=atol, rtol=0)
                   for key, got in fresh.items()):
                raise ValueError("legacy checkpoint model or walker inputs differ at the saved bead positions; "
                                 "use a new checkpoint_dir for a different run")
        if self.gle is not None:
            self.gle.aux.copy_(torch.as_tensor(arrays["gle_aux"], device=dev))
        self.heat_atom_base = torch.as_tensor(arrays["heat_base"], device=dev)
        self.heat_atom = torch.as_tensor(arrays["heat_atom"], device=dev)
        self.E.copy_(torch.as_tensor(arrays["energy"], device=dev))
        self.F.copy_(torch.as_tensor(arrays["forces"], device=dev))
        if self.every > 1:
            self.Fk.copy_(torch.as_tensor(arrays["kick_forces"], device=dev))
        if self.modes is not None:
            self.modes.restore(arrays, self.Fk)
            self._force_modes()
        if self.sc is not None:
            self.sc.odd_force.copy_(torch.as_tensor(arrays["sc_odd_force"], device=dev))
        if self.virial and "strain" in arrays:
            self.Wv.copy_(torch.as_tensor(arrays["strain"], device=dev))
        if self.exchange is not None and "ex_counts" in arrays:
            rows = [self.ex_row[int(w)] for w in st.walker_ids]
            self.ex_counts[rows] = torch.as_tensor(arrays["ex_counts"], device=dev)
            for wid in failed:
                if f"failed_ex_counts_{wid}" in arrays:
                    self.ex_counts[self.ex_row[wid]] = torch.as_tensor(arrays[f"failed_ex_counts_{wid}"], device=dev)
        if self.exchange is not None and "ex_balance" in arrays:  # checkpoints from before #736 have none
            rows = [self.ex_row[int(w)] for w in st.walker_ids]
            self.ex_balance[rows] = torch.as_tensor(arrays["ex_balance"], device=dev)
            for wid in failed:
                if f"failed_ex_balance_{wid}" in arrays:
                    self.ex_balance[self.ex_row[wid]] = torch.as_tensor(arrays[f"failed_ex_balance_{wid}"], device=dev)
        self.B = torch.zeros(st.W, dtype=torch.float64, device=dev)
        if self.bias is not None:
            files = {f.name: f for f in (path / "files").iterdir()} if (path / "files").is_dir() else {}
            again = self.bias.restore(files, meta.get("bias_outputs", {}), st.step, st, self.config.timestep,
                                      alive=np.array([i not in failed and i not in stopped for i in self.all_ids]))
            for key, tensor in self.bias.checkpoint_tensors().items():
                data = torch.as_tensor(arrays["centroid_" + key], device=dev)
                if data.shape != tensor.shape:
                    raise ValueError(f"wrong checkpoint shape for centroid bias {key} at step {st.step}")
                tensor.copy_(data)
            if hasattr(self.bias, "_validate_checkpoint"):
                self.bias._validate_checkpoint(st, arrays)
            self.B = torch.as_tensor(arrays["bias_energy"], device=dev)  # the bootstrap's forces are discarded
            if again is not None:
                _check_restored_bias(again.to(self.B), self.B, st.step, [int(w) for w in st.walker_ids])
            self.Fb.copy_(torch.as_tensor(arrays["bias_forces"], device=dev))
            if self.Sb is not None:
                self.Sb.copy_(torch.as_tensor(arrays["bias_strain"], device=dev))
        # Leave the run's logs and trajectories alone if bias validation failed.
        ckpt.truncate_outputs({str(self.dir / k): v for k, v in meta.get("outputs", {}).items()})
        for p in self._traj_files():  # frames written after the checkpoint, in files it did not know
            if str(p.relative_to(self.dir)) not in meta.get("outputs", {}):
                p.unlink()
        self.forces.rebuild(st, wrap=False)
        self.plan = {"s": st.step, "b": 0.0, "reb": st.step, "iv": 0, "g": 0.0}
        if self.stats is not None:
            self.stats.restarted_from = st.step

    # ------------------------------------------------------------------ checks and output
    def _non_finite(self):
        """Indices of the walkers whose last evaluation (model or bias) was not finite, or gave a bead force above
        ``RUNAWAY_FORCE`` (one host sync)."""
        import torch

        st = self.state
        bad_atom = ~torch.isfinite(self.F).all(-1).all(0) | ~torch.isfinite(self.Fb).all(-1)
        bad_atom |= (self.F.abs() > RUNAWAY_FORCE).any(-1).any(0)
        bad = st.walker_sum(bad_atom.to(torch.float64)) > 0
        bad |= ~torch.isfinite(self.E).all(0) | ~torch.isfinite(self.B)
        if self.Sb is not None:  # the bias's dB/dstrain, which the barostat's pressure adds
            bad |= ~torch.isfinite(self.Sb).all(-1).all(-1)
        self.syncs += 1
        return torch.nonzero(bad).flatten().tolist() if bool(bad.any()) else []

    def _output_heat(self):
        """Include the last half-step in reported heat while integration stays at the preceding kick."""
        if self.joined is None or not self.state.step or not self.state.W:
            return self.heat
        # The orthogonal transform preserves each atom's kinetic energy.
        delta = (self.modes.p.square() - self.state.p.square()).sum(-1).sum(0) * self.half_inv_mass
        return self.heat + self.state.walker_sum(delta)

    def _record(self, n):
        """Log row and trajectory frame of step ``n`` as device tensors (no host sync), if due."""
        cfg = self.config
        out = []
        log = n % cfg.log_interval == 0 or n == cfg.steps
        frame = cfg.trajectory_interval and n % cfg.trajectory_interval == 0
        if self.modes is not None and n and (log or frame or self._checkpoint_due(n)):
            if self.joined is None:
                self.state.p.copy_(self.modes.momenta())
            else:
                self.n_t.fill_(n)
                mid = self.joined.midpoint(self.modes.p, self.keys, self.seedtag, self.n_t)
                self.state.p.copy_(from_modes(self.C, mid, self.blocks))
        if log:
            est = estimators(self.state, self.E, self.F, self._output_heat(), None if self.bias is None else self.B,
                             springs=self.spring_terms, free=self.free, com=self.com_w,
                             stress=self._pressure_tensor() if self.virial else None,
                             volume=None if self.baro is None else self.state.cells.det().abs())
            if self.sc is not None:
                self.sc.log_estimators(self.state, est, self.E, self.F)
            if self.gle is not None:
                est["conserved"] += self.state.walker_sum(self.gle.aux_kinetic())
            out.append((n, "log", est) + ((self.state.centroid(),) if self.callback is not None else ()))
        if frame:
            st = self.state
            x = st.q.clone() if cfg.beads_in_trajectory else st.centroid()
            kinetic = kinetic_cv_atoms(st, self.F, self.free, self.com_w)
            tensors = kinetic_cv_tensors(st, self.F, self.free, self.com_w) if cfg.kinetic_cv_tensors else None
            if self.sc is not None:
                kinetic = kinetic + self.sc.mass_correction(st)
                if tensors is not None:
                    tensors = tensors + self.sc.mass_correction(st, tensor=True)
            out.append((n, "frame", x, radius_of_gyration(st, self.free), kinetic, st.centroid(st.p),
                        st.centroid(self.F))
                       + ((tensors,) if tensors is not None else ())
                       + ((self.forces.centroid_dipole(st),) if self.forces.polar else ())
                       + ((st.cells.clone(),) if self.baro is not None else ()))
        return out

    def _pressure_tensor(self):
        """Centroid-virial pressure tensor ``[W, 3, 3]`` (eV/A^3): ``(2 K_cv + (1/P) sum_s W_s) / V`` with
        ``K_cv`` the walker's (symmetrised) kinetic-energy tensor and ``W_s = -dE_s/dstrain`` the bead virial; NaN
        for isolated walkers."""
        import torch

        st = self.state
        k = st.walker_sum(kinetic_cv_tensors(st, self.F, com=self.com_w))
        volume = torch.linalg.det(st.cells).abs()
        periodic = torch.as_tensor(st.pbc, dtype=torch.bool, device=st.device)
        volume = torch.where(periodic, volume, torch.full_like(volume, float("nan")))
        return (2.0 * k - self.Wv.mean(0)) / volume[:, None, None]

    def _emit(self, records):
        """Copy recorded rows and frames to the host, the walkers' logs and log files."""
        st = self.state
        for n, kind, *data in records:
            if kind == "log":
                rows = np.zeros(st.W, dtype=self.log_dtype)
                rows["step"] = n
                rows["time"] = n * self.config.timestep
                for k, v in data[0].items():
                    rows[k] = v.detach().cpu().numpy()
                for w in range(st.W):
                    wid = int(st.walker_ids[w])
                    self.logs[wid].append(rows[w])
                    if self.dir is not None:
                        self._append_log(wid, rows[w])
                if self.callback is not None:
                    c = data[1].detach().cpu().numpy()
                    ids = [int(i) for i in st.walker_ids]
                    self.callback(PIMDFrame(step=int(n), indices=[self.all_ids.index(i) for i in ids],
                                            structure_ids=ids, log=rows.copy(),
                                            centroids=[c[st.offsets[w]:st.offsets[w + 1]].copy()
                                                       for w in range(st.W)]))
            else:
                x, rg, kcv, pc, fc, *extra = (d.cpu().numpy() for d in data)
                kct = extra[:1] if self.config.kinetic_cv_tensors else []
                dipole = extra[len(kct)] if self.forces.polar else None
                cells = extra[-1] if self.baro is not None else None
                for w in range(st.W):
                    a0, a1 = st.offsets[w], st.offsets[w + 1]
                    wid = int(st.walker_ids[w])
                    frame = (x[:, a0:a1] if self.config.beads_in_trajectory else x[a0:a1], rg[a0:a1], kcv[a0:a1],
                             pc[a0:a1], fc[a0:a1]) + tuple(t[a0:a1] for t in kct) \
                        + ((dipole[w],) if dipole is not None else ()) \
                        + ((cells[w],) if cells is not None else ())
                    if self.dir is not None:  # on disk, not in memory
                        self._append_frame(wid, n, *frame)
                        continue
                    self.frames[wid].append(frame[0])
                    self.rg_frames[wid].append(frame[1])
                    self.kcv_frames[wid].append(frame[2])
                    self.pc_frames[wid].append(frame[3])
                    self.fc_frames[wid].append(frame[4])
                    if kct:
                        self.kct_frames[wid].append(frame[5])
                    if dipole is not None:
                        self.dipole_frames.setdefault(wid, []).append(dipole[w])
                    if cells is not None:
                        self.cell_frames[wid].append(frame[-1])
                    self.frame_steps[wid].append(n)

    def _log_path(self, wid):
        return self.dir / f"walker_{wid}" / _LOG_NAME

    def _traj_dir(self, wid):
        return self.dir / f"walker_{wid}" / _TRAJ_DIR

    def _append_frame(self, wid, n, *fields):
        d = self._traj_dir(wid)
        if not (d / _TRAJ_SHAPE).exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / _TRAJ_SHAPE).write_text(json.dumps({"atoms": int(fields[1].shape[0]), "beads":
                                                     self.P if self.config.beads_in_trajectory else None}))
        names = _TRAJ_FIELDS + ((_TRAJ_TENSORS,) if self.config.kinetic_cv_tensors else ()) \
            + ((_TRAJ_DIPOLE,) if self.forces.polar else ()) \
            + ((_TRAJ_CELLS,) if self.baro is not None else ())
        for (name, dtype), value in zip(names, (np.int64(n),) + fields):
            with open(d / f"{name}.bin", "ab") as f:
                f.write(np.ascontiguousarray(value, dtype=dtype).tobytes())

    def _traj_files(self):
        """The trajectory files on disk (paths)."""
        return [p for wid in self.all_ids if self._traj_dir(wid).is_dir() for p in self._traj_dir(wid).glob("*.bin")]

    def _append_log(self, wid, row):
        path = self._log_path(wid)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# " + " ".join(self.log_dtype.names) + "\n")
        with open(path, "a") as f:
            f.write(" ".join(str(int(row[n])) if n == "step" else repr(float(row[n])) for n in self.log_dtype.names)
                    + "\n")

    def _checkpoint(self):
        st = self.state
        outputs = {}
        for wid in self.all_ids:
            p = self._log_path(wid)
            if p.exists():
                outputs[str(p.relative_to(self.dir))] = p.stat().st_size
        for p in self._traj_files():
            outputs[str(p.relative_to(self.dir))] = p.stat().st_size
        arrays = {"q": st.q, "p": st.p, "masses": st.masses, "image": st.image, "cells": st.cells,
                  "temperature": st.temperature, "energy": self.E, "forces": self.F, "heat": self._output_heat(),
                  "heat_base": self.heat_atom_base, "heat_atom": self.heat_atom,
                  "bias_energy": self.B, "bias_forces": self.Fb}
        if self.modes is not None and st.W:
            arrays.update(mode_q=self.modes.q, mode_p=self.modes.p)
        if self.gle is not None:
            arrays["gle_aux"] = self.gle.aux
        if self.every > 1:
            arrays["kick_forces"] = self.Fk
        if self.sc is not None:
            arrays["sc_odd_force"] = self.sc.odd_force
        if self.virial:
            arrays["strain"] = self.Wv  # the barostat's next step needs the last configuration's
        if self.Sb is not None:
            arrays["bias_strain"] = self.Sb
        if self.bias is not None:
            arrays.update({"centroid_" + k: v for k, v in self.bias.checkpoint_tensors().items()})
            if hasattr(self.bias, "_checkpoint_energy"):
                after = self.bias._checkpoint_energy(st)
                if after is not None:
                    arrays["centroid_after"] = after
        arrays = {k: v.detach().cpu().numpy() for k, v in arrays.items()}
        if self.exchange is not None:
            counts = self.ex_counts.cpu().numpy()
            arrays["ex_counts"] = counts[[self.ex_row[int(w)] for w in st.walker_ids]]
            for wid in self.failed:
                arrays[f"failed_ex_counts_{wid}"] = counts[self.ex_row[wid]]
            balance = self.ex_balance.cpu().numpy()
            arrays["ex_balance"] = balance[[self.ex_row[int(w)] for w in st.walker_ids]]
            for wid in self.failed:
                arrays[f"failed_ex_balance_{wid}"] = balance[self.ex_row[wid]]
        arrays.update(numbers=st.numbers, pbc=st.pbc, walker_ids=st.walker_ids, offsets=st.offsets)
        for wid, (_, qf, pf) in self.failed.items():  # a failed walker's last paths survive a restart
            if qf is not None:
                arrays[f"failed_q_{wid}"], arrays[f"failed_p_{wid}"] = qf, pf
        for wid, (_, qs, ps, _, cs) in self.stopped.items():  # and a stopped walker's final state
            arrays[f"stopped_q_{wid}"], arrays[f"stopped_p_{wid}"], arrays[f"stopped_cell_{wid}"] = qs, ps, cs
        meta = {"config": self.config.to_dict(), "outputs": outputs,
                "failed": {str(k): int(v[0]) for k, v in self.failed.items()},
                "stopped": {str(k): [int(v[0]), v[3]] for k, v in self.stopped.items()}}
        files = None
        if self.bias is not None:
            meta["bias_outputs"] = self.bias.outputs()
            meta["bias_last_update"] = st.step
            files = self.bias.snapshots()
        ckpt.save(self.dir, st.step, arrays, meta, files=files, keep=self.keep)

    def _end_of_step(self, n, records):
        t0 = self._tick()
        self._emit(records)
        if self._checkpoint_due(n):
            self._checkpoint()
        self._tock("io", t0)

    # ------------------------------------------------------------------ steps
    def _note_rebuild(self, n):
        p = self.plan
        p.update(iv=n - p["reb"], reb=n, s=n, b=0.0)  # the growth per step carries over to the new list

    def _plan_k(self):
        """Steps the next chunk may take before the skin rule is expected to ask for a rebuild (at least 1)."""
        p, cfg, st = self.plan, self.config, self.state
        if p["b"] == 0.0:  # just rebuilt: half the last interval between rebuilds (single steps if that is 1)
            k = p["iv"] // 2 if p["iv"] else 2
        elif p["g"] > 0:
            k = int((self.skin - p["b"]) / (1.5 * p["g"]))
        else:
            k = self.kmax
        k = min(k, self.kmax, cfg.steps - st.step)
        if self.dir is not None and cfg.checkpoint_interval:  # end chunks on checkpoint steps
            k = min(k, cfg.checkpoint_interval - st.step % cfg.checkpoint_interval)
        if self.exchange is not None:  # an exchange step is a single step of its own
            k = min(k, self.exchange[0] - 1 - st.step % self.exchange[0])
        return max(1, k)

    def _after_sync(self, s, bound):
        """Update the bound's growth estimate from the bound read at step ``s``."""
        p = self.plan
        g = (bound - p["b"]) / (s - p["s"]) if s > p["s"] else 0.0
        if s > p["reb"]:
            g = max(g, 0.5 * bound / (s - p["reb"]))
        p.update(s=s, b=bound, g=g)

    def _single_step(self):
        """One step with its checks: rebuild before the force call when needed, stop failing walkers after it."""
        st = self.state
        n = st.step + 1
        self._pre()
        if self.bias is not None and not self.bias.on_device:
            self._host_bias_checks(n)
        else:
            t0 = self._tick()
            bound = float(self.forces.skin_bound(st))
            self.syncs += 1
            self._tock("neighbours", t0)
            self._evaluate(bound >= self.skin, n)
            if bound < self.skin:
                self._after_sync(n, bound)
            self._bias_eval(n, self._checkpoint_due(n))
            st.step = n
            bad = self._non_finite()
            if bad:
                self._drop(bad)
        if not self.state.W:
            return
        self._post()
        if self.exchange is not None and n % self.exchange[0] == 0:
            if self.modes is not None:
                self.state.p.copy_(self.modes.momenta())
            self._exchange(n)
            if self.modes is not None:
                self.modes.reset(self.state, self.Fk)
                self._force_modes()
        self._bias_commit(n)
        records = self._record(n)
        if self._stop_requests_after(n, records):
            records = []
        self._end_of_step(n, records)
        if not self.state.W and self.dir is not None and not self._checkpoint_due(n):
            self._checkpoint()  # every walker has ended: the run's last checkpoint

    # ------------------------------------------------------------------ replica exchange
    def _exchange_balance(self):
        """``{walker id: dict}``: the exchange balance of each walker's pair with the next one up its group (none for
        the last), warning for a pair beyond ``|z| > 6`` (:func:`turbomace.md.exchange.balance_summary`)."""
        from ..md.exchange import balance_summary

        rows = self.ex_balance.cpu().numpy()
        out = {}
        for ids in self.exchange[2]:
            for m, wid in enumerate(ids[:-1]):
                if wid not in self.ex_row:
                    continue  # another MPI rank's
                down, up, z = balance_summary(rows[self.ex_row[wid]], f"walker {wid} and walker {ids[m + 1]}")
                out[wid] = {"downhill": down, "uphill_acceptance": up, "balance_z": z}
        return out

    def _hamiltonian(self):
        """``H_P`` (plus ``P B``) of every walker ``[W]``, in normal modes with the walkers' own springs."""
        st = self.state
        Pm = to_modes(self.C, st.p, self.blocks)
        Q = to_modes(self.C, st.q, self.blocks)
        h = st.walker_sum(0.5 * (Pm * Pm).sum(-1).sum(0) / st.momentum_masses
                          + 0.5 * st.masses * (self.omega * self.omega * (Q * Q).sum(-1)).sum(0)) + self.E.sum(0)
        return h if self.bias is None else h + self.P * self.B

    def _exchange(self, n):
        """Swap paths between neighbours of every group (:mod:`turbomace.pimd.exchange`) at step ``n``."""
        import torch

        from ..md.exchange import balance_add, metropolis
        from .exchange import uniforms

        st = self.state
        interval, kind, groups = self.exchange
        if kind == "ranks":
            self.bias.exchange(self, n)
            return
        attempt = n // interval
        where = {int(w): i for i, w in enumerate(st.walker_ids)}
        pairs = []  # (key, lower walker position, upper walker position, lower walker id)
        group_ids = self.config.exchange.get("group_ids", range(len(groups)))
        for g, ids in zip(group_ids, groups):
            alive = [w for w in ids if w in where]
            for m in range((attempt - 1) % 2, len(alive) - 1, 2):
                pairs.append(((g << 32) + m, where[alive[m]], where[alive[m + 1]], alive[m]))
        if not pairs:
            return
        dev = st.device
        u = uniforms(torch.as_tensor([k for k, *_ in pairs], dtype=torch.int64, device=dev), attempt,
                     self.config.seed)
        wa = torch.as_tensor([a for _, a, _, _ in pairs], dtype=torch.int64, device=dev)
        wb = torch.as_tensor([b for _, _, b, _ in pairs], dtype=torch.int64, device=dev)
        aperm = np.arange(st.A)  # the atom each atom's new path comes from
        wperm = np.arange(st.W)
        for _, a, b, _ in pairs:
            ra, rb = np.arange(st.offsets[a], st.offsets[a + 1]), np.arange(st.offsets[b], st.offsets[b + 1])
            aperm[ra], aperm[rb] = rb, ra
            wperm[a], wperm[b] = b, a
        aperm = torch.as_tensor(aperm, device=dev)
        wperm = torch.as_tensor(wperm, device=dev)
        h_old = self._hamiltonian()
        q0, p0, E0, F0 = st.q.clone(), st.p.clone(), self.E.clone(), self.F.clone()
        W0 = None if self.Wv is None else self.Wv.clone()
        cells0 = st.cells.clone() if self.baro is not None else None
        kt = st.kt_atom()
        beta = 1.0 / st.kt()
        if kind == "temperature":  # move each path onto its new temperature, then evaluate it there
            Q = to_modes(self.C, st.q, self.blocks)
            w2 = self.omega * self.omega
            scale = torch.ones_like(w2)
            scale[1:] = torch.sqrt((w2[1:, aperm] / kt[aperm]) / (w2[1:] / kt))
            st.q.copy_(from_modes(self.C, Q[:, aperm] * scale[..., None], self.blocks))
            p_new = p0[:, aperm] * torch.sqrt(kt / kt[aperm])[None, :, None]
            self._hold(st.q, p_new)
            if cells0 is not None:
                st.cells.copy_(cells0[wperm])
                self.forces.set_cells(st.cells)
            self._evaluate(True, n)
            v0, v1 = E0.sum(0), self.E.sum(0)
            delta = beta[wa] / self.P * (v0[wa] - v1[wa]) + beta[wb] / self.P * (v0[wb] - v1[wb])
            if cells0 is not None:
                pv = (self.baro.pressure * units.GPa) * cells0.det().abs()
                delta = delta + (beta[wa] - beta[wb]) * (pv[wa] - pv[wb])
        else:  # umbrella windows: the restraints alone decide
            r, at, k = self.bias.window_terms(st)
            cross = 0.5 * (k[wa] * (r[wb] - at[wa]) ** 2 + k[wb] * (r[wa] - at[wb]) ** 2)
            own = 0.5 * (k[wa] * (r[wa] - at[wa]) ** 2 + k[wb] * (r[wb] - at[wb]) ** 2)
            delta = -beta[wa] * (cross - own)
            st.q.copy_(q0[:, aperm])
            p_new = p0[:, aperm]
            self.E.copy_(E0[:, wperm])
            self.F.copy_(F0[:, aperm])
            if W0 is not None:
                self.Wv.copy_(W0[:, wperm])
        accept = metropolis(delta, u)
        rows = torch.as_tensor([self.ex_row[wid] for _, _, _, wid in pairs], device=dev)
        self.ex_counts[rows, 0] += 1
        self.ex_counts[rows, 1] += accept
        self.ex_balance = balance_add(self.ex_balance, rows, delta)  # D of each pair, as decided
        kw = torch.zeros(st.W, dtype=torch.bool, device=dev)
        kw[wa] = accept
        kw[wb] = accept
        ka = kw[st.walker]
        st.q.copy_(torch.where(ka[None, :, None], st.q, q0))
        st.p.copy_(torch.where(ka[None, :, None], p_new, p0))
        self.E.copy_(torch.where(kw[None, :], self.E, E0))
        self.F.copy_(torch.where(ka[None, :, None], self.F, F0))
        if W0 is not None:
            self.Wv.copy_(torch.where(kw[None, :, None, None], self.Wv, W0))
        if cells0 is not None:
            st.cells.copy_(torch.where(kw[:, None, None], cells0[wperm], cells0))
            self.forces.set_cells(st.cells)
        self.forces.rebuild(st)  # the lists of the walkers' new (or restored) paths
        if self.forces.polar or self.contraction is not None:
            self._evaluate(False, n)  # reconstruct multipoles and all contraction levels on the selected paths
        if self.bias is not None:
            if not self.bias.on_device:  # exclusively the generated, stateless PLUMED window
                self.bias.discard_evaluation(n)
            self._bias_eval(n, self._checkpoint_due(n))
        self.heat_atom_base = self.heat_atom_base + (h_old - self._hamiltonian())  # conserved stays continuous

    def _host_bias_checks(self, n):
        """Force call and bias of step ``n`` with a host-side bias, in one transfer when the skin rule allows.

        The bias needs the centroids on the host every step anyway; the probe of the model's outputs (non-finite
        values and runaway forces, as the checked step's) and, when the bound's growth predicts no rebuild, the skin
        bound go to the host with them. A predicted bound that turns out too large rebuilds the list and evaluates
        the model once more at the same positions (the bias has not run yet, so nothing else changes); a list just
        rebuilt is not checked again, so a zero skin rebuilds once per step (#847).

        On CUDA the centroids leave first, through a pinned buffer and an event, before the force call is launched:
        the bias then runs on the host while the device computes the model (#855), and the one blocking transfer
        after the model carries the probe and the bound only. The event wait does not drain the device's queue, so
        it is not counted as a host sync. A stale predicted list evaluates the model again, and the bias too (an
        ``ENERGY`` input read the first evaluation)."""
        import torch

        st = self.state
        p = self.plan
        bound_t = self.forces.skin_bound(st)
        rebuilt = False
        from .plumed import PlumedBias

        staged = st.q.is_cuda and type(self.bias) is PlumedBias and not env_off("TM_PIMD_BIAS_OVERLAP")
        if staged:  # centroids and cells in one pinned copy, ahead of the force call
            c = torch.cat([st.centroid().detach().reshape(-1), st.cells.detach().reshape(-1).to(st.q.dtype)])
            buf = getattr(self, "_cent_pinned", None)
            if buf is None or buf.numel() != c.numel() or buf.dtype != c.dtype:
                buf = self._cent_pinned = torch.empty(c.numel(), dtype=c.dtype, pin_memory=True)
            buf.copy_(c, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        if not (p["g"] > 0.0 and p["b"] + 2.0 * p["g"] < self.skin):  # no safe prediction: check first
            bound = float(bound_t)
            self.syncs += 1
            rebuilt = bound >= self.skin
            self._evaluate(rebuilt, n)
        else:
            self._evaluate(False, n)
        if staged:
            checkpoint = self._checkpoint_due(n)
            copied.synchronize()
            host_in = buf.numpy().copy()
            view = _HostView(st, host_in[3 * st.A:].reshape(st.W, 3, 3))
            cent = host_in[:3 * st.A].reshape(st.A, 3)
            out = self._bias_host(n, checkpoint, view, cent)  # on the host, while the device runs the model
            while True:
                if rebuilt:
                    bound_t = torch.zeros_like(bound_t)
                host = torch.stack([self._model_probe(), bound_t]).cpu().numpy()
                self.syncs += 1
                if rebuilt or host[-1] < self.skin:
                    break
                self._evaluate(True, n)  # the predicted list was stale for these positions: rebuild, evaluate again
                rebuilt = True
                self.bias.discard_evaluation(n)
                out = self._bias_host(n, checkpoint, view, cent)
            self._bias_upload(*out)  # after the model: these copies no longer wait for it
            if host[-1] > 0.0:
                self._after_sync(n, float(host[-1]))
            self._host_bias_after(n, host)
            return
        while True:
            if rebuilt:
                bound_t = torch.zeros_like(bound_t)
            host = torch.cat([st.centroid().reshape(-1), torch.stack([self._model_probe(), bound_t])]).cpu().numpy()
            self.syncs += 1
            if rebuilt or host[-1] < self.skin:
                break
            self._evaluate(True, n)  # the predicted list was stale for these positions: rebuild and evaluate again
            rebuilt = True
        if host[-1] > 0.0:
            self._after_sync(n, float(host[-1]))
        self._bias_eval(n, self._checkpoint_due(n), centroids=host[:-2].reshape(st.A, 3))
        self._host_bias_after(n, host)

    def _host_bias_after(self, n, host):
        """Drop the walkers whose bias or model output is not finite (``host[-2]`` is the model's probe)."""
        st = self.state
        st.step = n
        bad = set(self.bias.bad if hasattr(self.bias, "bad") else [])
        if self.Sb is not None:  # a barostat adds the bias's dB/dstrain to its pressure
            bad |= set(getattr(self.bias, "bad_strain", []))
        if not np.isfinite(host[-2]):
            bad |= set(self._non_finite())
        if bad:
            self._drop(sorted(bad))

    def _snapshot_tensors(self):
        """What a chunk undoes: positions, momenta, heat and, with a barostat, the cells."""
        st = self.state
        # A deposition changes the potential. Keep the pre-deposition kick and strain
        # alongside the post-commit state instead of re-evaluating at the boundary.
        bias = () if self.bias is None else (self.Fb,) + self.bias.rollback_tensors()
        if self.Sb is not None:
            bias += (self.Sb,)
        modes = self.modes.tensors if self.modes is not None else ()
        return ((st.q, st.p, self.heat_atom) + modes + bias + ((st.cells,) if self.baro is not None else ())
                + ((self.gle.aux,) if self.gle is not None else ()))

    def _chunk(self, k):
        """``k`` steps with one host sync (see the class docstring)."""
        import math

        import torch

        st = self.state
        s0 = st.step
        if self.snap is None:
            self.snap = tuple(t.clone() for t in self._snapshot_tensors())
        else:
            for a, b in zip(self.snap, self._snapshot_tensors()):
                a.copy_(b)
        bounds, probes, records = [], [], []
        for j in range(k):
            n = s0 + j + 1
            self._pre()
            bounds.append(self.forces.skin_bound(st))
            self._evaluate(False, n)
            self._bias_eval(n, False)
            probes.append(self._probe())
            self._post()
            self._bias_commit(n)
            st.step = n
            records.extend(self._record(n))
        vals = torch.stack(bounds + probes).tolist()
        self.syncs += 1
        self.n_chunks += 1
        bad = next((j for j in range(k) if not (vals[j] < self.skin and math.isfinite(vals[k + j]))), None)
        if bad is None:
            self._after_sync(s0 + k, vals[k - 1])
            self._end_of_step(s0 + k, records)
            return
        # back to the chunk's start; take the good steps again (the same numbers), then step bad + 1 with checks
        for a, b in zip(self._snapshot_tensors(), self.snap):
            a.copy_(b)
        if self.baro is not None:
            self.forces.set_cells(st.cells)
        st.step = s0
        self.n_t.fill_(s0)
        self._evaluate(False, s0)  # the forces at the start: the same list, so the same bits as before the chunk
        for j in range(bad):
            self._pre()
            self._evaluate(False, s0 + j + 1)
            self._bias_eval(s0 + j + 1, False)
            self._post()
            self._bias_commit(s0 + j + 1)
            st.step = s0 + j + 1
        self.replays += 1
        self.replayed += bad
        self._emit([r for r in records if r[0] <= st.step])
        self._single_step()

    # ------------------------------------------------------------------ main loop
    def execute(self):
        cfg = self.config
        t_start = time.perf_counter()
        path = None if self.dir is None else ckpt.latest(self.dir)
        if path is not None:
            self._restore(path)
        else:
            if self.dir is not None:  # a run that crashed before its first checkpoint left these: start them anew
                for p in self._traj_files() + [self._log_path(w) for w in self.all_ids]:
                    p.unlink(missing_ok=True)
            self._fresh_start()
            self._emit(self._record(0))
            if self._stop_requests(0) and not self.state.W and self.dir is not None:
                self._checkpoint()  # every walker stopped at its first update: the run ends here
        while self.state.step < cfg.steps and self.state.W:
            k = self._plan_k() if self.chunks_ok else 1
            before = self.state.step
            if k > 1:
                self._chunk(k)
            else:
                self._single_step()
            if self.stats is not None:
                self.stats.steps += self.state.step - before
        if self.stats is not None:
            self.stats.rebuilds = self.forces.rebuilds
            self.stats.force_retries = self.forces.retries
            self.stats.force_batches = self.forces.n_parts
            self.stats.host_syncs = self.syncs
            self.stats.chunks = self.n_chunks
            self.stats.replays = self.replays
            self.stats.replayed_steps = self.replayed
            self.stats.times["total"] = time.perf_counter() - t_start
        return self._results()

    def _results(self):
        st = self.state
        q = st.q.detach().cpu().numpy()
        p = st.p.detach().cpu().numpy()
        potential = self.E.mean(0) if self.sc is None else self.sc.potential(self.E)
        e = potential.detach().cpu().numpy()
        cells_now = st.cells.detach().cpu().numpy()
        counts = self.ex_counts.tolist() if self.exchange is not None else None
        balance = self._exchange_balance() if self.exchange is not None else {}
        out = []
        for i, at in enumerate(self.items):
            wid = self.all_ids[i]
            a = at.copy()
            a.calc = None
            failed, stopped = wid in self.failed, wid in self.stopped
            energy = float("nan")
            a.set_masses(self.masses[i])
            scale = 1.0 if self.sampling is None else np.sqrt(self.masses[i] / self.sampling[i])[:, None]
            if failed:  # MDResult convention: the input geometry; the beads keep the failure positions
                step, qb, pb = self.failed[wid]
            elif stopped:  # PLUMED asked it to stop: its state at that step
                step, qb, pb, energy, cell = self.stopped[wid]
                if self.baro is not None:
                    a.set_cell(cell)
                a.positions = qb.mean(0)
                a.set_momenta(pb.mean(0) * scale)
            else:
                w = int(np.nonzero(st.walker_ids == wid)[0][0])
                a0, a1 = st.offsets[w], st.offsets[w + 1]
                step, qb, pb = st.step, q[:, a0:a1], p[:, a0:a1]
                energy = float(e[w])
                if self.baro is not None:  # before the positions: set_cell keeps Cartesian positions
                    a.set_cell(cells_now[w])
                a.positions = qb.mean(0)
                a.set_momenta(pb.mean(0) * scale)
            log = np.array(self.logs[wid], dtype=self.log_dtype)
            if self.dir is not None and self._log_path(wid).exists():
                log = read_log(self.dir, wid)
            n = len(at)
            fr = read_trajectory(self.dir, wid) if self.dir is not None else None  # across restarts
            if fr is None and self.frames[wid]:
                fr = {"positions": np.array(self.frames[wid]), "steps": np.array(self.frame_steps[wid], dtype=np.int64),
                      "rgyr": np.array(self.rg_frames[wid]), "kinetic_cv_atoms": np.array(self.kcv_frames[wid]),
                      "centroid_momenta": np.array(self.pc_frames[wid]),
                      "centroid_forces": np.array(self.fc_frames[wid])}
                if self.kct_frames[wid]:
                    fr["kinetic_cv_tensors"] = np.array(self.kct_frames[wid])
                if wid in self.dipole_frames:
                    fr["centroid_dipole"] = np.array(self.dipole_frames[wid])
                if self.cell_frames[wid]:
                    fr["cells"] = np.array(self.cell_frames[wid])
            fr = fr or dict.fromkeys(("positions", "steps", "rgyr", "kinetic_cv_atoms", "centroid_momenta",
                                      "centroid_forces"))
            out.append(PIMDResult(
                atoms=a, energy=energy, beads=qb if qb is not None else np.repeat(at.positions[None], self.P, 0),
                bead_momenta=pb if pb is not None else np.zeros((self.P, n, 3)), log=log,
                trajectory=fr["positions"], trajectory_steps=fr["steps"], rgyr=fr["rgyr"],
                kinetic_cv_atoms=fr["kinetic_cv_atoms"], centroid_momenta=fr["centroid_momenta"],
                centroid_forces=fr["centroid_forces"], kinetic_cv_tensors=fr.get("kinetic_cv_tensors"),
                trajectory_cells=fr.get("cells"), centroid_dipole=fr.get("centroid_dipole"),
                exchanges=None if counts is None else tuple(counts[i]), exchange_balance=balance.get(wid),
                steps=int(step), failed=failed, config=self.config.to_dict(), structure_id=wid, stopped=stopped))
        return out


def _atom_ids(st):
    """Walker id of every atom ``[A]`` (int64 tensor)."""
    import torch

    return torch.as_tensor(st.walker_ids, dtype=torch.int64, device=st.device)[st.walker]


def read_log(checkpoint_dir, structure_id) -> np.ndarray:
    """The whole log of the walker with id ``structure_id`` of a checkpointed run (:data:`LOG_DTYPE`, or
    :data:`LOG_STRESS_DTYPE` for a run with ``log_stress=True``, :data:`LOG_NPT_DTYPE` with a barostat), across
    restarts. Columns are read by the names in
    the file's header; fields the file lacks (written before they existed) read as NaN."""
    path = Path(checkpoint_dir) / f"walker_{int(structure_id)}" / _LOG_NAME
    lines = path.read_text().splitlines()
    header = next((ln[1:].split() for ln in lines if ln.startswith("#")), list(LOG_DTYPE.names))
    dtype = LOG_NPT_DTYPE if "volume" in header else LOG_STRESS_DTYPE if STRESS_LOG_FIELDS[0] in header else LOG_DTYPE
    if "potential_td" in header:
        dtype = LOG_SC_DTYPE
    col = {name: k for k, name in enumerate(header)}
    rows = [ln.split() for ln in lines if ln and not ln.startswith("#")]
    out = np.zeros(len(rows), dtype=dtype)
    for j, r in enumerate(rows):
        out[j] = tuple(int(r[0]) if k == 0 else float(r[col[name]]) if col.get(name, len(r)) < len(r)
                       else float("nan") for k, name in enumerate(dtype.names))
    return out


def read_trajectory(checkpoint_dir, structure_id, mmap: bool = False):
    """The frames of the walker with id ``structure_id`` of a checkpointed run, across restarts, or ``None``
    if it kept none: a dict of arrays ``steps [frames]``, ``positions`` (centroids ``[frames, n, 3]``, or beads
    ``[frames, P, n, 3]`` with ``beads_in_trajectory``), ``rgyr [frames, n]``, ``kinetic_cv_atoms [frames, n]``,
    ``centroid_momenta [frames, n, 3]`` and ``centroid_forces [frames, n, 3]``, and ``kinetic_cv_tensors
    [frames, n, 3, 3]`` if the run kept them, and ``cells [frames, 3, 3]`` for a run with a barostat.
    For PolarMACE and MACEField ``centroid_dipole [frames, 3]`` is in e Angstrom.
    With ``mmap``, read-only memory maps instead, for trajectories
    larger than memory (each map holds a file descriptor)."""
    d = Path(checkpoint_dir) / f"walker_{int(structure_id)}" / _TRAJ_DIR
    if not (d / _TRAJ_SHAPE).exists() or not (d / "steps.bin").exists() or (d / "steps.bin").stat().st_size == 0:
        return None
    shape = json.loads((d / _TRAJ_SHAPE).read_text())
    n, P = shape["atoms"], shape["beads"]
    per = {"steps": (), "positions": (n, 3) if P is None else (P, n, 3), "rgyr": (n,), "kinetic_cv_atoms": (n,),
           "centroid_momenta": (n, 3), "centroid_forces": (n, 3), "kinetic_cv_tensors": (n, 3, 3), "cells": (3, 3),
           "centroid_dipole": (3,)}
    fields = _TRAJ_FIELDS + tuple(f for f in (_TRAJ_TENSORS, _TRAJ_CELLS, _TRAJ_DIPOLE) if (d / f"{f[0]}.bin").exists())
    frames = (d / "steps.bin").stat().st_size // 8
    if mmap:
        return {name: np.memmap(d / f"{name}.bin", dtype=dtype, mode="r", shape=(frames,) + per[name])
                for name, dtype in fields}
    return {name: np.fromfile(d / f"{name}.bin", dtype=dtype, count=frames * int(np.prod(per[name], dtype=np.int64)))
            .reshape((frames,) + per[name]) for name, dtype in fields}



class _HostView:
    """The ring-polymer state as :meth:`PlumedBias.evaluate` reads it, with the cells already on the host and a CPU
    device for its outputs (the driver uploads them after the model's results are in, #855)."""

    def __init__(self, st, cells):
        import torch

        self._st = st
        self.cells = torch.from_numpy(cells)
        self.device = torch.device("cpu")

    def __getattr__(self, name):  # everything else (masses, kt, pbc, ... at setup) is the state's
        return getattr(self._st, name)
