"""Molecular dynamics of one structure over the ranks of a ``torch.distributed`` job (#44).

``turbomace.md.md(structure, model, ..., domains="auto")`` lands here (:func:`md_domains`): the structure is split
over a grid of domains (:mod:`turbomace.domain_decomposition`, one GPU per rank) and integrated with the same step as
the single-GPU path (:class:`turbomace.md.stepper.MDStepper` with the ensemble's thermostat and barostat) on a
:class:`_DomainState`, whose per-system sums (kinetic energy, centre-of-mass momentum, the Bussi chi-square variate,
the kinetic tensor) are reduced over the ranks and whose cell moves with the domains. Initial velocities follow the
single-GPU stream of the structure (``default_rng([seed, id])``) and the thermostat noise is counter-based
(``noise="hash"``), so a run does not depend on the number of GPUs and agrees with the single-GPU
``md(..., noise="hash")`` to rounding. Results come back as an :class:`MDResult`, gathered on every rank when they fit.

:func:`run_md` is the lower-level loop (#39) on a :class:`~turbomace.domain_decomposition.DomainSystem` the caller
built: ``NVE()`` or ``NVT(Langevin())``, steps numbered from an explicit ``first_step``, per-rank trajectories with
velocities or in fp64. Both loops share :func:`_refresh` (migration, rebuild, rebalance) and :func:`checkpoint`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from ..md import integrators as integ
from ..md.stepper import MDState, MDStepper
from .driver import _migrate, checkpoint

GATHER_AUTO_ATOMS = 20_000_000
ENSEMBLE_FILE = "ensemble.json"  # the ensemble and its per-system state, in each checkpoint step directory


def _require_dist():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise ValueError("domains= needs a torch.distributed job "
                         "(e.g. turbomace.domain_decomposition.init_from_slurm())")


def _device():
    if not torch.cuda.is_available():
        raise ValueError("domains= needs CUDA (one GPU per rank)")
    return torch.device("cuda", torch.cuda.current_device())


def _model(model, dev, precision="fp64"):
    if hasattr(model, "compute_torch"):
        if not getattr(model, "is_cuda", False):
            raise ValueError("domains= needs the model on this rank's GPU (load(..., device='cuda:<local rank>'))")
        return model
    from ..model import load

    return load(str(model), device=str(dev), precision=precision)


def _grid(domains, cell, P, cutoff):
    from .grid import Grid

    if isinstance(domains, Grid):
        if domains.P != P:
            raise ValueError(f"the grid has {domains.P} domains but the job has {P} ranks")
        if domains.cutoff < cutoff - 1e-12:
            raise ValueError(f"the grid's halo ({domains.cutoff} A) is below the cutoff plus skin ({cutoff} A)")
        return domains
    if domains is True or domains == "auto":
        return Grid(cell, P, cutoff)
    dims = tuple(int(x) for x in domains)
    if len(dims) != 3:
        raise ValueError("domains must be 'auto', (px, py, pz) or a turbomace.domain_decomposition.Grid")
    return Grid(cell, P, cutoff, dims=dims)


def _resume(directory, comm, tm, skin, dev):
    """(DistributedAtoms, step) of the latest complete checkpoint in ``directory``, on a grid for this job (the
    saved cell, and the saved domains and cut planes when the number of ranks is the same), or None."""
    import json
    import os

    from .driver import restart
    from .grid import Grid

    latest = os.path.join(directory, "latest")
    if not os.path.exists(latest):
        return None
    with open(latest) as f:
        sub = os.path.join(directory, f.read().strip())
    with open(os.path.join(sub, "meta.json")) as f:
        meta = json.load(f)
    cell, dims = np.asarray(meta["cell"], dtype=np.float64), tuple(int(x) for x in meta["dims"])
    if int(np.prod(dims)) == comm.size:
        grid = Grid(cell, comm.size, tm.r_max + skin, dims=dims, cuts=meta.get("cuts"))
    else:
        grid = Grid(cell, comm.size, tm.r_max + skin)
    return restart(directory, grid, comm.rank, dev)


def setup(structures, model, domains, skin, seed, fix_com, kt_of, structure_id, halo_buffer_mb, need_velocities,
          resume_dir=None):
    """Common set-up of the multi-GPU md and relax: (tm, dev, comm, DomainSystem, input ase.Atoms or None,
    total atoms, single input, first step). With ``resume_dir`` holding a checkpoint, the atoms come from it."""
    from .comm import Comm
    from .driver import DomainSystem
    from .system import DistributedAtoms
    from .._batching import _structure_list

    _require_dist()
    dev = _device()
    comm = Comm()
    tm = _model(model, dev)
    dev = torch.device(tm.device)
    at = None
    step0 = 0
    resumed = _resume(resume_dir, comm, tm, skin, dev) if resume_dir is not None else None
    if resumed is not None:
        da, step0 = resumed
        if not isinstance(structures, DistributedAtoms):
            structures, single = _structure_list(structures)
            at = structures[0] if len(structures) == 1 else None
        else:
            single = True
    elif isinstance(structures, DistributedAtoms):
        da, single = structures, True
        grid = da.grid
        if grid.cutoff < tm.r_max + skin - 1e-12:
            raise ValueError("the atoms' grid halo is below the model cutoff plus skin")
    else:
        structures, single = _structure_list(structures)
        if len(structures) != 1:
            raise ValueError("domains= runs one structure over many GPUs; for batches of structures use "
                             "turbomace.MultiGPU")
        at = structures[0]
        if not np.asarray(at.pbc, dtype=bool).all():
            raise ValueError("domains= needs a structure periodic in all three directions")
        if not (np.isfinite(at.positions).all() and np.isfinite(at.cell.array).all()):
            raise ValueError("non-finite positions or cell")
        grid = _grid(domains, np.asarray(at.cell.array, dtype=np.float64), comm.size, tm.r_max + skin)
        da = DistributedAtoms.from_replicated(at, grid, comm.rank, dev)
        if need_velocities:  # the single-GPU stream: velocities of the whole structure, then this rank's rows
            masses = np.asarray(at.get_masses(), dtype=np.float64)
            if at.has("momenta"):
                vel = np.array(at.get_velocities(), dtype=np.float64)
                if fix_com and len(at):
                    vel -= (masses[:, None] * vel).sum(0) / masses.sum()
            else:
                vel = integ.maxwell_boltzmann(masses, kt_of(), np.random.default_rng([int(seed), int(structure_id)]),
                                              fix_com)
            if not np.isfinite(vel).all():
                raise ValueError("non-finite velocities")
            da.velocities = torch.as_tensor(vel, dtype=torch.float64, device=dev)[da.ids]
    n = torch.tensor([float(len(da))], dtype=torch.float64, device=dev)
    comm.allreduce(n)
    n_total = int(n.item())
    if need_velocities and da.velocities is None:  # distributed input without velocities: counter-based draw
        from .system import _hash_normal

        kt = kt_of()
        da.velocities = _hash_normal(da.ids, 2 * int(seed) + 1) * torch.sqrt(kt / da.masses)[:, None]
        if fix_com:
            _remove_com(da, comm)
    dom = DomainSystem(tm, da, comm, skin=skin, halo_buffer_mb=halo_buffer_mb)
    return tm, dev, comm, dom, at, n_total, single, step0


class SkinRule:
    """When the domains' neighbour lists and ghosts must be rebuilt: the rule of
    :func:`turbomace.neighbors.skin_bound` (``2 u + eps (r_max + skin) >= skin``, ``u`` the largest displacement
    from the affinely deformed positions of the last build, ``eps`` the strain since then), the largest over the
    ranks. With a fixed cell it is ``u >= skin / 2``."""

    def __init__(self, dom, r_list):
        self.dom, self.r_list = dom, float(r_list)
        self.take()

    def take(self):
        at, g = self.dom.atoms, self.dom.grid
        self.frac = at.positions @ torch.as_tensor(g.cinv, dtype=torch.float64, device=at.device)
        self.cell = g.cell.copy()
        self.cinv = g.cinv.copy()

    def due(self):
        at, g = self.dom.atoms, self.dom.grid
        cell = torch.as_tensor(g.cell, dtype=torch.float64, device=at.device)
        u = torch.linalg.vector_norm(at.positions - self.frac @ cell, dim=-1).max().reshape(1) if len(at) else \
            torch.zeros(1, dtype=torch.float64, device=at.device)
        self.dom.comm.allreduce(u, "max")
        eps = float(np.linalg.norm(self.cinv @ (g.cell - self.cell)))
        bound = 2 * float(u.item()) + eps * self.r_list
        if not math.isfinite(bound):
            raise FloatingPointError("non-finite positions or cell")
        return bound >= self.dom.skin


def _remove_com(da, comm):
    p = torch.cat([(da.masses[:, None] * da.velocities).sum(0), da.masses.sum().reshape(1)])
    comm.allreduce(p)
    da.velocities.sub_(p[:3] / p[3])


def _refresh(dom, st, rule, balance):
    """Before a force call: when ``rule`` is due, send the atoms that left to their new owners (with the
    components' per-atom state), rebuild, and above the ``balance`` threshold move the cut planes; otherwise send
    the ghosts' new positions. Returns ``(rebuilt, rebalanced)``. Raises ``FloatingPointError`` for non-finite
    positions or cell (from the rule)."""
    if not rule.due():
        dom.update_ghosts()
        return False, False
    extra = st.atom_state()
    moved = _migrate(dom, extra)
    dom.build()
    rebalanced = balance is not None and dom.imbalance()["time"] > float(balance)
    if rebalanced:
        if extra:
            moved.update(dom.rebalance("time", extra=moved)[1])
        else:
            dom.rebalance("time")
    st.set_atom_state(moved)
    dom.reset_timing()
    rule.take()
    return True, rebalanced


def gather_rows(da, n_total, comm, values):
    """Rows of per-atom ``values`` (this rank's atoms) placed by atom id into a full array on every rank."""
    out = torch.zeros((n_total,) + tuple(values.shape[1:]), dtype=values.dtype, device=values.device)
    out[da.ids] = values
    comm.allreduce(out)
    return out


def unwrapped(da):
    cell = torch.as_tensor(da.grid.cell, dtype=torch.float64, device=da.device)
    return da.positions + da.image.to(torch.float64) @ cell


def want_gather(gather, n_total):
    if gather == "auto":
        return n_total <= GATHER_AUTO_ATOMS
    if not isinstance(gather, bool):
        raise ValueError("gather must be True, False or 'auto'")
    return gather


class CellRejected(ValueError):
    """The barostat moved the cell beyond what the domains allow (a slab thinner than the halo)."""


class _DomainState(MDState):
    """The :class:`turbomace.md.stepper.MDState` of one structure spread over the ranks: this rank's atoms (read from
    the domains, which replace them at migrations), sums reduced over the ranks, the cell moved with the domains."""

    S = 1

    def __init__(self, dom, comps, n_total, dof, kt, sid, seed, fix_com, dt, timestep, cell_ref):
        f64 = torch.float64
        self.dom, self.comm = dom, dom.comm
        dev = dom.atoms.device
        self.n_total, self.ndof = int(n_total), int(dof)
        self.kt = torch.tensor([kt], dtype=f64, device=dev)
        self.dof = torch.tensor([float(dof)], dtype=f64, device=dev)
        self.sys_keys = torch.tensor([sid], dtype=torch.int64, device=dev)
        self.sid, self.seed, self.fix_com, self.dt, self.timestep = int(sid), int(seed), fix_com, dt, timestep
        self.hash_noise, self.gen, self.chi_mask = True, None, None
        self.cell_ref = cell_ref[None]
        self.volume = torch.tensor([abs(float(np.linalg.det(dom.grid.cell)))], dtype=f64, device=dev)
        self.forces, self.W, self.nstep = None, None, 0
        self.total_mass = self.sum(self.mass)
        self.comps = comps
        self.comp_state = [c.init_state(self) for c in comps]

    # per-atom views of this rank's atoms (new tensors after a migration: clear_cache())
    pos = property(lambda self: self.dom.atoms.positions)
    vel = property(lambda self: self.dom.atoms.velocities)
    mass = property(lambda self: self.dom.atoms.masses)
    inv_mass = property(lambda self: self.cached("inv_mass", lambda: 1.0 / self.mass))
    system = property(lambda self: self.cached("system", lambda: torch.zeros(len(self.dom.atoms), dtype=torch.int64,
                                                                             device=self.mass.device)))
    keys = property(lambda self: self.cached("keys", lambda: integ.atom_keys(self.sid, self.dom.atoms.ids)))
    flat = property(lambda self: self.cached("flat", lambda: self.dom.atoms.ids.to(torch.int64)))
    n_per_atom = property(lambda self: self.cached("n_per_atom", lambda: torch.full_like(self.flat, self.n_total)))
    dof_per_atom = property(lambda self: self.cached("dof_per_atom", lambda: torch.full_like(self.flat, self.ndof)))

    @property
    def cell(self):
        return torch.as_tensor(self.dom.grid.cell, dtype=torch.float64, device=self.mass.device)[None]

    def sum(self, values):
        out = super().sum(values)
        self.comm.allreduce(out)
        return out

    def centre_of_mass(self):
        # the domains keep positions wrapped with image counters: unwrapped = wrapped + image @ cell
        a = self.dom.atoms
        return self.sum(self.mass[:, None] * unwrapped(a)) / self.total_mass[:, None]

    def set_cell(self, cell, volume):
        try:
            self.dom.set_cell(cell[0].cpu().numpy())
        except ValueError as exc:
            raise CellRejected(str(exc)) from exc
        self.volume = volume

    def atom_state(self):
        """The components' per-atom state, including the in-step scratch (it moves with the atoms)."""
        return {(k, name): st[name] for k, (c, st) in enumerate(zip(self.comps, self.comp_state))
                for name, tag in c.state_tags.items() if tag in ("atom", "step")}

    def set_atom_state(self, moved):
        for (k, name), v in moved.items():
            self.comp_state[k][name] = v
        self.clear_cache()


def read_checkpoint_ensemble(directory):
    """The ``ensemble.json`` of the latest checkpoint in ``directory`` (a dict) or ``None``."""
    import json
    import os

    latest = os.path.join(directory, "latest")
    if not os.path.exists(latest):
        return None
    with open(latest) as f:
        path = os.path.join(directory, f.read().strip(), ENSEMBLE_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def md_domains(structures, model, ensemble, temperature=300.0, timestep=1.0, steps=1000, seed=0, fix_com=True,
               skin=0.5, log_interval=10, trajectory_interval=0, callback=None, return_stats=False,
               structure_ids=None, noise="hash", domains="auto", gather="auto", halo_buffer_mb=256.0, max_atoms=None,
               max_systems=None, checkpoint_dir=None, checkpoint_interval=0, trajectory_dir=None, balance=None):
    """:func:`turbomace.md.md` with ``domains``; see there."""
    import warnings

    from ase import units

    from .._warn import TurboMACEWarning
    from ..md.driver import LOG_DTYPE, MDFrame, MDResult, MDStats
    from ..md.ensembles import NVE, as_ensemble

    ensemble = as_ensemble(ensemble)
    if noise != "hash" and not isinstance(ensemble, NVE):
        raise ValueError("domains= draws counter-based thermostat noise (noise='hash'); a per-batch torch "
                         "generator cannot be split over ranks")
    if not (math.isfinite(timestep) and timestep > 0):
        raise ValueError("timestep must be positive and finite")
    if not math.isfinite(steps) or int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not math.isfinite(skin) or skin <= 0:
        raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
    if not math.isfinite(log_interval) or int(log_interval) != log_interval or log_interval < 1:
        raise ValueError("log_interval must be a positive integer")
    for name, value in (("trajectory_interval", trajectory_interval), ("checkpoint_interval", checkpoint_interval)):
        if not math.isfinite(value) or int(value) != value or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if max_atoms is not None or max_systems is not None:
        raise ValueError("max_atoms / max_systems are batch limits; domains= runs one structure")
    if balance is not None and not (math.isfinite(balance) and balance >= 1):
        raise ValueError("balance must be a threshold >= 1 (max / mean of the ranks' compute time)")
    if checkpoint_dir is not None and any(tag == "atom" for c in ensemble.components for tag in c.state_tags.values()):
        raise ValueError("checkpoints do not store per-atom thermostat or barostat state yet")
    if np.ndim(temperature) != 0:
        if np.size(temperature) != 1:
            raise ValueError("domains= runs one structure: give one temperature")
        temperature = float(np.asarray(temperature).reshape(-1)[0])
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    sid = 0 if structure_ids is None else int(list(structure_ids)[0])
    kt = float(units.kB * temperature)
    t_start = time.perf_counter()
    tm, dev, comm, dom, at_in, n_total, single, step0 = setup(structures, model, domains, float(skin), seed, fix_com,
                                                              lambda: kt, sid, halo_buffer_mb, True,
                                                              resume_dir=checkpoint_dir)
    if at_in is not None:
        ensemble.check_structure(0, at_in.pbc)
    gathering = want_gather(gather, n_total)
    if trajectory_interval and not gathering and trajectory_dir is None:
        raise ValueError("trajectory frames are gathered on every rank; with gather=False pass trajectory_dir "
                         "(one trajectory file per rank)")
    at = dom.atoms
    f64 = torch.float64
    dof = max(3 * n_total - 3, 0) if fix_com else 3 * n_total
    stepper = MDStepper(ensemble)
    stats = MDStats(batches=1, max_atoms=n_total, batch_atoms=[n_total])
    log, frames, frame_steps = [], [], []
    writer = None
    if trajectory_dir is not None and trajectory_interval:
        from .traj import TrajectoryWriter

        writer = TrajectoryWriter(trajectory_dir, comm.rank, "fp32", False, first_step=int(step0))

    def volume():
        return abs(float(np.linalg.det(dom.grid.cell)))

    def gsum(x):
        t = x.reshape(-1).to(f64).clone()
        comm.allreduce(t)
        return t

    def kinetic():
        return float(gsum((0.5 * at.masses * (at.velocities ** 2).sum(1)).sum())[0])

    def evaluate(stress):
        out = dom.compute(forces=True, stress=stress)
        if "stress" in out:  # dE/dstrain at this volume (the barostat may move the cell before it is logged)
            out["w"] = out["stress"] * volume()
            out["tr_w"] = float(torch.diagonal(out["w"]).sum())
        f = out["forces"]
        bad = torch.tensor([0.0 if math.isfinite(out["energy"]) else 1.0], dtype=f64, device=dev)
        bad = bad + (~torch.isfinite(f)).any().to(f64).reshape(1)
        comm.allreduce(bad)
        st.forces, st.W = f, (out["w"][None] if "w" in out else None)
        return out, bool(bad.item() > 0)

    def record(step, out):
        k = kinetic()
        temp = 2 * k / (dof * units.kB) if dof > 0 else 0.0
        vol = volume()
        if "stress" in out:
            pres = (2 * k - out["tr_w"]) / (3 * vol) / units.GPa
        else:
            pres = float("nan")
        ext = stepper.extended_energy(st)
        conserved = out["energy"] + k + (0.0 if ext is None else float(ext[0]))
        log.append((step, out["energy"], k, temp, pres, vol, conserved))
        if callback is not None:
            callback(MDFrame(step, [sid], np.array([out["energy"]]), np.array([k]), np.array([temp]),
                             np.array([pres]), np.array([vol]), np.array([conserved])))

    def save(step):
        sys_state = [{name: st.comp_state[k][name].cpu().tolist() for name, tag in c.state_tags.items()
                      if tag == "sys"} for k, c in enumerate(ensemble.components)]
        checkpoint(dom, checkpoint_dir, step,
                   files={ENSEMBLE_FILE: {"ensemble": ensemble.to_dict(), "state": sys_state}})

    cell_ref = torch.as_tensor(at_in.cell.array if at_in is not None else dom.grid.cell, dtype=f64, device=dev)
    dom.build()
    if balance is not None:
        dom.rebalance("edges")
        dom.reset_timing()
    st = _DomainState(dom, ensemble.components, n_total, dof, kt, sid, seed, fix_com, float(timestep) * units.fs,
                      float(timestep), cell_ref)
    if step0 and checkpoint_dir is not None:  # resumed: the saved ensemble and its per-system state
        saved = read_checkpoint_ensemble(checkpoint_dir)
        if saved is not None:
            if saved["ensemble"] != ensemble.to_dict():
                warnings.warn(f"resuming {checkpoint_dir} (saved with {saved['ensemble']}) with {ensemble!r}",
                              TurboMACEWarning, stacklevel=3)
            else:
                for k, rows in enumerate(saved["state"]):
                    for name, v in rows.items():
                        st.comp_state[k][name] = torch.as_tensor(v, dtype=st.comp_state[k][name].dtype, device=dev)
    rule = SkinRule(dom, tm.r_max + dom.skin)
    stats.rebuilds += 1
    out, failed = evaluate(True)
    step = int(step0)
    if not failed and step == 0:
        record(0, out)  # frames: every trajectory_interval steps from the first (as the single-GPU path)
        if writer is not None:
            writer.write(0, at)
    while step < steps and not failed:
        st.nstep = step + 1
        try:
            stepper.before_forces(st)  # an MTK, Melchionna or Langevin piston barostat moves the cell here
        except CellRejected:  # a component moved the cell beyond what the domains allow
            failed = True
            break
        try:
            rebuilt, _ = _refresh(dom, st, rule, balance)
        except FloatingPointError:
            failed = True
            break
        stats.rebuilds += int(rebuilt)
        nxt = step + 1
        log_now = nxt % log_interval == 0 or nxt == steps
        out, failed = evaluate(log_now or stepper.needs_virial)
        if failed:
            break
        try:
            stepper.after_forces(st)
        except CellRejected:  # the barostat moved the cell beyond what the domains allow
            failed = True
            break
        step = nxt
        stats.steps += 1
        stats.atom_steps += n_total
        if log_now:
            record(step, out)
        if trajectory_interval and step % trajectory_interval == 0:
            if writer is not None:
                writer.write(step, at)
            else:
                frames.append(gather_rows(at, n_total, comm, unwrapped(at)).cpu().numpy())
                frame_steps.append(step)
        if checkpoint_dir is not None and checkpoint_interval and step % checkpoint_interval == 0:
            save(step)
    if checkpoint_dir is not None and not failed and step > step0 and \
            not (checkpoint_interval and step % checkpoint_interval == 0):
        save(step)
    if writer is not None:
        writer.close()
    stats.wall = time.perf_counter() - t_start
    result = _result(at_in, dom, n_total, comm, out, failed, step, log, frames, frame_steps, gathering,
                     LOG_DTYPE, MDResult, velocities=True)
    out_r = result if single else [result]
    return (out_r, stats) if return_stats else out_r


def _result(at_in, dom, n_total, comm, out, failed, step, log, frames, frame_steps, gathering, log_dtype,
            result_cls, velocities):
    """The MDResult of a domains run (gathered on every rank when ``gathering``)."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    at = dom.atoms
    atoms = None
    energy = float("nan") if failed else float(out["energy"])
    if gathering:
        if failed and at_in is not None:
            atoms = at_in.copy()
        else:
            pos = gather_rows(at, n_total, comm, unwrapped(at)).cpu().numpy()
            if at_in is not None:
                atoms = at_in.copy()
                atoms.set_cell(dom.grid.cell)  # NpT: the final cell
                atoms.positions = pos
            else:
                num = gather_rows(at, n_total, comm, at.numbers.to(torch.float64)).cpu().numpy().astype(int)
                atoms = Atoms(numbers=num, positions=pos, cell=dom.grid.cell, pbc=True)
            if not failed:
                if velocities:
                    atoms.set_velocities(gather_rows(at, n_total, comm, at.velocities).cpu().numpy())
                props = {"energy": energy, "forces": gather_rows(at, n_total, comm, out["forces"]).cpu().numpy()}
                if "stress" in out:
                    s = out["stress"].cpu().numpy()
                    props["stress"] = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
                atoms.calc = SinglePointCalculator(atoms, **props)
    log_arr = np.array([tuple(r) for r in log], dtype=log_dtype)
    traj = np.stack(frames) if frames else None
    return result_cls(atoms, energy, bool(failed), int(step), log_arr, traj,
                      np.asarray(frame_steps, dtype=np.int64) if frames else None, dom)


def _blowup(step: int, what: str, checkpoint_dir):
    where = f"; the last checkpoint in {checkpoint_dir} is intact (restart from it)" if checkpoint_dir else ""
    raise FloatingPointError(f"non-finite {what} at MD step {step} (the simulation blew up: check the timestep, "
                             f"masses and structure){where}")


def run_md(dom, steps: int, timestep: float = 1.0, ensemble=None, temperature: float = 300.0, seed: int = 0,
           log_interval: int = 10, callback=None, first_step: int = 0,
           checkpoint_dir=None, checkpoint_interval: int = 0, trajectory=None, trajectory_interval: int = 0,
           trajectory_velocities: bool = False, trajectory_precision: str = "fp32", balance=None):
    """Molecular dynamics of a :class:`~turbomace.domain_decomposition.DomainSystem` (#39; all ranks call it
    together).

    ``ensemble``: ``turbomace.md.NVE()`` (velocity Verlet, the default) or ``turbomace.md.NVT(Langevin(friction))``
    (BAOAB, ``friction`` in 1/fs); :func:`turbomace.md.md` with ``domains=`` runs every ensemble and returns an
    ``MDResult``. Units are ASE's (velocities in Angstrom per ASE time unit, ``timestep`` in fs). Atoms without
    velocities get Maxwell-Boltzmann ones at ``temperature`` (centre-of-mass motion removed). Velocities and Langevin
    noise are drawn from each atom's id, the step and ``seed``, so a trajectory does not depend on the number of
    ranks. Neighbour lists are rebuilt (with atom migration) when an atom has moved half the skin. Returns the
    log rows ``(step, potential energy, kinetic energy, temperature)`` (the same on every rank; the temperature
    counts ``3 N`` degrees of freedom).

    Restarts: steps are numbered from ``first_step + 1`` (the noise depends on the step number, so a run
    continued from a checkpoint at step ``k`` with ``first_step=k`` draws the same noise as an unbroken run).
    With ``checkpoint_dir`` and ``checkpoint_interval``, :func:`checkpoint` runs every ``checkpoint_interval``
    steps and after the last; :func:`~turbomace.domain_decomposition.restart` reads the latest.

    A non-finite energy or displacement stops the run on every rank with ``FloatingPointError`` before
    anything is written for that step (checkpoints and trajectory frames stay at the last good step).

    Trajectory: with ``trajectory`` (a directory) and ``trajectory_interval``, every rank appends its atoms'
    ids and unwrapped positions (and velocities with ``trajectory_velocities``) to its own file every
    ``trajectory_interval`` steps and at step 0 of a fresh run (:mod:`turbomace.domain_decomposition.traj`; a
    restart cuts frames after ``first_step`` first).

    Load balance (#43): with ``balance`` (a threshold such as ``1.1``), at each neighbour-list rebuild the
    measured compute-time imbalance since the previous rebuild (max / mean over the ranks) is checked, and above
    the threshold the cut planes move (:meth:`DomainSystem.rebalance`). ``dom.stats`` then holds
    ``rebalances`` and the last ``time_imbalance``."""
    import os

    from ase import units

    from ..md.ensembles import NVE, NVT, as_ensemble
    from ..md.thermostats import Langevin
    from .system import _hash_normal

    ensemble = NVE() if ensemble is None else as_ensemble(ensemble)
    langevin = isinstance(ensemble, NVT) and type(ensemble.thermostat) is Langevin
    if not (langevin or isinstance(ensemble, NVE)):
        raise ValueError("run_md runs NVE() or NVT(Langevin(...)); turbomace.md.md(..., domains=...) runs every "
                         "ensemble")
    if dom.skin <= 0:
        raise ValueError("run_md needs a DomainSystem with a skin > 0 (the grid halo is cutoff + skin)")
    at, comm = dom.atoms, dom.comm
    kt = units.kB * float(temperature)
    if at.velocities is None:
        at.velocities = _hash_normal(at.ids, 2 * int(seed) + 1) * torch.sqrt(kt / at.masses)[:, None]
        _remove_com(at, comm)
    trace = (lambda *a: print(f"[dd rank {comm.rank}]", *a, flush=True)) if os.environ.get("TM_DD_TRACE") else \
        (lambda *a: None)
    first, last = int(first_step), int(first_step) + int(steps)
    writer = None
    if trajectory is not None and trajectory_interval:
        from .traj import TrajectoryWriter

        writer = TrajectoryWriter(trajectory, comm.rank, trajectory_precision, trajectory_velocities,
                                  first_step=first)
        if first == 0:
            writer.write(0, at)
    trace("build")
    dom.build()
    trace("first compute")
    out = dom.compute(forces=True, stress=False)
    count = torch.tensor([len(at)], dtype=torch.int64, device=at.device)
    comm.allreduce(count)
    n_total = int(count.item())
    # this API's policy: only generated initial velocities lose their centre-of-mass motion, and the logged
    # temperature counts 3 N degrees of freedom
    st = _DomainState(dom, ensemble.components, n_total, 3 * n_total, kt, 0, seed, False, float(timestep) * units.fs,
                      float(timestep), torch.as_tensor(dom.grid.cell, dtype=torch.float64, device=at.device))
    st.forces = out["forces"]
    stepper = MDStepper(ensemble)
    rule = SkinRule(dom, dom.grid.cutoff)
    log, rebuilds, rebalances = [], 0, 0
    dom.reset_timing()
    for step in range(first + 1, last + 1):
        st.nstep = step
        stepper.before_forces(st)
        try:
            rebuilt, rebalanced = _refresh(dom, st, rule, balance)
        except FloatingPointError:
            _blowup(step, "positions", checkpoint_dir)
        rebuilds += int(rebuilt)
        rebalances += int(rebalanced)
        trace("compute", step)
        out = dom.compute(forces=True, stress=False)
        if not math.isfinite(out["energy"]):  # summed over all ranks, so every rank stops here together
            _blowup(step, "energy", checkpoint_dir)
        st.forces = out["forces"]
        stepper.after_forces(st)
        if writer is not None and step % trajectory_interval == 0:
            writer.write(step, at)
        if checkpoint_dir is not None and checkpoint_interval and (step % checkpoint_interval == 0 or step == last):
            checkpoint(dom, checkpoint_dir, step)
        if log_interval and step % log_interval == 0:
            ke = float(st.kinetic()[0])
            temp = 2 * ke / (3 * n_total * units.kB)
            log.append((step, out["energy"], ke, temp))
            if callback is not None:
                callback(step, out["energy"], ke, temp)
    if writer is not None:
        writer.close()
    dom.stats["rebuilds"] = rebuilds
    dom.stats["rebalances"] = rebalances
    return log
