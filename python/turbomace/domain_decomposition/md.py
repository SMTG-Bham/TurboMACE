"""Molecular dynamics of one structure over the ranks of a ``torch.distributed`` job.

``MD(model, domains="auto").run(structure)`` uses :class:`_DomainMDRun`: the structure is split
over a grid of domains (:mod:`turbomace.domain_decomposition`, one GPU per rank) and integrated with the same step as
the single-GPU path (:class:`turbomace.md.stepper.MDStepper` with the ensemble's thermostat and barostat) on a
:class:`_DomainState`, whose per-system sums (kinetic energy, centre-of-mass momentum, the Bussi chi-square variate,
the kinetic tensor) are reduced over the ranks and whose cell moves with the domains. Initial velocities follow the
single-GPU stream of the structure (``default_rng([seed, id])``) and the thermostat noise is counter-based
(``noise="hash"``), so a run does not depend on the number of GPUs and agrees with the single-GPU
``md(..., noise="hash")`` to rounding. Results come back as an :class:`MDResult`, gathered on every rank when they fit.

:func:`run_md` is the lower-level loop on a :class:`~turbomace.domain_decomposition.DomainSystem` the caller
built: ``NVE()`` or ``NVT(Langevin())``, steps numbered from an explicit ``first_step``, per-rank trajectories with
velocities or in fp64. Both loops share :func:`_refresh` (migration, rebuild, rebalance) and :func:`checkpoint`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ..md import integrators as integ
from ..md.stepper import MDState, MDStepper
from .driver import _migrate, checkpoint

from .execution import (ENSEMBLE_FILE, RunawayStep, SkinRule, _remove_com, gather_rows, read_checkpoint_ensemble, setup,
                        unwrapped, want_gather)
from .._evaluation import DistributedEvaluator
from .._stress import voigt6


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
    rebalanced = balance is not None and (dom.imbalance()["time"] > float(balance)
                                          or (dom.grid.staggered and dom._reject_staggered))
    if rebalanced:
        if extra:
            moved.update(dom.rebalance("time", extra=moved)[1])
        else:
            dom.rebalance("time")
    st.set_atom_state(moved)
    dom.reset_timing()
    rule.take()
    return True, rebalanced


class CellRejected(ValueError):
    """The barostat moved the cell beyond what the domains allow (a slab thinner than the halo; a cell that is not
    finite, singular or collapsed)."""


def _cell_rejected(step, exc):
    """The warning of a run that ends because the cell left what the domains allow."""
    import warnings

    warnings.warn(f"MD: the cell at step {step + 1} cannot be run over the domains ({exc}); the structure finishes "
                  "as failed")


class _DomainState(MDState):
    """The :class:`turbomace.md.stepper.MDState` of one structure spread over the ranks: this rank's atoms (read from
    the domains, which replace them at migrations), sums reduced over the ranks, the cell moved with the domains."""

    S = 1
    whole = False

    def __init__(self, dom, comps, n_total, dof, kt, sid, seed, fix_com, dt, timestep, cell_ref, kt_schedule=None):
        f64 = torch.float64
        self.kt_schedule = kt_schedule  # before the components' init_state, which may check the ramp's end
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


@dataclass(eq=False, repr=False)
class _DomainMDRun:
    """State of one execution; never retained by its configuration object."""

    structures: object
    model: object
    ensemble: object
    temperature: object = 300.0
    timestep: float = 1.0
    steps: int = 1000
    seed: int = 0
    fix_com: bool = True
    skin: float = 0.5
    log_interval: int = 10
    trajectory_interval: int = 0
    callback: object = None
    return_stats: bool = False
    structure_ids: object = None
    noise: str = "hash"
    domains: object = "auto"
    gather: object = "auto"
    halo_buffer_mb: float = 256.0
    max_atoms: int | None = None
    max_systems: int | None = None
    checkpoint_dir: object = None
    checkpoint_interval: int = 0
    trajectory_dir: object = None
    balance: object = None
    constraints: object = None
    log_stress: bool = False

    def run(self):
        """:class:`turbomace.md.MD` with ``domains``; see there."""
        import warnings

        from ase import units

        self.units = units

        from .._warn import TurboMACEWarning
        from ..md.driver import LOG_DTYPE, LOG_STRESS_DTYPE, MDFrame, MDResult, MDStats
        from .. import constraints as cons_mod
        from .constraints import DomainConstraints, constraint_structure, domain_constraints

        self.MDFrame = MDFrame
        from ..md.ensembles import NVE, as_ensemble

        self.ensemble = as_ensemble(self.ensemble)
        if self.noise != "hash" and not isinstance(self.ensemble, NVE):
            raise ValueError(
                "domains= draws counter-based thermostat noise (noise='hash'); a per-batch torch "
                "generator cannot be split over ranks"
            )
        # timestep, steps, log_interval and trajectory_interval were checked by MD (the only caller)
        if not math.isfinite(self.skin) or self.skin <= 0:
            raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
        if (
            not math.isfinite(self.checkpoint_interval)
            or int(self.checkpoint_interval) != self.checkpoint_interval
            or self.checkpoint_interval < 0
        ):
            raise ValueError("checkpoint_interval must be a nonnegative integer")
        if self.max_atoms is not None or self.max_systems is not None:
            raise ValueError("max_atoms / max_systems are batch limits; domains= runs one structure")
        if self.balance is not None and not (math.isfinite(self.balance) and self.balance >= 1):
            raise ValueError("balance must be a threshold >= 1 (max / mean of the ranks' compute time)")
        from ..md.schedule import checkpoint_record, is_schedule, resolve, warn_unfollowed

        temp = self.temperature
        if not is_schedule(temp) and np.ndim(temp) != 0:
            vals = list(temp) if isinstance(temp, (list, tuple)) else list(np.asarray(temp).reshape(-1))
            if len(vals) != 1:
                raise ValueError("domains= runs one structure: give one temperature")
            temp = vals[0]
        # a float or a Ramp: the run starts at the schedule's start; the domains' state follows it by step
        (t0, t1, hold, length), = resolve(temp, 1, int(self.steps))[0]
        warn_unfollowed(t1 != t0, self.ensemble)
        self.schedule = checkpoint_record((t0, t1, hold, length))  # saved with checkpoints, checked on resume
        self.temperature = float(t0)
        self.kt_schedule_args = None if t1 == t0 else (float(self.units.kB * t1), hold, length)
        self.sid = 0 if self.structure_ids is None else int(list(self.structure_ids)[0])
        self.kt = float(self.units.kB * self.temperature)
        t_start = time.perf_counter()
        tm, self.dev, self.comm, self.dom, at_in, n_total, single, step0 = setup(
            self.structures,
            self.model,
            self.domains,
            float(self.skin),
            self.seed,
            self.fix_com,
            lambda: self.kt,
            self.sid,
            self.halo_buffer_mb,
            True,
            resume_dir=self.checkpoint_dir,
            constraints=self.constraints,
        )
        # resumed: the saved ensemble.json, after checking that the run keeps the saved temperature schedule
        saved = None
        if step0 and self.checkpoint_dir is not None:
            saved = _resumed_ensemble(self.checkpoint_dir, self.schedule)
        if at_in is not None:
            self.ensemble.check_structure(0, at_in.pbc)
        cat = constraint_structure(self.constraints, at_in, self.dom.atoms, n_total, self.comm)
        bound, constrained = domain_constraints(self.constraints, cat, "md")
        gathering = want_gather(self.gather, n_total)
        if self.trajectory_interval and not gathering and self.trajectory_dir is None:
            raise ValueError(
                "trajectory frames are gathered on every rank; with gather=False pass trajectory_dir "
                "(one trajectory file per rank)"
            )
        self.at = self.dom.atoms
        self.f64 = torch.float64
        from ..md.driver import check_npt_constraints, degrees_of_freedom

        if constrained:
            check_npt_constraints(self.ensemble, [bound], domains=True)
            masses = np.asarray(cat.get_masses(), dtype=np.float64)
            self.dof, self.fix_com = degrees_of_freedom(n_total, bound, masses, self.fix_com)
        else:
            self.dof = degrees_of_freedom(n_total, [], None, self.fix_com)[0]
        self.stepper = MDStepper(self.ensemble)
        stats = MDStats(batches=1, max_atoms=n_total, batch_atoms=[n_total])
        self.log, frames, frame_steps = [], [], []
        writer = None
        if self.trajectory_dir is not None and self.trajectory_interval:
            from .traj import TrajectoryWriter

            writer = TrajectoryWriter(
                self.trajectory_dir, self.comm.rank, "fp32", False, first_step=int(step0)
            )

        self.evaluator = DistributedEvaluator(self.dom)

        cell_ref = torch.as_tensor(
            at_in.cell.array if at_in is not None else self.dom.grid.cell, dtype=self.f64, device=self.dev
        )
        self.dom.build()
        if self.balance is not None:
            self.dom.rebalance("edges")
            self.dom.reset_timing()
        kt_schedule = None
        if self.kt_schedule_args is not None:  # a moving target temperature
            from ..md.schedule import KtSchedule

            kt1, hold, length = self.kt_schedule_args
            kt_schedule = KtSchedule([self.kt], [kt1], [hold], [length], self.dev)
        self.st = _DomainState(
            self.dom,
            self.ensemble.components,
            n_total,
            self.dof,
            self.kt,
            self.sid,
            self.seed,
            self.fix_com,
            float(self.timestep) * self.units.fs,
            float(self.timestep),
            cell_ref,
            kt_schedule=kt_schedule,
        )
        if constrained:
            self.st.constraints = DomainConstraints(bound, self.at, n_total, self.comm, unit_weights=False, wrapped=True)
            self.st.constraints.adjust_positions(self.st, self.st.pos.clone(), self.st.pos)
            self.st.constraints.project(self.st, self.st.vel, self.st.pos)
        if step0 and self.checkpoint_dir is not None:  # resumed: the saved ensemble and its per-system state
            if saved is not None:
                if saved["ensemble"] != self.ensemble.to_dict():
                    warnings.warn(
                        f"resuming {self.checkpoint_dir} (saved with {saved['ensemble']}) with {self.ensemble!r}",
                        TurboMACEWarning,
                        stacklevel=3,
                    )
                else:
                    for k, rows in enumerate(saved["state"]):
                        for name, v in rows.items():
                            self.st.comp_state[k][name] = torch.as_tensor(
                                v, dtype=self.st.comp_state[k][name].dtype, device=self.dev
                            )
                    # per-atom state: saved with each rank's atoms, it followed them through the first
                    # build's migration, so its rows are this rank's atoms in their current order
                    for (k, name), v in self._saved_atom_state().items():
                        ref = self.st.comp_state[k][name]
                        if v.shape != ref.shape:
                            raise ValueError(f"checkpoint {self.checkpoint_dir}: per-atom state {name!r} has shape "
                                             f"{tuple(v.shape)}, expected {tuple(ref.shape)}")
                        self.st.comp_state[k][name] = v.to(dtype=ref.dtype, device=self.dev)
                    self.st.clear_cache()
        self.at.extra = {}  # nothing else rides along with the atoms
        rule = SkinRule(self.dom, tm.r_max + self.dom.skin, dt=self.st.dt)
        stats.rebuilds += 1
        out, failed = self.evaluate(True)
        step = int(step0)
        if not failed and step == 0:
            self.record(
                0, out
            )  # frames: every trajectory_interval steps from the first (as the single-GPU path)
            if writer is not None:
                writer.write(0, self.at)
        while step < self.steps and not failed:
            self.st.nstep = step + 1
            try:
                self.stepper.before_forces(
                    self.st
                )  # an MTK, Melchionna or Langevin piston barostat moves the cell here
            except CellRejected as exc:  # a component moved the cell beyond what the domains allow
                _cell_rejected(step, exc)
                failed = True
                break
            try:
                rebuilt, _ = _refresh(self.dom, self.st, rule, self.balance)
            except RunawayStep as exc:  # every rank at this step (the reduced maximum)
                warnings.warn(f"MD: the structure blew up at step {step + 1} ({exc}) and finishes as failed")
                failed = True
                break
            except FloatingPointError:
                failed = True
                break
            stats.rebuilds += int(rebuilt)
            nxt = step + 1
            log_now = nxt % self.log_interval == 0 or nxt == self.steps
            out, failed = self.evaluate(log_now or self.stepper.needs_virial)
            if failed:
                break
            try:
                self.stepper.after_forces(self.st)
            except CellRejected as exc:  # the barostat moved the cell beyond what the domains allow
                _cell_rejected(step, exc)
                failed = True
                break
            step = nxt
            stats.steps += 1
            stats.atom_steps += n_total
            if log_now:
                self.record(step, out)
            if self.trajectory_interval and step % self.trajectory_interval == 0:
                if writer is not None:
                    writer.write(step, self.at)
                else:
                    frames.append(gather_rows(self.at, n_total, self.comm, unwrapped(self.at)).cpu().numpy())
                    frame_steps.append(step)
            if (
                self.checkpoint_dir is not None
                and self.checkpoint_interval
                and step % self.checkpoint_interval == 0
            ):
                self.save(step)
        if (
            self.checkpoint_dir is not None
            and not failed
            and step > step0
            and not (self.checkpoint_interval and step % self.checkpoint_interval == 0)
        ):
            self.save(step)
        if writer is not None:
            writer.close()
        if not failed and step > step0 and getattr(self.ensemble.barostat, "refresh_final", False):
            # Match the single-device readout after the barostat changed the
            # geometry. The new cell may also require migrating atoms.
            try:
                rebuilt, _ = _refresh(self.dom, self.st, rule, self.balance)
            except RunawayStep as exc:
                warnings.warn(f"MD: the final geometry at step {step} failed the displacement check ({exc})")
                failed = True
            except FloatingPointError:
                failed = True
            else:
                stats.rebuilds += int(rebuilt)
                out, failed = self.evaluate(True)
        if self.st.constraints is not None:
            self.st.constraints.check()
        stats.wall = time.perf_counter() - t_start
        from ..md.qtb import AdaptiveQTB

        log_dtype = LOG_STRESS_DTYPE if self.log_stress else LOG_DTYPE
        if isinstance(self.ensemble.thermostat, AdaptiveQTB):
            log_dtype = np.dtype(log_dtype.descr + [("qtb_fdt", np.float64)])
        result = _result(
            at_in,
            self.dom,
            n_total,
            self.comm,
            out,
            failed,
            step,
            self.log,
            frames,
            frame_steps,
            gathering,
            log_dtype,
            MDResult,
            velocities=True,
        )
        if constrained and result.atoms is not None:
            cons_mod.annotate_symmetry([result], [cat], [bound])
        out_r = result if single else [result]
        return (out_r, stats) if self.return_stats else out_r

    def volume(self):
        return abs(float(np.linalg.det(self.dom.grid.cell)))

    def gsum(self, x):
        t = x.reshape(-1).to(self.f64).clone()
        self.comm.allreduce(t)
        return t

    def kinetic(self):
        return float(self.gsum((0.5 * self.at.masses * (self.at.velocities**2).sum(1)).sum())[0])

    def evaluate(self, stress):
        out = self.evaluator.evaluate(virial=stress)
        if "stress" in out:  # dE/dstrain at the evaluated volume
            out["w"] = out["dE_dstrain"][0]
            out["tr_w"] = float(torch.diagonal(out["w"]).sum())
        f = out["forces"]
        bad = torch.tensor([0.0 if math.isfinite(out["energy"]) else 1.0], dtype=self.f64, device=self.dev)
        bad = bad + (~torch.isfinite(f)).any().to(self.f64).reshape(1)
        self.comm.allreduce(bad)
        self.st.forces, self.st.W = f, (out["w"][None] if "w" in out else None)
        if self.st.constraints is not None:
            self.st.energy = torch.zeros(1, dtype=self.f64, device=self.dev)
            self.stepper.constrain_forces(self.st)
            out["energy"] = out["energy"] + float(self.st.energy.item())
            if self.st.W is not None:
                out["w"] = self.st.W[0]
                out["stress"] = out["w"] / out["volume"]
                out["tr_w"] = float(torch.diagonal(out["w"]).sum())
        # the potential energy of the structure (with restraint energies), as the single-device state holds it;
        # ContourExploration reads it
        self.st.energy = torch.tensor([float(out["energy"])], dtype=self.f64, device=self.dev)
        return out, bool(bad.item() > 0)

    def record(self, step, out):
        k = self.kinetic()
        temp = integ.temperature(k, self.dof, self.units.kB)
        vol = self.volume()
        if "stress" in out:
            pres = integ.pressure(k, out["tr_w"], vol) / self.units.GPa
        else:
            pres = float("nan")
        ext = self.stepper.extended_energy(self.st)
        conserved = out["energy"] + k + (0.0 if ext is None else float(ext[0]))
        target = float(self.st.kt[0]) / self.units.kB  # the thermostat target of this step
        row = (step, out["energy"], k, temp, pres, vol, conserved, target)
        if self.log_stress:
            if "w" in out:
                stress = (integ.stress(out["w"], self.st.kinetic_tensor()[0], vol) / self.units.GPa).cpu().numpy()
            else:
                stress = np.full((3, 3), np.nan)
            row += (stress,)
        from ..md.qtb import AdaptiveQTB

        if isinstance(self.ensemble.thermostat, AdaptiveQTB):
            row += (float(self.ensemble.thermostat.deviation(self.st)[0]),)
        self.log.append(row)
        if self.callback is not None:
            self.callback(
                self.MDFrame(
                    step,
                    [self.sid],
                    np.array([out["energy"]]),
                    np.array([k]),
                    np.array([temp]),
                    np.array([pres]),
                    np.array([vol]),
                    np.array([conserved]),
                    np.array([target]),
                )
            )

    def save(self, step):
        sys_state = [
            {
                name: self.st.comp_state[k][name].cpu().tolist()
                for name, tag in c.state_tags.items()
                if tag == "sys"
            }
            for k, c in enumerate(self.ensemble.components)
        ]
        # per-atom state (e.g. ContourExploration's directions) is written with each rank's atoms
        self.at.extra = {f"{k}.{name}": self.st.comp_state[k][name]
                         for k, c in enumerate(self.ensemble.components)
                         for name, tag in c.state_tags.items() if tag == "atom"}
        try:
            checkpoint(
                self.dom,
                self.checkpoint_dir,
                step,
                files={ENSEMBLE_FILE: _ensemble_file(self.ensemble, sys_state, self.schedule)},
            )
        finally:
            self.at.extra = {}

    def _saved_atom_state(self):
        """``{(component, name): tensor}`` of the per-atom state read with the atoms from the checkpoint."""
        out = {}
        for key, v in self.at.extra.items():
            k, _, name = key.partition(".")
            if k.isdigit() and name:
                out[(int(k), name)] = v
        return out


def _ensemble_file(ensemble, sys_state, schedule):
    """The ``ensemble.json`` of a checkpoint: the ensemble, its per-system state and the run's temperature schedule
    (:func:`turbomace.md.schedule.checkpoint_record`)."""
    return {"ensemble": ensemble.to_dict(), "state": sys_state, "temperature": schedule}


def _resumed_ensemble(directory, schedule):
    """The ``ensemble.json`` of the latest checkpoint in ``directory`` (or ``None``). Raises ``ValueError`` when the
    resuming run's temperature ``schedule`` differs from the saved one and either moves
    (:func:`turbomace.md.schedule.check_resumed`); checkpoints without one are not checked."""
    from ..md.schedule import check_resumed

    saved = read_checkpoint_ensemble(directory)
    if saved is not None:
        check_resumed(saved.get("temperature"), schedule, directory)
    return saved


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
                    props["stress"] = voigt6(s)
                atoms.calc = SinglePointCalculator(atoms, **props)
    log_arr = np.array([tuple(r) for r in log], dtype=log_dtype)
    traj = np.stack(frames) if frames else None
    return result_cls(atoms, energy, bool(failed), int(step), log_arr, traj,
                      np.asarray(frame_steps, dtype=np.int64) if frames else None, dom)


def _blowup(step: int, what: str, checkpoint_dir, reason=None):
    where = f"; the last checkpoint in {checkpoint_dir} is intact (restart from it)" if checkpoint_dir else ""
    if reason is not None:  # finite values, atoms too fast: the batched driver's reason
        raise FloatingPointError(f"MD step {step}: the simulation blew up ({reason}){where}")
    raise FloatingPointError(f"non-finite {what} at MD step {step} (the simulation blew up: check the timestep, "
                             f"masses and structure){where}")


def run_md(dom, steps: int, timestep: float = 1.0, ensemble=None, temperature: float = 300.0, seed: int = 0,
           log_interval: int = 10, callback=None, first_step: int = 0,
           checkpoint_dir=None, checkpoint_interval: int = 0, trajectory=None, trajectory_interval: int = 0,
           trajectory_velocities: bool = False, trajectory_precision: str = "fp32", balance=None):
    """Molecular dynamics of a :class:`~turbomace.domain_decomposition.DomainSystem` (all ranks call it
    together).

    ``ensemble``: ``turbomace.md.NVE()`` (velocity Verlet, the default) or ``turbomace.md.NVT(Langevin(friction))``
    (BAOAB, ``friction`` in 1/fs); :class:`turbomace.md.MD` with ``domains=`` supports additional thermostats
    and barostats and returns an ``MDResult``. ``MonteCarloBarostat`` is not supported over domains.
    Units are ASE's (velocities in Angstrom per ASE time unit, ``timestep`` in fs). Atoms without
    velocities get Maxwell-Boltzmann ones at ``temperature`` (centre-of-mass motion removed). Velocities and Langevin
    noise are drawn from each atom's id, the step and ``seed``, independently of rank count. Changing the
    domain layout can still change floating-point rounding in the trajectory. Neighbour lists are rebuilt
    (with atom migration) when an atom has moved half the skin. Returns the
    log rows ``(step, potential energy, kinetic energy, temperature)`` (the same on every rank; the temperature
    counts ``3 N`` degrees of freedom).

    Restarts: steps are numbered from ``first_step + 1`` (the noise depends on the step number, so a run
    continued from a checkpoint at step ``k`` with ``first_step=k`` draws the same noise as an unbroken run).
    With ``checkpoint_dir`` and ``checkpoint_interval``, :func:`checkpoint` runs every ``checkpoint_interval``
    steps and after the last; :func:`~turbomace.domain_decomposition.restart` reads the latest.

    A non-finite energy or displacement, or an atom moving more than 10 Angstrom in one step (``|v| dt``, the
    limit of :class:`turbomace.md.MD`), stops the run on every rank with ``FloatingPointError`` before
    anything is written for that step (checkpoints and trajectory frames stay at the last good step).

    Trajectory: with ``trajectory`` (a directory) and ``trajectory_interval``, every rank appends its atoms'
    ids and unwrapped positions (and velocities with ``trajectory_velocities``) to its own file every
    ``trajectory_interval`` steps and at step 0 of a fresh run (:mod:`turbomace.domain_decomposition.traj`; a
    restart cuts frames after ``first_step`` first).

    Load balance: with ``balance`` (a threshold such as ``1.1``), at each neighbour-list rebuild the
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
        raise ValueError("run_md runs NVE() or NVT(Langevin(...)); turbomace.md.MD(..., domains=...) runs every "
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
    rule = SkinRule(dom, dom.grid.cutoff, dt=st.dt)
    log, rebuilds, rebalances = [], 0, 0
    dom.reset_timing()
    for step in range(first + 1, last + 1):
        st.nstep = step
        stepper.before_forces(st)
        try:
            rebuilt, rebalanced = _refresh(dom, st, rule, balance)
        except RunawayStep as exc:  # every rank at this step (the reduced maximum)
            _blowup(step, "positions", checkpoint_dir, reason=str(exc))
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
