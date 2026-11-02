"""Molecular dynamics of one structure over the ranks of a ``torch.distributed`` job (#44).

``turbomace.md.md(structure, model, ..., domains="auto")`` lands here: the structure is split over a grid of
domains (:mod:`turbomace.dd`, one GPU per rank) and integrated with the same steps as the single-GPU path
(velocity Verlet, BAOAB Langevin, Bussi stochastic velocity rescaling; :mod:`turbomace.md.integrators`),
with the per-system sums (kinetic energy, centre-of-mass momentum, the Bussi chi-square variate) reduced over
the ranks. Initial velocities follow the single-GPU stream of the structure (``default_rng([seed, id])``) and the
thermostat noise is counter-based (``noise="hash"``), so a run does not depend on the number of GPUs and agrees
with the single-GPU ``md(..., noise="hash")`` to rounding. Results come back as an :class:`MDResult`, gathered on
every rank when they fit.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import integrators as integ

GATHER_AUTO_ATOMS = 20_000_000


def _require_dist():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise ValueError("domains= needs a torch.distributed job (e.g. turbomace.domain.init_from_slurm())")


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
    from ..dd import Grid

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
        raise ValueError("domains must be 'auto', (px, py, pz) or a turbomace.dd.Grid")
    return Grid(cell, P, cutoff, dims=dims)


def setup(structures, model, domains, skin, seed, fix_com, kt_of, structure_id, halo_buffer_mb, need_velocities):
    """Common set-up of the multi-GPU md and relax: (tm, dev, comm, DomainSystem, input ase.Atoms or None,
    total atoms, single input)."""
    from ..dd import Comm, DistributedAtoms, DomainSystem
    from ..relax.driver import _structure_list

    _require_dist()
    dev = _device()
    comm = Comm()
    tm = _model(model, dev)
    dev = torch.device(tm.device)
    at = None
    if isinstance(structures, DistributedAtoms):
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
        from ..dd.system import _hash_normal

        kt = kt_of()
        da.velocities = _hash_normal(da.ids, 2 * int(seed) + 1) * torch.sqrt(kt / da.masses)[:, None]
        if fix_com:
            _remove_com(da, comm)
    dom = DomainSystem(tm, da, comm, skin=skin, halo_buffer_mb=halo_buffer_mb)
    return tm, dev, comm, dom, at, n_total, single


def _remove_com(da, comm):
    p = torch.cat([(da.masses[:, None] * da.velocities).sum(0), da.masses.sum().reshape(1)])
    comm.allreduce(p)
    da.velocities.sub_(p[:3] / p[3])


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


def md_domains(structures, model, ensemble="nvt_langevin", temperature=300.0, timestep=1.0, steps=1000,
               friction=0.01, tau=100.0, seed=0, fix_com=True, skin=0.5, log_interval=10, trajectory_interval=0,
               callback=None, return_stats=False, structure_ids=None, noise="hash", domains="auto", gather="auto",
               halo_buffer_mb=256.0, max_atoms=None, max_systems=None):
    """:func:`turbomace.md.md` with ``domains``; see there."""
    from ase import units

    from ..dd.driver import _migrate
    from .driver import ENSEMBLES, LOG_DTYPE, MDFrame, MDResult, MDStats

    if ensemble not in ENSEMBLES:
        raise ValueError(f"unknown ensemble {ensemble!r}; choose one of {', '.join(ENSEMBLES)}")
    if noise != "hash" and ensemble != "nve":
        raise ValueError("domains= draws counter-based thermostat noise (noise='hash'); a per-batch torch "
                         "generator cannot be split over ranks")
    for name, value in (("timestep", timestep), ("friction", friction), ("tau", tau)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite")
    if not math.isfinite(steps) or int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not math.isfinite(skin) or skin <= 0:
        raise ValueError("domains= needs a positive skin (the domains' halo is cutoff + skin)")
    if not math.isfinite(log_interval) or int(log_interval) != log_interval or log_interval < 1:
        raise ValueError("log_interval must be a positive integer")
    if (not math.isfinite(trajectory_interval) or int(trajectory_interval) != trajectory_interval
            or trajectory_interval < 0):
        raise ValueError("trajectory_interval must be a nonnegative integer")
    if max_atoms is not None or max_systems is not None:
        raise ValueError("max_atoms / max_systems are batch limits; domains= runs one structure")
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
    tm, dev, comm, dom, at_in, n_total, single = setup(structures, model, domains, float(skin), seed, fix_com,
                                                       lambda: kt, sid, halo_buffer_mb, True)
    gathering = want_gather(gather, n_total)
    if trajectory_interval and not gathering:
        raise ValueError("trajectory frames are gathered on every rank; with gather=False use "
                         "turbomace.dd.md(trajectory=...) for one trajectory file per rank")
    at = dom.atoms
    f64 = torch.float64
    dt, half = float(timestep) * units.fs, 0.5 * float(timestep) * units.fs
    c1, c_b = math.exp(-friction * timestep), math.exp(-timestep / tau)
    dof = max(3 * n_total - 3, 0) if fix_com else 3 * n_total
    vol = abs(float(np.linalg.det(dom.grid.cell)))
    keys_of = lambda: integ.atom_keys(sid, at.ids)  # noqa: E731  (atoms move between ranks: recompute)
    stats = MDStats(batches=1, max_atoms=n_total, batch_atoms=[n_total])
    log, frames, frame_steps = [], [], []

    def gsum(x):
        t = x.reshape(-1).to(f64).clone()
        comm.allreduce(t)
        return t

    def kinetic():
        return float(gsum((0.5 * at.masses * (at.velocities ** 2).sum(1)).sum())[0])

    def evaluate(stress):
        out = dom.compute(forces=True, stress=stress)
        f = out["forces"]
        bad = torch.tensor([0.0 if math.isfinite(out["energy"]) else 1.0], dtype=f64, device=dev)
        bad = bad + (~torch.isfinite(f)).any().to(f64).reshape(1)
        comm.allreduce(bad)
        return out, bool(bad.item() > 0)

    def record(step, out):
        k = kinetic()
        temp = 2 * k / (dof * units.kB) if dof > 0 else 0.0
        if "stress" in out:
            tr = float(torch.diagonal(out["stress"]).sum()) * vol
            pressure = (2 * k - tr) / (3 * vol) / units.GPa
        else:
            pressure = float("nan")
        log.append((step, out["energy"], k, temp, pressure))
        if callback is not None:
            callback(MDFrame(step, [sid], np.array([out["energy"]]), np.array([k]), np.array([temp]),
                             np.array([pressure])))

    dom.build()
    ref = at.positions.clone()
    stats.rebuilds += 1
    out, failed = evaluate(True)
    step = 0
    if not failed:
        record(0, out)  # frames: every trajectory_interval steps from the first (as the single-GPU path)
    while step < steps and not failed:
        inv_m = (1.0 / at.masses)[:, None]
        at.velocities.add_(out["forces"] * inv_m, alpha=half)
        if ensemble == "nvt_langevin":
            at.positions.add_(at.velocities, alpha=half)
            sigma = torch.sqrt((1 - c1 * c1) * kt * inv_m)
            integ.langevin_o_hash(at.velocities, c1, sigma, keys_of(), step + 1, seed)
            if fix_com:
                _remove_com(at, comm)
            at.positions.add_(at.velocities, alpha=half)
        else:
            at.positions.add_(at.velocities, alpha=dt)
        moved = ((at.positions - ref) ** 2).sum(1).max().sqrt().reshape(1) if len(at) else \
            torch.zeros(1, dtype=f64, device=dev)
        comm.allreduce(moved, "max")
        if not math.isfinite(float(moved.item())):
            failed = True
            break
        if float(moved.item()) > 0.5 * dom.skin:
            _migrate(dom)
            dom.build()
            ref = at.positions.clone()
            stats.rebuilds += 1
        else:
            dom.update_ghosts()
        nxt = step + 1
        log_now = nxt % log_interval == 0 or nxt == steps
        out, failed = evaluate(log_now)
        if failed:
            break
        at.velocities.add_(out["forces"] * (1.0 / at.masses)[:, None], alpha=half)
        if ensemble == "nvt_bussi":
            n_t = torch.full((len(at),), n_total, dtype=torch.int64, device=dev)
            dof_t = torch.full((len(at),), dof, dtype=torch.int64, device=dev)
            chi_atom, r1 = integ.bussi_hash_terms(keys_of(), at.ids.to(torch.int64), n_t, dof_t, nxt, seed,
                                                  torch.tensor([sid], dtype=torch.int64, device=dev))
            chi = gsum(chi_atom.sum())
            k = torch.tensor([kinetic()], dtype=f64, device=dev)
            alpha = integ.bussi_alpha(k, torch.tensor([float(dof)], dtype=f64, device=dev),
                                      torch.tensor([kt], dtype=f64, device=dev), c_b, chi, r1)
            at.velocities.mul_(alpha[0])
        step = nxt
        stats.steps += 1
        stats.atom_steps += n_total
        if log_now:
            record(step, out)
        if trajectory_interval and step % trajectory_interval == 0:
            frames.append(gather_rows(at, n_total, comm, unwrapped(at)).cpu().numpy())
            frame_steps.append(step)
    stats.wall = time.perf_counter() - t_start
    result = _result(at_in, dom, n_total, comm, out, failed, step, log, frames, frame_steps, gathering, vol,
                     LOG_DTYPE, MDResult, velocities=True)
    out_r = result if single else [result]
    return (out_r, stats) if return_stats else out_r


def _result(at_in, dom, n_total, comm, out, failed, step, log, frames, frame_steps, gathering, vol, log_dtype,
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
