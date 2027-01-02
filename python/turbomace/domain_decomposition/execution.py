"""Execution setup, geometry and checkpoint utilities shared by distributed simulations."""

from __future__ import annotations

import contextlib
import math
import numpy as np
import torch

from ..md import integrators as integ

GATHER_AUTO_ATOMS = 20_000_000
# Below this many atoms per rank, CPU domains (one process per socket) ran slower than one process over all cores:
# on 2 x 48-core Xeon 8568Y+ sockets, 0.94x at 5.5k atoms per rank and 1.02x at 16k (#577, bench/domain).
CPU_MIN_ATOMS_PER_RANK = 10_000
ENSEMBLE_FILE = "ensemble.json"


def _require_dist():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        raise ValueError(
            "domains= needs a torch.distributed job "
            "(e.g. turbomace.domain_decomposition.init_from_slurm())"
        )


def _device(model=None):
    """This rank's device for ``domains=``: the CPU for a CPU model (or a configuration that loads one with
    ``device="cpu"``) and when the ranks run on the CPU (``init_from_slurm("gloo", device="cpu")``, or a gloo group
    without a visible GPU: one process per domain, typically one per socket, #577); otherwise this process's GPU.
    A Gaudi model (``halo_host``, #178; also as a simulation configuration's model) keeps its tensors on the host
    and reaches its card itself."""
    from .comm import cpu_ranks

    if getattr(model, "halo_host", False) or getattr(getattr(model, "model", None), "halo_host", False):
        return torch.device("cpu")
    loaded = model if hasattr(model, "compute_torch") else getattr(model, "model", None)
    if getattr(loaded, "is_hip", False):
        from ._hip import tensor_device

        return tensor_device(loaded)
    if hasattr(model, "compute_torch"):
        asked = getattr(model, "device", None)
    else:
        asked = (getattr(model, "_options", None) or {}).get("device")
    if asked is not None and (str(asked).partition(":")[0] == "hip" or
                              (torch.version.hip and str(asked).partition(":")[0] == "cuda")):
        from ._hip import rank_device

        return rank_device(asked)
    if (asked is not None and str(asked).split(":")[0] == "cpu") or cpu_ranks():
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("domains= needs CUDA (one GPU per rank), or CPU ranks in a gloo group "
                         "(init_from_slurm('gloo', device='cpu'))")
    return torch.device("cuda", torch.cuda.current_device())


def _model(model, dev, precision="fp64", **load_options):
    if hasattr(model, "compute_torch"):
        if load_options:  # a loaded model takes no other configuration
            from ..model import as_model

            model = as_model(model, **load_options)
        if getattr(model, "is_metal", False):
            raise ValueError("domains= does not run Metal models: CUDA, or the CPU (one gloo process per domain)")
        if getattr(model, "halo_host", False):  # Gaudi (#178): host tensors, the model reaches its card itself
            pass
        elif getattr(model, "is_hip", False):
            from ._hip import tensor_device

            if tensor_device(model) != torch.device(dev):
                raise ValueError("HIP domain model and rank tensors must use the same device")
        elif torch.device(dev).type == "cpu":
            if str(getattr(model, "device", "")).split(":")[0] != "cpu":
                raise ValueError("CPU ranks need a CPU model (load(..., device='cpu'))")
        elif not getattr(model, "is_cuda", False):
            raise ValueError(
                "domains= needs the model on this rank's GPU (load(..., device='cuda:<local rank>'))"
            )
        return model
    from ..model import load

    kind = str(dev).partition(":")[0]
    if kind == "hip" or (kind == "cuda" and torch.version.hip):
        from ._hip import rank_device

        dev = f"hip:{rank_device(dev).index}"
    return load(str(model), device=str(dev), precision=precision or "fp64", **load_options)


def _grid(domains, cell, P, cutoff):
    from .grid import Grid

    if isinstance(domains, Grid):
        if domains.P != P:
            raise ValueError(f"the grid has {domains.P} domains but the job has {P} ranks")
        if domains.cutoff < cutoff - 1e-12:
            raise ValueError(
                f"the grid's halo ({domains.cutoff} A) is below the cutoff plus skin ({cutoff} A)"
            )
        # Rebalancing and cell moves belong to this execution, not its reusable
        # configuration. Only small grid metadata is copied, never atom tensors.
        from copy import deepcopy

        return deepcopy(domains)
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


def _polar_inputs(tm, at):
    """A polar or MACEField model's per-system inputs of the structure, read from ``at.info`` as ``compute`` reads
    them, or ``None`` for other models: the total charge and spin multiplicity, and for a MACEField model the external
    field. A ``DistributedAtoms`` input (``at`` ``None``) has the defaults: charge 0, spin 1, no field.

    A polar model refuses an external field: its energy depends on the positions relative to the structure's
    barycentre, which the ranks see wrapped differently. A MACEField model's field blocks act on each atom's own
    features, so every rank evaluates its atoms with the structure's field. A MACELES model gets the defaults, which
    it ignores: its latent Ewald op takes the structure's cell and all-reduces its structure factors over the ranks
    as the polar ops do."""
    if getattr(tm, "is_les", False):
        return {"total_charge": 0.0, "total_spin": 1.0}
    polar = getattr(tm, "is_polar", False)
    field = getattr(tm, "is_field", False) and not polar
    if not polar and not field:
        return None
    if at is None:
        out = {"total_charge": 0.0, "total_spin": 1.0}
        return {**out, "external_field": [0.0, 0.0, 0.0]} if field else out
    from ..polar import inputs_from_atoms

    p = inputs_from_atoms([at])
    out = {"total_charge": float(p["total_charge"][0]), "total_spin": float(p["total_spin"][0])}
    if field:
        return {**out, "external_field": [float(x) for x in p["external_field"][0]]}
    if np.any(np.asarray(p["external_field"]) != 0):
        raise NotImplementedError("domains= runs polar models without an external field: its energy depends on the "
                                  "positions relative to the barycentre, which the ranks wrap differently")
    return out


def _dispersion_charge(tm, at):
    """The structure's total charge for a D4 correction, read from ``at.info`` as ``compute(at)`` reads it, else
    ``None``."""
    dispersion = getattr(tm, "dispersion", None)
    charges = None if dispersion is None or at is None else dispersion.charges_from_atoms([at])
    return None if charges is None else float(charges[0])


def _embedding_features(tm, at):
    """Joint-embedding features (charge, spin) of the structure, one row each, read from ``at.info`` as
    ``compute(at)`` reads them and checked before the first evaluation; ``None`` when the model has no joint
    embedding or the atoms come without an ``ase.Atoms`` (a :class:`DistributedAtoms` input, or a checkpoint resumed
    without the structure), which carry no ``info``: the model then sees the defaults (charge 0, spin
    multiplicity 1)."""
    from ..embedding import driver_features, per_atom_names

    per_atom = per_atom_names(getattr(tm, "program", None))
    if per_atom:  # their rows would have to migrate with the atoms between the ranks
        raise NotImplementedError(f"domains= does not support per-atom embedding features ({sorted(per_atom)}); run "
                                  "without domains=")
    if at is None:
        return None
    return driver_features(tm, [at]) or None


def setup(
    structures,
    model,
    domains,
    skin,
    seed,
    fix_com,
    kt_of,
    structure_id,
    halo_buffer_mb,
    need_velocities,
    resume_dir=None,
    constraints=None,
):
    """Common set-up of the ``domains=`` md and relax (GPU ranks, or CPU ranks in a gloo group): (tm, dev, comm,
    DomainSystem, input ase.Atoms or None, total atoms, single input, first step). With ``resume_dir`` holding a
    checkpoint, the atoms come from it. On CPU ranks, rank 0 warns below :data:`CPU_MIN_ATOMS_PER_RANK` atoms per
    rank.
    """
    from .comm import Comm
    from .driver import DomainSystem
    from .system import DistributedAtoms
    from .._batching import _structure_list

    _require_dist()
    comm = Comm()
    from .._simulation import _SimulationConfig
    from ._hip import collective_setup

    # A rank-local load failure must be visible before any peer starts migration.
    check = torch.version.hip and comm.backend == "gloo"
    with collective_setup(comm, "simulation setup") if check else contextlib.nullcontext():
        dev = _device(model)
        if isinstance(model, _SimulationConfig):
            model = model._resolve_model(dev)
        tm = _model(model, dev)
        if not getattr(tm, "is_hip", False):
            dev = torch.device("cpu") if getattr(tm, "halo_host", False) else torch.device(tm.device)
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
            raise ValueError(
                "domains= runs one structure over many GPUs; for batches of structures use "
                "turbomace.MultiGPU"
            )
        at = structures[0]
        if not np.asarray(at.pbc, dtype=bool).all():
            raise ValueError("domains= needs a structure periodic in all three directions")
        if not (np.isfinite(at.positions).all() and np.isfinite(at.cell.array).all()):
            raise ValueError("non-finite positions or cell")
        grid = _grid(domains, np.asarray(at.cell.array, dtype=np.float64), comm.size, tm.r_max + skin)
        da = DistributedAtoms.from_replicated(at, grid, comm.rank, dev)
        if need_velocities:  # the single-GPU stream: velocities of the whole structure, then this rank's rows
            from ..constraints import anchors
            from .constraints import domain_constraints

            bound, _ = domain_constraints(constraints, at, "md")
            fix_com = fix_com and not anchors(bound)
            masses = np.asarray(at.get_masses(), dtype=np.float64)
            if at.has("momenta"):
                vel = np.array(at.get_velocities(), dtype=np.float64)
                if fix_com and len(at):
                    vel -= (masses[:, None] * vel).sum(0) / masses.sum()
            else:
                vel = integ.maxwell_boltzmann(
                    masses, kt_of(), np.random.default_rng([int(seed), int(structure_id)]), fix_com
                )
            if not np.isfinite(vel).all():
                raise ValueError("non-finite velocities")
            da.velocities = torch.as_tensor(vel, dtype=torch.float64, device=dev)[da.ids]
    n = torch.tensor([float(len(da))], dtype=torch.float64, device=dev)
    comm.allreduce(n)
    n_total = int(n.item())
    if dev.type == "cpu" and comm.size > 1 and n_total < CPU_MIN_ATOMS_PER_RANK * comm.size and comm.rank == 0:
        import warnings

        from .._warn import TurboMACEWarning

        warnings.warn(f"domains= on {comm.size} CPU ranks with {n_total} atoms ({n_total // comm.size} per rank): "
                      f"below about {CPU_MIN_ATOMS_PER_RANK} atoms per rank, one process over all cores (without "
                      "domains=) is usually faster", TurboMACEWarning, stacklevel=3)
    if need_velocities and da.velocities is None:  # distributed input without velocities: counter-based draw
        from .system import _hash_normal

        kt = kt_of()
        da.velocities = _hash_normal(da.ids, 2 * int(seed) + 1) * torch.sqrt(kt / da.masses)[:, None]
        if fix_com:
            _remove_com(da, comm)
    dom = DomainSystem(tm, da, comm, skin=skin, halo_buffer_mb=halo_buffer_mb,
                       features=_embedding_features(tm, at), polar=_polar_inputs(tm, at),
                       charge=_dispersion_charge(tm, at))
    return tm, dev, comm, dom, at, n_total, single, step0


class SkinRule:
    """When the domains' neighbour lists and ghosts must be rebuilt: the rule of
    :func:`turbomace.neighbors.skin_bound` (``2 u + eps (r_max + skin) >= skin``, ``u`` the largest displacement
    from the affinely deformed positions of the last build, ``eps`` the strain since then), the largest over the
    ranks. With a fixed cell it is ``u >= skin / 2``.

    ``dt`` (MD, ASE time units): the same reduction also carries the largest ``|v| dt`` over the ranks, and above
    :data:`turbomace.md.driver._RUNAWAY_STEP` :meth:`due` raises :class:`RunawayStep` on every rank."""

    def __init__(self, dom, r_list, dt=None):
        self.dom, self.r_list = dom, float(r_list)
        self.dt = None if dt is None else float(dt)
        self.take()

    def take(self):
        at, g = self.dom.atoms, self.dom.grid
        self.frac = at.positions @ torch.as_tensor(g.cinv, dtype=torch.float64, device=at.device)
        self.cell = g.cell.copy()
        self.cinv = g.cinv.copy()

    def due(self):
        at, g = self.dom.atoms, self.dom.grid
        cell = torch.as_tensor(g.cell, dtype=torch.float64, device=at.device)
        u = (
            torch.linalg.vector_norm(at.positions - self.frac @ cell, dim=-1).max().reshape(1)
            if len(at)
            else torch.zeros(1, dtype=torch.float64, device=at.device)
        )
        if self.dt is not None:  # the step's largest displacement |v| dt, in the same reduction
            s = (
                torch.linalg.vector_norm(at.velocities, dim=-1).max().reshape(1) * self.dt
                if len(at)
                else torch.zeros(1, dtype=torch.float64, device=at.device)
            )
            u = torch.cat([u, s])
        self.dom.comm.allreduce(u, "max")
        vals = u.tolist()  # the step's one host sync
        eps = float(np.linalg.norm(self.cinv @ (g.cell - self.cell)))
        bound = 2 * vals[0] + eps * self.r_list
        if not math.isfinite(bound):
            raise FloatingPointError("non-finite positions or cell")
        if self.dt is not None:
            from ..md.driver import _RUNAWAY_STEP

            if not vals[1] <= _RUNAWAY_STEP:
                raise RunawayStep(vals[1])
        return bound >= self.dom.skin


class RunawayStep(FloatingPointError):
    """An atom moved more than :data:`turbomace.md.driver._RUNAWAY_STEP` in one step (``|v| dt``, the largest over
    the ranks, so every rank raises it at the same step); the message is the batched driver's reason."""

    def __init__(self, step_length):
        from ..md.driver import _fast_reason

        self.step_length = float(step_length)
        super().__init__(_fast_reason(self.step_length, 1.0))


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
