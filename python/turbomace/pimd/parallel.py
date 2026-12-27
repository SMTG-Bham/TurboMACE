"""Split independent walkers or a shared ring-polymer force calculation over CUDA devices."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import wraps
from inspect import signature
from pathlib import Path

import numpy as np

from .._batching import _structure_list
from ..multi_gpu import MultiGPU, split_by_work
from .bias import DistanceRestraint
from .checkpoint import driver_record
from .plumed import PlumedBias
from .state import resolve_masses
from .exchange import ReplicaExchange


def _device(device):
    import torch

    return torch.cuda.device(device) if torch.device(device).type == "cuda" else nullcontext()


def _split(options):
    value = options.get("split_beads", False)
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("split_beads must be a boolean")
    return value


def dispatch_pimd(fn):
    """Accept a MultiGPU anywhere a PIMD driver passes its model to pimd."""
    params = signature(fn)

    @wraps(fn)
    def call(structures, model, *args, **kwargs):
        if isinstance(model, MultiGPU):
            if _split(kwargs):
                first = model.models[0]
                with _device(first.device if getattr(first, "is_cuda", False) and not model.is_hip else "cpu"):
                    return fn(structures, model, *args, **kwargs)
            opts = params.bind(structures, model, *args, **kwargs).arguments
            opts.pop("model")
            return model.pimd(**opts)
        return fn(structures, model, *args, **kwargs)
    return call


def run(pool, structures, beads, options):
    """Run the ordinary sampler on each model with disjoint walker IDs, bias contexts and checkpoints."""
    from ..md.exchange import ReplicaExchange as MDExchange
    from .driver import _ase_constraints, _per_structure_masses, _temperatures, pimd
    from .umbrella import _PlumedWindowBias

    if pool.is_hip:
        raise NotImplementedError("PIMD on HIP requires AMD qualification")
    if _split(options):
        return pimd(structures, pool, beads, **options)
    items, single = _structure_list(structures)
    n = len(items)
    if n == 0:
        raise ValueError("pimd needs at least one structure")
    ids = np.arange(n) if options.get("structure_ids") is None else np.asarray(options["structure_ids"], dtype=np.int64)
    if ids.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError("structure_ids must be distinct, one per walker")
    exchange = options.get("exchange")
    exchange_layout = units = None
    if exchange is not None:
        if not isinstance(exchange, ReplicaExchange):
            raise TypeError("exchange must be a turbomace.pimd.ReplicaExchange")
        exchange_layout = MDExchange(exchange.interval, exchange.groups or None)
        units = exchange_layout._units(n)
        _, com = _ase_constraints(items)
        if com is not None and not all(com):
            raise ValueError("replica exchange needs FixCom on every structure or on none")
    work = [beads * len(a) for a in items]
    root = options.get("checkpoint_dir")
    if root is not None:
        layout = split_by_work(work, len(pool.models), units)
        active = {str(m.device): ids[group].tolist() for m, group in zip(pool.models, layout) if group}
        # Older single-device pool runs used the same flat checkpoint layout as pimd(model).
        legacy_flat = (Path(root) / "latest").exists()
        if legacy_flat and len(active) > 1:
            raise ValueError("this checkpoint has a single-device layout; resume it on one device")
        if exchange_layout is not None and len(active) > 1:
            active["exchange"] = {"interval": exchange.interval,
                                  "groups": [ids[list(g)].tolist() for g in exchange_layout._groups_of(n)]}
        root = driver_record(root, "MultiGPU.pimd", active)
    if len(pool.models) == 1 or n == 1:
        if root is not None and not legacy_flat:
            options = dict(options, checkpoint_dir=root / str(pool.models[0].device).replace(":", "_"))
        result = pimd(items[0] if single else items, pool.models[0], beads, **options)
        if options.get("return_stats"):
            result, stats = result
            return result, {str(pool.models[0].device): stats}
        return result
    bias = options.get("bias")
    temps = _temperatures(options.get("temperature", 300.), n)
    masses = _per_structure_masses(options.get("masses"), items, single)
    per_walker = dict(temperature=temps, masses=[resolve_masses(a, m) for a, m in zip(items, masses)])
    if options.get("sampling_masses") is not None:
        given = _per_structure_masses(options["sampling_masses"], items, single, "sampling_masses")
        per_walker["sampling_masses"] = [resolve_masses(a, s, base=m, name="sampling_masses")
                                         for a, m, s in zip(items, per_walker["masses"], given)]
    per_walker["structure_ids"] = ids
    for name in ("freeze_centroid", "initial_beads"):
        if options.get(name) is not None:
            if len(options[name]) != n:
                raise ValueError(f"{name} needs one array per walker")
            per_walker[name] = options[name]
    if type(bias) in (PlumedBias, _PlumedWindowBias):
        if exchange is not None and type(bias) is PlumedBias:
            raise ValueError("replica exchange needs generated PLUMED proton-transfer restraints")
        if len(bias.inputs) != n:
            raise ValueError("PlumedBias needs one input per walker")
        bias._validate(temperatures=temps)  # detect files shared across devices before creating any contexts
    elif type(bias) is DistanceRestraint:
        centres = np.broadcast_to(bias.at, (n,))
        stiffness = np.broadcast_to(bias.kappa, (n,)) if np.ndim(bias.kappa) else None
    elif bias is not None:
        raise ValueError("MultiGPU.pimd supports DistanceRestraint or PlumedBias, one context per walker")
    constraint = options.get("constrain_centroid")
    if constraint is not None:
        cv, at = constraint
        targets = np.broadcast_to(at, (n,))

    def on_device(model, subset, idx):
        kw = dict(options)
        kw.update({name: [values[i] for i in idx] for name, values in per_walker.items()})
        if root is not None:
            kw["checkpoint_dir"] = root if legacy_flat else root / str(model.device).replace(":", "_")
        if exchange_layout is not None:
            selected = exchange_layout._subset(idx, n)
            kw["exchange"] = ReplicaExchange(exchange.interval, [] if selected is None else selected.groups)
            kw["exchange"]._group_ids = [i for i, group in enumerate(exchange_layout._groups_of(n)) if group[0] in idx]
        if type(bias) is DistanceRestraint:
            kappa = bias.kappa if stiffness is None else stiffness[idx]
            kw["bias"] = DistanceRestraint(bias.i, bias.j, centres[idx], kappa, bias.pbc)
        elif type(bias) is _PlumedWindowBias:
            kw["bias"] = bias.subset(idx)
        elif type(bias) is PlumedBias:
            kw["bias"] = PlumedBias([bias.inputs[i] for i in idx], logs=[bias.logs[i] for i in idx],
                                    kernel=bias.kernel_path, policy=bias.policy, continuation=bias.continuation,
                                    charges=None if bias.charges is None else [bias.charges[i] for i in idx],
                                    backend=bias.backend)
        if constraint is not None:
            kw["constrain_centroid"] = (deepcopy(cv), targets[idx])
        callback = options.get("callback")
        if callback is not None:
            def report(frame):
                callback(replace(frame, indices=[idx[j] for j in frame.indices]))
            kw["callback"] = report
        return pimd(subset, model, beads, **kw)

    groups, parts = pool._run(on_device, items, work, units=units)
    results, stats = [None] * n, {}
    for device, part in parts.items():
        if options.get("return_stats"):
            part, stats[str(pool.models[device].device)] = part
        for i, result in zip(groups[device], part):
            results[i] = result
    return (results, stats) if options.get("return_stats") else results


def _bead_models(pool, count, *, checkpoint_dir=None):
    """Check all active force models before creating bias contexts or touching a checkpoint."""
    from .config import dispersion_identity, model_identity

    if not isinstance(pool, MultiGPU):
        raise TypeError("split_beads=True needs a MultiGPU pool")
    if pool.is_hip:
        raise NotImplementedError("PIMD on HIP requires AMD qualification")
    if checkpoint_dir is not None and (Path(checkpoint_dir) / "driver.json").exists():
        raise ValueError("split_beads uses a flat checkpoint, not a walker pool directory")
    models = tuple(pool.models[:count])

    def identity(model):
        data = model_identity(model)
        data.pop("device", None)
        return data, dispersion_identity(model), getattr(model, "head", None)

    root = identity(models[0])
    if any(identity(m) != root for m in models[1:]):
        raise ValueError("split_beads needs the same potential and numerical settings on every device")
    return models


class _BeadShards:
    """One adapter per contiguous range of beads, with a common image and skin reference.

    Every bead contains the same ordered walkers, hence the same atom count.
    The root alone advances the rings, owns bias and exchange state and saves
    checkpoints. GPU copies for the entire input precede any calculation,
    and all calculations are enqueued before copying the first result back.
    """

    def __init__(self, models, state, structures, *, skin, max_atoms, fixed_cell):
        import torch

        from .forces import BeadForces, bead_inputs

        self.fixed_cell = fixed_cell
        self.r_list = float(models[0].r_max) + skin
        self.P, self.A, self.W = state.P, state.A, state.W
        self.device = state.device
        self.cells = state.cells.clone()
        self.ref = None
        self.rebuilds = 0
        self.shards = []
        base, extra = divmod(state.P, len(models))
        lo = 0
        for i, model in enumerate(models):
            hi = lo + base + int(i < extra)
            device = torch.device(model.device) if model.is_cuda else torch.device("cpu")
            # Only positions, cells, walker indices and images are needed by BeadForces.
            view = replace(state, q=torch.empty_like(state.q[lo:hi], device=device), p=None,
                           walker=state.walker.to(device), cells=state.cells.to(device, copy=True),
                           image=torch.zeros_like(state.image, device=device))
            with _device(device):
                local = BeadForces(model, view, skin=skin, max_atoms=max_atoms, fixed_cell=fixed_cell,
                                   **bead_inputs(model, structures))
            self.shards.append((slice(lo, hi), view, local))
            lo = hi
        self.polar = self.shards[0][2].polar
        self.field_only = self.shards[0][2].field_only
        self.energy = state.q.new_empty((self.P, self.W))
        self.forces = torch.empty_like(state.q)
        self.strain = None
        if self.field_only:
            self.field_dipoles = state.q.new_empty((self.P, self.W, 3))
        elif self.polar:
            self.bead_charges = state.q.new_empty((self.P, self.A))
            self.bead_dipoles = torch.empty_like(state.q)

    @property
    def n_parts(self):
        return sum(local.n_parts for _, _, local in self.shards)

    @property
    def retries(self):
        return sum(local.retries for _, _, local in self.shards)

    def centroid_dipole(self, state, beads=slice(None)):
        from .forces import BeadForces

        return BeadForces.centroid_dipole(self, state, beads)

    def set_cells(self, cells):
        # Called inside a captured barostat step. Defer cross-device traffic to the force call.
        self.cells.copy_(cells)

    def skin_bound(self, state):
        from ..neighbors import skin_bound

        if self.ref is None:
            return state.q.new_full((), float("inf"))
        return skin_bound(state.q.reshape(-1, 3), self.cells, self.ref, self.r_list, fixed_cell=self.fixed_cell)

    def _scatter(self, state, rebuild):
        for span, view, local in self.shards:
            view.q.copy_(state.q[span], non_blocking=True)
            if rebuild:
                view.image.copy_(state.image, non_blocking=True)
            if not self.fixed_cell:
                view.cells.copy_(self.cells, non_blocking=True)
                local.set_cells(view.cells)

    def rebuild(self, state, wrap=True):
        import torch

        from ..neighbors import skin_reference

        if wrap:
            self.shards[0][2].wrap(state)
        self._scatter(state, True)
        for _, view, local in self.shards:
            with _device(local.device):
                local.rebuild(view, wrap=False)
        # Subtracting a common integer cell image cancels in the affine displacement.
        # Keep one reference on the coordinator to avoid sending positions just to test the skin.
        x = state.q.reshape(-1, 3)
        if self.fixed_cell:
            self.ref = {"mode": "free", "pos": x.clone()}
        else:
            pbc = torch.as_tensor(np.repeat(state.pbc[:, None], 3, axis=1), device=self.device)
            self.ref = skin_reference(x, self.cells, pbc, state.walker.repeat(self.P))
        self.rebuilds += 1

    def __call__(self, state, virial=False, rebuild=False):
        if rebuild or self.ref is None:
            self.rebuild(state)
        else:
            self._scatter(state, False)
        if virial and self.strain is None:
            self.strain = state.q.new_empty((self.P, self.W, 3, 3))
        outputs = []
        for _, view, local in self.shards:
            with _device(local.device):
                outputs.append(local(view, virial=virial))
        for (span, _, local), (e, f, strain) in zip(self.shards, outputs, strict=True):
            self.energy[span].copy_(e, non_blocking=True)
            self.forces[span].copy_(f, non_blocking=True)
            if virial:
                self.strain[span].copy_(strain, non_blocking=True)
            if self.field_only:
                self.field_dipoles[span].copy_(local.field_dipoles, non_blocking=True)
            elif self.polar:
                self.bead_charges[span].copy_(local.bead_charges, non_blocking=True)
                self.bead_dipoles[span].copy_(local.bead_dipoles, non_blocking=True)
        return self.energy, self.forces, self.strain if virial else None
