"""Independent ring-polymer walkers and umbrella windows distributed over CUDA devices (#67)."""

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


def dispatch_pimd(fn):
    """Accept a MultiGPU anywhere a PIMD driver passes its model to pimd."""
    params = signature(fn)

    @wraps(fn)
    def call(structures, model, *args, **kwargs):
        if isinstance(model, MultiGPU):
            opts = params.bind(structures, model, *args, **kwargs).arguments
            opts.pop("model")
            return model.pimd(**opts)
        return fn(structures, model, *args, **kwargs)
    return call


def run(pool, structures, beads, options):
    """Run the ordinary sampler on each model with disjoint walker IDs, bias contexts and checkpoints."""
    from .driver import _per_structure_masses, _temperatures, pimd

    if pool.is_hip:
        raise NotImplementedError("PIMD on HIP requires AMD qualification (#269)")
    items, single = _structure_list(structures)
    n = len(items)
    if n == 0:
        raise ValueError("pimd needs at least one structure")
    ids = np.arange(n) if options.get("structure_ids") is None else np.asarray(options["structure_ids"], dtype=np.int64)
    if ids.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError("structure_ids must be distinct, one per walker")
    work = [beads * len(a) for a in items]
    root = options.get("checkpoint_dir")
    if root is not None:
        layout = split_by_work(work, len(pool.models))
        active = {str(m.device): ids[group].tolist() for m, group in zip(pool.models, layout) if group}
        # Older single-device pool runs used the same flat checkpoint layout as pimd(model).
        legacy_flat = (Path(root) / "latest").exists()
        if legacy_flat and len(active) > 1:
            raise ValueError("this checkpoint has a single-device layout; resume it on one device")
        root = driver_record(root, "MultiGPU.pimd", active)
    if len(pool.models) == 1 or n == 1:
        if root is not None and not legacy_flat:
            options = dict(options, checkpoint_dir=root / str(pool.models[0].device).replace(":", "_"))
        result = pimd(items[0] if single else items, pool.models[0], beads, **options)
        if options.get("return_stats"):
            result, stats = result
            return result, {str(pool.models[0].device): stats}
        return result
    if options.get("exchange") is not None:
        raise ValueError("MultiGPU.pimd splits independent walkers; run interacting replica-exchange groups on one device")
    bias = options.get("bias")
    temps = _temperatures(options.get("temperature", 300.), n)
    masses = _per_structure_masses(options.get("masses"), items, single)
    per_walker = dict(temperature=temps, masses=[resolve_masses(a, m) for a, m in zip(items, masses)])
    per_walker["structure_ids"] = ids
    for name in ("freeze_centroid", "initial_beads"):
        if options.get(name) is not None:
            if len(options[name]) != n:
                raise ValueError(f"{name} needs one array per walker")
            per_walker[name] = options[name]
    if type(bias) is PlumedBias:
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
            kw["checkpoint_dir"] = root / str(model.device).replace(":", "_")
        if type(bias) is DistanceRestraint:
            kappa = bias.kappa if stiffness is None else stiffness[idx]
            kw["bias"] = DistanceRestraint(bias.i, bias.j, centres[idx], kappa, bias.pbc)
        elif type(bias) is PlumedBias:
            kw["bias"] = PlumedBias([bias.inputs[i] for i in idx], logs=[bias.logs[i] for i in idx],
                                    kernel=bias.kernel_path)
        if constraint is not None:
            kw["constrain_centroid"] = (cv, targets[idx])
        callback = options.get("callback")
        if callback is not None:
            def report(frame):
                callback(replace(frame, indices=[idx[j] for j in frame.indices]))
            kw["callback"] = report
        return pimd(subset, model, beads, **kw)

    groups, parts = pool._run(on_device, items, work)
    results, stats = [None] * n, {}
    for device, part in parts.items():
        if options.get("return_stats"):
            part, stats[str(pool.models[device].device)] = part
        for i, result in zip(groups[device], part):
            results[i] = result
    return (results, stats) if options.get("return_stats") else results
