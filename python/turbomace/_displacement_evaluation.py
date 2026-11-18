"""Bounded native force batches for finite-displacement calculations.

The public model ``compute`` method owns neighbour graphs, embedding features,
dispersion and backend memory recovery. This adapter only bounds the stream of
ASE geometries and maps its flat force arrays back to displacement jobs.
"""

from collections import deque
from dataclasses import dataclass, field
import time

import numpy as np

from ._batching import (
    _atom_budget, _halved_budget, _is_device_oom, _release_device_workspace, _validate_batch_limits,
)


_OOM = object()


@dataclass(frozen=True)
class DisplacementJob:
    """One displaced geometry, identified within its parent calculation."""

    parent: int
    key: str
    atoms: object


@dataclass
class DisplacementStats:
    """Force-evaluation counters for one calculation run.

    ``batches`` counts public ``compute`` submissions, and ``evaluations`` counts
    their geometries, including submissions repeated to isolate device allocation
    failures. Backend-internal chunking and retries are not exposed by that API
    and are not counted here. ``wall`` is time spent in those submissions.
    ``max_atoms`` is the initial atom target; a larger single geometry is admitted
    alone. ``cached`` counts jobs supplied by the caller's persistent force store;
    ``failed`` counts jobs with nonfinite results or an unrecoverable device OOM.
    """

    evaluations: int = 0
    batches: int = 0
    wall: float = 0.0
    max_atoms: int = 0
    batch_atoms: list[int] = field(default_factory=list)
    batch_sizes: list[int] = field(default_factory=list)
    cached: int = 0
    failed: int = 0


def _check_model_features(model):
    # compute(Atoms) collects graph features from atoms.info, but does not read
    # arbitrary per-atom embeddings. Reject that unsupported contract explicitly.
    program = getattr(model, "program", None)
    spec = getattr(program, "meta", {}).get("embedding")
    if spec:
        missing = [f["name"] for f in spec["features"] if f["per"] != "graph"]
        if missing:
            raise ValueError(
                "finite-displacement ASE inputs do not supply per-atom embedding "
                "features: " + ", ".join(missing)
            )


def _submit(model, jobs, budget, kind, stats):
    """Return host results, or a sentinel after a device allocation failure.

    Keep the failing compute frame and its device temporaries out of the retry
    loop, so releasing the allocator cache can actually recover their storage.
    """
    stats.batches += 1
    stats.evaluations += len(jobs)
    stats.batch_sizes.append(len(jobs))
    stats.batch_atoms.append(sum(len(job.atoms) for job in jobs))
    started = time.perf_counter()
    try:
        return model.compute(
            [job.atoms for job in jobs], forces=True, stress=False, max_atoms=budget
        )
    except RuntimeError as exc:
        if not _is_device_oom(kind, exc):
            raise
        return _OOM
    finally:
        stats.wall += time.perf_counter() - started


def _failed(job, stats):
    stats.failed += 1
    return job, float("nan"), np.full((len(job.atoms), 3), np.nan)


def _unpack(jobs, result, stats):
    energy, forces = np.asarray(result["energy"]), np.asarray(result["forces"])
    if np.iscomplexobj(energy) or np.iscomplexobj(forces):
        raise ValueError("native displacement energies and forces must be real")
    expected_atoms = sum(len(job.atoms) for job in jobs)
    if energy.shape != (len(jobs),) or forces.shape != (expected_atoms, 3):
        raise ValueError("native displacement result has inconsistent energy or force shapes")
    offset = 0
    for job, value in zip(jobs, energy):
        end = offset + len(job.atoms)
        part = forces[offset:end]
        if np.isfinite(value) and np.isfinite(part).all():
            # ASE correction methods may modify their input force arrays.
            yield job, float(value), np.array(part, dtype=np.float64, copy=True)
        else:
            yield _failed(job, stats)
        offset = end


def evaluate_displacements(model, jobs, *, max_atoms=None, max_batch=None, stats):
    """Yield ``(job, energy, raw_forces)`` in input order using bounded batches.

    ``max_batch`` limits geometries per public model call. ``max_atoms`` bounds
    their total atoms on every backend, with an oversized geometry evaluated
    alone, as in the other simulation drivers. At most one extra pending job is
    retained while forming a batch; the input iterator is never materialized.

    Native ``compute`` forwards supported graph embeddings and dispersion data
    from each job's ASE atoms. Forces are not modified by ASE constraints here.
    Nonfinite results and a single geometry that cannot fit on CUDA/HIP yield NaNs;
    unexpected model errors propagate. Device OOM isolation may repeat submissions
    whose results the backend could not return.
    """
    _validate_batch_limits(max_atoms=max_atoms, max_batch=max_batch)
    if not callable(getattr(model, "compute", None)):
        raise TypeError("finite-displacement calculations require a native model with compute()")
    # a MultiGPU model (#431) splits each batch over its devices: the budget is per device, a batch fills them all
    members = list(getattr(model, "models", None) or [model])
    ref = members[0]
    _check_model_features(ref)

    import torch

    kind = ("hip" if getattr(ref, "is_hip", False)
            else "cuda" if getattr(ref, "is_cuda", False) else "cpu")
    # HIP host inference needs neither a ROCm PyTorch build nor a torch device:
    # its budget comes from the native HIP runtime, not the torch allocator.
    device = ref.device if kind == "hip" else torch.device(ref.device if kind == "cuda" else "cpu")
    budget = _atom_budget(max_atoms, device, kind, ref)
    stats.max_atoms = budget
    n_dev = len(members)
    limit = None if max_batch is None else int(max_batch)
    source = iter(jobs)
    pending = None
    exhausted = False

    while not exhausted or pending is not None:
        batch, count = [], 0
        while limit is None or len(batch) < limit:
            if pending is None:
                try:
                    pending = next(source)
                except StopIteration:
                    exhausted = True
                    break
            size = len(pending.atoms)
            if size == 0:
                raise ValueError("a displacement geometry must contain at least one atom")
            if batch and count + size > budget * n_dev:
                break
            batch.append(pending)
            count += size
            pending = None
            if count >= budget * n_dev:
                break
        if not batch:
            continue

        remaining = deque([batch])
        while remaining:
            current = remaining.popleft()
            result = _submit(model, current, budget, kind, stats)
            if result is not _OOM:
                yield from _unpack(current, result, stats)
                del result
                continue

            for member in members:
                _release_device_workspace(kind, member)
            if len(current) == 1:
                yield _failed(current[0], stats)
                continue

            budget = min(budget, _halved_budget(sum(len(job.atoms) for job in current) // n_dev or 1))
            # Split by geometry count to guarantee progress even for one unusually
            # large geometry. compute also applies the reduced device atom budget.
            middle = len(current) // 2
            remaining.appendleft(current[middle:])
            remaining.appendleft(current[:middle])
        # Do not retain the previous batch while the source creates the next one.
        del current, remaining, batch
