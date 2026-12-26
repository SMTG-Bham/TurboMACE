"""Batches of independent structures on several GPUs.

:class:`MultiGPU` assigns independent structures to CUDA or HIP devices by atom count.
Each device evaluates its share in one thread and the caller receives results in
input order. CUDA also supports batched relaxation, MD and path-integral MD.

A structure gets the same result on any device as on one GPU up to batching, which the single-device paths
already vary with ``max_atoms``: energies, forces and stresses agree to rounding (a smaller batch can take
the host neighbour list and another summation order), MD initial velocities are the same (each structure
keeps its global ``structure_ids`` stream), but thermostat noise is drawn per batch, so stochastic
trajectories differ from a single-GPU run (with the same statistics).
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np

__all__ = ["MultiGPU", "split_by_work"]


def split_by_work(work: Sequence[float], n: int, units=None) -> list[list[int]]:
    """Indices of ``work`` in ``n`` groups of similar total (largest first to the lightest group).

    Each group keeps input order. Optional units are indivisible lists of structure indices, such as replica
    exchange groups. The checkpoint layout and execution use the same partition."""
    if units is not None:
        shares = split_by_work([sum(float(work[i]) for i in unit) for unit in units], n)
        return [sorted(i for q in share for i in units[q]) for share in shares]
    groups: list[list[int]] = [[] for _ in range(n)]
    heap = [(0.0, d) for d in range(n)]
    for i in sorted(range(len(work)), key=lambda k: (-float(work[k]), k)):
        load, d = heapq.heappop(heap)
        groups[d].append(i)
        heapq.heappush(heap, (load + float(work[i]), d))
    return [sorted(g) for g in groups]


class MultiGPU:
    """One model per CUDA or HIP device; batches split across the devices.

    Parameters
    ----------
    models : sequence of TurboMACE
        Loaded models, one per device (``cuda:<k>`` or ``hip:<k>``), all of the same
        backend, potential and precision. On HIP use :meth:`compute` for batched inference.
    """

    def __init__(self, models: Sequence):
        if not models:
            raise ValueError("MultiGPU needs at least one model")
        self.models = list(models)
        devs = [str(m.device) for m in self.models]
        backends = {device.partition(":")[0] for device in devs}
        if not backends <= {"cuda", "hip"}:
            raise ValueError(f"MultiGPU requires CUDA or HIP models, got {devs}")
        if len(backends) > 1:
            raise ValueError("MultiGPU cannot mix HIP and other backends")
        self.is_hip = backends == {"hip"}
        if len(set(devs)) != len(devs):
            raise ValueError(f"MultiGPU needs one model per device, got {devs}")

    @classmethod
    def load(cls, path_or_program, devices: Optional[Sequence] = None, **load_kwargs) -> "MultiGPU":
        """Load ``path_or_program`` on each device (default: every PyTorch-visible GPU, including ROCm).

        Explicit ``devices=["hip:0", "hip:1"]`` selects HIP without requiring PyTorch discovery.
        ``load_kwargs`` are passed to :func:`turbomace.load` (``precision``, ``radial``, ...)."""
        from .model import load

        if devices is None:
            import torch
            devices = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
        if not devices:
            raise ValueError("no visible GPU devices")
        return cls([load(path_or_program, device=str(d), **load_kwargs) for d in devices])

    def __len__(self) -> int:
        return len(self.models)

    def _run(self, fn, items: list, work: Sequence[float], units=None):
        """``fn(model, sub_items, indices)`` on every device's share, in parallel; per-device results. ``units``
        (lists of indices, e.g. MD replica groups) are kept on one device."""
        groups = split_by_work(work, len(self.models), units)

        def task(d):
            model = self.models[d]
            if self.is_hip:
                # Native HIP entry points select and restore their owned device.
                # Host inference needs neither ROCm Torch nor its CUDA namespace.
                return fn(model, [items[i] for i in groups[d]], groups[d])
            import torch
            with torch.cuda.device(model.device):
                return fn(model, [items[i] for i in groups[d]], groups[d])

        busy = [d for d in range(len(self.models)) if groups[d]]
        if not busy:
            return groups, {}
        if len(busy) == 1:
            return groups, {busy[0]: task(busy[0])}
        with ThreadPoolExecutor(max_workers=len(busy)) as pool:
            futures = {d: pool.submit(task, d) for d in busy}
            return groups, {d: f.result() for d, f in futures.items()}

    def compute(self, atoms_list, forces: bool = True, stress: bool = True, node_energy: bool = False,
                max_atoms: Optional[int] = None):
        """:meth:`TurboMACE.compute` of a batch, split across the devices; same return format."""
        from ase import Atoms

        from .model import _PER_ATOM_OUTPUTS

        if isinstance(atoms_list, Atoms):
            return self.models[0].compute(atoms_list, forces=forces, stress=stress, node_energy=node_energy,
                                          max_atoms=max_atoms)
        items = list(atoms_list)
        if not items:
            return self.models[0].compute(items, forces=forces, stress=stress, node_energy=node_energy,
                                          max_atoms=max_atoms)
        counts = np.array([len(a) for a in items], dtype=np.int64)
        groups, parts = self._run(
            lambda m, sub, idx: m.compute(sub, forces=forces, stress=stress, node_energy=node_energy,
                                          max_atoms=max_atoms),
            items, counts)
        B, starts = len(items), np.concatenate([[0], np.cumsum(counts)])
        out = {}
        for d, res in parts.items():
            sub_counts = counts[groups[d]]
            sub_starts = np.concatenate([[0], np.cumsum(sub_counts)])
            for key, val in res.items():
                val = np.asarray(val)
                if key in _PER_ATOM_OUTPUTS:  # per atom: back structure by structure
                    if key not in out:
                        out[key] = np.empty((int(starts[-1]),) + val.shape[1:], dtype=val.dtype)
                    for j, i in enumerate(groups[d]):
                        out[key][starts[i]:starts[i + 1]] = val[sub_starts[j]:sub_starts[j + 1]]
                else:  # per structure
                    if key not in out:
                        out[key] = np.empty((B,) + val.shape[1:], dtype=val.dtype)
                    out[key][groups[d]] = val
        return out

    def _per_structure(self, driver, structures, per_structure_kwargs, kwargs, global_ids=False):
        if self.is_hip:
            raise NotImplementedError("HIP MultiGPU supports inference only; MD and relaxation are not implemented")
        from ase import Atoms

        single = isinstance(structures, Atoms)
        items = [structures] if single else list(structures)
        n = len(items)
        split_kw = {}
        for name in per_structure_kwargs:  # e.g. one temperature per structure
            val = kwargs.get(name)
            if val is not None and not np.isscalar(val) and not getattr(val, "_md_schedule", False):  # (a Ramp is one value)
                vals = list(val)
                if len(vals) != n:
                    raise ValueError(f"{name} needs one value per structure ({n}), got {len(vals)}")
                split_kw[name] = vals
        from .constraints import is_per_structure

        if is_per_structure(kwargs.get("constraints"), n):  # one constraint list per structure: split with them
            split_kw["constraints"] = list(kwargs["constraints"])
        return_stats = bool(kwargs.get("return_stats", False))
        exchange = kwargs.get("exchange")  # MD replica groups stay on one device
        units = exchange._units(n) if exchange is not None else None

        def fn(model, sub, idx):
            kw = dict(kwargs)
            for name, vals in split_kw.items():
                kw[name] = [vals[i] for i in idx]
            if global_ids:  # e.g. MD velocity streams follow the structure, not its place in the split
                ids = kwargs.get("structure_ids")
                kw["structure_ids"] = [(ids[i] if ids is not None else i) for i in idx]
            if exchange is not None:  # the groups of this device's structures, renumbered
                kw["exchange"] = exchange._subset(idx, n)
            return driver(sub, model, **kw)

        work = [len(a) for a in items]
        groups, parts = self._run(fn, items, work) if units is None else self._run(fn, items, work, units)
        results = [None] * n
        stats = {}
        for d, res in parts.items():
            sub, st = res if return_stats else (res, None)
            sub = [sub] if not isinstance(sub, list) else sub
            for j, i in enumerate(groups[d]):
                results[i] = sub[j]
            if exchange is not None:  # replica-group summaries in the call's numbering
                full = [list(g) for g in exchange._groups_of(n)]
                for ex in {id(e): e for e in (getattr(r, "exchange", None) for r in sub) if e is not None}.values():
                    ex["members"] = [groups[d][k] for k in ex["members"]]
                    ex["group"] = full.index(ex["members"])
            if return_stats:
                stats[str(self.models[d].device)] = st
        out = results[0] if single else results
        return (out, stats) if return_stats else out

    def relax(self, structures, **kwargs):
        """:class:`~turbomace.relax.Relaxation` across CUDA devices, with results in input order.

        One ``ase.Atoms`` returns one result; an iterable returns a list. HIP raises ``NotImplementedError``.

        With ``return_stats=True`` the statistics come back per device (a dict keyed by device)."""
        if self.is_hip:
            raise NotImplementedError("HIP MultiGPU relaxation is not implemented")
        from .relax import Relaxation

        return Relaxation._run_with_options(structures, self, **kwargs)

    def md(self, structures, **kwargs):
        """:class:`~turbomace.md.MD` across CUDA devices, with results in input order.

        One ``ase.Atoms`` returns one result; an iterable returns a list. HIP raises ``NotImplementedError``.

        A per-structure ``temperature`` sequence is split with them. ``callback`` runs in the devices'
        threads. With ``return_stats=True`` the statistics come back per device."""
        if self.is_hip:
            raise NotImplementedError("HIP MultiGPU MD is not implemented")
        from .md import MD

        return MD._run_with_options(structures, self, **kwargs)

    def pimd(self, structures, beads: int, **kwargs):
        """Path-integral dynamics of independent walkers, balanced by bead-atoms across CUDA devices.

        Takes the options of :func:`turbomace.pimd.pimd`. Walker IDs, temperatures, isotope masses, distance
        restraints and PLUMED inputs follow each structure. Callbacks run in each device's thread with global
        indices. Independent exchange groups stay intact on their assigned devices. Checkpoints live under
        ``checkpoint_dir/cuda_N`` and record the device assignment for restart.

        With ``split_beads=True`` the pool shares each walker's bead forces across devices instead. One ring
        or a single exchange group can use several GPUs. Biases, exchange and checkpoints follow the ordinary
        single-device layout on the first device. Only that device reports aggregate statistics.
        """
        from .pimd.parallel import run

        return run(self, structures, beads, kwargs)
