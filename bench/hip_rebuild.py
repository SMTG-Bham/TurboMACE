"""Bounded neighbour prefetch trial for the resident simulation benchmark.

The active graph remains owned by the driver and engine. Build at most one
spare list per topology, on the *current* geometry of a warm evaluation.
A spare never changes the driver's decision to rebuild. At that decision
the ordinary strain-aware test must still admit the spare's reference.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from time import perf_counter

import torch

from turbomace._batching import _is_device_oom
from turbomace._driver_graph import build_graph
from turbomace._evaluation import BatchedEvaluator
from turbomace.model import _CUDA_RELEASE_CACHE_ATOMS
from turbomace.neighbors import skin_bound


# Use the same control for all three runs. Keep active lists stored, step
# decisions synchronous, and no replay addresses alive across a handover.
EAGER = {"TM_MD_SYNC": "1", "TM_MD_GRAPH": "0", "TM_HIP_MD_GRAPH": "0",
         "TM_HIP_EXPERIMENTAL_GRAPH": "0", "TM_MD_REGEN": "0"}


@contextmanager
def eager():
    previous = {key: os.environ.get(key) for key in EAGER}
    os.environ.update(EAGER)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def state_hash(results):
    digest = hashlib.sha256()
    for result in results:
        a = result.atoms
        for array in (a.positions, a.cell.array, a.get_velocities(), a.get_forces()):
            if array is not None:
                digest.update(array.astype("<f8", copy=False).tobytes())
        digest.update(float(result.energy).hex().encode("ascii"))
    return digest.hexdigest()


def used(row):
    counts = row["counts"]
    return counts.get("adopted", 0) > 0 and not counts.get("allocation_failures")


def _retain(graph, system, stream):
    """Retain cross-stream allocations through their last use and count each storage once."""
    storage = {}

    def visit(x):
        if isinstance(x, dict):
            for value in x.values():
                visit(value)
        elif isinstance(x, (tuple, list)):
            for value in x:
                visit(value)
        elif isinstance(x, torch.Tensor) and x is not system:
            if stream is not None and x.is_cuda:
                x.record_stream(stream)
            data = x.untyped_storage()
            storage[(x.device, data.data_ptr())] = data.nbytes()

    visit(graph)
    return sum(storage.values())


@dataclass
class Pending:
    source: int
    graph: dict
    system: torch.Tensor
    species: torch.Tensor
    pbc: object
    counts: tuple

    def valid(self, batch, positions, cell, radius, skin):
        if (batch.nl["version"] != self.source or batch.system is not self.system
                or batch.species is not self.species or batch.pbc is not self.pbc
                or tuple(batch.counts) != self.counts or not len(positions)):
            return False
        # Even for normally fixed cells, test the cell itself at handover.
        return bool(skin_bound(positions, cell, self.graph["ref"], radius) < skin)


class RebuildTrial:
    """One instrumented driver run. The evaluator factory is local to its model."""

    def __init__(self, model, mode, after):
        if mode not in ("sync", "serial", "overlap") or after < 1:
            raise ValueError("invalid rebuild experiment")
        if mode == "overlap" and not getattr(model, "is_hip", False):
            raise ValueError("overlap requires a HIP model")
        self.model, self.mode, self.after = model, mode, after
        self.counts = Counter()
        self.host = Counter()
        self.events = []
        self.worker = None
        self.peak = 0
        self.disabled = False

    def __call__(self, structures, r_list, stats, *, fixed_cell=False):
        return _Evaluator(self, structures, r_list, stats, fixed_cell=fixed_cell)

    @contextmanager
    def installed(self):
        if any(os.environ.get(k) != v for k, v in EAGER.items()):
            raise ValueError("rebuild experiments need eager execution and stored edges")
        if hasattr(self.model, "_batched_evaluator"):
            raise ValueError("requires an ordinary single-device model")
        self.model._batched_evaluator = self
        try:
            yield
        finally:
            del self.model._batched_evaluator

    def report(self):
        # The caller has synchronised the measured run. No per-step event
        # reads or extra timing fences on the measured path.
        device = Counter()
        for kind, start, finish, search in self.events:
            end = start.elapsed_time(finish)
            device[kind] += end
            if search is not None:
                a, b = search
                device["prefetch"] += a.elapsed_time(b)
                device["concurrent_window"] += max(0., min(end, start.elapsed_time(b)) - start.elapsed_time(a))
        unused = self.counts["built"] - self.counts["adopted"] - self.counts["rejected"]
        return dict(mode=self.mode, after=self.after, counts=dict(self.counts), unused=unused,
                    peak_spare_bytes=self.peak, host_seconds=dict(self.host), stream_ms=dict(device))


class _Evaluator(BatchedEvaluator):
    def __init__(self, trial, *args, **kw):
        super().__init__(trial.model, *args, **kw)
        self.trial = trial

    def _adopt(self, batch, positions, cell):
        pending = batch.nl.pop("_spare", None)
        if pending is None:
            return False
        if not pending.valid(batch, positions, cell, self.r_list, self.stats.skin):
            self.trial.counts["rejected"] += 1
            return False
        batch.nl = pending.graph
        self.stats.rebuilds += 1
        return True

    def _spare(self, batch, positions, cell, primary, start):
        trial = self.trial
        # Do not share the active list's bin workspace, fixed-cell caches,
        # or device engine graph. Preparation runs only on adoption.
        def build():
            return build_graph(self.model, positions, cell, batch.pbc, batch.system, len(batch.counts),
                               self.r_list, fixed_cell=self.fixed_cell, ws={})

        search = None
        if primary is None:
            graph = build()
        else:
            if trial.mode == "overlap":
                if trial.worker is None:
                    trial.worker = torch.cuda.Stream(device=positions.device)
                stream = trial.worker
                # Positions are ready at the start of inference. The search
                # has no dependency on its outputs.
                stream.wait_event(start)
            else:
                stream = primary
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                a.record(stream)
                try:
                    graph = build()
                finally:
                    # Subsequent integrator writes and retries must wait for
                    # every read of this geometry, including a partial build.
                    try:
                        b.record(stream)
                        if stream is not primary:
                            primary.wait_event(b)
                    except RuntimeError:
                        stream.synchronize()
                        raise
            search = (a, b)
        trial.peak = max(trial.peak, _retain(graph, batch.system, primary))
        batch.nl["_spare"] = Pending(batch.nl["version"], graph, batch.system, batch.species, batch.pbc,
                                     tuple(batch.counts))
        trial.counts["built"] += 1
        return search

    def evaluate(self, batch, positions, cell, *, rebuild, **kwargs):
        trial = self.trial
        primary = torch.cuda.current_stream(positions.device) if positions.is_cuda else None
        if primary is not None:
            start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(primary)
        else:
            start = None
        t0 = perf_counter()
        kind = "warm"
        if batch.nl is None:
            kind = "initial"
        elif rebuild:
            if self._adopt(batch, positions, cell):
                rebuild, kind = False, "adopted"
            else:
                kind = "rebuild"

        result = super().evaluate(batch, positions, cell, rebuild=rebuild, **kwargs)
        if primary is not None:
            finish.record(primary)
        trial.host[kind] += perf_counter() - t0
        trial.counts[kind] += 1
        search = None
        if trial.mode != "sync" and kind == "warm" and not trial.disabled:
            graph = batch.nl
            graph["_uses"] = graph.get("_uses", 0) + 1
            if graph["_uses"] == trial.after:
                # Larger-list construction can drop engine scratch. Only
                # stored lists that leave the running engine alone qualify.
                if not (0 < len(positions) < _CUDA_RELEASE_CACHE_ATOMS and self.stats.skin > 0):
                    trial.counts["ineligible"] += 1
                else:
                    t0 = perf_counter()
                    try:
                        search = self._spare(batch, positions, cell, primary, start)
                    except RuntimeError as error:
                        if not (isinstance(error, torch.cuda.OutOfMemoryError) or
                                (getattr(self.model, "is_hip", False) and _is_device_oom("hip", error))):
                            raise
                        trial.counts["allocation_failures"] += 1
                        trial.disabled = True
                    trial.host["prefetch"] += perf_counter() - t0
        if primary is not None:
            trial.events.append((kind, start, finish, search))
        return result
