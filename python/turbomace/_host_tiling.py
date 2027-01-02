"""Host tiling: one structure evaluated in boxes cut from space, for structures that do not fit on the GPU as a whole.

The structure stays in host memory and its cell is cut into boxes, the host tiles. Each is evaluated
as an open graph of its own atoms and its halo: the atoms within as many cutoffs of the box as the model has
message-passing layers, periodic images included. The energy of that graph is the sum over the box's own atoms only, so
its gradient holds every contribution of these energies, to the box's atoms and to the halo's. Adding the gradients of
all boxes gives the forces and the virial of the whole structure. Nothing is approximated: the sums are those of one
call, in another order.

Only one host tile is on the device at a time. Positions, forces and the sorted atom list (about 4 bytes per atom) stay
in host memory, so the size of the structure is limited by host memory and time alone.

The engine's own tiles are another thing: they split the work of a layer over its receiving atoms, and keep the features
of every atom on the GPU. :attr:`TurboMACE.host_tiling <turbomace.TurboMACE.host_tiling>` decides when host tiles take
over: by default where a CUDA call does not fit in tiles. Keeping the inputs of the tiles in host memory (the host
offload) is the other way, which takes longer and far more host memory.
"""

from __future__ import annotations

import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from ._graph_version import next_graph_version
from ._threads import omp_threads, warn_if_lowered
from .neighbors import _open_frame

__all__ = ["HostTileRun", "HostModel", "layers_of", "unsupported", "may_cut", "starts_cut", "make_room", "compute"]

# Bytes of device memory per atom of a host tile, halo included, for the first guess of its size. The first host tile
# measures it, and the size follows (HostTileRun._resize).
_ROW_BYTES = {"fp32": 6.0e4, "mixed": 6.0e4, "fp64": 1.2e5}
_FILL = 0.8  # of the free device memory: lists and sorts need some for a moment
_FEWEST_ATOMS = 1 << 17  # a smaller structure that does not fit on the GPU is not helped by host tiling
_FEWEST_ROWS = 1 << 12  # in the first guess: less only where that does not fit
_MOST_ROWS = 1 << 23  # a larger host tile saves less than 5% of the halo work, and its edges must fit in 31 bits


# ops that sum over the edges of a receiving atom (an edge_mlp only makes the weights of the conv that reads it)
_EDGE_SUMS = {"conv", "edge_sum", "zbl"}
_LOCAL = {"act", "add", "edge_mlp", "elem_linear", "embed", "energy", "gate", "linear", "node_div", "radial", "symcon"}


def layers_of(program) -> int:
    """How many cutoffs away an atom can still change a site energy: the number of edge sums in a row."""
    hops = {}
    for op in program.ops:
        reach = max((hops.get(v, 0) for v in op.inputs), default=0)
        hops[op.output] = reach + (op.op in _EDGE_SUMS)
    return max(1, max(hops.values(), default=1))


def unsupported(model) -> str | None:
    """Why a model cannot run in host tiles, or ``None``."""
    if model.dispersion is not None:
        return "a dispersion correction"
    if model.takes_system_inputs:
        return "long-range terms or an external field"
    if model._hx_id is not None or model._head_id is not None:
        return "a joint embedding or several heads"
    other = {op.op for op in model.program.ops} - _EDGE_SUMS - _LOCAL
    if other:
        return f"operations whose reach is not known ({', '.join(sorted(other))})"
    return None


def may_cut(model, n_atoms: int) -> bool:
    """Whether a structure that does not fit on the device in tiles runs in host tiles (``model.host_tiling``
    is ``"auto"``)."""
    return (n_atoms >= _FEWEST_ATOMS and getattr(model, "_host_tiling", 0) == "auto" and model.is_cuda
            and unsupported(model) is None)


@contextlib.contextmanager
def before_offload(model, n_atoms: int):
    """Inside, a call on one structure of ``n_atoms`` raises the out-of-memory error where its tiles would need host
    memory for their inputs, if host tiling can take over."""
    if not may_cut(model, n_atoms):
        yield
        return
    model.engine._refuse_offload = True
    try:
        yield
    finally:
        model.engine._refuse_offload = False


def make_room(model):
    """Give back all that the engine keeps from the last structure, its graph too: the buffers only grow, and those of a
    structure that did not fit would stay beside every host tile."""
    from ._batching import _release_device_workspace

    model._discard_cuda_graph()
    model.engine._release_graph()
    _release_device_workspace("cuda", model, workspace=False)


def _free(model) -> int:
    """Free device memory, less what the caller keeps beside the engine."""
    import torch

    return torch.cuda.mem_get_info(torch.device(model.device))[0] - model.engine.reserve_external


def _widest_input(model) -> int:
    """Numbers per atom that enter the widest convolution."""
    return max((sum(mul * (2 * l + 1) for mul, l, _ in op.attrs["irreps_in"]) for op in model.program.ops
                if op.op == "conv" and "irreps_in" in op.attrs), default=0)


def starts_cut(model, n_atoms: int) -> bool:
    """Whether a structure runs in host tiles without trying the device first: ``model.host_tiling`` is a number, this
    many atoms did not fit before, or they cannot fit."""
    limit = getattr(model, "_host_tiling", 0)
    if limit != "auto":
        return limit > 0 and n_atoms > 0
    if not may_cut(model, n_atoms):
        return False
    if model._host_tile_atoms:
        return n_atoms >= model._host_tile_atoms
    # In tiles the gradient of the inputs of a later layer is on the device for all atoms, whatever is kept in host
    # memory. A call that is known to fail would fill host memory first.
    import torch

    total = torch.cuda.mem_get_info(torch.device(model.device))[1]
    return n_atoms * _widest_input(model) * (8 if model.precision == "fp64" else 4) > total


def _run_of(model) -> "HostTileRun":
    """The model's own, which knows the size of host tile that fits."""
    if model._host_tile_run is None:
        model._host_tile_run = HostTileRun(model)
    return model._host_tile_run


def compute(model, atoms, forces, stress, node_energy) -> dict:
    """One ``ase.Atoms`` in host tiles, as the engine outputs that ``TurboMACE._finish`` takes."""
    limit = model.host_tiling
    return _run_of(model).evaluate(atoms.positions, model.species_of(atoms.numbers), atoms.cell.array, atoms.pbc, forces=forces,
                        virial=stress, node_energy=node_energy, max_rows=None if limit == "auto" else limit)


class HostModel:
    """A model whose structures run in host tiles, as the simulation drivers see it: a model on the host, where
    positions, velocities and forces stay, that builds no neighbour list of its own."""

    is_cuda = is_hip = is_metal = False
    is_polar = is_les = takes_system_inputs = False
    dispersion = None
    device = "cpu"

    def __init__(self, model):
        self.model, self.r_max, self.precision = model, model.r_max, model.precision
        self.meta, self.species_of = model.meta, model.species_of
        self.run = _run_of(model)
        if model.is_cuda:
            make_room(model)

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        return _HostEvaluator(self, stats)


class _HostEvaluator:
    """The drivers' evaluation of one structure (:class:`~turbomace._evaluation.BatchedEvaluator`)."""

    def __init__(self, host, stats):
        self.host, self.stats = host, stats

    def evaluate(self, batch, positions, cell, *, rebuild, virial, cache=None, out=None, reserve=None, reserve_bytes=0,
                 forces=True, node_energy=False):
        import torch

        if len(batch.counts) != 1:
            raise ValueError("host tiling takes one structure at a time")
        batch.nl = {"ref": None, "version": next_graph_version()}  # no list: every host tile finds its neighbours anew
        self.stats.rebuilds += 1
        limit = self.host.model.host_tiling
        res = self.host.run.evaluate(positions.numpy(), batch.species.numpy(), cell[0].numpy(),
                                     batch.pbc.reshape(-1, 3)[0].numpy(), forces=forces, virial=virial,
                                     node_energy=node_energy, max_rows=None if limit == "auto" else limit)
        return {k: torch.from_numpy(v) for k, v in res.items()}


class _Slot(NamedTuple):
    """The arrays of a host tile: positions, species, the atoms of its rows and the gradient that comes back."""

    x: object
    z: object
    ids: np.ndarray
    forces: object


class _Inline:
    """An executor that does the work at once, where the evaluation itself takes the host's threads."""

    class _Done:
        def result(self):
            return None

    def submit(self, work, *args):
        work(*args)
        return self._Done()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Resize(Exception):
    """Cut again with host tiles of ``rows`` atoms."""

    def __init__(self, rows):
        super().__init__(rows)
        self.rows = rows


def _lattice(cell, pbc):
    """Three independent vectors whose periodic ones are those of the cell."""
    if pbc.all():
        return np.ascontiguousarray(cell, dtype=np.float64)
    return np.array(_open_frame(cell, pbc), dtype=np.float64) if pbc.any() else np.eye(3)


class HostTileRun:
    """Evaluates structures in host tiles, one after another.

    Without ``max_rows`` the host tiles of a CUDA model take the device memory that is free, and keep their size from
    one evaluation to the next.
    """

    def __init__(self, model):
        reason = unsupported(model)
        if reason:
            raise NotImplementedError(f"a structure in host tiles cannot have {reason}")
        warn_if_lowered()  # the host sorts the atoms and cuts the host tiles
        self.model = model
        self.layers = layers_of(model.program)
        self.profile = False  # time the parts of a CUDA host tile (waits for the device after each)
        self.rows = None  # atoms per host tile that fitted (automatic size)
        self.stats: dict = {}
        self._staging = None
        self._grid = None  # the atoms of this evaluation, sorted
        self._most = _MOST_ROWS
        self._low = None  # least free device memory seen, while the size is being found

    def evaluate(self, positions, species, cell, pbc, forces=True, virial=True, node_energy=False, out=None,
                 max_rows=None):
        """Energy, forces and ``dE_dstrain`` of one structure, as :meth:`TurboMACE.compute_graph` returns them for a
        batch of one. ``positions`` (float64) and ``species`` (int32) are host arrays; ``out`` is an optional float64
        array for the forces; ``max_rows`` the atoms of the largest host tile, its halo included."""
        try:
            return self._evaluate(max_rows, positions, species, cell, pbc, forces, virial, node_energy, out)
        finally:
            self._grid = None

    def _evaluate(self, max_rows, *args):
        model = self.model
        if max_rows is not None or not model.is_cuda:
            return self._pass(*args, int(max_rows or _MOST_ROWS))
        import torch

        from ._batching import _is_device_oom

        found = self.rows is not None
        if not found:
            make_room(model)
            self._most = _MOST_ROWS
            free = _free(model)
            self.rows = int(min(_MOST_ROWS, max(_FEWEST_ROWS, _FILL * free / _ROW_BYTES[model.precision])))
        tries = 0
        while True:
            error = None
            try:
                res = self._pass(*args, self.rows, None if found or tries > 3 else free)
                self._low = None
                return res
            except _Resize as again:
                self.rows = again.rows
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not _is_device_oom("cuda", exc):
                    self.rows = self.rows if found else None
                    raise
                if not self.stats.get("fits", True):  # the smallest boxes
                    self.rows = None
                    raise
                error = exc.with_traceback(None)
            # outside the handlers: the tensors of the failed pass are gone
            tries += 1
            if error is not None:
                del error
                self.rows, found = max(1, int(0.6 * min(self.rows, self.stats.get("max_rows", self.rows)))), True
            self._staging = None
            make_room(model)

    def _resize(self, rows, free):
        """After the first host tile of ``rows`` atoms, with ``free`` bytes before it: a better size, if this one
        is far from it."""
        used = max(1, free - self._low) / rows
        if getattr(self.model.engine, "checkpoint_active", False):  # it runs its layers twice to save memory
            self._most = int(0.7 * rows)
        best = int(min(self._most, max(_FEWEST_ROWS, _FILL * free / used)))
        if best < 0.8 * rows or best > 1.25 * rows and self.stats["tiles"] > 4:
            raise _Resize(best)

    def _pass(self, positions, species, cell, pbc, forces, virial, node_energy, out, max_rows, free=None):
        from . import _core

        positions = np.ascontiguousarray(positions, dtype=np.float64)
        species = np.ascontiguousarray(species, dtype=np.int32)
        n, r_max = len(positions), float(self.model.r_max)
        pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), 3)
        seconds = dict.fromkeys(("sort", "wait", "upload", "list", "graph", "compute", "download",
                                 "gather", "scatter"), 0.0)
        mark = time.perf_counter()

        def lap(name):
            nonlocal mark
            now = time.perf_counter()
            seconds[name] += now - mark
            mark = now

        self._lap = lap
        with omp_threads(self.model):
            grid = self._grid  # (sorted already, where the host tiles get another size)
            if grid is None:
                grid = self._grid = _core.HostTiles(positions, _lattice(cell, pbc), [bool(p) for p in pbc], r_max, r_max,
                                                 self.layers)
            fits = grid.cut(max_rows)
        lap("sort")
        self.stats = dict(tiles=len(grid), rows=grid.total_rows, max_rows=grid.max_rows, fits=fits,
                          host_bytes=grid.bytes, seconds=seconds)
        f = None
        if forces:
            f = np.zeros((n, 3)) if out is None else out
            if out is not None:
                f[...] = 0.0
        e_node = np.zeros(n) if node_energy else None
        energy, w = 0.0, np.zeros((3, 3))
        slots = self._buffers(max(1, grid.max_rows))
        # every host tile of a layered or partly empty cell with the same radial tables
        self.model.engine.set_present_elements(np.flatnonzero(np.bincount(species)).tolist())
        self._low = free

        def host_work(b, done):
            """Add the forces of host tile ``b - 2``, whose buffers are free then, and fill them with ``b``."""
            t = time.perf_counter()
            slot = slots[b % 2]
            with omp_threads(self.model):
                if done is not None and forces:
                    grid.scatter(b - 2, slot.ids[:len(done)], done, f)
                u = time.perf_counter()
                if b < len(grid):
                    grid.gather(b, positions, species, slot.x.numpy(), slot.z.numpy(), slot.ids)
            seconds["scatter"] += u - t
            seconds["gather"] += time.perf_counter() - u

        # A CUDA model: the host works on the tiles before and after the one on the device. Its thread does one thing at
        # a time, in the order of the tiles, so the sums of the forces have the same bits in every run.
        worker = ThreadPoolExecutor(1) if self.model.is_cuda and len(grid) > 1 else _Inline()
        with worker:
            jobs = [worker.submit(host_work, 0, None), None]
            found = [None, None]  # the forces in each slot, not added yet
            for b in range(len(grid)):
                if b + 1 < len(grid) and b == 0:
                    jobs[1] = worker.submit(host_work, 1, None)
                jobs[b % 2].result()
                lap("wait")
                shells, slot = grid.rows(b), slots[b % 2]
                k = shells[-1]
                res = self._tile(slot, shells, forces, virial, node_energy)
                if b == 0 and free is not None:
                    self._resize(k, free)
                    self._low = None
                energy += float(res["energy"][0])
                if virial:
                    w += res["dE_dstrain"][0]
                if node_energy:
                    e_node[slot.ids[:shells[0]]] = res["node_energy"][:shells[0]]
                found[b % 2] = np.ascontiguousarray(res["forces"]) if forces else None
                jobs[b % 2] = worker.submit(host_work, b + 2, found[b % 2])
            for job in jobs:
                if job is not None:
                    job.result()
            lap("wait")
        res = {"energy": np.array([energy])}
        if forces:
            res["forces"] = f
        if virial:
            res["dE_dstrain"] = w[None]
        if node_energy:
            res["node_energy"] = e_node
        return res

    def _buffers(self, rows):
        """Arrays for two host tiles, page-locked for a CUDA model."""
        import torch

        if self._staging is None or len(self._staging[0].ids) < rows:
            pin = self.model.is_cuda
            self._staging = None
            self._staging = [_Slot(torch.empty((rows, 3), dtype=torch.float64, pin_memory=pin),
                                   torch.empty(rows, dtype=torch.int32, pin_memory=pin), np.empty(rows, dtype=np.int64),
                                   torch.empty((rows, 3), dtype=torch.float64, pin_memory=True) if pin else None)
                             for _ in range(2)]
        return self._staging

    # ------------------------------------------------------------ one host tile
    def _tile(self, slot, shells, forces, virial, node_energy):
        """The open graph of one host tile: energies of its first ``shells[0]`` atoms, edges into the first
        ``shells[-2]``."""
        import torch

        from .model import Graph
        from .neighbors import batched_neighbor_list

        if self.model.is_cuda:
            return self._tile_cuda(slot, shells, forces, virial, node_energy)
        model, n = self.model, shells[-1]
        x, z = slot.x[:n], slot.z[:n]
        zero = torch.zeros(n, dtype=torch.int64)
        with omp_threads(model):
            s, r, _, _ = batched_neighbor_list(x, torch.zeros((1, 3, 3), dtype=torch.float64),
                                               torch.zeros((1, 3), dtype=torch.bool), model.r_max, zero, 1, compact=True,
                                               receiver_limit=shells[-2])
        self._lap("list")
        g = Graph(x.numpy(), z.numpy(), zero.numpy().astype(np.int32), s.numpy(), r.numpy(), np.zeros((len(s), 3)), 1)
        weights = np.zeros(n)
        weights[:shells[0]] = 1.0
        with _node_weights(model.engine, weights, len(s)):
            res = model.compute_graph(g, forces=forces, virial=virial, node_energy=node_energy)
        self._lap("compute")
        return res

    def _tile_cuda(self, slot, shells, forces, virial, node_energy):
        import torch

        from .model import _CUDA_RELEASE_CACHE_ATOMS, _release_for_list
        from .neighbors import batched_neighbor_list

        model, n = self.model, shells[-1]
        x, z = slot.x[:n], slot.z[:n]
        dev = torch.device(model.device)

        def lap(name):
            if self._low is not None:
                self._low = min(self._low, _free(model))
            if self.profile:
                torch.cuda.synchronize(dev)
            self._lap(name)

        pos = x.to(dev, non_blocking=True)
        species = z.to(dev, non_blocking=True)
        system = torch.zeros(n, dtype=torch.int64, device=dev)
        cell = np.zeros((1, 3, 3))
        lap("upload")
        _release_for_list(model.engine, n, dev, 0)
        s, r, _, sh = batched_neighbor_list(pos, cell, np.zeros((1, 3), dtype=bool), model.r_max, system, 1, compact=True,
                                            receiver_limit=shells[-2], trusted_system=True, with_system=False,
                                            host_extent=(x.numpy(), np.array([n])))
        lap("list")
        version, engine = next_graph_version(), model.engine
        system = system.to(torch.int32)
        tile_rows = engine.tile_rows
        try:
            engine.tile_rows = 0
            engine._refuse_offload = self.stats["fits"]  # a smaller host tile is faster
            engine._set_core_rows(shells[0], n)  # the energy of these atoms, whose surroundings skip the last layer
            model.prepare_graph(species, system, s, r, sh, 1, version, positions=pos)
            self.stats["edges"] = self.stats.get("edges", 0) + len(s)
            del s, r, sh
            if n >= _CUDA_RELEASE_CACHE_ATOMS:
                torch.cuda.empty_cache()  # the list's blocks, for the engine's buffers
            lap("graph")
            res = model.compute_torch(pos, species, system, None, None, None, 1, version, forces=forces, virial=virial,
                                      node_energy=node_energy, cells=torch.as_tensor(cell, device=dev),
                                      check_geometry=True)
            lap("compute")
            if shells[0] < n:
                self.stats["skips"] = self.stats.get("skips", True) and engine.memory_report()["core_rows"] == 1
            if forces:
                f = slot.forces[:n]
                f.copy_(res.pop("forces"))
            res = {k: v.cpu().numpy() for k, v in res.items()}
            if forces:
                res["forces"] = f.numpy()
            lap("download")
            return res
        finally:
            engine._set_core_rows(-1, -1)
            engine._refuse_offload = False
            engine.tile_rows = tile_rows


@contextlib.contextmanager
def _node_weights(engine, weights, n_edges):
    """CPU engine: the energy is ``sum_i weights[i] E_i`` inside this block."""
    engine.set_alchemical_weights(weights, np.ones(n_edges))
    try:
        yield
    finally:
        engine.set_alchemical_weights(np.empty(0), np.empty(0))
