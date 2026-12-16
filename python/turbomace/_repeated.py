"""Exact repeated environments for a single resident CUDA graph.

For the admitted programs the only intersite reads are two local convolutions,
their one-hop densities, and an optional one-hop pair energy. A force therefore
depends on at most two reverse and two forward hops. On a symmetric graph equal
depth-four labels imply equal forces. Two more refinements retain the labelled
endpoints needed to differentiate the energy under joint translation of each
depth-four class. No force or model output is cached.
"""
from dataclasses import dataclass

import numpy as np
import torch

from . import _core, _cuda_io
from ._graph_version import next_graph_version

_MP = "embed radial elem_linear linear conv linear symcon linear add elem_linear " \
      "linear conv linear symcon linear add linear linear act linear energy"
_MPA = "embed radial zbl linear conv linear edge_sum node_div elem_linear symcon linear " \
       "elem_linear linear conv linear edge_sum node_div symcon linear add linear linear act linear energy"


@dataclass
class _Plan:
    inputs: tuple
    version: int
    weights: torch.Tensor | None
    scale: int
    inverse: torch.Tensor
    order: torch.Tensor | None
    starts: torch.Tensor | None
    force_index: torch.Tensor
    mass: torch.Tensor | None

    def compute(self, model, forces, virial, node_energy):
        # Uniform populations need no weighted engine or temporary weight buffers.
        try:
            if self.weights is not None:
                model.engine._set_repeated_weights(self.weights.data_ptr(), len(self.weights))
            # The compact graph already has validated device inputs. Lift
            # directly into the packed full-size buffer and transfer once.
            n = len(self.inverse)
            packed = False
            if not node_energy and _cuda_io.enabled():
                views = model._io().outputs(n, 1, forces, virial)
                full_f = views.get("f")
                f = full_f.new_empty((len(self.inputs[0]), 3)) if forces else None
                if forces:
                    views["f"] = f
                packed = model._lean_graph_launch(*self.inputs, 1, self.version, forces, virial, None, views)
            if packed:
                full_site = site = None
            else:
                out = model.compute_torch(*self.inputs, 1, version=self.version, forces=forces, virial=virial,
                                          node_energy=node_energy, check_geometry=True)
                f, site = out.get("forces"), out.get("node_energy")
                full_f = f.new_empty((n, 3)) if forces else None
                full_site = site.new_empty(n) if node_energy else None
            if forces or node_energy:
                groups = len(self.starts) - 1 if forces and self.starts is not None else 0
                sums = self.mass.new_empty((groups, 3)) if groups else None
                fields = (self.force_index, self.inverse, self.mass, self.starts, self.order,
                          sums, f, site, full_f, full_site)
                _core._repeated_lift(n, groups, *(a.data_ptr() if a is not None else 0 for a in fields),
                                     torch.cuda.current_stream().cuda_stream)
            if packed:
                result = model._fetch_io()
            else:
                if forces:
                    out["forces"] = full_f
                if node_energy:
                    out["node_energy"] = full_site
                result = {k: v.cpu().numpy() for k, v in out.items()}
            if self.scale != 1:
                result["energy"] *= self.scale
                if virial:
                    result["dE_dstrain"] *= self.scale
            return result
        finally:
            if self.weights is not None:
                model.engine._set_repeated_weights(0, 0)


_FIRST_CALL = 4096
_WAIT = object()


def _lattice(pos, sender, receiver, shifts):
    """Certify a regular grid without accepting arbitrary near-grid inputs."""
    ticks, images = torch.empty_like(pos), torch.empty_like(shifts)
    pitch = pos.new_empty(3)
    failed = sender.new_empty(1)
    _core._repeated_lattice(len(pos), len(sender), sender.data_ptr(), receiver.data_ptr(),
                            pos.data_ptr(), shifts.data_ptr(), ticks.data_ptr(), images.data_ptr(),
                            pitch.data_ptr(), failed.data_ptr(), torch.cuda.current_stream(pos.device).cuda_stream)
    return None if failed.item() else (ticks, images, pitch)


def _classify(pos, species, system, sender, receiver, shifts, n_species, precision, pitch=None):
    n, e, dev = len(pos), len(sender), pos.device
    cap = max(16384, 1 << (2 * n).bit_length())
    off = torch.empty(n + 1, dtype=torch.int32, device=dev)
    slots = torch.empty(cap, dtype=torch.int32, device=dev)
    magnitudes = torch.empty((3, 512), dtype=torch.float64, device=dev)
    status = torch.empty(10, dtype=torch.int32, device=dev)
    perm, direction, nbr = (torch.empty_like(sender) for _ in range(3))
    temp, label, fourth = (torch.empty_like(species) for _ in range(3))
    stream = torch.cuda.current_stream().cuda_stream
    pack = (system, receiver, perm, off, sender, pos, shifts, species, direction, nbr, slots,
            temp, label, fourth, magnitudes, status)
    _core._repeated_axis_classes(n, e, n_species, cap, *(x.data_ptr() for x in pack), stream)
    info = status.tolist()
    if info[0] & 1:
        raise ValueError("invalid atom, species or system index in repeated graph")
    if info[0] or 10 * info[1] >= 9 * n or 2 * info[6] >= n:
        return None

    # Only O(N) integers cross to the host at setup. Keeping the complete
    # edge table on the GPU avoids starting a general-purpose GPU sort.
    labels = label.cpu().numpy()
    ids = np.arange(n, dtype=np.int32)
    first = np.full(n, n, dtype=np.int32)
    np.minimum.at(first, labels, ids)
    owners = first[labels]
    split = info[6] > info[4]
    if split and precision != "fp64":
        # Bound the number of weighted gradients landing on one fp32 row.
        order = np.argsort(owners, kind="stable")
        rows = owners[order]
        start = np.maximum.accumulate(np.where(np.r_[True, rows[1:] != rows[:-1]], ids, 0))
        owners[order] = order[ids - (ids - start) % 128]
    roots = ids[owners == ids]
    inv = (owners == ids).cumsum(dtype=np.int32)[owners] - 1
    sizes = np.bincount(inv)
    degrees = np.diff(off.cpu().numpy())[roots]
    dest = np.r_[np.int32(0), degrees.cumsum(dtype=np.int32)]
    edges = int(dest[-1])
    if not edges:
        return None

    def upload(a):
        return torch.as_tensor(a, device=dev)

    src = torch.empty(edges, device=dev, dtype=torch.int32)
    dst = torch.empty_like(src)
    vec = torch.empty((edges, 3), device=dev, dtype=torch.float64)
    pack = (off, upload(roots), upload(inv), upload(dest), direction, nbr, magnitudes, src, dst, vec)
    _core._repeated_axis_compact(len(roots), *(x.data_ptr() for x in pack), stream)
    if pitch is not None:
        # Only the classifier works in integer units. Restore Angstroms
        # before passing the representative vectors to the engine.
        vec.mul_(pitch)
    inputs = (upload(np.zeros((len(roots), 3))), upload(species.cpu().numpy()[roots]),
              upload(np.zeros(len(roots), dtype=np.int32)), src, dst, vec)
    uniform = bool((sizes == sizes[0]).all())
    scale = int(sizes[0]) if uniform else 1
    weights = None if uniform else upload(sizes.astype(np.float64))
    inverse = pack[2]
    if split:
        # Force support is four hops. Several sixth-round representatives
        # can contribute to one force, in canonical root order.
        _, force_index, population = np.unique(fourth.cpu().numpy(), return_inverse=True, return_counts=True)
        groups = force_index[roots]
        order = upload(np.argsort(groups, kind="stable").astype(np.int32))
        starts = upload(np.r_[np.int32(0), np.bincount(groups).cumsum(dtype=np.int32)])
        mass = upload(population / scale)
        force_index = upload(force_index.astype(np.int32))
    else:
        order = starts = None
        force_index = inverse
        mass = None if uniform else upload(sizes.astype(np.float64))
    return _Plan(inputs, next_graph_version(), weights, scale, inverse, order, starts, force_index, mass)


class Repeated:
    """One graph-local classification, reused only after exact content checks."""

    def __init__(self, *, automatic, species):
        self.automatic = automatic
        # A random alloy can have perfectly periodic coordinates. Check
        # for a short motif before trying the first call. Prefer the host
        # input to avoid a device sync. This is only a scheduling hint:
        # the classifier always uses the current species for every atom.
        self.early = automatic and len(species) >= _FIRST_CALL
        if self.early:
            sample = species[:96]
            sample = sample.tolist() if hasattr(sample, "tolist") else list(sample)
            self.early = any(sample[k:] == sample[:-k] for k in range(1, 33))
        self.ready = False
        self.grid_tested = False
        self.previous = None
        self.seen = 0
        self.changed = None
        self.plan = None
        self.snapshot = None
        self.version = None

    def _disable(self, graph):
        # An automatic miss stays on the ordinary path until the caller
        # prepares a new graph. Moving inputs pay no per-step device checks.
        self.plan = self.snapshot = self.previous = self.changed = None
        graph._repeated = None

    def _stable(self, x, n):
        if isinstance(x, np.ndarray):
            if x.dtype != np.float64 or x.shape != (n, 3):
                return False
            if self.previous is None:
                self.previous = x.copy()
            elif not isinstance(self.previous, np.ndarray) or not np.array_equal(self.previous, x):
                return False
        elif isinstance(x, torch.Tensor) and x.is_cuda and x.shape == (n, 3) and x.dtype == torch.float64:
            # Admission only. Avoid lazy loading a device comparison kernel.
            # Subsequent hits compare every field on device in a single launch.
            return self._stable(x.detach().cpu().numpy(), n)
        else:
            return False
        self.seen += 1
        return True

    def evaluate(self, model, graph, forces, virial, node_energy):
        n, e = len(graph.positions), len(graph.sender)
        if not (graph.n_systems == 1 and 512 <= n <= 2**20 and 0 < e < 2**29
                and model.engine._repeated_allowed and model.dispersion is None
                and not model.takes_system_inputs and model._hx_id is None and model._head_id is None
                and model.r_max == 6.0 and " ".join(op.op for op in model.program.ops) in (_MP, _MPA)):
            return None
        x = graph.positions
        if self.automatic and not self.ready:
            if not self._stable(x, n):
                self._disable(graph)
                return None
            # Only certified regular grids can bypass the reuse delay.
            if self.seen < (3 if n >= 16384 else 5 if n >= 4096 else 8):
                if self.seen != 1 or not self.early:
                    return None
                # Reject common rattled inputs before a host-to-device copy.
                # This sample can only veto the early attempt. The CUDA
                # check still verifies every coordinate and every shift.
                sample = self.previous[:32]
                if (sample < 0).any() or ((sample > 0) & (sample < 0.5)).any():
                    self.grid_tested = True
                    return None
            else:
                self.previous = None
                self.ready = True
        with torch.cuda.device(model._cuda_index()), torch.no_grad():
            try:
                out = self._evaluate(model, graph, n, e, forces, virial, node_energy)
            except torch.cuda.OutOfMemoryError:
                if not self.automatic:
                    raise
                out = None
            if out is _WAIT:
                return None
            if self.automatic and out is None:
                self._disable(graph)
            return out

    def _evaluate(self, model, g, n, e, forces, virial, node_energy):
        dev = torch.device("cuda", model._cuda_index())
        fields = (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)
        shapes = ((n, 3), (n,), (n,), (e,), (e,), (e, 3))
        arrays = []
        for a, shape in zip(fields, shapes):
            dtype = torch.float64 if len(shape) == 2 else torch.int32
            if not isinstance(a, torch.Tensor):
                a = torch.as_tensor(np.ascontiguousarray(a, dtype=np.float64 if len(shape) == 2 else np.int32),
                                    device=dev)
            if (a.device != dev or a.dtype != dtype or a.shape != shape or a.layout != torch.strided or
                    not a.is_contiguous() or a.is_neg() or a.is_conj()):
                return None
            arrays.append(a)

        # A version alone says nothing about coordinates, cell shifts or in-place
        # edits through another view. Compare actual values, including topology.
        key = (g.version, model._cuda_index(), len(model.atomic_numbers), model.precision, n, e)
        if self.snapshot is not None and key == self.version:
            _core._repeated_changed(n, e, *(x.data_ptr() for x in (*arrays, *self.snapshot)),
                                    self.changed.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if not self.changed.item():
                if self.plan is None:
                    return None
                return self.plan.compute(model, forces, virial, node_energy)
        if self.automatic and self.snapshot is not None:
            return None
        self.plan = self.snapshot = None
        # Reserve space for classification scratch and the saved inputs.
        if self.automatic and torch.cuda.mem_get_info(dev)[0] < 160 * e + 512 * n + (256 << 20):
            return None
        # Always snapshot the original arrays, including all low bits.
        pos, species, system, sender, receiver, shifts = arrays
        pitch = None
        if not self.automatic or not self.grid_tested:
            self.grid_tested = True
            grid = _lattice(pos, sender, receiver, shifts)
            if grid is not None:
                pos, shifts, pitch = grid
            elif self.automatic and not self.ready:
                # Keep the delayed exact classifier for defects and skew cells.
                return _WAIT
        plan = _classify(pos, species, system, sender, receiver, shifts,
                         len(model.atomic_numbers), model.precision, pitch)
        if self.automatic and (plan is None or len(plan.inputs[0]) * 4 > n or len(plan.inputs[3]) * 4 > e):
            return None
        self.ready = True
        self.previous = None
        self.changed = torch.empty((), device=dev, dtype=torch.int32)
        self.snapshot = tuple(x.clone() for x in arrays)
        self.plan = plan
        self.version = key
        if plan is None:
            return None
        return plan.compute(model, forces, virial, node_energy)


def prepare_strain(model, atoms, max_strain):
    """Freeze one reference geometry and transform only the representative vectors."""
    from dataclasses import replace

    from .neighbors import build_graph

    if (isinstance(max_strain, (bool, np.bool_)) or
            not isinstance(max_strain, (int, float, np.integer, np.floating)) or not 0 <= max_strain <= .1):
        raise ValueError("max_strain must be a real number in [0, 0.1]")
    if not np.all(atoms.pbc) or not 512 <= len(atoms) <= 2**20:
        raise ValueError("expected one periodic crystal with 512 to 1048576 atoms")
    # For every row vector r, |r F| >= (1 - ||F-I||) |r|. The
    # extra margin covers rounding in the host neighbour search.
    cutoff = model.r_max / (1 - float(max_strain)) + 1.e-9
    transform = None
    if 4096 <= len(atoms) <= 131072 and model._sm100_repeated():
        from ._crystal import prepare_basis_strain

        transform = prepare_basis_strain(model, atoms, cutoff)
    if transform is None:
        graph, *_ = build_graph([atoms], cutoff, model.species_of)
        ref = model.device_graph(graph, repeated=True)
        # Ask the ordinary explicit classifier to check the model, topology
        # and geometry. A miss must never reuse a previous graph's plan.
        ref._repeated.evaluate(model, ref, False, False, False)
        plan = ref._repeated.plan
        if plan is None:
            raise ValueError("a groupable CUDA crystal and a supported MP-0 or MPA-0 program are required")
        vectors = plan.inputs[-1]

    def evaluate(F, *, forces=True, virial=True, node_energy=False):
        matrix = np.asarray(F)
        if matrix.shape != (3, 3) or matrix.dtype.kind not in "fiu":
            raise ValueError("expected a real 3 by 3 deformation matrix")
        matrix = np.ascontiguousarray(matrix, dtype=np.float64)
        if (not np.isfinite(matrix).all() or
                np.linalg.norm(matrix - np.eye(3), ord=2) > max_strain + 1.e-14):
            raise ValueError("nonfinite deformation or strain exceeds max_strain")
        if model.dispersion is not None or not model.engine._repeated_allowed:
            raise ValueError("the model no longer supports repeated environments")
        if transform is not None:
            return transform(matrix, forces, virial, node_energy)
        # Equality of directed edge vectors survives any common linear
        # transformation. Topology, multiplicity and force lifting stay fixed.
        with torch.cuda.device(vectors.device), torch.no_grad():
            current = vectors @ torch.as_tensor(matrix, device=vectors.device)
            transformed = replace(plan, inputs=(*plan.inputs[:-1], current))
            return transformed.compute(model, forces, virial, node_energy)

    return evaluate
