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

from . import _core
from ._graph_version import next_graph_version

_MP = "embed radial elem_linear linear conv linear symcon linear add elem_linear " \
      "linear conv linear symcon linear add linear linear act linear energy"
_MPA = "embed radial zbl linear conv linear edge_sum node_div elem_linear symcon linear " \
       "elem_linear linear conv linear edge_sum node_div symcon linear add linear linear act linear energy"
_EMPTY = np.empty(0, np.float64)


@dataclass
class _Plan:
    inputs: tuple
    version: int
    weights: tuple | None
    scale: int
    inverse: torch.Tensor
    order: torch.Tensor | None
    lengths: torch.Tensor | None
    force_index: torch.Tensor
    mass: torch.Tensor | None

    def compute(self, model, forces, virial, node_energy):
        # Uniform populations need no weighted engine or temporary weight buffers.
        try:
            if self.weights is not None:
                model.engine.set_alchemical_weights(*self.weights)
            out = model.compute_torch(*self.inputs, 1, version=self.version, forces=forces, virial=virial,
                                      node_energy=node_energy, check_geometry=True)
            if self.scale != 1:
                out["energy"].mul_(self.scale)
                if virial:
                    out["dE_dstrain"].mul_(self.scale)
            if forces:
                f = out["forces"]
                if self.order is not None:
                    # Reduce in canonical root order, including in deterministic mode.
                    f = torch.segment_reduce(f.index_select(0, self.order), "sum", lengths=self.lengths, unsafe=True)
                if self.mass is not None:
                    f = f / self.mass[:, None]
                out["forces"] = f.index_select(0, self.force_index)
            if node_energy:
                out["node_energy"] = out["node_energy"].index_select(0, self.inverse)
            return {k: v.cpu().numpy() for k, v in out.items()}
        finally:
            if self.weights is not None:
                model.engine.set_alchemical_weights(_EMPTY, _EMPTY)


def _symmetric(receiver, sender, code):
    # Collision-free keys: two 16-bit atom indices and three 10-bit components.
    # Because each biased component is in [1,1023], subtraction cannot borrow.
    src, dst = sender.long(), receiver.long()
    opposite = ((1024 << 20) + (1024 << 10) + 1024) - code
    forward = ((dst << 46) | (src << 30)) + code
    reverse = ((src << 46) | (dst << 30)) + opposite
    return torch.equal(forward.sort().values, reverse.sort().values)


def _classify(pos, species, system, sender, receiver, shifts, n_species, precision):
    n, dev = len(pos), pos.device
    # Validate every index before passing raw device pointers to the row kernels.
    valid = ((sender >= 0) & (sender < n) & (receiver >= 0) & (receiver < n)).all()
    valid &= ((species >= 0) & (species < n_species) & (system == 0)).all()
    if not valid.item():
        raise ValueError("invalid atom, species or system index in repeated graph")
    if not pos.isfinite().all().item():
        return None
    receiver, order = torch.sort(receiver)
    sender = sender.index_select(0, order)
    shifts = shifts.index_select(0, order)
    ids = torch.arange(n + 1, dtype=torch.int32, device=dev)
    off = torch.searchsorted(receiver, ids, out_int32=True)
    cap = 1 << (2 * n).bit_length()
    slots = torch.empty(cap, dtype=torch.int32, device=dev)
    status = torch.empty(7, dtype=torch.int32, device=dev)
    direction, nbr = torch.empty_like(sender), torch.empty_like(sender)
    temp, label, fourth = (torch.empty_like(species) for _ in range(3))
    pack = (off, sender, pos, shifts, species, direction, nbr, slots, temp, label, fourth, status)
    _core._repeated_classes(n, cap, *(x.data_ptr() for x in pack), torch.cuda.current_stream().cuda_stream)
    info = status.tolist()
    if info[0] or 10 * info[1] >= 9 * n or 2 * info[6] >= n:
        return None
    if not _symmetric(receiver, nbr, direction):
        return None

    # Canonical representatives remove the hash table's insertion order.
    owners = torch.full_like(label, n)
    owners.scatter_reduce_(0, label.long(), ids[:-1], "amin")
    owner = owners.index_select(0, label)
    roots, inv, size = torch.unique(owner, sorted=True, return_inverse=True, return_counts=True)
    split = info[6] > info[4]
    if split and precision != "fp64":
        # A defect can send thousands of weighted gradients to a single
        # fp32 row. Keep one real representative per 128 members instead.
        # The fourth-round force groups and all directed edge vectors stay exact.
        perm = torch.argsort(inv, stable=True)
        starts = size.cumsum(0) - size
        rows = inv[perm]
        bucket = (torch.arange(n, device=dev) - starts[rows]) // 128
        key = torch.empty_like(inv)
        key[perm] = rows * n + bucket
        _, inv, size = torch.unique(key, sorted=True, return_inverse=True, return_counts=True)
        roots = torch.full_like(size, n)
        roots.scatter_reduce_(0, inv, ids[:-1].long(), "amin")
        owner = roots[inv]
    select = (owner == ids[:-1]).index_select(0, receiver).nonzero().flatten()
    src = inv.index_select(0, nbr.index_select(0, select)).int()
    dst = inv.index_select(0, receiver.index_select(0, select)).int()
    codes = direction.index_select(0, select)
    vec = torch.stack([((codes >> b) & 1023) - 512 for b in (20, 10, 0)], 1).double() / 64
    inputs = (pos.new_zeros((len(roots), 3)), species.index_select(0, roots),
              torch.zeros_like(roots, dtype=torch.int32), src, dst, vec)
    sizes = size.cpu().numpy()
    uniform = bool((sizes == sizes[0]).all())
    scale = int(sizes[0]) if uniform else 1
    weights = None if uniform else (sizes.astype(np.float64), np.ones(len(src), np.float64))
    if split:
        # One fourth-round class can span several sixth-round representatives.
        _, force_index, population = torch.unique(fourth, sorted=True, return_inverse=True, return_counts=True)
        groups = force_index.index_select(0, roots)
        order = torch.argsort(groups, stable=True)
        lengths = torch.bincount(groups, minlength=len(population))
        mass = population.double() / scale
    else:
        order = lengths = None
        force_index = inv
        mass = None if uniform else size.double()
    return _Plan(inputs, next_graph_version(), weights, scale, inv, order, lengths, force_index, mass)


class Repeated:
    """One graph-local classification, reused only after exact content checks."""

    def __init__(self):
        self.plan = None
        self.snapshot = None
        self.version = None

    def evaluate(self, model, graph, forces, virial, node_energy):
        n, e = len(graph.positions), len(graph.sender)
        if not (graph.n_systems == 1 and 1024 <= n <= 65535 and 0 < e < 2**29
                and model.engine._repeated_allowed and model.dispersion is None
                and not model.takes_system_inputs and model._hx_id is None and model._head_id is None
                and model.r_max == 6.0 and " ".join(op.op for op in model.program.ops) in (_MP, _MPA)):
            return None
        # Host updates are common in MD. A few coordinates can rule out a
        # common lattice before a device transfer. Acceptance still requires
        # every directed edge vector to pass the exact CUDA check.
        x = graph.positions
        if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.shape == (n, 3):
            delta = (x[1:5] - x[:1]) * 64
            if not np.array_equal(delta, np.trunc(delta)):
                self.plan = self.snapshot = None
                return None
        with torch.cuda.device(model._cuda_index()), torch.no_grad():
            return self._evaluate(model, graph, n, e, forces, virial, node_energy)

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
        key = (g.version, model._cuda_index(), len(model.atomic_numbers), model.precision)
        if self.snapshot is None or key != self.version or not all(
                torch.equal(x, old) for x, old in zip(arrays, self.snapshot)):
            self.plan = self.snapshot = None
            # A necessary condition for the lattice encoding. Reject moving
            # off-grid frames before sorting or allocating edge-sized scratch.
            pos, _, _, sender, receiver, shifts = arrays
            s, r = sender[:32], receiver[:32]
            if not ((s >= 0) & (s < n) & (r >= 0) & (r < n)).all().item():
                raise ValueError("invalid atom index in repeated graph")
            v = (pos.index_select(0, r) - pos.index_select(0, s) + shifts[:32]) * 64
            if not torch.equal(v, v.trunc()):
                return None
            plan = _classify(*arrays, len(model.atomic_numbers), model.precision)
            self.snapshot = tuple(x.clone() for x in arrays)
            self.plan = plan
            self.version = key
        if self.plan is None:
            return None
        return self.plan.compute(model, forces, virial, node_energy)
