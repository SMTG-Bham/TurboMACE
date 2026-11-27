"""Training-free alchemical interpolation on a fixed structure (Nam et al., arXiv:2404.10746)."""

import operator

import numpy as np
import torch
from ase.data import atomic_numbers

from .._stress import stress_volume
from ..neighbors import build_graph
from .executor import ReferenceExecutor


class _WeightedMessages(ReferenceExecutor):
    def op_radial(self, op, V, **kwargs):
        # Every supported convolution is linear in these radial coefficients before summing over edges.
        return super().op_radial(op, V, **kwargs) * self.edge_weights[:, None]


def _check_program(program):
    meta = program.meta
    if (meta.get("model_class") not in ("MACE", "ScaleShiftMACE") or meta.get("num_interactions") != 2
            or meta.get("program_heads") or meta.get("embedding")):
        raise ValueError("alchemical evaluation requires a two-interaction, single-head MACE or ScaleShiftMACE "
                         "program without auxiliary embeddings")
    allowed = {"embed", "radial", "linear", "elem_linear", "conv", "symcon", "add", "act", "gate", "energy"}
    unsupported = sorted({op.op for op in program.ops} - allowed)
    if unsupported:
        raise ValueError(f"unsupported alchemical operations: {', '.join(unsupported)}")
    radial = {op.output for op in program.ops if op.op == "radial"}
    conv = [op for op in program.ops if op.op == "conv"]
    if len(conv) != 2 or any(op.inputs[2] not in radial for op in conv):
        raise ValueError("alchemical evaluation requires two convolutions with radial message weights")


def _atomic_number(element):
    if isinstance(element, str):
        if element not in atomic_numbers:
            raise ValueError(f"unknown element {element!r}")
        return atomic_numbers[element]
    return operator.index(element)


class AlchemicalReference:
    """Prepare one ASE structure for CPU fp64 composition scans with an exported MACE program.

    All atoms of ``reference_element`` share ``candidates``, an ordered sequence of element symbols or atomic
    numbers. The physical geometry is copied at construction. Reuse :meth:`compute` for new fractions.
    """

    @torch.inference_mode(False)
    def __init__(self, program, atoms, *, reference_element, candidates):
        _check_program(program)
        target = _atomic_number(reference_element)
        if isinstance(candidates, str):
            raise ValueError("pass candidates as a sequence of elements")
        candidates = tuple(_atomic_number(z) for z in candidates)
        if len(candidates) < 2 or len(set(candidates)) != len(candidates):
            raise ValueError("at least two distinct candidate elements are required")
        mixed = atoms.numbers == target
        if not mixed.any():
            raise ValueError("reference element is absent from the structure")
        ztable = {z: i for i, z in enumerate(program.meta["atomic_numbers"])}
        for z in set(atoms.numbers[~mixed]) | set(candidates):
            if z not in ztable:
                raise ValueError(f"element {z} is absent from the program's element table")
        # Build on the physical structure, before creating any coincident alchemical nodes.
        graph, cells, pbcs = build_graph([atoms], program.meta["r_max"], lambda z: z, images=True)
        self._positions = torch.tensor(graph.positions, dtype=torch.float64)
        self._cell = torch.tensor(cells[0], dtype=torch.float64)
        self._volume = stress_volume(cells[0], pbcs[0])
        self._n_states = len(candidates)

        sender, receiver = np.asarray(graph.sender), np.asarray(graph.receiver)
        ordinary, sites = np.flatnonzero(~mixed), np.flatnonzero(mixed)
        self._parent = torch.tensor(np.r_[ordinary, np.tile(sites, len(candidates))])
        self._species = torch.tensor([ztable[z] for z in atoms.numbers[ordinary]]
                                     + [ztable[z] for z in candidates for _ in sites])
        self._node_state = torch.tensor(np.r_[np.zeros(len(ordinary), dtype=int),
                                              np.repeat(np.arange(1, len(candidates) + 1), len(sites))])
        # Equation 4: non-alchemical nodes are shared. Every other edge belongs to one compositional state.
        lookup = np.empty(len(atoms), dtype=int)
        lookup[ordinary] = np.arange(len(ordinary))
        shared = ~mixed[sender] & ~mixed[receiver]
        physical_edges = np.flatnonzero(~shared)
        edges = [np.stack((lookup[sender[shared]], lookup[receiver[shared]]))]
        shifts = [np.asarray(graph.shifts)[shared]]
        weight_state = [np.zeros(np.count_nonzero(shared), dtype=int)]
        for state in range(len(candidates)):
            lookup[sites] = len(ordinary) + state * len(sites) + np.arange(len(sites))
            edges.append(np.stack((lookup[sender[physical_edges]], lookup[receiver[physical_edges]])))
            shifts.append(np.asarray(graph.shifts)[physical_edges])
            # Equation 5: only an alchemical sender at an ordinary receiver carries a fractional weight.
            weight_state.append(np.where(~mixed[receiver[physical_edges]], state + 1, 0))
        self._edges = torch.tensor(np.concatenate(edges, axis=1), dtype=torch.long)
        self._shifts = torch.tensor(np.concatenate(shifts), dtype=torch.float64) @ self._cell
        self._edge_state = torch.tensor(np.concatenate(weight_state))
        self._batch = torch.zeros(len(self._parent), dtype=torch.long)
        self._program = program
        self._consts = ReferenceExecutor(program).consts

    def compute(self, fractions):
        """Return energy (eV), forces on physical atoms (eV/Å), stress (eV/Å³), and ``dE_dlambda`` (eV).

        Fractions are in candidate order and must sum to one. The partial derivatives are unprojected.
        A fraction transfer of dx from candidate i to j has derivative dE_dlambda[j] - dE_dlambda[i].
        """
        values = np.asarray(fractions, dtype=np.float64)
        if (values.shape != (self._n_states,) or not np.isfinite(values).all() or np.any(values < 0)
                or not np.isclose(values.sum(), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("fractions must contain one finite nonnegative value per candidate and sum to one")
        with torch.inference_mode(False), torch.enable_grad():
            fractions = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            weights = torch.cat((fractions.new_ones(1), fractions))
            positions = self._positions.clone().requires_grad_(True)
            strain = positions.new_zeros((3, 3), requires_grad=True)
            sym = (strain + strain.T) * 0.5
            ex = _WeightedMessages(self._program, consts=self._consts, node_energy=True)
            ex.edge_weights = weights[self._edge_state]
            ex.energy((positions + positions @ sym)[self._parent], self._species, self._edges,
                      self._shifts + self._shifts @ sym, self._batch, 1)
            energy = ex.aux["node_energy"] @ weights[self._node_state]
            grad_pos, grad_strain, grad_lambda = torch.autograd.grad(energy, (positions, strain, fractions))
        stress = grad_strain.numpy() / self._volume if self._volume else np.zeros((3, 3))
        return {"energy": energy.item(), "forces": -grad_pos.numpy(), "stress": stress,
                "dE_dlambda": grad_lambda.numpy()}
