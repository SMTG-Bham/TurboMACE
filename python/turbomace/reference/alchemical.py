"""Training-free alchemical interpolation on a fixed structure (Nam et al., arXiv:2404.10746)."""

import operator
from functools import cached_property
from itertools import product
from typing import NamedTuple

import numpy as np
import torch
from ase.data import atomic_numbers

from .._stress import stress_volume
from ..neighbors import build_graph
from .executor import ReferenceExecutor


class _WeightedMessages(ReferenceExecutor):
    def op_radial(self, op, V, **kwargs):
        # Weight each edge after its networks, before pooling either messages or learned neighbour densities.
        return super().op_radial(op, V, **kwargs) * self.edge_weights[:, None]

    def op_edge_mlp(self, op, V, **kwargs):
        # Attention blocks: the edge network reads the sender's and receiver's features unweighted; its output, the
        # message weights, is weighted like a radial network's (mace-torch applies its cutoff at the same place).
        return super().op_edge_mlp(op, V, **kwargs) * self.edge_weights[:, None]

    def op_zbl(self, op, V, **kwargs):
        # The node readout already weights the half-pair at a mixed receiver.
        return super().op_zbl(op, V, edge_weights=self.edge_weights, **kwargs)


def _check_program(program):
    meta = program.meta
    if (meta.get("model_class") not in ("MACE", "ScaleShiftMACE") or meta.get("num_interactions") != 2
            or meta.get("program_heads") or meta.get("embedding")):
        raise ValueError("alchemical evaluation requires a two-interaction, single-head MACE or ScaleShiftMACE "
                         "program without auxiliary embeddings")
    allowed = {"embed", "radial", "linear", "elem_linear", "conv", "symcon", "add", "act", "gate", "energy",
               "edge_sum", "node_div", "zbl", "edge_mlp"}
    unsupported = sorted({op.op for op in program.ops} - allowed)
    if unsupported:
        raise ValueError(f"unsupported alchemical operations: {', '.join(unsupported)}")
    radial = {op.output: op for op in program.ops if op.op == "radial"}
    conv = [op for op in program.ops if op.op == "conv"]
    # Attention blocks (RealAgnosticAttResidualInteractionBlock): message weights from an edge network over
    # [basis(r), down[sender], down[receiver]], read only by their block's convolution.
    edge_mlp = {op.output for op in program.ops if op.op == "edge_mlp"}
    for op in program.ops:
        if op.op == "edge_mlp" and (len(op.inputs) != 3 or op.inputs[0] != "r"):
            raise ValueError("alchemical edge_mlp requires the distance and two node projections")
        reads = [name for name in op.inputs if name in edge_mlp]
        if reads and not (op.op == "conv" and reads == [op.inputs[2]]):
            raise ValueError("alchemical edge_mlp outputs may only be convolution message weights")
    if len(conv) != 2 or any(op.inputs[2] not in radial and op.inputs[2] not in edge_mlp for op in conv):
        raise ValueError("alchemical evaluation requires two convolutions with radial message weights")
    density_cols = {(name, group["col"]): bool(group.get("pair_inputs")) for name, op in radial.items()
                    for group in op.attrs["groups"] if group.get("post") == "tanh_sq" and group.get("ncol") == 1}
    # NonLinear packs each pair-conditioned message network immediately before its pair-conditioned density.
    pair_messages = {(name, group["col"] + group["ncol"]): (op, g) for name, op in radial.items()
                     for g, group in enumerate(op.attrs["groups"])
                     if group.get("pair_inputs") and group.get("post") == "none"}
    paired_densities = {key for key, paired in density_cols.items() if paired}
    if not paired_densities <= set(pair_messages):
        raise ValueError("alchemical pair-conditioned messages require a companion nonlinear density")
    for key, (op, g) in pair_messages.items():
        # A folded first attention block has no companion density: one table (linear_down of the species
        # embedding) feeds both ends of the edge, where NonLinear has separate source and target embeddings.
        if key not in paired_densities and not np.array_equal(program.tensors[op.params[f"g{g}_src"]],
                                                              program.tensors[op.params[f"g{g}_tgt"]]):
            raise ValueError("alchemical pair-conditioned messages require a companion nonlinear density")
    densities = {}
    for op in program.ops:
        if op.op == "edge_sum":
            if len(op.inputs) != 1 or (op.inputs[0], op.attrs.get("col")) not in density_cols:
                raise ValueError("alchemical edge_sum requires a learned radial density column")
            densities[op.output] = density_cols[op.inputs[0], op.attrs["col"]]
        elif op.op == "node_div":
            coefficients = (op.attrs.get("a"), op.attrs.get("b"))
            if len(op.inputs) != 2 or op.inputs[1] not in densities:
                raise ValueError("alchemical node_div requires a learned radial density")
            if not all(isinstance(c, (int, float)) and np.isfinite(c) for c in coefficients):
                raise ValueError("alchemical node_div requires finite density coefficients")
            if not densities[op.inputs[1]] and coefficients != (1, 1):
                raise ValueError("alchemical node_div requires the one-plus-density normalisation")


def _atomic_number(element):
    if isinstance(element, str):
        if element not in atomic_numbers:
            raise ValueError(f"unknown element {element!r}")
        return atomic_numbers[element]
    return operator.index(element)


class _StateGraph(NamedTuple):
    parent: torch.Tensor
    species: torch.Tensor
    node_state: torch.Tensor
    edges: torch.Tensor
    shifts: torch.Tensor
    edge_state: torch.Tensor
    batch: torch.Tensor


class AlchemicalStructure:
    """The compositional states of one structure (Nam et al., equations 4 and 5), shared by
    :class:`AlchemicalReference` and the native :class:`turbomace.alchemical.Alchemical`."""

    @torch.inference_mode(False)
    def __init__(self, program, atoms, *, reference_element, candidates, max_joint_states=256):
        _check_program(program)
        self._max_joint_states = operator.index(max_joint_states)
        if self._max_joint_states < 1:
            raise ValueError("max_joint_states must be positive")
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

        self._sender, self._receiver = np.asarray(graph.sender), np.asarray(graph.receiver)
        self._images = np.asarray(graph.shifts)
        self._ordinary, self._sites = np.flatnonzero(~mixed), np.flatnonzero(mixed)
        self._ordinary_species = np.array([ztable[z] for z in atoms.numbers[self._ordinary]], dtype=int)
        self._candidate_species = np.array([ztable[z] for z in candidates])
        self._mixed = mixed
        self._program = program
        choices = np.broadcast_to(np.arange(len(candidates))[:, None], (len(candidates), len(self._sites)))
        self._shared_graph = self._state_graph(choices)

    def _state_graph(self, choices):
        """Expand the physical edges for each compositional state (one row of candidate indices)."""
        ordinary, sites = self._ordinary, self._sites
        sender, receiver = self._sender, self._receiver
        parent = torch.tensor(np.r_[ordinary, np.tile(sites, len(choices))])
        species = torch.tensor(np.r_[self._ordinary_species, self._candidate_species[choices].ravel()])
        node_state = torch.tensor(np.r_[np.zeros(len(ordinary), dtype=int),
                                        np.repeat(np.arange(1, len(choices) + 1), len(sites))])
        # Equation 4: ordinary nodes and ordinary--ordinary edges are shared across states.
        lookup = np.empty(len(self._mixed), dtype=int)
        lookup[ordinary] = np.arange(len(ordinary))
        shared = ~self._mixed[sender] & ~self._mixed[receiver]
        edges = [np.stack((lookup[sender[shared]], lookup[receiver[shared]]))]
        shifts = [self._images[shared]]
        weight_state = [np.zeros(np.count_nonzero(shared), dtype=int)]
        src, dst = sender[~shared], receiver[~shared]
        other_shifts = self._images[~shared]
        sends_to_ordinary = ~self._mixed[dst]
        for state in range(len(choices)):
            lookup[sites] = len(ordinary) + state * len(sites) + np.arange(len(sites))
            edges.append(np.stack((lookup[src], lookup[dst])))
            shifts.append(other_shifts)
            # Equation 5: only an alchemical sender at an ordinary receiver carries a fractional weight.
            weight_state.append(np.where(sends_to_ordinary, state + 1, 0))
        return _StateGraph(parent, species, node_state, torch.tensor(np.concatenate(edges, axis=1)),
                           torch.tensor(np.concatenate(shifts), dtype=torch.float64) @ self._cell,
                           torch.tensor(np.concatenate(weight_state)), torch.zeros_like(parent))

    @cached_property
    def _independent_states(self):
        count = self._n_states ** len(self._sites)
        if count > self._max_joint_states:
            raise ValueError(f"site-specific fractions require {self._n_states}**{len(self._sites)} joint states, exceeding "
                             f"max_joint_states={self._max_joint_states}")
        choices = np.array(list(product(range(self._n_states), repeat=len(self._sites))))
        graph = self._shared_graph if len(self._sites) == 1 else self._state_graph(choices)
        return torch.tensor(choices), graph

    def _fractions(self, fractions):
        values = np.asarray(fractions, dtype=np.float64)
        if values.shape not in ((self._n_states,), (len(self._sites), self._n_states)):
            raise ValueError("fractions must have one value per candidate or one such row per mixed site")
        if (not np.isfinite(values).all() or np.any(values < 0)
                or not np.allclose(values.sum(axis=-1), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("fractions must be finite, nonnegative and sum to one in each row")
        return values

    def _state_weights(self, fractions):
        """The graph for ``fractions`` (a float64 tensor) and the weight of each state, index 0 the ordinary one."""
        graph = self._shared_graph
        state_fractions = fractions
        if fractions.ndim == 2:
            choices, graph = self._independent_states
            state_fractions = fractions[torch.arange(len(self._sites)), choices].prod(dim=1)
        return graph, torch.cat((fractions.new_ones(1), state_fractions))


class AlchemicalReference(AlchemicalStructure):
    """Prepare one ASE structure for CPU fp64 composition scans with an exported MACE program.

    All atoms of ``reference_element`` share ``candidates``, an ordered sequence of element symbols or atomic
    numbers. The physical geometry is copied at construction. Reuse :meth:`compute` for new fractions.
    Independent per-site fractions expand to one joint state per assignment of candidates to sites.
    ``max_joint_states`` bounds this expansion before allocation.
    """

    @torch.inference_mode(False)
    def __init__(self, program, atoms, **kwargs):
        super().__init__(program, atoms, **kwargs)
        self._consts = ReferenceExecutor(program).consts

    def compute(self, fractions):
        """Return energy (eV), forces on physical atoms (eV/Å), stress (eV/Å³), and ``dE_dlambda`` (eV).

        A vector gives the shared fractions. A matrix assigns one row to each mixed site in ASE atom order.
        Each row is in candidate order and sums to one. Derivatives have the same shape as the input and
        are unprojected. Within each row, transferring fraction from i to j gives derivative g[j] - g[i].
        """
        values = self._fractions(fractions)
        with torch.inference_mode(False), torch.enable_grad():
            fractions = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            graph, weights = self._state_weights(fractions)
            positions = self._positions.clone().requires_grad_(True)
            strain = positions.new_zeros((3, 3), requires_grad=True)
            sym = (strain + strain.T) * 0.5
            ex = _WeightedMessages(self._program, consts=self._consts, node_energy=True)
            ex.edge_weights = weights[graph.edge_state]
            ex.energy((positions + positions @ sym)[graph.parent], graph.species, graph.edges,
                      graph.shifts + graph.shifts @ sym, graph.batch, 1)
            energy = ex.aux["node_energy"] @ weights[graph.node_state]
            grad_pos, grad_strain, grad_lambda = torch.autograd.grad(energy, (positions, strain, fractions))
        stress = grad_strain.numpy() / self._volume if self._volume else np.zeros((3, 3))
        return {"energy": energy.item(), "forces": -grad_pos.numpy(), "stress": stress,
                "dE_dlambda": grad_lambda.numpy()}
