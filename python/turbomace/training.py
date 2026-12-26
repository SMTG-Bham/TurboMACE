"""Differentiable evaluation of a TurboMACE program for training.

:class:`TrainableProgram` evaluates a :class:`~turbomace.program.Program` with plain torch operations (the
reference executor, :mod:`turbomace.reference`) and holds the program's weights as ``torch.nn.Parameter``.
The energy is differentiable to any order with respect to positions, shifts and weights, so
``create_graph=True``, Hessians and force-matching losses work, and :meth:`TrainableProgram.to_program` writes
the trained weights back into a program that :func:`turbomace.load` turns into a fast engine.

It runs on the CPU or on CUDA tensors (``net.to("cuda", torch.float32)``, float64 or float32), evaluates the radial
MLP exactly (no splines) and is much slower than the engine: it is for training and fine-tuning, not for inference.
:func:`turbomace.torch_op.energy` takes its second derivatives from it for supported CPU and CUDA float64 ``radial="exact"`` models.
"""

from __future__ import annotations

import dataclasses
import operator
import re
from copy import deepcopy
from typing import Dict, Optional

import numpy as np
import torch

from .program import Op, Program

__all__ = ["TrainableProgram", "OneShift", "centred_energy_mse", "CompositionOffsets", "composition_counts"]

# the op kinds the training path evaluates; the polar long-range ops mix numpy into the reference executor
_OPS = {"embed", "radial", "zbl", "linear", "elem_linear", "conv", "edge_sum", "node_div", "add", "act", "edge_mlp",
        "node_input", "gate", "symcon", "energy"}
# weight roles that are constants of the architecture, not weights: the coupling coefficients of the convolution
# and of the symmetric contraction (and their integer index tables)
_FIXED_ROLES = {"conv": re.compile(r"cg_(idx|val)\d+"), "symcon": re.compile(r"(mono|uidx|uval)\d+")}
# weights stored as op attributes: the density normalisation 1 / (a rho + b) of the interaction blocks. The
# non-linear blocks' (mace-torch's trainable beta and alpha) are always parameters; the density blocks' constants
# 1 and 1 only with train_density_norm=True
_ATTR_WEIGHTS = {"node_div": ("a", "b")}
# program tensors indexed by an atom's element (or an edge end's), by op and role: with ``elements`` only the rows of
# those elements are parameters (#801). Every other tensor is shared by all elements and stays whole.
_ELEMENT_ROLES = {"embed": re.compile(r"table"), "radial": re.compile(r"g\d+_(src|tgt)"),
                  "elem_linear": re.compile(r"w\d+"), "symcon": re.compile(r"w\d+"), "energy": re.compile(r"e0")}


def _nonlinear_node_divs(program: Program) -> set:
    """Indices of the ``node_div`` ops of NonLinear interaction blocks, from the program's structure.

    The exporter emits ``gate(node_div(m1, rho) + res)`` for a NonLinear block (``a``, ``b`` are mace-torch's
    ``beta``, ``alpha``), so its ``node_div`` output is read by an ``add`` op; a density block's ``node_div``
    (constants ``a = b = 1``) feeds the linear or the product instead.
    """
    adds = {v for op in program.ops if op.op == "add" for v in op.inputs}
    return {i for i, op in enumerate(program.ops) if op.op == "node_div" and op.output in adds}


def _buffer_name(name: str) -> str:
    """A module attribute name for the program tensor ``name`` (``"linear_w "`` -> ``"linear_w_12"``)."""
    return re.sub(r"\W", "_", name)


def _strained(positions, shifts, strain, system, sender):
    """Positions and Cartesian edge shifts under a homogeneous strain per system (``strain`` ``[n_systems, 3, 3]``)."""
    atom_strain = strain[system.long()]
    return (positions + torch.einsum("ni,nij->nj", positions, atom_strain),
            shifts + torch.einsum("ei,eij->ej", shifts, atom_strain[sender.long()]))


class TrainableProgram(torch.nn.Module):
    """A program evaluated in torch with its weights as trainable parameters.

    Parameters
    ----------
    program : Program or TurboMACE
        The program, or a loaded model whose ``program`` is used. A model with a dispersion correction is
        rejected: the correction is not part of the program.
    train_e0 : bool, optional
        Whether the per-element reference energies ``e0`` are parameters (default ``False``: they are fixed, as
        mace-torch keeps its atomic energies fixed).
    train_density_norm : bool, optional
        Whether the constants ``a = b = 1`` of the density blocks' normalisation ``1 / (a rho + b)`` are parameters
        (default ``False``: they are fixed, as in mace-torch, which does not train them). The non-linear blocks'
        ``a`` and ``b`` (mace-torch's ``beta`` and ``alpha``) are always parameters.
    elements : sequence of int, optional
        Atomic numbers of the training data (the union over every structure, chosen once). Only these elements' rows
        of the per-element weights (embedding, element-dependent linears and symmetric-contraction weights, pair
        embeddings, ``e0``) are parameters, and the module runs on species renumbered to them; the other rows stay
        the program's, and :meth:`to_program` returns the full program. A graph with another element is refused.
        Default: every element is trained.
    contraction : {"projected", "reference"}, optional
        How the symmetric contraction and the convolution are evaluated: ``"projected"`` (default) multiplies the
        monomials by a dense constant map onto the weight basis and then by each atom's weights, and forms each
        convolution message by one batched product with a packed coupling table
        (:class:`~turbomace.reference.projected.ProjectedExecutor`), which keeps smaller tensors alive in the
        force graph; ``"reference"`` expands every sparse coupling, as the reference executor does. The two are the
        same function, equal to rounding.

    Attributes
    ----------
    program : Program
        The program the module was built from, with its own copy of the fixed tensors: an in-place edit of the
        given program's tensors afterwards does not reach the module (its weights are not changed by training; see
        :meth:`to_program`).
    weights : torch.nn.ParameterDict
        The trainable weights, keyed by a name derived from the program tensor's name (``"linear_w#12"`` is
        ``"linear_w_12"``); :attr:`tensor_names` maps them back.
    tensor_names : dict of str to str
        Parameter key -> program tensor name.
    attr_names : dict of str to tuple
        Parameter key -> ``(op index, attribute)`` for the weights stored as op attributes: ``a`` and ``b`` of each
        non-linear block's ``node_div`` op, and of the density blocks' with ``train_density_norm=True`` (the
        density normalisation ``1 / (a rho + b)``; key ``"node_div_<index>_a"``).
    active_numbers : list of int or None
        The selected elements (``elements``), sorted, or ``None``.
    element_shapes : dict of str to tuple
        Parameter key -> program shape of each weight held as the selected rows only. Such a parameter has the
        selected elements' rows (``e0``: their entries, per head) in place of all of them.
    element_rows : torch.Tensor
        Buffer (with ``elements``): the model element index of each selected element, saved in ``state_dict()``. A
        state with other rows is refused on loading.

    Raises
    ------
    NotImplementedError
        If the program has ops this path does not evaluate (the long-range ops of polar models).
    ValueError
        If a model with a dispersion correction is given, or ``elements`` is empty or names an element the model
        lacks.

    Notes
    -----
    The parameters are the program's tensors, a reparametrisation of the mace-torch weights the exporter read:
    e3nn's normalisation constants are folded into them and the per-element maps are expanded. The model is the
    same function and the gradients are exact for it, but optimiser settings (learning rates, weight decay) do not
    carry over from mace-torch one to one. Fixed, not trained: the coupling coefficients (``conv`` and ``symcon``
    constants), the other op attributes (scale and shift, radial basis frequencies, ZBL constants, covalent
    radii), the joint embedding's weights (evaluated in NumPy from the features) and, unless ``train_e0=True``,
    ``e0``. The density normalisation of the non-linear blocks (mace-torch's trainable ``alpha`` and ``beta``) is
    trained; the constant ``a = b = 1`` of the density blocks, which mace-torch does not train, only with
    ``train_density_norm=True``.
    """

    def __init__(self, program, *, train_e0: bool = False, train_density_norm: bool = False, elements=None,
                 contraction: str = "projected"):
        super().__init__()
        if contraction not in ("projected", "reference"):
            raise ValueError('contraction must be "projected" or "reference"')
        self.contraction = contraction
        if not isinstance(program, Program):
            if getattr(program, "dispersion", None) is not None:
                raise ValueError("the training path evaluates the program only, not the model's dispersion "
                                 "correction; pass model.program to train the MACE part")
            program = program.program
        bad = sorted({op.op for op in program.ops} - _OPS)
        if bad:
            raise NotImplementedError(f"the training path does not evaluate the ops {bad} (polar models are not "
                                      "supported)")
        self.program = program
        self._consts: dict = {}  # the executor's constants per (device, dtype), converted and copied once
        self.train_e0 = bool(train_e0)
        self.train_density_norm = bool(train_density_norm)
        self.weights = torch.nn.ParameterDict()
        self.tensor_names: Dict[str, str] = {}
        trainable = set()
        for op in program.ops:
            fixed = _FIXED_ROLES.get(op.op)
            for role, name in op.params.items():
                if fixed is not None and fixed.fullmatch(role):
                    continue
                if op.op == "energy" and role == "e0" and not self.train_e0:
                    continue
                if np.asarray(program.tensors[name]).dtype.kind != "f":
                    raise ValueError(f"weight {name} of a {op.op} op is not a floating-point tensor")
                trainable.add(name)
        for name in sorted(trainable):
            key = _buffer_name(name)
            if key in self.tensor_names:
                raise ValueError(f"program tensors {self.tensor_names[key]} and {name} map to the same key")
            self.tensor_names[key] = name
            self.weights[key] = torch.nn.Parameter(torch.tensor(np.asarray(program.tensors[name]),
                                                                dtype=torch.float64))
        # the fixed tensors are the module's own: an edit of the given program's tensors afterwards reaches no
        # device, dtype, prepared input or to_program() (the trained ones are only read for their initial values)
        trained = set(self.tensor_names.values())
        program = dataclasses.replace(program, tensors={k: (v if k in trained else np.array(v, copy=True))
                                                        for k, v in program.tensors.items()})
        self.program = program
        self._compact(program, elements)
        self.attr_names: Dict[str, tuple] = {}
        nonlinear = _nonlinear_node_divs(program)
        for index, op in enumerate(program.ops):
            if op.op == "node_div" and index not in nonlinear and not self.train_density_norm:
                continue
            for attr in _ATTR_WEIGHTS.get(op.op, ()):
                key = f"{op.op}_{index}_{attr}"
                if key in self.tensor_names:
                    raise ValueError(f"program tensor {self.tensor_names[key]} and op attribute {key} map to the "
                                     "same key")
                self.attr_names[key] = (index, attr)
                self.weights[key] = torch.nn.Parameter(torch.tensor(float(op.attrs[attr]), dtype=torch.float64))

    def _compact(self, program, elements):
        """Keep only the rows of ``elements`` of the element-indexed weights (#801).

        The executor then runs a compact program: those tensors (trainable or not) and the per-element op
        attributes (radial transform radii, ZBL charges and radii) cut to the selected elements, on species
        renumbered to them. :meth:`to_program` puts the rows back into the full tensors.
        """
        self._base = program  # the program the executor runs
        self.element_shapes: Dict[str, tuple] = {}  # key -> program shape of each compact weight
        self.active_numbers = None
        if elements is None:
            return
        numbers = [int(z) for z in program.meta["atomic_numbers"]]
        wanted = sorted({operator.index(z) for z in elements})
        missing = [z for z in wanted if z not in numbers]
        if not wanted or missing:
            raise ValueError(f"elements must be atomic numbers of the model ({numbers}); not in it: {missing}"
                             if missing else "elements must name at least one atomic number")
        rows = [numbers.index(z) for z in wanted]
        n_el = len(numbers)
        self._n_elements, self._rows = n_el, np.asarray(rows)
        self._e0 = {op.params["e0"] for op in program.ops if op.op == "energy" and "e0" in op.params}
        roles: Dict[str, set] = {}
        for op in program.ops:
            pattern = _ELEMENT_ROLES.get(op.op)
            agnostic = op.op == "symcon" and op.attrs.get("agnostic")
            for role, name in op.params.items():
                roles.setdefault(name, set()).add(pattern is not None and not agnostic
                                                  and pattern.fullmatch(role) is not None)
        tensors = dict(program.tensors)
        for name, kinds in roles.items():
            if True not in kinds:
                continue
            if kinds != {True}:  # read per element by one op and as a whole by another
                raise ValueError(f"program tensor {name} is element-indexed in one op and shared in another; "
                                 "elements= cannot select its rows")
            full = np.asarray(program.tensors[name])
            if name in self._e0:  # per element, or per head and element (heads first)
                if full.size % n_el:
                    raise ValueError(f"program tensor {name} has {full.size} entries for {n_el} elements")
                part = full.reshape(-1, n_el)[:, rows]
                tensors[name] = np.ascontiguousarray(part.reshape(-1) if full.ndim == 1 else part)
            elif full.ndim == 0 or full.shape[0] != n_el:
                raise ValueError(f"program tensor {name} has shape {full.shape}, not one row per element ({n_el})")
            else:
                tensors[name] = np.ascontiguousarray(full[rows])
        for key, name in self.tensor_names.items():
            if tensors[name] is not program.tensors[name]:
                self.element_shapes[key] = tuple(np.asarray(program.tensors[name]).shape)
                self.weights[key] = torch.nn.Parameter(torch.tensor(tensors[name], dtype=torch.float64))

        def cut(values, what):
            values = list(values)
            if len(values) != n_el:
                raise ValueError(f"{what} has {len(values)} entries for {n_el} elements")
            return [values[i] for i in rows]
        ops = []
        for op in program.ops:
            attrs = op.attrs
            transform = attrs.get("transform") if op.op in ("radial", "edge_mlp") else None
            if transform is not None and transform.get("type", "none") != "none":
                attrs = dict(attrs, transform=dict(transform, radii=cut(transform["radii"], "transform radii")))
            if op.op == "zbl":
                attrs = dict(attrs, Z=cut(attrs["Z"], "ZBL Z"), radii=cut(attrs["radii"], "ZBL radii"))
            ops.append(op if attrs is op.attrs else Op(op.op, op.inputs, op.output, attrs, op.params))
        self._base = Program(program.meta, ops, tensors)
        self.register_buffer("element_rows", torch.tensor(rows, dtype=torch.long))
        index = torch.full((n_el,), -1, dtype=torch.long)
        index[self.element_rows] = torch.arange(len(rows))
        self.register_buffer("element_index", index, persistent=False)  # model element -> compact row, or -1
        self.active_numbers = wanted
        self._register_load_state_dict_pre_hook(self._check_rows)

    def _check_rows(self, state_dict, prefix, *args):
        stored = state_dict.get(prefix + "element_rows")
        if stored is not None and not torch.equal(stored.cpu(), self.element_rows.cpu()):
            numbers = self.program.meta["atomic_numbers"]
            raise ValueError(f"the state was trained on the elements {[numbers[i] for i in stored.tolist()]}, "
                             f"this module selects {self.active_numbers}")

    def _apply(self, fn, *args, **kwargs):
        """``Module.to`` and the like: also drop the executor's constants of any other device or dtype, which would
        otherwise stay allocated. Those of the weights' device and dtype stay (a recorded
        :class:`~turbomace.training_graph.GraphedStep` reads them)."""
        out = super()._apply(fn, *args, **kwargs)
        weight = next(iter(self.weights.values()), None)
        if weight is not None:
            for key in [k for k in self._consts if k != (weight.device, weight.dtype)]:
                del self._consts[key]
        return out

    # ------------------------------------------------------------------
    def _tensors(self) -> Dict[str, torch.Tensor]:
        return {name: self.weights[key] for key, name in self.tensor_names.items()}

    def _program(self) -> Program:
        """The program with the attribute weights replaced by the parameters (ops copied where they change)."""
        base = self._base
        if not self.attr_names:
            return base
        ops = list(base.ops)
        for key, (index, attr) in self.attr_names.items():
            op = ops[index]
            if op is base.ops[index]:
                op = ops[index] = Op(op.op, op.inputs, op.output, dict(op.attrs), op.params)
            op.attrs[attr] = self.weights[key]
        return Program(base.meta, ops, base.tensors)

    def prepare_inputs(self, system, n_systems: int, features: Optional[dict] = None) -> dict:
        """The executor's per-atom inputs of a batch (joint embedding, head rows) as tensors on the weights' device
        and dtype, for :meth:`forward`'s ``inputs`` (no host copy per step, as CUDA graph capture needs, #802).

        Parameters
        ----------
        system : array_like or torch.Tensor
            System index of each atom.
        n_systems : int
            Number of systems.
        features : dict, optional
            As for :meth:`forward`.

        Returns
        -------
        dict
            Name to tensor, for ``forward(..., inputs=...)``; reusable for every batch with the same systems,
            features and heads.
        """
        from .embedding import head_rows, joint_embedding, program_heads

        weight = next(iter(self.weights.values()))
        batch_np = np.asarray(system.detach().cpu() if torch.is_tensor(system) else system).astype(np.int64)
        feats = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                 for k, v in (features or {}).items() if k != "head"}
        inputs = {"joint_embedding": joint_embedding(self.program, batch_np, int(n_systems), feats)}
        if program_heads(self.program):
            inputs["head"] = head_rows(self.program, int(n_systems), (features or {}).get("head"))[batch_np]
        return {k: (None if v is None else
                    torch.as_tensor(np.ascontiguousarray(v), device=weight.device,
                                    dtype=weight.dtype if np.issubdtype(np.asarray(v).dtype, np.floating) else None))
                for k, v in inputs.items()}

    def _system_inputs(self, n_systems: int, features: Optional[dict] = None) -> Optional[dict]:
        """The executor's inputs as one row per system (heads; a joint embedding whose features are all per
        system), on the weights' device and dtype, or ``None`` when an input is per atom. Gathering a batch's rows by
        its ``system`` gives :meth:`prepare_inputs` of that batch, whatever its atoms' order (#802)."""
        from .embedding import graph_embedding, head_rows, per_system, program_heads

        if self.program.meta.get("embedding") and not per_system(self.program):
            return None
        weight = next(iter(self.weights.values()))
        feats = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                 for k, v in (features or {}).items() if k != "head"}
        rows = {"joint_embedding": graph_embedding(self.program, int(n_systems), feats)}
        if program_heads(self.program):
            rows["head"] = head_rows(self.program, int(n_systems), (features or {}).get("head"))
        return {k: (None if v is None else
                    torch.as_tensor(np.ascontiguousarray(v), device=weight.device,
                                    dtype=weight.dtype if np.issubdtype(np.asarray(v).dtype, np.floating) else None))
                for k, v in rows.items()}

    def forward(self, positions, species, system, sender, receiver, shifts, n_systems: int, *,
                features: Optional[dict] = None, inputs: Optional[dict] = None) -> torch.Tensor:
        """Per-system energies, differentiable to any order with respect to positions, shifts and weights.

        Parameters
        ----------
        positions : torch.Tensor
            Atom positions ``(N, 3)`` in Angstrom, on the weights’ device and dtype (CPU or CUDA, float64 or float32).
        species, system, sender, receiver : torch.Tensor
            Model element index and system index of each atom, and edge sender and receiver atoms; integer tensors
            on the weights’ device (the graph of :func:`turbomace.torch_op.energy`).
        shifts : torch.Tensor
            Cartesian edge shift vectors ``(E, 3)`` in Angstrom, matching the positions’ dtype and device. They may require gradients
            (strain derivatives: stress or virial losses).
        n_systems : int
            Number of systems.
        features : dict, optional
            Joint-embedding features (fixed inputs) and, for a program with several heads, ``"head"``: as in
            :meth:`~turbomace.model.TurboMACE.compute_torch`.
        inputs : dict, optional
            :meth:`prepare_inputs` of this batch, used instead of ``features``: the call then copies nothing to or
            from the host.

        Returns
        -------
        torch.Tensor
            Energies ``(n_systems,)`` in eV, with the weights’ dtype.

        Raises
        ------
        TypeError, ValueError
            If a tensor has the wrong device, dtype or shape, or ``n_systems`` is not a nonnegative
            integer.
        """
        from .embedding import head_rows, joint_embedding, program_heads
        from .reference.executor import ReferenceExecutor
        from .reference.projected import ProjectedExecutor

        if isinstance(n_systems, (bool, np.bool_)) or not isinstance(n_systems, (int, np.integer)) or n_systems < 0:
            raise TypeError("n_systems must be a nonnegative host integer")
        n_systems = int(n_systems)
        weight = next(iter(self.weights.values()))
        dtype, device = weight.dtype, weight.device
        for name, value, kind in (("positions", positions, "f"), ("shifts", shifts, "f"), ("species", species, "i"),
                                  ("system", system, "i"), ("sender", sender, "i"), ("receiver", receiver, "i")):
            if not torch.is_tensor(value):
                raise TypeError(f"{name} must be a torch.Tensor")
            if value.device != device:
                raise ValueError(f"the weights are on {device} (move them with .to()): {name} is on {value.device}")
            if kind == "f" and value.dtype != dtype:
                raise TypeError(f"{name} must be {str(dtype).replace('torch.', '')}, the dtype of the weights "
                                "(cast them with .to())")
            if kind == "i" and (value.dtype.is_floating_point or value.dtype.is_complex or value.dtype == torch.bool):
                raise TypeError(f"{name} must be an integer tensor")
        n, e = positions.shape[0], sender.shape[0]
        if positions.shape != (n, 3) or shifts.shape != (e, 3) or species.shape != (n,) or system.shape != (n,) \
                or receiver.shape != (e,):
            raise ValueError("expected positions (N, 3), species and system (N,), sender and receiver (E,) and "
                             "shifts (E, 3)")
        species = species.long()
        poison = None
        if self.active_numbers is not None and device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # a recorded step (GraphedStep) cannot raise or read the host: a system with an element outside
            # elements= gets a NaN energy instead (and no wrong row: the index is clamped)
            compact = self.element_index[species]
            poison = compact < 0
            species = compact.clamp(min=0)
        elif self.active_numbers is not None:  # renumber to the compact rows
            compact = self.element_index[species]
            if bool((compact < 0).any()):
                numbers = self.program.meta["atomic_numbers"]
                present = sorted({numbers[i] for i in torch.unique(species).tolist()})
                raise ValueError(f"the graph has elements {present}; this module trains only "
                                 f"{self.active_numbers} (elements=): build it with the union of the elements of "
                                 "every structure")
            species = compact
        program = self.program
        batch = system.long()
        if inputs is None:
            batch_np = batch.cpu().numpy()
            feats = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                     for k, v in (features or {}).items() if k != "head"}
            inputs = {"joint_embedding": joint_embedding(program, batch_np, n_systems, feats)}
            if program_heads(program):
                inputs["head"] = head_rows(program, n_systems, (features or {}).get("head"))[batch_np]
        elif features is not None:
            raise ValueError("give features or inputs (prepare_inputs), not both")
        key = (device, dtype)
        executor = ProjectedExecutor if self.contraction == "projected" else ReferenceExecutor
        ex = executor(self._program(), dtype=dtype, inputs=inputs, tensors=self._tensors(), device=device,
                               consts=self._consts.get(key))
        self._consts[key] = ex.consts
        edge_index = torch.stack([sender.long(), receiver.long()])
        energy = ex.energy(positions, species, edge_index, shifts, batch, n_systems)
        if poison is not None:
            bad = torch.zeros(n_systems, dtype=torch.int32, device=device).index_add_(0, batch, poison.int()) > 0
            energy = torch.where(bad, torch.full_like(energy, float("nan")), energy)
        return energy

    def energy_forces(self, positions, species, system, sender, receiver, shifts, n_systems: int, *,
                      features: Optional[dict] = None, create_graph: bool = True, inputs: Optional[dict] = None):
        """Energies and forces, the forces differentiable in turn (for force-matching losses).

        Takes the arguments of :meth:`forward`; ``positions`` need not require gradients (a leaf copy that does is
        used when they do not). ``create_graph=False`` gives detached forces.

        Returns
        -------
        tuple of torch.Tensor
            Energies ``(n_systems,)`` in eV and forces ``(N, 3)`` in eV/Angstrom.
        """
        if not positions.requires_grad:
            positions = positions.detach().requires_grad_(True)
        energy = self(positions, species, system, sender, receiver, shifts, n_systems, features=features,
                      inputs=inputs)
        grad, = torch.autograd.grad(energy.sum(), positions, create_graph=create_graph)
        return energy, -grad

    def energy_forces_strain(self, positions, species, system, sender, receiver, shifts, n_systems: int, *,
                             features: Optional[dict] = None, create_graph: bool = True,
                             inputs: Optional[dict] = None):
        """Energies, forces and strain derivatives, all differentiable in turn (for stress or virial losses).

        Takes the arguments of :meth:`energy_forces`. A homogeneous strain per system, at zero, is applied to the
        positions and the Cartesian edge shifts; the derivative of each system's energy with respect to it is the
        virial. **Stress** in ASE's sign convention is ``de_dstrain / volume`` (eV/Angstrom^3), for a periodic
        system of cell volume ``volume``.

        Returns
        -------
        tuple of torch.Tensor
            Energies ``(n_systems,)`` in eV, forces ``(N, 3)`` in eV/Angstrom and ``de_dstrain``
            ``(n_systems, 3, 3)`` in eV.
        """
        if not positions.requires_grad:
            positions = positions.detach().requires_grad_(True)
        strain = torch.zeros(int(n_systems), 3, 3, dtype=positions.dtype, device=positions.device,
                             requires_grad=True)
        strained, shifts = _strained(positions, shifts, strain, system, sender)
        energy = self(strained, species, system, sender, receiver, shifts, n_systems, features=features,
                      inputs=inputs)
        grad, de_dstrain = torch.autograd.grad(energy.sum(), (positions, strain), create_graph=create_graph)
        return energy, -grad, de_dstrain

    def to_program(self) -> Program:
        """A copy of the program with the current weights, for :func:`turbomace.load` or :meth:`Program.save`.

        Returns
        -------
        Program
            Metadata and ops copied, tensors those of :attr:`program` with the trained ones replaced (float64).
        """
        tensors = dict(self.program.tensors)
        for key, name in self.tensor_names.items():
            value = self.weights[key].detach().cpu().numpy().astype(np.float64)
            if key in self.element_shapes:  # the trained rows into a copy of the full tensor
                full = np.array(self.program.tensors[name], dtype=np.float64)
                if name in self._e0:
                    view = full.reshape(-1, self._n_elements)
                    view[:, self._rows] = value.reshape(view.shape[0], -1)
                else:
                    full[self._rows] = value
                value = full
            tensors[name] = np.ascontiguousarray(value)
        out = Program(deepcopy(self.program.meta), deepcopy(self.program.ops), tensors)
        for key, (index, attr) in self.attr_names.items():
            out.ops[index].attrs[attr] = float(self.weights[key].detach())
        out._counter = self.program._counter
        return out


def _reduced_matmul() -> bool:
    """Whether float32 matrix products use TF32 or bfloat16."""
    try:
        return torch.get_float32_matmul_precision() != "highest"  # "high" with torch.backends.cuda.matmul.allow_tf32
    except RuntimeError:  # PyTorch 2.9 and later: set by a backend's fp32_precision, which this does not describe
        return True


class OneShift:
    """The weight gradient of an energy, force and stress loss from two first-order passes (#1073).

    ``loss.backward()`` on a loss of the forces differentiates through them, which needs their graph
    (``create_graph=True``). :meth:`backward` estimates the same gradient from two ordinary passes, the second with
    the atoms moved slightly, so it keeps less memory::

        shift = OneShift(net)
        for args, n_systems, e_ref, f_ref in batches:
            opt.zero_grad(set_to_none=True)
            loss = shift.backward(lambda e, f: ((e - e_ref) ** 2).mean() + ((f - f_ref) ** 2).mean(), *args, n_systems)
            opt.step()

    For one system let ``a``, ``-v`` and ``u`` be the derivatives of the loss with respect to the energy, the forces and
    the strain derivative, ``grad E`` the energy's weight gradient, ``s`` a random sign and ``h`` a step. The two passes
    add up to

    ``(a + s/h) grad E(x + s h v, strain s h u) - (s/h) grad E(x)``

    Averaged over both signs this is the central difference for the exact gradient, with an error of order ``h^2``. A
    single call also has a random error of order ``h``, whose mean is zero. Every system has its own sign, and half of
    the signs in a batch are positive.

    ``h`` is needed before the first pass, but ``v`` is known only after it. So ``h`` follows from the largest ``v`` of
    the earlier batches, and the first batch takes one more pass to find it. Keep one object for the whole run.

    Parameters
    ----------
    net : TrainableProgram or torch.nn.parallel.DistributedDataParallel
        The module, or its ``DistributedDataParallel`` wrapper: the ranks then average their gradients once per call.
    step : float, optional
        How far the second pass moves an atom at most (Angstrom, default 0.01) in a batch like the earlier ones. For a
        strain it is the change in length of an edge as long as the cutoff.
    limit : float, optional
        Largest move in units of ``step`` (default 5). A system whose ``v`` or ``u`` is so much larger than in the
        earlier batches that it would move further is held back, and its force and stress gradient shrinks in
        proportion, much like gradient clipping. :attr:`limited` counts these systems.
    strain : bool, optional
        Also pass the loss each system's strain derivative ``dE/dstrain`` ``(n_systems, 3, 3)`` in eV, as from
        :meth:`TrainableProgram.energy_forces_strain` (default ``False``).
    generator : torch.Generator, optional
        Source of the signs, on the weights' device (default: PyTorch's global one).

    Notes
    -----
    The estimate subtracts two nearly equal gradients. Float32 is precise enough, but TF32 and bfloat16 matrix products
    are not, and :meth:`backward` refuses them. With ``inputs`` a call copies nothing to or from the host.
    """

    _DECAY = 0.9  # per call, of the largest derivative seen

    def __init__(self, net, *, step: float = 0.01, limit: float = 5.0, strain: bool = False, generator=None):
        from ._validation import number, positive

        self.net, self.strain, self.generator = net, bool(strain), generator
        self.step, self.limit = positive("step", step), number("limit", limit, minimum=1)
        self._size = self._limited = None  # tensors: the largest move for h = 1 expected in a batch, and the count

    @property
    def limited(self) -> int:
        """How many systems ``limit`` has held back so far (reading it waits for the device)."""
        return 0 if self._limited is None else int(self._limited)

    def state_dict(self) -> dict:
        """What a resumed run needs to go on like an unbroken one, apart from the state of the random generator."""
        return {"size": None if self._size is None else self._size.clone(),
                "limited": None if self._limited is None else self._limited.clone()}

    def load_state_dict(self, state: dict) -> None:
        """Continue from a :meth:`state_dict`."""
        self._size = None if state["size"] is None else state["size"].clone()
        self._limited = None if state["limited"] is None else state["limited"].clone()

    def backward(self, loss_fn, positions, species, system, sender, receiver, shifts, n_systems: int, *,
                 features: Optional[dict] = None, inputs: Optional[dict] = None) -> torch.Tensor:
        """Add the estimated gradient of a loss to the ``grad`` of the trainable weights, as ``loss.backward()`` does.

        Parameters
        ----------
        loss_fn : callable
            ``loss_fn(energies, forces)`` to a scalar tensor, or ``loss_fn(energies, forces, de_dstrain)`` with
            ``strain=True``. It may use the weights too, for a penalty on them. The first call evaluates it twice.
        positions, species, system, sender, receiver, shifts, n_systems, features, inputs
            The batch, as for :meth:`TrainableProgram.forward`. Neither ``positions`` nor ``shifts`` get a gradient.

        Returns
        -------
        torch.Tensor
            The loss, detached.

        Raises
        ------
        ValueError
            If the weights are float32 and matrix products are set to a lower precision
            (``torch.set_float32_matmul_precision``, ``torch.backends.cuda.matmul.allow_tf32``).
        """
        loss, _ = self._backward(loss_fn, positions, species, system, sender, receiver, shifts, n_systems,
                                 features=features, inputs=inputs)
        return loss

    def _backward(self, loss_fn, positions, species, system, sender, receiver, shifts, n_systems, *,
                  features=None, inputs=None, prime=False):
        """Also return the detached predictions for a recorded step. With prime=True only
        initialise the two device scalars, without a sign draw or any parameter gradients.
        """
        module = getattr(self.net, "module", self.net)  # without the wrapper of DistributedDataParallel
        params = [p for p in module.parameters() if p.requires_grad]
        if positions.dtype == torch.float32 and _reduced_matmul():
            raise ValueError("OneShift subtracts two nearly equal gradients, which TF32 or bfloat16 matrix products "
                             "spoil: call torch.set_float32_matmul_precision(\"highest\") or train in float64")
        n = int(n_systems)
        if inputs is None:
            inputs = module.prepare_inputs(system, n, features)
        elif features is not None:
            raise ValueError("give features or inputs (prepare_inputs), not both")
        x, shifts, owner = positions.detach(), shifts.detach(), system.long()

        def energies(net, x, strain):
            strained = (x, shifts) if strain is None else _strained(x, shifts, strain, system, sender)
            return net(strained[0], species, system, sender, receiver, strained[1], n, inputs=inputs)

        def predict(weight, into):
            """Energies, forces and strain derivatives, all detached. ``weight`` times the energies' gradients is added
            to the tensors ``into``."""
            leaves = [x.clone().requires_grad_(True)]
            if self.strain:
                leaves.append(x.new_zeros(n, 3, 3).requires_grad_(True))
            energy = energies(module, leaves[0], leaves[1] if self.strain else None)
            (energy * weight).sum().backward(inputs=leaves + into)
            return [energy.detach(), -leaves[0].grad / weight[owner, None],
                    *(g.grad / weight[:, None, None] for g in leaves[1:])]

        def derivatives(predictions, into):
            """The loss, its derivatives, and each system's largest move for ``h = 1``. The loss's own gradient is added
            to the tensors ``into``."""
            for p in predictions:
                p.requires_grad_(True)
            loss = loss_fn(*predictions)
            loss.backward(inputs=predictions + into)
            d = [torch.zeros_like(p) if p.grad is None else p.grad for p in predictions]
            move = x.new_zeros(n).scatter_reduce(0, owner, d[1].norm(dim=1), "amax")
            for u in d[2:]:  # an edge at the cutoff
                move = move + module.program.meta["r_max"] * u.flatten(1).norm(dim=1)
            return loss.detach(), d, move

        floor = torch.finfo(x.dtype).tiny ** 0.5  # for a loss that depends on neither forces nor strain
        if self._size is None:
            self._size = derivatives(predict(x.new_ones(n), []), [])[2].max().clamp(min=floor)
            self._limited = torch.zeros((), dtype=torch.int64, device=x.device)
        self._size = self._size.to(x)
        self._limited = self._limited.to(device=x.device)
        if prime:
            return
        size = self._size
        rate = self._signs(n, x) * size / self.step  # s/h
        prediction = predict(-rate, params)
        loss, d, move = derivatives(prediction, params)
        far = self.limit * size / move.clamp(min=floor)
        shift = far.clamp(max=1.0) / rate  # s h
        energy = energies(self.net, x - shift[owner, None] * d[1], shift[:, None, None] * d[2] if self.strain else None)
        (energy * (d[0] + rate)).sum().backward(inputs=params)
        # Every recorded shape reads the same two addresses on its next replay.
        self._limited.add_((far < 1).sum())
        largest = torch.nan_to_num(move.max(), nan=0.0, posinf=0.0)  # a loss that is not finite does not count
        self._size.copy_(torch.maximum(self._DECAY * size, largest).clamp(min=floor))
        return loss, tuple(p.detach() for p in prediction)

    def _signs(self, n, like):
        """One random sign per system. Half of them are positive, or one more or less of an odd number."""
        draws = torch.rand(n + 1, dtype=like.dtype, device=like.device, generator=self.generator)
        order = draws[:n].argsort() + (draws[n] < 0.5).long()
        return (1 - 2 * (order % 2)).to(like)


def centred_energy_mse(energies: torch.Tensor, references: torch.Tensor, *, population: Optional[int] = None,
                       weights: Optional[torch.Tensor] = None, species: Optional[torch.Tensor] = None,
                       system: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Energy loss for fine-tuning on structures of one composition, with the energy offset left free (#805).

    When every training structure has the same composition, a constant offset between the model's energies and the
    references (another electronic-structure method, for example) is one free intercept. Minimising the energy MSE
    over it leaves the variance of the residuals ``r = energies - references``. This returns the unbiased estimate of
    that variance from a batch of ``b`` distinct structures drawn uniformly from a training set of ``M``
    (``population``) structures::

        mean((r - mean(r))**2) * b (M - 1) / (M (b - 1))

    Averaged over every batch of the training set it is the training set's variance ``mean_M((r - mean_M(r))**2)``,
    and a batch of the whole set (``b = M``) gives that variance, whose gradient is that of the energy MSE at its
    optimal intercept. ``population=None`` takes the training set as infinite (factor ``b / (b - 1)``). A constant
    added to ``references`` changes nothing, so large absolute references can be shifted by their training mean (in
    float64) before casting to float32.

    When structures are drawn with unequal probabilities ``p_i`` (a weighted sampler, with replacement), pass the
    importance weights ``weights = 1 / p_i`` (any common scale). The loss is then the self-normalised weighted
    variance with the reliability-weights correction::

        sum(w (r - rw)**2) / (sum(w) - sum(w**2) / sum(w)),    rw = sum(w r) / sum(w)

    Uniform weights give the ``population=None`` loss. Each batch's loss is exactly invariant to a constant added
    to ``references``, so it stays safe with large absolute references. It estimates the training set's variance
    consistently, with a bias of order ``1/b`` when the weights differ; the unweighted loss under such a sampler
    estimates a different, sampler-weighted variance. An exactly unbiased form exists but loses the per-batch
    invariance (its offset terms cancel only on average), so it is not offered.

    The loss is in eV^2, like the energy MSE it replaces: weigh it against the force MSE in the same way. The
    intercept is not fitted: after training, take it from the training residuals alone,
    ``offset = (references - energies).mean()`` over the training set, and add it to the model's energies before
    comparing them with validation or test references (see the training guide).

    Parameters
    ----------
    energies, references : torch.Tensor
        Model and reference energies ``(b,)`` in eV, one per structure of the batch (``b >= 2``).
    population : int, optional
        The number of structures ``M >= b`` in the training set the batch is drawn from.
    weights : torch.Tensor, optional
        ``(b,)`` positive importance weights ``1 / p_i`` for a batch drawn with unequal probabilities ``p_i``.
        Not with ``population``, which describes uniform draws without replacement.
    species, system : torch.Tensor, optional
        The batch graph's species and system index of each atom. Given together, they check that every structure
        has the same composition.

    Returns
    -------
    torch.Tensor
        The scalar loss, differentiable with respect to ``energies``.

    Raises
    ------
    ValueError
        If the batch has fewer than two structures (a single structure's centred residual is zero, so its energy
        would not be fitted at all), ``population`` is smaller than the batch, the shapes do not match, the
        weights are not positive and finite or come with ``population``, or the structures differ in composition.
    """
    if energies.dim() != 1 or energies.shape != references.shape:
        raise ValueError(f"energies and references must be (b,) tensors of one shape, got {tuple(energies.shape)} "
                         f"and {tuple(references.shape)}")
    b = int(energies.shape[0])
    if b < 2:
        raise ValueError("the centred energy loss needs at least two structures per batch: a single structure's "
                         "centred residual is zero, so its energy would not be fitted")
    if population is None:
        factor = b / (b - 1)
    else:
        if isinstance(population, (bool, np.bool_)) or not isinstance(population, (int, np.integer)) \
                or population < b:
            raise ValueError(f"population must be an integer of at least the batch size {b}, got {population!r}")
        factor = b * (int(population) - 1) / (int(population) * (b - 1))
    if (species is None) != (system is None):
        raise ValueError("give species and system together (the batch graph's) to check the composition")
    if species is not None:
        if species.shape != system.shape or species.numel() == 0 or int(system.max()) >= b or int(system.min()) < 0:
            raise ValueError(f"species and system must be (N,) tensors of one shape with system indices below {b}")
        n_species = int(species.max()) + 1
        counts = torch.bincount(system.long() * n_species + species.long(), minlength=b * n_species)
        if not bool((counts.reshape(b, n_species) == counts.reshape(b, n_species)[:1]).all()):
            raise ValueError("the structures of the batch differ in composition: the centred energy loss is for one "
                             "composition, where a single offset is the only freedom")
    r = energies - references
    if weights is not None:
        if population is not None:
            raise ValueError("give weights (unequal draws with replacement) or population (uniform draws without "
                             "replacement), not both")
        weights = torch.as_tensor(weights, dtype=r.dtype, device=r.device)
        if weights.shape != r.shape or not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
            raise ValueError(f"weights must be a ({b},) tensor of positive finite importance weights")
        w = weights / weights.sum()  # the scale cancels; normalised first so the correction stays in range
        mean = (w * r).sum()
        return (w * (r - mean).square()).sum() / (1.0 - w.square().sum())
    return (r - r.mean()).square().mean() * factor


def composition_counts(species, system, n_systems: int, n_elements: int) -> np.ndarray:
    """Atoms of each model element per structure: ``(n_systems, n_elements)`` float64, from a batch graph's species and
    system index of each atom (for :class:`CompositionOffsets`)."""
    sp = np.asarray(species.detach().cpu() if torch.is_tensor(species) else species).astype(np.int64)
    sy = np.asarray(system.detach().cpu() if torch.is_tensor(system) else system).astype(np.int64)
    out = np.zeros((int(n_systems), int(n_elements)))
    np.add.at(out, (sy, sp), 1.0)
    return out


class CompositionOffsets:
    """Per-element energy offsets fitted to training residuals alone, in the subspace the training compositions
    identify (#805).

    A model fine-tuned on another electronic-structure reference, or trained with :func:`centred_energy_mse`, is
    off by an energy that depends on composition. With per-element offsets ``w``, the fit minimises
    ``sum_i (residual_i - counts_i . w)^2`` over the training structures. Only the components of ``w`` in the row
    space of the training composition matrix are identified (its rank ``k``; one composition gives ``k = 1``, a
    single intercept per atom count). Those components are fitted, and the rest are zero (the least-norm solution,
    from an SVD with relative cutoff ``rcond``). Applying the offsets to a composition outside that row space is
    refused: its offset is not determined by the training data.

    Per-element offsets cancel in every energy difference that conserves atoms: formation and reaction energies,
    and differences between structures of one composition. Fitting them changes none of those.

    Parameters
    ----------
    counts : array_like
        ``(M, Z)`` atoms of each element per training structure (:func:`composition_counts`).
    residuals : array_like
        ``(M,)`` reference minus model energies of the training structures, in eV (float64 recommended).
    rcond : float
        Singular values below ``rcond`` times the largest are treated as zero.

    Attributes
    ----------
    weights : numpy.ndarray
        ``(Z,)`` least-norm offsets per element, in eV per atom.
    basis : numpy.ndarray
        ``(Z, k)`` orthonormal basis of the identified composition directions.
    rank : int
        ``k``.
    rms : float
        Root-mean-square training residual left after the fit, in eV.

    Raises
    ------
    ValueError
        If the shapes do not match, or there are no training structures.
    """

    def __init__(self, counts, residuals, rcond: float = 1e-10):
        N = np.asarray(counts, dtype=np.float64)
        r = np.asarray(residuals, dtype=np.float64)
        if N.ndim != 2 or r.shape != (N.shape[0],) or N.shape[0] == 0:
            raise ValueError(f"expected counts (M, Z) and residuals (M,) with M > 0, got {N.shape} and {r.shape}")
        U, S, Vt = np.linalg.svd(N, full_matrices=False)
        k = int((S > rcond * S.max()).sum()) if S.size and S.max() > 0 else 0
        self.rank = k
        self.basis = Vt[:k].T
        self.weights = self.basis @ ((U[:, :k].T @ r) / S[:k]) if k else np.zeros(N.shape[1])
        self.rms = float(np.sqrt(np.mean((r - N @ self.weights) ** 2)))
        self._tol = 1e-8 * (float(np.abs(N).max()) if N.size else 1.0)

    def __call__(self, counts) -> np.ndarray:
        """Offsets ``counts @ weights`` in eV, one per structure: add them to the model's energies.

        Raises
        ------
        ValueError
            If a composition has a component outside the training compositions' span.
        """
        N = np.atleast_2d(np.asarray(counts, dtype=np.float64))
        if N.shape[1] != self.weights.shape[0]:
            raise ValueError(f"counts must have {self.weights.shape[0]} columns, got {N.shape[1]}")
        outside = N - (N @ self.basis) @ self.basis.T
        bad = np.flatnonzero(np.abs(outside).max(axis=1) > self._tol * max(1.0, float(np.abs(N).max())))
        if bad.size:
            raise ValueError(f"structures {bad.tolist()[:5]} have compositions outside the span of the training "
                             f"compositions (rank {self.rank}): their offsets are not identified by the training data")
        return N @ self.weights

