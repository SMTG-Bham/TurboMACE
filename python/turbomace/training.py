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

import re
from copy import deepcopy
from typing import Dict, Optional

import numpy as np
import torch

from .program import Op, Program

__all__ = ["TrainableProgram"]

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

    Attributes
    ----------
    program : Program
        The program the module was built from (its weights are not changed by training; see :meth:`to_program`).
    weights : torch.nn.ParameterDict
        The trainable weights, keyed by a name derived from the program tensor's name (``"linear_w#12"`` is
        ``"linear_w_12"``); :attr:`tensor_names` maps them back.
    tensor_names : dict of str to str
        Parameter key -> program tensor name.
    attr_names : dict of str to tuple
        Parameter key -> ``(op index, attribute)`` for the weights stored as op attributes: ``a`` and ``b`` of each
        non-linear block's ``node_div`` op, and of the density blocks' with ``train_density_norm=True`` (the
        density normalisation ``1 / (a rho + b)``; key ``"node_div_<index>_a"``).

    Raises
    ------
    NotImplementedError
        If the program has ops this path does not evaluate (the long-range ops of polar models).
    ValueError
        If a model with a dispersion correction is given.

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

    def __init__(self, program, *, train_e0: bool = False, train_density_norm: bool = False):
        super().__init__()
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

    # ------------------------------------------------------------------
    def _tensors(self) -> Dict[str, torch.Tensor]:
        return {name: self.weights[key] for key, name in self.tensor_names.items()}

    def _program(self) -> Program:
        """The program with the attribute weights replaced by the parameters (ops copied where they change)."""
        if not self.attr_names:
            return self.program
        ops = list(self.program.ops)
        for key, (index, attr) in self.attr_names.items():
            op = ops[index]
            if op is self.program.ops[index]:
                op = ops[index] = Op(op.op, op.inputs, op.output, dict(op.attrs), op.params)
            op.attrs[attr] = self.weights[key]
        return Program(self.program.meta, ops, self.program.tensors)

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
        ex = ReferenceExecutor(self._program(), dtype=dtype, inputs=inputs, tensors=self._tensors(), device=device,
                               consts=self._consts.get(key))
        self._consts[key] = ex.consts
        edge_index = torch.stack([sender.long(), receiver.long()])
        return ex.energy(positions, species.long(), edge_index, shifts, batch, n_systems)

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

    def to_program(self) -> Program:
        """A copy of the program with the current weights, for :func:`turbomace.load` or :meth:`Program.save`.

        Returns
        -------
        Program
            Metadata and ops copied, tensors those of :attr:`program` with the trained ones replaced (float64).
        """
        tensors = dict(self.program.tensors)
        for key, name in self.tensor_names.items():
            tensors[name] = np.ascontiguousarray(self.weights[key].detach().cpu().numpy().astype(np.float64))
        out = Program(deepcopy(self.program.meta), deepcopy(self.program.ops), tensors)
        for key, (index, attr) in self.attr_names.items():
            out.ops[index].attrs[attr] = float(self.weights[key].detach())
        out._counter = self.program._counter
        return out
