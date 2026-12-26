"""Muon or SOAP on a program's hidden channel maps, Adam on the rest (#806).

A program's hidden ``linear`` maps act on channel (multiplicity) space with the same matrix on every magnetic
component, so each is one natural matrix for a matrix optimiser; an ``elem_linear`` map is one such matrix per
element. :func:`parameter_roles` sorts a :class:`~turbomace.training.TrainableProgram`'s weights by role from the
program's data flow. :class:`ChannelMuon` batches channel matrices of equal shapes and :class:`ChannelSOAP`
uses moving covariance eigenbases. :func:`hybrid_optimizer` pairs either with Adam for every other weight
(embedding, radial MLP, symmetric contraction, readouts, ``e0``).

The Muon step per matrix ``G`` (the gradient; for an element map, one element's rows): ``M <- mu M + G``, direction
``D = G + mu M`` (Nesterov) or ``M``, ``X = D / max(|D|_F, eps)``, five Newton-Schulz iterations ``A = X X^T``,
``X <- 3.4445 X + (-4.775 A + 2.0315 A^2) X`` (on the wide orientation), then ``W <- W - lr scale sqrt(max(m, n)) X``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch

from ._channel_soap import ChannelSOAP

__all__ = ["parameter_roles", "ChannelMuon", "ChannelSOAP", "HybridOptimizer", "hybrid_optimizer"]

_NS = (3.4445, -4.7750, 2.0315)
_CHAIN = {"linear", "elem_linear", "act"}


def parameter_roles(net) -> Dict[str, str]:
    """Role of each of ``net.weights`` (a :class:`~turbomace.training.TrainableProgram`): ``"channel"`` for the
    matrices of the hidden ``linear`` maps, ``"element_channel"`` for those of ``elem_linear`` maps (one matrix per
    element), and ``"embedding"``, ``"radial"``, ``"contraction"``, ``"readout"``, ``"energy"`` or ``"other"``.

    A ``linear`` map belongs to the readout when the energy is reached from it through ``linear``, ``elem_linear``
    and ``act`` ops only (the readouts and the non-linear readout's layers); it is a hidden channel map otherwise.
    """
    program = net.program
    readers: Dict[str, List] = {}
    for op in program.ops:
        for name in op.inputs:
            readers.setdefault(name, []).append(op)
    readout = set()
    changed = True
    while changed:  # ops whose output reaches the energy only through the readout chain
        changed = False
        for k, op in enumerate(program.ops):
            if k in readout or op.op not in _CHAIN:
                continue
            outs = readers.get(op.output, [])
            if outs and all(o.op == "energy" or program.ops.index(o) in readout for o in outs):
                readout.add(k)
                changed = True
    role_of_tensor = {}
    for k, op in enumerate(program.ops):
        for key, tensor in op.params.items():
            if op.op in ("linear", "elem_linear"):
                role = "readout" if k in readout else ("channel" if op.op == "linear" else "element_channel")
                if key.startswith("b"):
                    role = "readout" if k in readout else "other"  # biases are vectors
            else:
                role = {"embed": "embedding", "radial": "radial", "edge_mlp": "radial", "symcon": "contraction",
                        "energy": "energy"}.get(op.op, "other")
            role_of_tensor.setdefault(tensor, role)
    roles = {}
    for key in net.weights:
        tensor = net.tensor_names.get(key)
        role = role_of_tensor.get(tensor, "other")
        shape = net.weights[key].shape
        if role == "channel" and len(shape) != 2 or role == "element_channel" and len(shape) != 3:
            role = "other"
        roles[key] = role
    for key in getattr(net, "attr_names", {}):
        roles.setdefault(key, "other")
    return roles


def _newton_schulz(X: torch.Tensor, steps: int) -> torch.Tensor:
    """Five-step quintic Newton-Schulz on a batch ``(k, m, n)`` with ``m <= n`` (rows orthonormalised)."""
    a, b, c = _NS
    for _ in range(steps):
        A = X @ X.transpose(-1, -2)
        X = a * X + (b * A + c * (A @ A)) @ X
    return X


class ChannelMuon(torch.optim.Optimizer):
    """Muon on channel matrices, batched over matrices of equal shape.

    Parameters
    ----------
    params : iterable
        Parameter groups; a 2-D parameter is one matrix, a 3-D parameter ``(n_elements, m, n)`` is one matrix per
        row listed in its group's ``rows`` (default: every row). Groups from :func:`hybrid_optimizer` set ``rows``
        to the active elements.
    lr : float
        Learning rate ``eta`` (default 1e-4).
    momentum : float
        ``mu`` (default 0.95).
    nesterov : bool
        Direction ``G + mu M`` (default) or ``M``.
    ns_steps : int
        Newton-Schulz iterations (default 5).
    eps : float
        Floor of the Frobenius norm (default 1e-7).
    scale : float
        Update RMS factor: the step is ``lr scale sqrt(max(m, n))`` times the orthogonalised direction (default
        0.2, matching Adam's update RMS).
    normalize_rms : bool
        Explicitly scale each nonzero direction to update RMS ``lr * scale`` instead of relying
        on unit singular values. The norm floor still applies to very small directions.

    Notes
    -----
    Momentum is kept per matrix (an element map's rows each have their own) in float32, or in the parameter's
    dtype if wider. A matrix whose gradient is not finite is skipped, its weight and momentum unchanged, and
    counted in :attr:`nonfinite`. A parameter without a gradient is skipped.
    """

    def __init__(self, params, lr: float = 1e-4, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 eps: float = 1e-7, scale: float = 0.2, normalize_rms: bool = False):
        if lr < 0 or not 0 <= momentum < 1 or ns_steps < 0 or eps <= 0:
            raise ValueError("lr >= 0, 0 <= momentum < 1, ns_steps >= 0 and eps > 0 are required")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, eps=eps,
                                      scale=scale, rows=None, normalize_rms=normalize_rms))
        for group in self.param_groups:
            for p in group["params"]:
                if p.dim() not in (2, 3):
                    raise ValueError(f"ChannelMuon takes matrices (2-D) or element maps (3-D), not {tuple(p.shape)}")
        self._nonfinite = 0
        self._rows = {}

    def load_state_dict(self, state_dict):
        if any("ns_steps" not in g for g in state_dict["param_groups"]):
            raise ValueError("expected a ChannelMuon optimizer state")
        super().load_state_dict(state_dict)
        self._rows.clear()  # the restored groups may select different element rows

    @property
    def nonfinite(self) -> int:
        """Number of matrix updates skipped for a non-finite gradient (read lazily: reading it synchronises)."""
        return int(self._nonfinite)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # every matrix of one shape and setting is handled as one stacked tensor: a fixed number of kernels per
        # shape, not per parameter
        batches: Dict[tuple, list] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                rows = None
                g = p.grad
                if p.dim() == 3:
                    key = (id(p), p.device)
                    if key not in self._rows:  # once per parameter: no host-to-device copy per step
                        r = group["rows"] if group["rows"] is not None else range(p.shape[0])
                        self._rows[key] = torch.as_tensor(list(r), dtype=torch.long, device=p.device)
                    rows = self._rows[key]
                    g = g.index_select(0, rows)
                else:
                    g = g.unsqueeze(0)
                state = self.state[p]
                mdtype = torch.promote_types(p.dtype, torch.float32)
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros(tuple(g.shape) if rows is not None else tuple(p.shape),
                                                           dtype=mdtype, device=p.device)
                buf = state["momentum_buffer"]
                key = (tuple(g.shape[-2:]), mdtype, p.device, group["momentum"], group["nesterov"],
                       group["ns_steps"], group["eps"], group.get("normalize_rms", False))
                coeff = group["lr"] * group["scale"] * math.sqrt(max(g.shape[-2:]))
                batches.setdefault(key, []).append((p, rows, g, buf.reshape(-1, *g.shape[-2:]), coeff))
        for (shape, mdtype, device, mu, nesterov, steps, eps, normalize), items in batches.items():
            G = torch.cat([g for _, _, g, _, _ in items]).to(mdtype)
            B = torch.cat([b for _, _, _, b, _ in items])
            finite = torch.isfinite(G).all(dim=(-1, -2))[:, None, None]
            self._nonfinite = self._nonfinite + (~finite).sum()  # stays on the device: no sync
            B = torch.where(finite, mu * B + torch.nan_to_num(G), B)
            counts = [g.shape[0] for _, _, g, _, _ in items]
            torch._foreach_copy_([b for _, _, _, b, _ in items], list(B.split(counts)))
            D = G + mu * B if nesterov else B
            X = torch.where(finite, D, torch.zeros_like(D))
            X = X / X.norm(dim=(-1, -2), keepdim=True).clamp_min(eps)
            wide = shape[0] <= shape[1]
            X = _newton_schulz(X if wide else X.transpose(-1, -2), steps)
            if not wide:
                X = X.transpose(-1, -2)
            if normalize:
                X = X * (math.sqrt(min(shape)) / X.norm(dim=(-1, -2), keepdim=True).clamp_min(eps))
            parts = torch._foreach_mul(list(X.split(counts)), [c for _, _, _, _, c in items])
            flat = [(p, u[0]) for (p, rows, _, _, _), u in zip(items, parts) if rows is None]
            if flat:
                ps = [p for p, _ in flat]
                torch._foreach_sub_(ps, [u.to(p.dtype) for p, u in flat])
            for (p, rows, _, _, _), u in zip(items, parts):
                if rows is not None:
                    p.index_add_(0, rows, -u.to(p.dtype))
        return loss


class HybridOptimizer:
    """Several optimisers stepped together (Muon or SOAP on channel matrices, Adam on the rest): ``step``, ``zero_grad``,
    ``state_dict`` and ``load_state_dict`` act on each in turn."""

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer]):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state):
        if len(state["optimizers"]) != len(self.optimizers):
            raise ValueError("the state is of another optimiser combination")
        for o, s in zip(self.optimizers, state["optimizers"]):
            o.load_state_dict(s)


def hybrid_optimizer(net, lr: float = 1e-4, *, adam_lr: Optional[float] = None, elements: Optional[Iterable[int]] = None,
                     muon_roles: Sequence[str] = ("channel", "element_channel"), adam_kwargs: Optional[dict] = None,
                     max_matrix_dim: Optional[int] = None, matrix_optimizer: str = "muon",
                     **matrix_kwargs) -> HybridOptimizer:
    """Muon or SOAP on ``net``'s channel matrices and Adam on every other trainable weight.

    Parameters
    ----------
    net : TrainableProgram
        The module; weights with ``requires_grad=False`` are left out (frozen).
    lr : float
        The matrix optimizer's learning rate, and Adam's unless ``adam_lr`` is given.
    elements : iterable of int, optional
        Atomic numbers whose rows of the element maps receive matrix updates (default: every active element).
        Pass the training data's elements to save work.
    muon_roles : sequence of str
        Roles (:func:`parameter_roles`) given to the matrix optimizer, including for SOAP. ``()`` gives Adam everywhere.
    adam_kwargs : dict, optional
        Further arguments of :class:`torch.optim.Adam` (``fused=True`` on CUDA, for example).
    max_matrix_dim : int, optional
        Give matrices with either dimension larger than this to Adam. Scalars, vectors and other
        unsupported shapes always go to Adam, even for a selected role.
    matrix_optimizer : {"muon", "soap"}
        Matrix update rule (default Muon).
    **matrix_kwargs
        Further arguments of :class:`ChannelMuon` or :class:`ChannelSOAP`.
    """
    if matrix_optimizer not in ("muon", "soap"):
        raise ValueError("matrix_optimizer must be 'muon' or 'soap'")
    matrix_cls = ChannelMuon if matrix_optimizer == "muon" else ChannelSOAP
    roles = parameter_roles(net)
    rows = None
    if elements is not None:
        numbers = list(net.active_numbers or net.program.meta["atomic_numbers"])
        selected = {int(z) for z in elements}
        if not selected or not selected.issubset(numbers):
            raise ValueError(f"elements must be a nonempty subset of the module's active elements {numbers}")
        rows = sorted(numbers.index(z) for z in selected)
    if max_matrix_dim is not None and (isinstance(max_matrix_dim, bool) or not isinstance(max_matrix_dim, int)
                                       or max_matrix_dim < 1):
        raise ValueError("max_matrix_dim must be a positive integer")
    muon, adam = [], []
    for key, p in net.weights.items():
        if not p.requires_grad:
            continue
        eligible = p.dim() == 2 or (p.dim() == 3 and roles[key] == "element_channel")
        if eligible and max_matrix_dim is not None:
            eligible = max(p.shape[-2:]) <= max_matrix_dim
        (muon if eligible and roles[key] in muon_roles else adam).append((key, p))
    groups = []
    flat = [p for k, p in muon if p.dim() == 2]
    if flat:
        groups.append({"params": flat})
    for k, p in muon:
        if p.dim() == 3:
            groups.append({"params": [p], "rows": rows})
    optimizers = []
    if groups:
        optimizers.append(matrix_cls(groups, lr=lr, **matrix_kwargs))
    if adam:
        optimizers.append(torch.optim.Adam([p for _, p in adam], lr=lr if adam_lr is None else adam_lr,
                                           **(adam_kwargs or {})))
    return HybridOptimizer(optimizers)
