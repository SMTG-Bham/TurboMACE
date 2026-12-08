"""TurboMACE energy as a differentiable torch op (first derivatives).

``energy(model, positions, ...)`` returns per-system energies; ``backward``
gives dE/dpositions from the engine's hand-written VJP, so TurboMACE can sit
inside larger torch computations (e.g. combined potentials, constraints,
structure optimisation with torch optimisers). The engine does not provide second derivatives: a request to
construct a derivative graph (``create_graph=True``), including Hessian calculations, is served by the training
path (:class:`turbomace.training.TrainableProgram`, pure torch, much slower) for a CPU or CUDA float64 model loaded
with ``radial="exact"`` (on the model's device) and raises ``RuntimeError`` otherwise. Gradients with respect to model weights are
not provided by the op; ``TrainableProgram`` gives them.
"""

from __future__ import annotations

import torch


def _second_order_unavailable(model, positions) -> str:
    """Why ``create_graph=True`` cannot be served by the training path for this model and input ('' if it can).

    It can when the training path computes the same function as the engine: a CPU or CUDA float64 model with the
    exact radial MLP (``radial="exact"``; splines differ at their tolerance), no dispersion correction and no polar
    ops, evaluated on float64 positions on the model's device (the training path runs there, #516).
    """
    program = getattr(model, "program", None)
    if program is None:
        return "this model has no program"
    if _training_device(model, positions) is None:
        return "the training path runs on the CPU or on CUDA, on the device of the model and the positions"
    if getattr(model, "precision", None) != "fp64" or positions.dtype != torch.float64:
        return "the training path is float64"
    if getattr(model, "radial", None) != "exact":
        return "load the model with radial='exact' so that the second derivatives belong to the engine's function"
    if getattr(model, "dispersion", None) is not None:
        return "the dispersion correction is not part of the training path"
    from .training import _OPS

    if any(op.op not in _OPS for op in program.ops):
        return "the program has ops the training path does not evaluate (polar models)"
    return ""


def _training_device(model, positions):
    """The device the training path runs on for this model and these positions: the CPU for a CPU model, the
    model's CUDA device for a CUDA model given positions on that device, else None."""
    device = str(getattr(model, "device", ""))
    if device == "cpu":
        return torch.device("cpu") if positions.device.type == "cpu" else None
    if getattr(model, "is_cuda", False) and device.startswith("cuda") and positions.device.type == "cuda":
        dev = torch.device(device)
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        pos_index = positions.device.index if positions.device.index is not None else torch.cuda.current_device()
        return torch.device("cuda", index) if index == pos_index else None
    return None


def _trainable(model, device=None):
    """The model's frozen training-path evaluator on ``device`` (default the CPU), built on first use and cached on
    the model."""
    device = torch.device("cpu") if device is None else torch.device(device)
    tp = getattr(model, "_trainable_program", None)
    if tp is None or next(iter(tp.parameters()), torch.empty(0)).device != device:
        from .training import TrainableProgram

        tp = TrainableProgram(model.program).requires_grad_(False)  # weights are fixed inputs of the op
        if device.type != "cpu":
            tp = tp.to(device)
        model._trainable_program = tp
    return tp


class _Energy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, model, species, system, sender, receiver, shifts, n_systems,
                version, metadata):
        # mps tensors are float32 (Apple GPUs have no float64); CPU and CUDA tensors stay float64 and the
        # dtype checks of compute_torch still reject any other shifts dtype
        real = torch.float32 if positions.device.type == "mps" else torch.float64
        res = model.compute_torch(positions.detach().to(real).contiguous(), species,
                                  system, sender, receiver, shifts, n_systems,
                                  version, forces=True, virial=False, **metadata)
        ctx.save_for_backward(res["forces"], system.long(), positions, species, sender, receiver, shifts)
        ctx.tm_model, ctx.tm_n_systems, ctx.tm_meta = model, n_systems, metadata
        return res["energy"].to(positions.dtype)

    @staticmethod
    def backward(ctx, grad_e):
        forces, system, positions, species, sender, receiver, shifts = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Engine forces are detached: letting autograd build a graph from them would silently give a zero
            # Hessian with strict=False. Where the training path reproduces the model exactly, differentiate it.
            reason = _second_order_unavailable(ctx.tm_model, positions)
            if reason:
                raise RuntimeError(
                    "TurboMACE energy supports only first-order derivatives here (" + reason + "); "
                    "create_graph=True and higher derivatives are not supported. For second derivatives "
                    "or weight gradients (training) use turbomace.training.TrainableProgram.")
            tp = _trainable(ctx.tm_model, _training_device(ctx.tm_model, positions))
            with torch.enable_grad():
                pos = positions.detach().requires_grad_(True) if not positions.requires_grad else positions
                e = tp(pos, species, system, sender, receiver, shifts.detach(), ctx.tm_n_systems,
                       features=ctx.tm_meta.get("features"))
                g, = torch.autograd.grad(e, pos, grad_outputs=grad_e.to(e.dtype), create_graph=True)
            return (g.to(grad_e.dtype),) + (None,) * 9
        g = -forces * grad_e.to(forces.dtype)[system].unsqueeze(-1)
        return (g.to(grad_e.dtype),) + (None,) * 9


def _host(value):
    """A fixed input as a host float64 array (tensors are detached and copied to the host)."""
    import numpy as np

    if torch.is_tensor(value):
        value = value.detach().cpu()
    return np.asarray(value, dtype=np.float64)


def _embedding_features(model, features, total_charges, total_spins):
    """``features`` completed from ``total_charges``/``total_spins`` for the joint embedding's charge and spin.

    ``compute`` feeds the embedding, D4 and polar inputs from the same ``atoms.info`` charge and spin; the op
    takes them as ``total_charges``/``total_spins``, so they must not be dropped by a nonpolar joint embedding
    (#355). Values given both ways must agree.
    """
    import numpy as np

    if features is not None:
        for name, value in features.items():
            if torch.is_tensor(value) and value.requires_grad:
                raise ValueError(f"TurboMACE energy does not provide gradients with respect to feature '{name}'")
    program = getattr(model, "program", None)
    spec = (getattr(program, "meta", None) or {}).get("embedding")
    if not spec:
        return features
    declared = {f["name"]: f for f in spec["features"]}
    out = dict(features or {})
    for name, value, arg in (("total_charge", total_charges, "total_charges"),
                             ("total_spin", total_spins, "total_spins")):
        if value is None or name not in declared or declared[name]["per"] != "graph":
            continue
        if name in out:
            given, other = _host(out[name]), _host(value)
            if given.size != other.size or not np.array_equal(given.reshape(-1), other.reshape(-1)):
                raise ValueError(f"features['{name}'] and {arg} give different values for the joint embedding")
            continue
        out[name] = _host(value)
    return out or features


def energy(model, positions, species, system, sender, receiver, shifts, n_systems: int,
           version: int = -1, *, cells=None, pbc=None, atomic_numbers=None,
           total_charges=None, total_spins=None, external_fields=None, features=None) -> torch.Tensor:
    """Evaluate per-system energies as a differentiable torch op.

    Resident ROCm tensors use the model's caller-stream HIP route, without host staging.
    Index tensors must be int32 and shifts float64 (float32 for tensors on the ``mps`` device of a
    Metal model, which are evaluated in place without copies). Backward requests with
    ``create_graph=True`` and higher-derivative APIs (Hessians) are evaluated by the training path for a CPU or CUDA
    float64 model loaded with ``radial="exact"`` (no dispersion, no polar ops; the second derivatives are those
    of the exact-radial function the engine evaluates) and raise ``RuntimeError`` for any other model.

    Parameters
    ----------
    model : TurboMACE
        Loaded model, on the device of the tensors.
    positions : torch.Tensor
        Atom positions of shape ``(N, 3)`` in Angstrom. They are converted to contiguous float64
        for the engine (float32 on ``mps``); gradients flow to this tensor.
    species : torch.Tensor
        Model element index of each atom, int32, shape ``(N,)``.
    system : torch.Tensor
        System index of each atom, int32, shape ``(N,)``.
    sender : torch.Tensor
        Edge sender atom indices, int32, shape ``(E,)``.
    receiver : torch.Tensor
        Edge receiver atom indices, int32, shape ``(E,)``.
    shifts : torch.Tensor
        Cartesian edge shift vectors in Angstrom, float64, shape ``(E, 3)``.
    n_systems : int
        Number of systems, as a nonnegative host integer (not a tensor or boolean).
    version : int, optional
        Neighbour-list version. A negative value (default ``-1``) makes the engine rebuild its
        cached graph metadata on every call; otherwise reuse the cache while the value is
        unchanged and the sizes match.
    cells, pbc, atomic_numbers, total_charges : optional
        Geometry and charge metadata for a dispersion-enabled model, with the conventions
        of :meth:`~turbomace.model.TurboMACE.compute_torch`. ``cells`` and ``pbc`` are
        required with dispersion and for polar models. Cells and total charges are treated as fixed
        inputs; tensors requesting their gradients are rejected, as are differentiable Cartesian shifts.
    total_spins, external_fields : optional
        Polar models' spin multiplicities and external fields (see :mod:`turbomace.polar`), fixed inputs.
    features : dict of str to array_like, optional
        Joint-embedding input features by name, as in :meth:`~turbomace.model.TurboMACE.compute_torch`
        (one row per system or atom, see :func:`turbomace.embedding.joint_embedding`); fixed inputs.
        For a model whose joint embedding declares ``total_charge`` or ``total_spin``, a value missing from
        ``features`` is taken from ``total_charges`` or ``total_spins`` when those are given, so that one
        charge and spin per system feed the embedding, D4 and a polar model alike, as
        :meth:`~turbomace.model.TurboMACE.compute` reads them from ``atoms.info``. Missing everywhere, they
        default to charge 0 and multiplicity 1 (:data:`turbomace.embedding.DEFAULTS`).

    Returns
    -------
    torch.Tensor
        Energies of shape ``(n_systems,)`` in eV, with the dtype of ``positions``.

    Raises
    ------
    TypeError, ValueError
        From :meth:`~turbomace.model.TurboMACE.compute_torch` if a tensor has the wrong type,
        dtype, device, layout or shape, or ``n_systems`` is invalid. ``ValueError`` also if a feature or
        fixed input requests gradients, or if ``features`` and ``total_charges``/``total_spins`` give
        different values for the same embedding feature.
    RuntimeError
        During backward, if gradient mode is enabled (``create_graph=True`` or a higher
        derivative is requested) and the model is not a CPU or CUDA float64 ``radial="exact"`` model without dispersion
        or polar ops.

    Notes
    -----
    The backward pass returns ``-forces`` weighted by the incoming gradient, which gives
    dE/dpositions in eV/Angstrom. Exported model weights are fixed, not trainable tensor inputs.
    Saved force tensors belong to each forward call; another engine evaluation or workspace release
    does not replace them. Normal Torch producer/consumer stream ordering remains the caller's duty.
    """
    for name, value in (("shifts", shifts), ("cells", cells), ("total_charges", total_charges),
                        ("external_fields", external_fields)):
        if torch.is_tensor(value) and value.requires_grad:
            raise ValueError(f"TurboMACE energy does not provide gradients with respect to {name}")
    features = _embedding_features(model, features, total_charges, total_spins)
    metadata = {
        key: value
        for key, value in (("cells", cells), ("pbc", pbc),
                           ("atomic_numbers", atomic_numbers), ("total_charges", total_charges),
                           ("total_spins", total_spins), ("external_fields", external_fields),
                           ("features", features))
        if value is not None
    }
    return _Energy.apply(positions, model, species, system, sender, receiver, shifts,
                         n_systems, version, metadata)
