"""Replay a whole force-training step as one CUDA graph (#802).

On small systems a training step's time is mostly kernel launches and host work: a step of MACE-OMAT-0 medium on one
ethanol launches thousands of kernels for the energy, the forces with ``create_graph=True``, the backward pass and the
optimiser. :class:`GraphedStep` records that step once for a fixed batch shape and replays it, copying each new
batch into the recorded input buffers first.

::

    net = TrainableProgram(program).to("cuda", torch.float32)
    lr = torch.tensor(1e-4, device="cuda")              # a tensor: the replay reads it, so it can change
    opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=True)

    def loss_fn(energy, forces, batch):
        return ((energy - batch["energy"]) ** 2).mean() + ((forces - batch["forces"]) ** 2).mean()

    step = GraphedStep(net, opt, loss_fn, batches[0])
    for batch in batches:
        loss = step(batch)   # the loss tensor, on the device (read it with .item() when needed)

A batch is a dict of tensors on the weights' device: ``positions``, ``species``, ``system``, ``sender``,
``receiver`` and ``shifts`` as for :meth:`~turbomace.training.TrainableProgram.forward`, plus whatever ``loss_fn``
reads (labels, weights). Every batch must match the first in shapes and dtypes (pad edges with
:func:`pad_edges`), and in ``n_systems``, features and heads, which are fixed at recording.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

__all__ = ["GraphedStep", "pad_edges"]

_GRAPH = ("positions", "species", "system", "sender", "receiver", "shifts")


def pad_edges(batch: dict, n_edges: int, r_max: float) -> dict:
    """``batch`` with ``n_edges`` edges: the extra edges join atom 0 to itself with a shift of ``2 r_max`` along x.

    Such an edge's length is the shift's, beyond the cutoff, and does not depend on the positions, so it adds
    nothing to the energy, the forces or any gradient. Batches of one shape can then share one recorded graph.

    Parameters
    ----------
    batch : dict
        A batch, as for :class:`GraphedStep`.
    n_edges : int
        Edges in the result, at least the batch's.
    r_max : float
        The model's cutoff (:attr:`turbomace.model.TurboMACE.r_max`).

    Returns
    -------
    dict
        A shallow copy of ``batch`` with ``sender``, ``receiver`` and ``shifts`` padded.

    Raises
    ------
    ValueError
        If the batch has more than ``n_edges`` edges.
    """
    e = batch["sender"].shape[0]
    if e > n_edges:
        raise ValueError(f"the batch has {e} edges, more than n_edges={n_edges}")
    out = dict(batch)
    pad = n_edges - e
    sender = batch["sender"]
    out["sender"] = torch.cat([sender, sender.new_zeros(pad)])
    out["receiver"] = torch.cat([batch["receiver"], batch["receiver"].new_zeros(pad)])
    shift = batch["shifts"].new_zeros(pad, 3)
    shift[:, 0] = 2.0 * float(r_max)
    out["shifts"] = torch.cat([batch["shifts"], shift])
    return out


class GraphedStep:
    """One training step (clear gradients, energies and forces, loss, backward, optimiser step) recorded as a CUDA
    graph and replayed per batch.

    Parameters
    ----------
    net : TrainableProgram
        On a CUDA device.
    optimizer : torch.optim.Optimizer
        Over parameters of ``net``; one that steps on the device without host synchronisation, such as
        ``torch.optim.Adam(..., capturable=True)``. A group with ``capturable=False`` is refused. **A float learning
        rate is recorded as a constant:** to change it during training (schedules, warm-up), create the optimiser
        with a device tensor, ``lr=torch.tensor(1e-4, device="cuda")``, and change that tensor in place
        (``group["lr"].fill_(...)``; PyTorch's schedulers do this for tensor rates). A call after a float rate has
        been changed raises ``ValueError`` rather than training at the old rate.
    loss_fn : callable
        ``loss_fn(energy, forces, batch)`` to a scalar tensor; it must not synchronise with the host (no ``.item()``,
        no boolean indexing).
    example : dict
        A batch of the shape every later batch will have, used for the warm-up and the recording.
    n_systems : int, optional
        Systems per batch; default the number of distinct ``system`` indices in ``example``.
    features : dict, optional
        Joint-embedding features and heads, as for :meth:`~turbomace.training.TrainableProgram.forward`, fixed for
        every replay. To vary them per batch (each structure's head, charge or spin), give every batch an
        ``"inputs"`` entry instead, ``net.prepare_inputs(system, n_systems, features)`` of that batch. Its tensors
        are copied into the recorded ones like the rest of the batch, and every later batch must then carry one.
    warmup : int
        Eager steps on ``example`` on a side stream before recording, as PyTorch's capture needs. **They are
        training steps:** the weights and optimiser state move as in ``warmup`` ordinary steps on ``example``.
    backward_inputs : bool
        Back-propagate only to the parameters (``loss.backward(inputs=...)``), skipping the leaf positions.

    Attributes
    ----------
    loss : torch.Tensor
        The recorded loss; each call overwrites it.
    energy : torch.Tensor
        Detached energies from the recorded step, overwritten by each call.
    forces : torch.Tensor
        Detached forces from the recorded step, overwritten by each call.
    record_seconds : float
        Seconds spent recording (warm-up excluded).

    Raises
    ------
    ValueError
        If ``net`` is not on a CUDA device, the optimiser is not capturable, a batch has the wrong shape, or a
        float learning rate has changed since recording.
    """

    def __init__(self, net, optimizer, loss_fn: Callable, example: dict, *, n_systems: Optional[int] = None,
                 features: Optional[dict] = None, warmup: int = 3, backward_inputs: bool = True):
        import time

        weight = next(iter(net.weights.values()))
        if weight.device.type != "cuda":
            raise ValueError(f"GraphedStep needs the weights on a CUDA device, not {weight.device}")
        for group in optimizer.param_groups:
            if group.get("capturable") is False:
                raise ValueError("the optimiser must step without host synchronisation: create it with "
                                 "capturable=True (torch.optim.Adam, AdamW and others)")
        if warmup < 1:
            raise ValueError("warmup must be at least 1")
        missing = [k for k in _GRAPH if k not in example]
        if missing:
            raise ValueError(f"the batch lacks {missing}")
        self.net, self.optimizer, self.loss_fn = net, optimizer, loss_fn
        if n_systems is None:
            n_systems = int(torch.unique(example["system"]).numel())
        self.n_systems = int(n_systems)
        self.static = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in example.items()
                       if k != "inputs"}
        self._check(example)
        self._batch_inputs = "inputs" in example
        if self._batch_inputs:
            if features is not None:
                raise ValueError("give features or the batches' inputs, not both")
            self.inputs = {k: (None if v is None else v.detach().clone()) for k, v in example["inputs"].items()}
        else:
            self.inputs = net.prepare_inputs(example["system"], self.n_systems, features)
        self._params = [p for p in net.parameters() if p.requires_grad]
        self._backward_inputs = bool(backward_inputs)

        stream = torch.cuda.Stream(device=weight.device)
        stream.wait_stream(torch.cuda.current_stream(weight.device))
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                self._step()
        torch.cuda.current_stream(weight.device).wait_stream(stream)
        torch.cuda.synchronize(weight.device)
        self.graph = torch.cuda.CUDAGraph()
        t0 = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.loss, self.energy, self.forces = self._step()
        torch.cuda.synchronize(weight.device)
        self.record_seconds = time.perf_counter() - t0
        self._float_lr = [(i, g["lr"]) for i, g in enumerate(optimizer.param_groups) if not torch.is_tensor(g["lr"])]

    def _check(self, batch):
        for k, v in self.static.items():
            if not torch.is_tensor(v):
                continue
            b = batch.get(k)
            if not torch.is_tensor(b) or b.shape != v.shape or b.dtype != v.dtype or b.device != v.device:
                got = None if b is None else (tuple(b.shape), b.dtype, getattr(b, "device", None))
                raise ValueError(f"batch[{k!r}] must be a tensor of shape {tuple(v.shape)}, {v.dtype} on "
                                 f"{v.device} as at recording (got {got}); pad edges with pad_edges")

    def _step(self):
        s = self.static
        self.optimizer.zero_grad(set_to_none=True)
        energy, forces = self.net.energy_forces(s["positions"], s["species"], s["system"], s["sender"],
                                                s["receiver"], s["shifts"], self.n_systems, inputs=self.inputs)
        loss = self.loss_fn(energy, forces, s)
        loss.backward(inputs=self._params if self._backward_inputs else None)
        self.optimizer.step()
        return loss.detach(), energy.detach(), forces.detach()

    def __call__(self, batch: dict) -> torch.Tensor:
        """Copy ``batch`` into the recorded buffers and replay the step; returns :attr:`loss` (on the device)."""
        self._check(batch)
        for i, lr in self._float_lr:
            if self.optimizer.param_groups[i]["lr"] != lr:
                raise ValueError(f"the learning rate of group {i} changed from {lr} to "
                                 f"{self.optimizer.param_groups[i]['lr']}, but a float rate is a constant of the "
                                 "recorded step: create the optimiser with lr=torch.tensor(..., device=...) and "
                                 "change it in place")
        new_inputs = batch.get("inputs")
        if self._batch_inputs and new_inputs is None:
            raise ValueError("the step was recorded with per-batch inputs: give every batch its \"inputs\" "
                             "(prepare_inputs), or the last batch's heads and features would be reused")
        if new_inputs is not None:
            if set(new_inputs) != set(self.inputs) or any(
                    (a is None) != (b is None) or (a is not None and (a.shape != b.shape or a.dtype != b.dtype))
                    for k in self.inputs for a, b in [(self.inputs[k], new_inputs[k])]):
                raise ValueError("batch['inputs'] must have the recorded inputs' names, shapes and dtypes "
                                 "(prepare_inputs of a batch of the same systems)")
        for k, v in self.static.items():
            if torch.is_tensor(v):
                v.copy_(batch[k], non_blocking=True)
        if new_inputs is not None:
            for k, v in self.inputs.items():
                if v is not None:
                    v.copy_(new_inputs[k], non_blocking=True)
        self.graph.replay()
        return self.loss
