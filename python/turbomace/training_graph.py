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

For batches of several shapes, :class:`GraphedSteps` keeps one recording per shape in a bounded cache, padding edge
counts up to a bucket so that batches of one atom count share a recording.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Optional

import torch

__all__ = ["GraphedStep", "GraphedSteps", "pad_edges"]

_GRAPH = ("positions", "species", "system", "sender", "receiver", "shifts")


def _generator_matches_device(generator_device: torch.device, device: torch.device) -> bool:
    # A generator constructed with device="cuda" may report an unindexed device.
    # Tensor devices always have an index on CUDA.
    if generator_device.type == "cuda" and generator_device.index is None:
        generator_device = torch.device("cuda", torch.cuda.current_device())
    return generator_device == device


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
        no boolean indexing). With ``strain=True``, ``loss_fn(energy, forces, batch, de_dstrain)``.
    example : dict or sequence of dict
        A batch of the shape every later batch will have, used for the warm-up and the recording; with
        ``accumulate=k``, a sequence of ``k`` such batches.
    n_systems : int, optional
        Systems per batch; default the number of distinct ``system`` indices in ``example``.
    features : dict, optional
        Joint-embedding features and heads, as for :meth:`~turbomace.training.TrainableProgram.forward`, fixed for
        every replay. Per-system values (heads, per-system features) belong to the system index: each batch's atoms
        take the rows of their own ``system``, however the atoms are ordered. Per-atom features stay with the
        example's atoms, row for row. To vary them per batch (each structure's head, charge or spin), give every
        batch an ``"inputs"`` entry instead, ``net.prepare_inputs(system, n_systems, features)`` of that batch. Its
        tensors are copied into the recorded ones like the rest of the batch, and every later batch must then carry
        one.
    warmup : int
        Eager steps on ``example`` on a side stream before recording, as PyTorch's capture needs.
    train_warmup : bool
        ``True`` (default): **the warm-up steps are training steps**, and the weights and optimiser state move as in
        ``warmup`` ordinary steps on ``example``. ``False``: the weights and the optimiser state are put back after
        the warm-up, so making the step trains nothing (resuming from a checkpoint, a second shape sharing the
        weights). State the optimiser creates during the warm-up is put back to zeros, its initial value for
        ``Adam`` and ``AdamW``; for another optimiser without state yet, take one ordinary step first.
    backward_inputs : bool
        Back-propagate only to the parameters (``loss.backward(inputs=...)``), skipping the leaf positions.
    accumulate : int
        Batches per optimiser step. With ``k > 1`` each call takes a sequence of ``k`` batches, back-propagates
        ``loss / k`` of each into the same gradients and steps once (the gradient of the mean loss), all in one
        recorded graph.
    skip_nonfinite : bool
        Leave the weights and the optimiser state (moments and step count) unchanged when the loss or a gradient
        is not finite, decided on the device without a host synchronisation (:attr:`skipped`, :attr:`skips`).
        It keeps a copy of the weights and the optimiser state.
    pool : optional
        A memory pool shared with other recordings (``torch.cuda.graph_pool_handle()``, or another recording's
        ``graph.pool()``). The recordings then reuse one another's working memory, so **their outputs** (``loss``,
        ``energy``, ``forces``, ``de_dstrain``) **are valid only until any of them is replayed again**, not only
        this one; read or copy them first. :class:`GraphedSteps` uses this with ``share_pool=True``.
    strain : bool
        Also pass the loss each system's strain derivative ``de_dstrain`` ``(n_systems, 3, 3)`` in eV, from
        :meth:`~turbomace.training.TrainableProgram.energy_forces_strain`, for stress or virial losses: stress in
        ASE's sign is ``de_dstrain / volume`` (carry the volumes in the batch).
    one_shift : turbomace.training.OneShift, optional
        Estimate the weight gradient with two first-order passes. Give one
        estimator for this net with the same ``strain`` setting, shared across
        shapes. The default uses exact gradients. A fresh estimator uses the
        first example to initialise its scale, even with ``train_warmup=False``.
        With training disabled during warm-up, the random stream, scale and
        outlier count are restored in place before recording.

    Attributes
    ----------
    loss : torch.Tensor
        The recorded loss (the mean over the batches with ``accumulate > 1``); each call overwrites it.
    energy : torch.Tensor or tuple of torch.Tensor
        Detached energies from the recorded step, overwritten by each call (one per batch with ``accumulate > 1``).
    forces : torch.Tensor or tuple of torch.Tensor
        Detached forces from the recorded step, likewise.
    de_dstrain : torch.Tensor or tuple of torch.Tensor or None
        With ``strain=True``, detached strain derivatives from the recorded step, likewise.
    skipped : torch.Tensor or None
        With ``skip_nonfinite``: a device boolean, whether the last call left the weights unchanged.
    skips : torch.Tensor or None
        With ``skip_nonfinite``: a device integer, the calls skipped so far.
    record_seconds : float
        Seconds spent recording (warm-up excluded).

    Raises
    ------
    ValueError
        If ``net`` is not on a CUDA device, the optimiser is not capturable, a batch has the wrong shape, keys or
        constant entries, or since the recording a float learning rate has changed, or the weights' storage, dtype
        or device, the trainable set, the optimiser's state tensors, parameter groups or other options have
        changed (the recorded step would go on training the old ones: make a new ``GraphedStep``, with
        ``train_warmup=False`` to train nothing while recording).

    Notes
    -----
    With a module that trains only some elements (``TrainableProgram(elements=...)``), the recorded step cannot
    raise for a batch holding another element: those systems get NaN energies, so the loss is NaN (and with
    ``skip_nonfinite`` the step is skipped). The example batch is checked when the step is made.

    A plain ``net.load_state_dict`` copies into the existing weights and keeps the recording valid.
    ``optimizer.load_state_dict`` replaces the optimiser's state tensors (the step count, the learning-rate tensor)
    and is refused at the next call: resume by loading both state dicts and making the ``GraphedStep`` afterwards,
    with ``train_warmup=False``. Eager evaluations (validation) between calls do not disturb the recording.
    """

    def __init__(self, net, optimizer, loss_fn: Callable, example, *, n_systems: Optional[int] = None,
                 features: Optional[dict] = None, warmup: int = 3, train_warmup: bool = True,
                 backward_inputs: bool = True, accumulate: int = 1, skip_nonfinite: bool = False,
                 strain: bool = False, pool=None, one_shift=None):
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
        if isinstance(accumulate, bool) or not isinstance(accumulate, int) or accumulate < 1:
            raise ValueError("accumulate must be a positive integer")
        self.accumulate = accumulate
        examples = self._batches(example)
        for b in examples:
            missing = [k for k in _GRAPH if k not in b]
            if missing:
                raise ValueError(f"the batch lacks {missing}")
        self.net, self.optimizer, self.loss_fn = net, optimizer, loss_fn
        self.strain = bool(strain)
        self.one_shift = one_shift
        if one_shift is not None:
            from .training import OneShift

            if not isinstance(one_shift, OneShift) or one_shift.net is not net or one_shift.strain != self.strain:
                raise ValueError("one_shift must be a OneShift for this net with matching strain")
            if not backward_inputs:
                raise ValueError("one_shift accumulates gradients only on the parameters, use backward_inputs=True")
            if one_shift.generator is not None:
                if not _generator_matches_device(one_shift.generator.device, weight.device):
                    raise ValueError(f"the OneShift random generator must be on the weights' CUDA device "
                                     f"({weight.device}, got {one_shift.generator.device})")
                if not hasattr(torch.cuda.CUDAGraph, "register_generator_state"):
                    raise ValueError("this PyTorch version needs the default generator for recorded OneShift")
        if n_systems is None:
            n_systems = int(torch.unique(examples[0]["system"]).numel())
        self.n_systems = int(n_systems)
        self._static = [{k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in b.items() if k != "inputs"}
                        for b in examples]
        for b, s in zip(examples, self._static):
            self._check(b, s)
        self._batch_inputs = "inputs" in examples[0]
        self._rows = None
        if any(("inputs" in b) != self._batch_inputs for b in examples):
            raise ValueError("give every batch its \"inputs\", or none")
        if self._batch_inputs:
            if features is not None:
                raise ValueError("give features or the batches' inputs, not both")
            self._inputs = [{k: (None if v is None else v.detach().clone()) for k, v in b["inputs"].items()}
                            for b in examples]
        else:  # per-system rows, gathered by each batch's system inside the step (#802)
            self._rows = net._system_inputs(self.n_systems, features)
            self._inputs = [net.prepare_inputs(b["system"], self.n_systems, features) if self._rows is None else None
                            for b in examples]
        self._params = [p for p in net.parameters() if p.requires_grad]
        self._backward_inputs = bool(backward_inputs)
        owned = [p for g in optimizer.param_groups for p in g["params"]]
        if not train_warmup:
            fresh = [p for p in owned if not optimizer.state.get(p)]
            if fresh and type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
                raise ValueError(f"train_warmup=False puts state the warm-up creates back to zeros, the initial "
                                 f"state of Adam and AdamW only: take one ordinary step with this "
                                 f"{type(optimizer).__name__} first")
            kept = self._snapshot(owned)
            if one_shift is not None:
                # A fresh estimator needs one pilot to set its first scale. Save
                # that scale and the random stream before the warm-up steps.
                inputs = self._batch_rows(self._static[0], self._inputs[0])
                self._shifted(self._static[0], inputs, prime=True)
                rng = one_shift.generator or torch.cuda.default_generators[weight.device.index]
                shift_state, rng_state = one_shift.state_dict(), rng.get_state()

        stream = torch.cuda.Stream(device=weight.device)
        stream.wait_stream(torch.cuda.current_stream(weight.device))
        try:
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    self._eager_step()
        finally:
            torch.cuda.current_stream(weight.device).wait_stream(stream)
            torch.cuda.synchronize(weight.device)
            if not train_warmup:
                self._restore(owned, kept)
                if one_shift is not None:
                    # Other shapes can already hold these two addresses.
                    one_shift._size.copy_(shift_state["size"])
                    one_shift._limited.copy_(shift_state["limited"])
                    rng.set_state(rng_state)
        self.skip_nonfinite = bool(skip_nonfinite)
        self.skipped = self.skips = None
        if self.skip_nonfinite:  # every tensor the optimiser step writes, and a copy to put back
            self._live = [p for p in owned] + [v for p in owned for v in optimizer.state[p].values()
                                               if torch.is_tensor(v)]
            self._kept = [t.detach().clone() for t in self._live]
            self.skipped = torch.zeros((), dtype=torch.bool, device=weight.device)
            self.skips = torch.zeros((), dtype=torch.int64, device=weight.device)
        torch.cuda.synchronize(weight.device)
        self.graph = torch.cuda.CUDAGraph()
        if one_shift is not None and one_shift.generator is not None:
            self.graph.register_generator_state(one_shift.generator)
        t0 = time.perf_counter()
        with torch.cuda.graph(self.graph, pool=pool):
            self.loss, self.energy, self.forces, self.de_dstrain = self._step()
        torch.cuda.synchronize(weight.device)
        self.record_seconds = time.perf_counter() - t0
        self._float_lr = [(i, g["lr"]) for i, g in enumerate(optimizer.param_groups) if not torch.is_tensor(g["lr"])]
        self._recorded = self._fingerprint()
        self._watch_state()
        self._consts = dict(getattr(net, "_consts", {}))  # the constants the graph reads stay allocated

    @property
    def static(self):
        """The recorded input buffers: a dict, or a list of dicts with ``accumulate > 1``."""
        return self._static[0] if self.accumulate == 1 else self._static

    @property
    def inputs(self):
        """The recorded prepared inputs: a dict, or a list of dicts with ``accumulate > 1``; with ``features`` whose
        inputs are all per system, the per-system rows (one dict) every batch's atoms take by their ``system``."""
        if self._rows is not None:
            return self._rows
        return self._inputs[0] if self.accumulate == 1 else self._inputs

    def _batches(self, batch):
        if self.accumulate == 1:
            if not isinstance(batch, dict):
                raise ValueError("a batch is a dict of tensors (a sequence of batches only with accumulate > 1)")
            return [batch]
        if isinstance(batch, dict) or len(batch) != self.accumulate:
            raise ValueError(f"accumulate={self.accumulate}: give a sequence of {self.accumulate} batches")
        return list(batch)

    def _check(self, batch, static):
        for k, v in static.items():
            if not torch.is_tensor(v):
                if k not in batch or not (batch[k] is v or _same(batch[k], v)):
                    raise ValueError(f"batch[{k!r}] is not a tensor, so it is a constant of the recorded step: every "
                                     f"batch must carry the recorded value {v!r} (make it a tensor to vary it)")
                continue
            b = batch.get(k)
            if not torch.is_tensor(b) or b.shape != v.shape or b.dtype != v.dtype or b.device != v.device:
                got = None if b is None else (tuple(b.shape), b.dtype, getattr(b, "device", None))
                raise ValueError(f"batch[{k!r}] must be a tensor of shape {tuple(v.shape)}, {v.dtype} on "
                                 f"{v.device} as at recording (got {got}); pad edges with pad_edges")
        extra = sorted(set(batch) - set(static) - {"inputs"})
        if extra:
            raise ValueError(f"the batch has entries the recorded step does not read: {extra} (the loss reads the "
                             "recorded batch's entries; record with an example that has them)")

    def _snapshot(self, owned):
        """Copies of the weights and the optimiser state, for :meth:`_restore`."""
        import copy

        state = {p: {k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                     for k, v in self.optimizer.state[p].items()} for p in owned if self.optimizer.state.get(p)}
        return [p.detach().clone() for p in owned], state

    def _restore(self, owned, kept):
        """Put the weights and the optimiser state back in place (their storage stays), state created since to
        zeros."""
        weights, state = kept
        with torch.no_grad():
            for p, w in zip(owned, weights):
                p.copy_(w)
            for p in owned:
                st = self.optimizer.state[p]
                old = state.get(p, {})
                for k, v in list(st.items()):
                    if k in old:
                        if torch.is_tensor(v):
                            v.copy_(old[k])
                        else:
                            st[k] = old[k]
                    elif torch.is_tensor(v):
                        v.zero_()
                    else:
                        raise ValueError(f"cannot put back the optimiser state {k!r} the warm-up created")
        self.optimizer.zero_grad(set_to_none=True)

    def _fingerprint(self):
        """What the recorded graph holds by address or as a constant: the weights' storage, dtype and device, the
        trainable set and the optimiser's groups and options (the float learning rate apart). The optimiser's state
        tensors are checked by :meth:`_state_changed` against those recorded."""
        params = tuple(self.net.parameters())
        groups = [(tuple(map(id, g["params"])),
                   {k: (("tensor", v.data_ptr()) if torch.is_tensor(v) else v) for k, v in g.items()
                    if k != "params" and not (k == "lr" and not torch.is_tensor(v))})
                  for g in self.optimizer.param_groups]
        shift = self.one_shift
        estimate = None
        if shift is not None:
            from .training import _reduced_matmul

            estimate = (id(shift), id(shift.net), shift.step, shift.limit, shift.strain, id(shift.generator),
                        tuple((id(t), t.data_ptr()) if t is not None else None for t in (shift._size, shift._limited)),
                        params[0].dtype == torch.float32 and _reduced_matmul())
        return dict(estimate=estimate, weights=tuple((id(p), p.data_ptr()) for p in params),
                    dtype=tuple((p.dtype, p.device) for p in params),
                    trainable=tuple(p.requires_grad for p in params), groups=groups)

    def _watch_state(self):
        """Record the optimiser's state tensors (each parameter's dict, key, tensor and address)."""
        self._state = self.optimizer.state
        self._state_tensors = [(st, k, v, v.data_ptr()) for g in self.optimizer.param_groups for p in g["params"]
                               for st in [self.optimizer.state[p]] for k, v in st.items() if torch.is_tensor(v)]

    def _state_changed(self) -> bool:
        return self.optimizer.state is not self._state or any(
            st.get(k) is not v or v.data_ptr() != ptr for st, k, v, ptr in self._state_tensors)

    def _eager_step(self):
        return self._step(record=False)

    def _batch_rows(self, batch, inputs):
        if self._rows is None:
            return inputs
        system = batch["system"].long()
        return {k: (None if v is None else v[system]) for k, v in self._rows.items()}

    def _shifted(self, batch, inputs, prime=False):
        """Use the existing loss signature and return unscaled predictions for logging."""
        count = len(self._static)

        def loss_fn(energy, forces, *strain):
            loss = self.loss_fn(energy, forces, batch, *strain)
            return loss / count if count > 1 else loss

        args = tuple(batch[k] for k in _GRAPH)
        return self.one_shift._backward(loss_fn, *args, self.n_systems, inputs=inputs, prime=prime)

    def _step(self, record=True):
        k = len(self._static)
        if record and self.skip_nonfinite and self.one_shift is not None:
            shift_buffers = (self.one_shift._size, self.one_shift._limited)
            previous = tuple(t.clone() for t in shift_buffers)
        self.optimizer.zero_grad(set_to_none=True)
        losses, energies, forces_, strains = [], [], [], []
        for s, inputs in zip(self._static, self._inputs):
            inputs = self._batch_rows(s, inputs)
            if self.one_shift is not None:
                scaled, predictions = self._shifted(s, inputs)
                losses.append(scaled * k if k > 1 else scaled)
                energies.append(predictions[0])
                forces_.append(predictions[1])
                strains.append(predictions[2] if self.strain else None)
                continue
            args = (s["positions"], s["species"], s["system"], s["sender"], s["receiver"], s["shifts"],
                    self.n_systems)
            if self.strain:
                energy, forces, de_dstrain = self.net.energy_forces_strain(*args, inputs=inputs)
                loss = self.loss_fn(energy, forces, s, de_dstrain)
                strains.append(de_dstrain.detach())
            else:
                energy, forces = self.net.energy_forces(*args, inputs=inputs)
                loss = self.loss_fn(energy, forces, s)
                strains.append(None)
            (loss / k if k > 1 else loss).backward(inputs=self._params if self._backward_inputs else None)
            losses.append(loss.detach())
            energies.append(energy.detach())
            forces_.append(forces.detach())
        loss = losses[0] if k == 1 else torch.stack(losses).mean()
        if record and self.skip_nonfinite:
            with torch.no_grad():
                grads = [p.grad for p in self._params if p.grad is not None]
                ok = torch.isfinite(loss)
                if grads:  # the largest magnitude of each gradient: NaN or inf when any element is
                    ok = ok & torch.isfinite(torch.stack(torch._foreach_norm(grads, float("inf")))).all()
                torch._foreach_copy_(self._kept, [t.detach() for t in self._live])
            self.optimizer.step()
            with torch.no_grad():
                for t, kept in zip(self._live, self._kept):
                    t = t.detach()
                    torch.where(ok, t, kept, out=t)
                if self.one_shift is not None:
                    for t, kept in zip(shift_buffers, previous):
                        torch.where(ok, t, kept, out=t)
                self.skipped.copy_(~ok)
                self.skips.add_((~ok).long())
        else:
            self.optimizer.step()
        if k == 1:
            return loss, energies[0], forces_[0], strains[0]
        return loss, tuple(energies), tuple(forces_), (tuple(strains) if self.strain else None)

    def _changes(self):
        now, rec = self._fingerprint(), self._recorded
        why = {"estimate": "the OneShift state, settings or matrix precision",
               "dtype": "the weights' dtype or device (net.to())",
               "weights": "the weights' storage (net.to(), a replaced Parameter or .data)",
               "trainable": "the trainable set (requires_grad)",
               "groups": "the optimiser's parameter groups or options (add_param_group, betas, weight decay, ...)"}
        # the options present at recording: keys added since (a scheduler's initial_lr) are not read by the step
        now["groups"] = [(ids, {k: opts.get(k, _MISSING) for k in old}) for (ids, opts), (_, old)
                         in zip(now["groups"], rec["groups"])] + now["groups"][len(rec["groups"]):]
        out = [text for key, text in why.items() if not _same(now[key], rec[key])]
        if self._state_changed():
            out.append("the optimiser's state tensors (optimizer.load_state_dict)")
        return out

    def __call__(self, batch) -> torch.Tensor:
        """Copy ``batch`` (with ``accumulate > 1``, a sequence of batches) into the recorded buffers and replay the
        step; returns :attr:`loss` (on the device)."""
        batches = self._batches(batch)
        for b, s in zip(batches, self._static):
            self._check(b, s)
        for i, lr in self._float_lr:
            if self.optimizer.param_groups[i]["lr"] != lr:
                raise ValueError(f"the learning rate of group {i} changed from {lr} to "
                                 f"{self.optimizer.param_groups[i]['lr']}, but a float rate is a constant of the "
                                 "recorded step: create the optimiser with lr=torch.tensor(..., device=...) and "
                                 "change it in place")
        changed = self._changes()
        if changed:
            raise ValueError(f"{'; '.join(changed)} changed since the step was recorded, and the recorded step would "
                             "go on training the old ones: make a new GraphedStep (train_warmup=False trains "
                             "nothing while recording)")
        for b, recorded in zip(batches, self._inputs):
            new_inputs = b.get("inputs")
            if new_inputs is not None and not self._batch_inputs:
                raise ValueError("the step was recorded with features, not per-batch inputs: a batch's \"inputs\" "
                                 "would not be read (record with an example that carries them)")
            if self._batch_inputs and new_inputs is None:
                raise ValueError("the step was recorded with per-batch inputs: give every batch its \"inputs\" "
                                 "(prepare_inputs), or the last batch's heads and features would be reused")
            if new_inputs is not None:
                if set(new_inputs) != set(recorded) or any(
                        (a is None) != (c is None) or (a is not None and (a.shape != c.shape or a.dtype != c.dtype))
                        for k in recorded for a, c in [(recorded[k], new_inputs[k])]):
                    raise ValueError("batch['inputs'] must have the recorded inputs' names, shapes and dtypes "
                                     "(prepare_inputs of a batch of the same systems)")
        for b, s, recorded in zip(batches, self._static, self._inputs):
            for k, v in s.items():
                if torch.is_tensor(v):
                    v.copy_(b[k], non_blocking=True)
            new_inputs = b.get("inputs")
            if new_inputs is not None and self._batch_inputs:
                for k, v in recorded.items():
                    if v is not None:
                        v.copy_(new_inputs[k], non_blocking=True)
        self.graph.replay()
        return self.loss


class GraphedSteps:
    """Recorded training steps for batches of several shapes: one :class:`GraphedStep` per shape, recorded when the
    shape first appears and kept in a bounded least-recently-used cache.

    ::

        steps = GraphedSteps(net, opt, loss_fn, r_max=model.r_max, edge_bucket=256, max_graphs=8)
        for batch in batches:        # any atom counts and edge counts
            loss = steps(batch)
        print(steps.stats)           # calls, hits, recordings, evictions, record_seconds, pool_bytes, ...

    Each call trains exactly one step on its batch. A batch's edges are first padded with :func:`pad_edges` up to the
    next multiple of ``edge_bucket``, so counts rounded to the same multiple can share a recording;
    atom counts and every other entry's shape stay exact, so a batch of another atom count is another shape. A shape
    seen for the first time is recorded with ``train_warmup=False`` (recording trains nothing) and then replayed.
    When ``max_graphs`` recordings are held, the least recently used one is dropped: its graph and memory pool are
    released once nothing refers to its outputs any more (the ``loss`` tensors its calls returned).

    Batches of one shape must have one number of systems. By default each batch is required to carry a per-system
    tensor (the reference energies, say: leading dimension the number of systems at recording), which then tells
    shapes with different system counts apart; otherwise pass ``n_systems``, a function of the batch (it may read
    the device, a host synchronisation per call).

    Parameters
    ----------
    net, optimizer, loss_fn
        As for :class:`GraphedStep`.
    r_max : float, optional
        The model's cutoff (:attr:`turbomace.model.TurboMACE.r_max`), for the padding edges; needed with
        ``edge_bucket``.
    edge_bucket : int or None
        Pad edges up to a multiple of this (default 256); ``None`` keeps edge counts exact.
    max_graphs : int
        Recordings held at once (default 8).
    n_systems : callable, optional
        ``n_systems(batch) -> int``, part of the shape (see above).
    share_pool : bool
        Record every shape into one shared memory pool (default) instead of a pool each: the recordings then keep
        about one recording's working memory in all, not one each (44 recordings of about 150 atoms: 1.8 GiB
        against 50 GiB). **A call's returned loss (and** ``last``'s **outputs) are valid only until the next call,
        whatever its shape**: read or copy them before calling again (work queued on the stream before the call,
        such as ``total += loss``, is safe). ``False``: each recording keeps its own outputs until it is replayed
        again.
    **kwargs
        Passed to every :class:`GraphedStep`: ``warmup``, ``features``, ``backward_inputs``, ``skip_nonfinite``,
        ``strain``.

    Attributes
    ----------
    stats : dict
        ``calls``; ``hits`` (calls replaying a held recording); ``recordings`` (misses); ``evictions``;
        ``record_seconds`` (making the recordings: warm-up and recording); ``graphs`` (held now); ``pool_bytes``
        (device memory the held recordings keep, each measured as the growth of the allocator's reserved memory
        while it was made); ``edges`` and ``padded_edges`` (summed over calls).
    last : GraphedStep or None
        The recording the last call replayed (its ``energy``, ``forces``, ``skipped``).
    """

    def __init__(self, net, optimizer, loss_fn: Callable, *, r_max: Optional[float] = None,
                 edge_bucket: Optional[int] = 256, max_graphs: int = 8, n_systems: Optional[Callable] = None,
                 share_pool: bool = True, **kwargs):
        for key in ("example", "train_warmup", "accumulate", "pool"):
            if key in kwargs:
                raise TypeError(f"GraphedSteps makes each recording from the first batch of its shape, with "
                                f"train_warmup=False and accumulate=1: {key}= is not an option")
        if isinstance(max_graphs, bool) or not isinstance(max_graphs, int) or max_graphs < 1:
            raise ValueError("max_graphs must be a positive integer")
        if edge_bucket is not None:
            if isinstance(edge_bucket, bool) or not isinstance(edge_bucket, int) or edge_bucket < 1:
                raise ValueError("edge_bucket must be a positive integer or None")
            if r_max is None:
                raise ValueError("padding edges to a bucket needs the model's r_max")
        if n_systems is not None and not callable(n_systems):
            raise TypeError("n_systems must be a function of the batch")
        self.net, self.optimizer, self.loss_fn = net, optimizer, loss_fn
        self.r_max, self.edge_bucket, self.max_graphs, self.n_systems = r_max, edge_bucket, max_graphs, n_systems
        self.share_pool = bool(share_pool)
        self._pool_handle = None
        self.kwargs = kwargs
        self._held = OrderedDict()
        self._pool = {}
        self.last = None
        self.stats = dict(calls=0, hits=0, recordings=0, evictions=0, record_seconds=0.0, graphs=0, pool_bytes=0,
                          edges=0, padded_edges=0)

    @property
    def hit_rate(self) -> float:
        """Hits over calls (0 before the first call)."""
        return self.stats["hits"] / self.stats["calls"] if self.stats["calls"] else 0.0

    def pad(self, batch: dict) -> dict:
        """``batch`` with its edges padded up to the next multiple of ``edge_bucket`` (itself without a bucket)."""
        if self.edge_bucket is None:
            return batch
        e = int(batch["sender"].shape[0])
        target = max(1, -(-e // self.edge_bucket)) * self.edge_bucket
        return batch if target == e else pad_edges(batch, target, self.r_max)

    @staticmethod
    def _signature(value):
        if torch.is_tensor(value):
            return ("tensor", tuple(value.shape), value.dtype, value.device)
        if isinstance(value, dict):
            return ("dict", tuple(sorted((k, GraphedSteps._signature(v)) for k, v in value.items())))
        if value is None or isinstance(value, (bool, int, float, str)):
            return ("value", value)
        return ("object", id(value))

    def _prepare(self, batch):
        if not isinstance(batch, dict):
            raise ValueError("a batch is a dict of tensors")
        e = int(batch["sender"].shape[0])
        batch = self.pad(batch)
        key = tuple(sorted((k, self._signature(v)) for k, v in batch.items()))
        n = None
        if self.n_systems is not None:
            n = int(self.n_systems(batch))
            key = key + (("n_systems", n),)
        return batch, key, n, e

    def plan(self, batches) -> dict:
        """Predict hits, recordings, evictions and padding for a sequence, starting with an empty cache.

        Use host batches to compare cache sizes and buckets without allocating CUDA graphs. The input
        sequence must have the same layouts, labels and order as the training batches. This uses the
        same shape keys and edge padding as training, including a custom ``n_systems`` function. No
        model, loss or optimizer is called. The live cache and its statistics are unchanged. This
        predicts counts only and does not check the numerical values or GPU memory requirements.
        """
        held = OrderedDict()
        unique = set()
        edges = padded = hits = recordings = 0
        for raw in batches:
            batch, key, _, e = self._prepare(raw)
            edges += e
            padded += int(batch["sender"].shape[0]) - e
            if key in held:
                held.move_to_end(key)
                hits += 1
            else:
                if len(held) == self.max_graphs:
                    held.popitem(last=False)
                held[key] = None
                unique.add(key)
                recordings += 1
        return dict(calls=hits + recordings, hits=hits, recordings=recordings,
                    evictions=recordings - len(held), graphs=len(held), unique_shapes=len(unique),
                    edges=edges, padded_edges=padded)

    def __call__(self, batch: dict) -> torch.Tensor:
        """Pad ``batch``'s edges, then replay the recording of its shape (recording it first if it is new); returns
        that recording's :attr:`GraphedStep.loss`."""
        import time

        batch, key, n, e = self._prepare(batch)
        step = self._held.get(key)
        self.stats["calls"] += 1
        self.stats["edges"] += e
        self.stats["padded_edges"] += int(batch["sender"].shape[0]) - e
        if step is None:
            if n is None:
                count = int(torch.unique(batch["system"]).numel())
                if not any(torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == count
                           for k, v in batch.items() if k not in _GRAPH):
                    raise ValueError(f"the batch has {count} systems but no per-system tensor (leading dimension "
                                     f"{count}) to tell it from a batch of the same shapes with another number of "
                                     "systems: add one (the reference energies) or pass n_systems=")
            while len(self._held) >= self.max_graphs:
                old, evicted = self._held.popitem(last=False)
                if self.last is evicted:
                    self.last = None
                del evicted  # release before measuring reserved memory or allocating the replacement
                if not self.share_pool:
                    self._pool.pop(old, None)
                elif not self._held:  # the last recording using the shared pool just went away
                    self._pool.clear()
                    # The allocator can retire this pool even if a caller still holds
                    # the last loss tensor. A replacement needs a fresh handle.
                    self._pool_handle = None
                self.stats["evictions"] += 1
                self.stats["graphs"] = len(self._held)
                self.stats["pool_bytes"] = sum(self._pool.values())
            device = batch["positions"].device
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved(device)
            t0 = time.perf_counter()
            pool = self._pool_handle
            if self.share_pool and pool is None:
                pool = torch.cuda.graph_pool_handle()
            step = GraphedStep(self.net, self.optimizer, self.loss_fn, batch, n_systems=n, train_warmup=False,
                               pool=pool, **self.kwargs)
            self.stats["record_seconds"] += time.perf_counter() - t0
            torch.cuda.empty_cache()
            growth = max(0, torch.cuda.memory_reserved(device) - reserved)
            if self.share_pool:
                self._pool_handle = pool  # publish a new handle only after a successful recording
                # One running total for the shared pool. A per-miss entry would grow without
                # bound and make each later call sum the entire history of evictions.
                self._pool[None] = self._pool.get(None, 0) + growth
            else:
                self._pool[key] = growth
            self._held[key] = step
            self.stats["recordings"] += 1
        else:
            self._held.move_to_end(key)
            self.stats["hits"] += 1
        self.stats["graphs"] = len(self._held)
        self.stats["pool_bytes"] = sum(self._pool.values())
        self.last = step
        return step(batch)


_MISSING = object()


def _same(a, b) -> bool:
    try:
        return bool(a == b)
    except Exception:  # arrays and other values without one truth value
        try:
            import numpy as np

            return type(a) is type(b) and bool(np.array_equal(a, b))
        except Exception:
            return False
