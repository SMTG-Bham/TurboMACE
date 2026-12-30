"""Seed blocks for the force and stress derivatives of an affine readout."""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
import torch


def voigt(m):
    """Symmetric strain components in ASE order, including any leading batch dimensions."""
    s = 0.5 * (m + m.transpose(-1, -2))
    return torch.stack([s[..., 0, 0], s[..., 1, 1], s[..., 2, 2], s[..., 1, 2], s[..., 0, 2], s[..., 0, 1]], -1)


def _rows(derivatives, volume):
    """Concatenate Cartesian force rows and, optionally, stress rows for each seed."""
    values = -derivatives[0].flatten(-2)
    if volume is not None:
        stress = voigt(derivatives[1]) / volume[:, None]
        values = torch.cat((values, stress.flatten(-2)), dim=-1)
    return values


def _grad(output, inputs, seed):
    if len(seed) == 1:
        grads = torch.autograd.grad(output, inputs, grad_outputs=seed[0], retain_graph=True, allow_unused=True)
        return [g[None] if g is not None else v.new_zeros((1, *v.shape)) for v, g in zip(inputs, grads)]
    grads = torch.autograd.grad(output, inputs, grad_outputs=seed, is_grads_batched=True, retain_graph=True,
                                allow_unused=True)
    return [g if g is not None else v.new_zeros((len(seed), *v.shape)) for v, g in zip(inputs, grads)]


def _layout(counts, stress):
    """For each output row give its local seed and system. One seed covers all systems that have that row."""
    count = int(counts.max())
    local = np.concatenate([np.arange(3 * n) for n in counts])
    system = np.repeat(np.arange(len(counts)), 3 * counts)
    if stress:
        local = np.r_[local, 3 * count + np.tile(np.arange(6), len(counts))]
        system = np.r_[system, np.repeat(np.arange(len(counts)), 6)]
    return local, system


@contextmanager
def sweep_stream(device, capture):
    """Run the forward and all corresponding backwards on the same side stream."""
    if not capture:
        yield
        return
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(caller)
        try:
            with torch.cuda.stream(side):
                yield
        finally:
            caller.wait_stream(side)


def _clock(device):
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    return time.perf_counter()


class Sweep:
    """One direction of the mixed derivative on one batch's live autograd graph."""

    def __init__(self, phi, wrt, counts, volume, direction, block):
        self.phi, self.wrt, self.volume = phi, wrt, volume
        systems, weights = phi.shape
        self.force_rows = 3 * len(wrt[0])
        self.rows = self.force_rows + (6 * systems if volume is not None else 0)
        self.direct = direction == "weights"
        if self.direct:
            self.count = weights
            self.output = phi.sum(dim=0)
            self.columns = torch.arange(weights, device=phi.device)
        else:
            # The derivatives of sum(c * phi) with respect to positions and strain are linear in c.
            # A separate row of c for each system keeps the systems' contributions independent.
            self.c = torch.ones_like(phi, requires_grad=True)
            deriv = torch.autograd.grad((self.c * phi).sum(), wrt, create_graph=True, retain_graph=True,
                                        allow_unused=True)
            self.output = _rows([torch.zeros_like(v) if g is None else g for v, g in zip(wrt, deriv)], volume)
            local, system = _layout(counts, volume is not None)
            self.count = int(local.max()) + 1
            # Gather the rows for each block without a device nonzero or a padded [largest, systems, P] result.
            order = np.argsort(local, kind="stable")
            self.cuts = np.r_[0, np.cumsum(np.bincount(local))]
            self.columns = torch.as_tensor(local, device=phi.device)
            self.order = torch.as_tensor(order, device=phi.device)
            self.members = torch.as_tensor(system[order], device=phi.device)
            self.indices = self.columns[self.order]
        self.width = min(block, self.count)
        self.offsets = torch.arange(self.width, device=phi.device)
        self.graph = None
        self.record_seconds = 0.
        self.sampled = None

    def record(self):
        """Capture only the VJP. All saved tensors belong to this batch and stay live until its last copy."""
        from ._graphed import capture

        start = _clock(self.phi.device)
        self.static = self.seed(0)

        def run():
            self.value = self.apply(self.static)

        self.graph = capture(run, torch.cuda.current_stream(self.phi.device), None, warm=run)
        self.record_seconds = _clock(self.phi.device) - start

    def seed(self, start):
        # A short final block has zero seeds at the end, keeping every replay the same shape.
        return ((start + self.offsets[:, None]) == self.columns[None]).to(self.phi.dtype)

    def apply(self, seed):
        if self.direct:
            return _rows(_grad(self.output, self.wrt, seed), self.volume)
        if not self.output.requires_grad:
            return self.phi.new_zeros((len(seed), *self.phi.shape))
        return _grad(self.output, (self.c,), seed)[0]

    def _write(self, result, first):
        stop = min(first + self.width, self.count)
        if self.graph is None:
            value = self.apply(self.seed(first))
        else:
            self.static.copy_(self.seed(first))
            self.graph.replay()
            value = self.value
        # The replay overwrites value. Each copy below completes on its stream before the next replay.
        if self.direct:
            result[:, first:stop].copy_(value[:stop - first].T)
        else:
            part = slice(int(self.cuts[first]), int(self.cuts[stop]))
            result.index_copy_(0, self.order[part], value[self.indices[part] - first, self.members[part]])

    def run(self):
        if self.sampled is None:
            result = self.phi.new_empty((self.rows, self.phi.shape[1]))
            done = ()
        else:
            result, done = self.sampled
            self.sampled = None
        for first in range(0, self.count, self.width):
            if first not in done:
                self._write(result, first)
        return result[:self.force_rows], result[self.force_rows:]

    def estimate(self, started):
        """Time setup plus three representative blocks, including seed generation and output copies."""
        result = self.phi.new_empty((self.rows, self.phi.shape[1]))
        blocks = (self.count + self.width - 1) // self.width
        self._write(result, 0)
        ready = _clock(self.phi.device)
        samples = []
        starts = (0, (blocks // 2) * self.width, (blocks - 1) * self.width)
        for first in starts:
            begin = _clock(self.phi.device)
            self._write(result, first)
            samples.append(_clock(self.phi.device) - begin)
        # _write copied these rows out of any replay buffer. Finish them
        # only if this probe wins and is still live on this very batch.
        self.sampled = result, starts
        per_block = float(np.median(samples))
        return dict(first_seconds=ready - started, blocks=blocks, block_seconds=per_block,
                    record_seconds=self.record_seconds,
                    estimate_seconds=ready - started + (blocks - 1) * per_block)


def calibrate(phi, wrt, counts, volume, block, capture, preferred):
    """Time both ways. Return scalar timings and, separately, a winning probe for this batch only."""
    start = _clock(phi.device)
    estimates = {}
    # Try the predicted winner last. Holding both candidates for comparison
    # would keep two sets of saved tensors and CUDA graph pools alive.
    other = "weights" if preferred == "coordinates" else "coordinates"
    for direction in (other, preferred):
        before = _clock(phi.device)
        probe = Sweep(phi, wrt, counts, volume, direction, block)
        if capture:
            probe.record()
        estimates[direction] = probe.estimate(before)
        if direction == other:
            del probe
    chosen = min(estimates, key=lambda name: estimates[name]["estimate_seconds"])
    plan = {"direction": chosen, "costs": estimates, "probe_seconds": _clock(phi.device) - start,
            "reused": chosen == preferred}
    return plan, probe if chosen == preferred else None
