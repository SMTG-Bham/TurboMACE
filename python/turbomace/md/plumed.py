"""Classical adapter for the shared PLUMED batch lifecycle."""

import numpy as np
import torch

from ..pimd.plumed import PlumedBias

__all__ = ["PlumedBias"]


def _check_options(md, bias, first_step, exchange):
    if type(bias) is not PlumedBias:
        raise TypeError("MD bias must be a PlumedBias")
    if first_step or bias.restart_step is not None:
        raise ValueError("first_step cannot restore PLUMED history and cached forces in classical MD")
    if exchange is not None or md.domains is not None or type(md.model).__name__ == "MultiGPU":
        raise ValueError("MD PLUMED currently requires independent structures on a single device")
    if md.hma is not None or any(getattr(c, "evaluates", False) for c in md.ensemble.components):
        raise ValueError("MD PLUMED cannot be combined with HMA or Monte Carlo trial evaluations")


class _Session:
    """One live batch. Split into single contexts only when retrying interrupted systems."""

    def __init__(self, bias, accepted=None):
        self.bias = bias
        self.accepted = accepted
        self.candidate = None

    @classmethod
    def start(cls, template, items, cfg):
        indices = [it.index for it in items]
        bias = template.subset(indices)
        masses = [it.masses for it in items]
        offsets = np.cumsum([0] + [it.n for it in items])
        bias._open(range(len(items)), [it.sid for it in items], offsets, np.concatenate(masses),
                   [it.pbc.all() for it in items], [it.kt for it in items], cfg["timestep"], False,
                   [template._validated[i] for i in indices])
        return cls(bias)

    def retry(self, items, results, waiting):
        """A re-admitted structure first reuses the accepted force, even after a hill deposition."""
        if all(results[it.index] is not None for it in items):
            return
        if self.bias._transfer is not None:
            interrupted = self.bias._transfer.future is not None
            self.bias.drain()
            if interrupted and self.bias.mode == "passthrough":
                raise RuntimeError("cannot replay an interrupted passthrough PLUMED action on a new batch")
        if self.bias.pending is not None:
            raise RuntimeError("cannot roll back a PLUMED action after an interrupted force application")
        end = sum(it.n for it in items)
        for w in reversed(range(len(items))):
            it = items[w]
            batch = self.bias._batch.pop()
            if results[it.index] is None:
                child = self.bias.subset([w])
                child._batch = batch
                child._periodic = bool(it.pbc.all())
                child.files = [self.bias.files[w]]
                child.last_update = self.bias.last_update
                cached = None
                if self.accepted is not None:
                    e, f, v = self.accepted
                    cached = tuple(x.cpu().clone() for x in (e[w:w+1], f[end-it.n:end], v[w:w+1]))
                waiting[it.index] = _Session(child, cached)
            else:
                batch.close()
            end -= it.n

    def apply(self, b, step):
        """Add the PLUMED increments before constraint projection. Preserve bare model energy."""
        b.model_energy = b.energy
        if step == self.bias.last_update:
            self.candidate = tuple(x.to(b.pos.device) for x in self.accepted)
        else:
            self.candidate = self.bias._evaluate(step, b.pos, b.cell, b.offsets, b.pos.device,
                                                 model=(b.energy, b.forces, b.W))
        energy, forces, strain = self.candidate
        b.bias_energy = energy
        b.energy = b.energy + energy
        b.forces = b.forces + forces
        if b.W is not None:
            b.W = b.W + strain

    def commit(self, step):
        if step != self.bias.last_update:
            self.bias.commit(step)
        self.accepted, self.candidate = self.candidate, None

    def close(self):
        self.bias.close()
