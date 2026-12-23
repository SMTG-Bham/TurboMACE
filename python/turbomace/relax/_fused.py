"""The fixed-cell L-BFGS step of a batch of small systems as one CUDA kernel (``cpp/src/cuda/cuda_relax.cu``).

A step is bound by the host at a few hundred atoms: the convergence bookkeeping, the L-BFGS update with its graph
copies, the skin bound and the live-atom count are about 100 tiny launches. :class:`FusedStep` keeps the batch and the
optimiser's state in fixed buffers that one kernel, with one block per system, updates in place. It takes the steps of
:func:`~turbomace.relax.driver._advance_once` and :func:`~turbomace.relax.optimizers._lbfgs_compact` up to rounding, with
the state in the same layout, so refills merge batches as before. ``TM_RELAX_FUSED=0``: the torch kernels (A/B).
"""

from __future__ import annotations

import torch

from .._env import env_off
from .optimizers import CURVATURE_EPS, LBFGS, Layout, _lbfgs_lean

# The most atoms per system: one block handles a system, so a larger one uses too little of the GPU.
MAX_ATOMS = 8192


def fused_step(b, opt, fmax, max_steps):
    """A :class:`FusedStep` for the batch ``b``, or ``None`` when its steps need the torch kernels."""
    from .. import _core

    if (type(opt) is not LBFGS or "rinv" not in b.opt_state or b.relax_cell or b.cons is not None
            or b.node_e is not None or not b.s.is_cuda or b.s.dtype != torch.float64 or torch.version.hip is not None
            or not hasattr(_core, "relax_lbfgs") or opt.m > 32 or not 0 < min(b.counts) or max(b.counts) > MAX_ATOMS
            or type(b.layout) is not Layout or b.layout.segments.perm is not None
            or b.layout.segments.offsets is None or _lbfgs_lean(b.n_atoms) or env_off("TM_RELAX_FUSED")):
        return None
    return FusedStep(b, opt, fmax, max_steps)


class FusedStep:
    """The buffers and kernel arguments of one batch (a refill makes a new batch, and a new object)."""

    def __init__(self, b, opt, fmax, max_steps):
        from .. import _core

        N, S, dev = b.n_atoms, len(b.counts), b.s.device
        z = lambda *shape, dt=torch.float64: torch.zeros(shape, dtype=dt, device=dev)  # noqa: E731
        for name in ("s", "steps", "done", "converged", "failed", "energy", "forces"):  # written in place from here on
            setattr(b, name, getattr(b, name).clone(memory_format=torch.contiguous_format))
        for k, t in b.opt_state.items():
            b.opt_state[k] = t.contiguous()
        self.b, self.version = b, None
        self.out = (z(S), z(N, 3), None)  # the engine writes its results here
        self.anchor, self.work, self.status = z(N, 3), z(N, 3), z(2)
        self.scratch, self.ticket = z(2 * S), z(1, dt=torch.int32)
        a = self.args = _core.RelaxLbfgsArgs()
        a.n_atoms, a.n_systems, a.pairs, a.max_steps = N, S, opt.m, int(max_steps)
        a.fmax, a.h0, a.maxstep, a.curvature_eps = float(fmax), opt.h0, float(opt.maxstep), CURVATURE_EPS
        self._offsets = b.layout.segments.offsets.to(torch.int64).contiguous()
        a.offsets = self._offsets.data_ptr()
        for name, t in (("x", b.s), ("last_energy", b.energy), ("last_forces", b.forces), ("steps", b.steps),
                        ("done", b.done), ("converged", b.converged), ("failed", b.failed), *b.opt_state.items(),
                        ("anchor", self.anchor), ("work", self.work), ("status", self.status),
                        ("scratch", self.scratch), ("ticket", self.ticket)):
            setattr(a, name, t.data_ptr())
        self._run = _core.relax_lbfgs

    def step(self, res):
        """Convergence bookkeeping and one optimiser step for every live system, from the evaluation ``res``."""
        b = self.b
        if b.nl["version"] != self.version:  # the skin bound of a fixed cell: 2 max |x - anchor| (neighbors.skin_bound)
            ref = b.nl["ref"]
            if ref["mode"] == "strain":
                self.anchor.copy_(torch.einsum("ni,nij->nj", ref["frac"], b.ref_cell[ref["system"]]))
            else:
                self.anchor.copy_(ref["pos"])
            self.version = b.nl["version"]
        energy, forces = (t.to(torch.float64).contiguous() for t in (res["energy"], res["forces"]))
        self.args.energy, self.args.forces = energy.data_ptr(), forces.data_ptr()
        with torch.cuda.device(b.s.device):
            self._run(self.args, torch.cuda.current_stream().cuda_stream)

    def read(self):
        """``(skin bound, live atoms)`` after the last step (the step's one host sync)."""
        return self.status.tolist()
