"""Batched Bloch products on one primitive cell's energy and force graph (#783)."""

import threading

import numpy as np
import torch

from .reference.executor import ReferenceExecutor


class _Phase(torch.autograd.Function):
    """Mix pairs of real Hessian seeds at one sender gather inside the batched VJP.

    Each complex direction contributes two consecutive rows of the **mapped**
    axis. That axis is hidden from ordinary tensor operations in a vmap. Use
    the public batching rule to apply a different rotation at each edge.
    No other operation needs to see or mix these rows.
    """

    @staticmethod
    def forward(values, cosine, sine):
        raise RuntimeError("a Bloch phase acts only inside a batched Hessian product")

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass  # no third derivatives

    @staticmethod
    def vmap(info, in_dims, values, cosine, sine):
        batch = values.movedim(in_dims[0], 0)
        real, imag = batch.reshape(len(cosine), 2, *batch.shape[1:]).unbind(1)
        shape = cosine.shape + (1,) * (real.ndim - 2)
        c, s = cosine.reshape(shape), sine.reshape(shape)
        out = torch.stack((c * real - s * imag, s * real + c * imag), dim=1)
        return out.flatten(0, 1), 0


class TangentExecutor(ReferenceExecutor):
    """Attach the phase to the linearisation of *both* halves of a force calculation.

    The equilibrium forward and backward passes are ordinary real primitive-cell
    operations. On differentiating the gradient, a seed first traverses the
    recorded adjoint of each gather, from sender nodes to edges. It needs the
    forward phase there. On the way back through the original gather it needs
    the conjugate phase, before contributions from different images are summed.
    """

    def __init__(self, program, phases, **kw):
        super().__init__(program, **kw)
        self.cosine, self.sine = phases.cos(), phases.sin()
        self._rotation = None
        self._lock = threading.Lock()

    def _sender(self, x, snd):
        edges = x[snd]
        if edges.requires_grad:
            edges.register_hook(self._adjoint)
        return edges

    def _adjoint(self, grad):
        if self._rotation is None:  # first derivative, create_graph=True
            if grad.requires_grad:
                # Give this branch its own hook even if its incoming gradient
                # also feeds the (unphased) receiver path, e.g. an edge vector.
                grad = grad.clone()
                grad.register_hook(self._tangent)
            return grad
        c, s = self._rotation
        return _Phase.apply(grad, c, -s)

    def _tangent(self, grad):
        return _Phase.apply(grad, *self._rotation)

    def products(self, gradient, positions, vectors, batch_size):
        """One real and one imaginary seed per (wave vector, direction) pair."""
        def product(seed):
            return torch.autograd.grad(gradient, positions, grad_outputs=seed, retain_graph=True)[0]

        out = np.zeros(vectors.shape, dtype=np.complex128)
        qs, columns = np.nonzero(np.any(vectors != 0, axis=1))
        for start in range(0, len(qs), batch_size):
            q, k = qs[start:start + batch_size], columns[start:start + batch_size]
            chunk = vectors[q, :, k]
            seed = torch.as_tensor(np.stack((chunk.real, chunk.imag), axis=1), dtype=positions.dtype,
                                   device=positions.device).reshape(-1, *positions.shape)
            indices = torch.as_tensor(q, device=positions.device)
            # The hooks belong to the retained force graph. Concurrent uses of
            # one Hessian must not replace each other's rotations mid-product.
            with self._lock:
                self._rotation = self.cosine[indices], self.sine[indices]
                try:
                    result = torch.vmap(product)(seed)
                finally:
                    self._rotation = None
            rows = result.reshape(len(q), 2, -1).double().cpu().numpy()
            out[q, :, k] = rows[:, 0] + 1j * rows[:, 1]
        return out
