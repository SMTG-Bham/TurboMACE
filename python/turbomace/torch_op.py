"""TurboMACE energy as a differentiable torch op (first derivatives).

``energy(model, positions, ...)`` returns per-system energies; ``backward``
gives dE/dpositions from the engine's hand-written VJP, so TurboMACE can sit
inside larger torch computations (e.g. combined potentials, constraints,
structure optimisation with torch optimisers). Requests to construct a
derivative graph (``create_graph=True``), including Hessian calculations,
are rejected because the engine does not provide second derivatives.
Gradients with respect to model weights are not provided.
"""

from __future__ import annotations

import torch


class _Energy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, model, species, system, sender, receiver, shifts, n_systems,
                version):
        res = model.compute_torch(positions.detach().to(torch.float64).contiguous(), species,
                                  system, sender, receiver, shifts, n_systems, version,
                                  forces=True, virial=False)
        ctx.save_for_backward(res["forces"], system.long())
        return res["energy"].to(positions.dtype)

    @staticmethod
    def backward(ctx, grad_e):
        if torch.is_grad_enabled():
            # Engine forces are detached. Letting autograd build a graph here
            # can silently produce a zero Hessian with strict=False.
            raise RuntimeError(
                "TurboMACE energy supports only first-order derivatives; "
                "create_graph=True and higher derivatives are not supported.")
        forces, system = ctx.saved_tensors
        g = -forces * grad_e.to(forces.dtype)[system].unsqueeze(-1)
        return (g.to(grad_e.dtype),) + (None,) * 8


def energy(model, positions, species, system, sender, receiver, shifts, n_systems: int,
           version: int = -1) -> torch.Tensor:
    """Per-system energy with first-order position gradients only.

    Index tensors must be int32 and shifts float64. Backward requests with
    ``create_graph=True`` and higher-derivative APIs raise ``RuntimeError``.
    """
    return _Energy.apply(positions, model, species, system, sender, receiver, shifts,
                         int(n_systems), int(version))
