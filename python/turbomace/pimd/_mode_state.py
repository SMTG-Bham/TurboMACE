"""Persistent normal-mode state between physical force evaluations."""

from .normal_modes import from_modes, to_modes


class ModeState:
    """Positions, momenta and endpoint forces in normal modes on the sampler's device.

    Keep the conversion to bead positions on the force path. Only observations,
    checkpoints and exchanges need momenta in bead coordinates. An input
    position and force are already available at startup and on an exchange.
    """

    def __init__(self, state, matrix, blocks):
        import torch

        self.C, self.blocks = matrix, blocks
        self.q, self.p, self.f = (torch.empty_like(state.q) for _ in range(3))

    @property
    def tensors(self):
        return self.q, self.p, self.f

    def reset(self, state, forces):
        self.q.copy_(to_modes(self.C, state.q, self.blocks))
        self.p.copy_(to_modes(self.C, state.p, self.blocks))
        self.f.copy_(to_modes(self.C, forces, self.blocks))

    def restore(self, data, forces):
        import numpy as np
        import torch

        # Reconstructing the modes from rounded bead coordinates would
        # change the trajectory on a restart. The force is transformed once
        # per endpoint, so its saved bead values suffice.
        for key, target in (("mode_q", self.q), ("mode_p", self.p)):
            if (key not in data or data[key].shape != target.shape or data[key].dtype != np.float64
                    or not np.isfinite(data[key]).all()):
                raise ValueError(f"missing or invalid {key} in normal-mode checkpoint")
            target.copy_(torch.as_tensor(data[key], device=target.device))
        self.f.copy_(to_modes(self.C, forces, self.blocks))

    def drift(self, coeff):
        a, b, c = coeff
        next_p = a * self.p + b * self.q
        self.q.mul_(a).add_(c * self.p)
        self.p.copy_(next_p)

    def kick(self, half_dt, forces=None):
        if forces is not None:
            self.f.copy_(to_modes(self.C, forces, self.blocks))
        self.p.add_(self.f * half_dt)

    def positions(self):
        return from_modes(self.C, self.q, self.blocks)

    def momenta(self):
        return from_modes(self.C, self.p, self.blocks)


class JoinedPILE:
    """An OBABO boundary as one full Ornstein-Uhlenbeck step, with an optional midpoint.

    With half-step coefficients c and sigma and independent normals x, y, take the two
    half-step noises as (c x + y) / sqrt(1+c²) and (x - c y) / sqrt(1+c²). This orthogonal
    change preserves their joint law. The two updates compose to c² p + sigma sqrt(1+c²) x.
    Only the intermediate momentum needs y. Reusing the next full step's x here keeps
    the trajectory independent of observations and of the length of the run.
    """

    def __init__(self, c, sigma):
        self.c, self.sigma = c, sigma
        self.full_c = c * c
        self.scale = (1 + self.full_c).sqrt()
        self.full_sigma = self.scale * sigma

    def coefficients(self, counter):
        import torch

        # Counter 2 starts step 1 and has no preceding O. Keep this branch on device for CUDA graphs.
        first = counter == 2
        return torch.where(first, self.c, self.full_c), torch.where(first, self.sigma, self.full_sigma)

    def midpoint(self, p, keys, seedtag, step):
        from .noise import THERMOSTAT, counter_tag, normals_tagged

        x = normals_tagged(keys, counter_tag(seedtag, 2 * step + 2), THERMOSTAT)
        y = normals_tagged(keys, counter_tag(seedtag, 2 * step + 1), THERMOSTAT)
        return self.c * p + self.sigma * ((self.c * x + y) / self.scale)
