"""SO(3) average of the closing spring of a free molecular path (#1089).

Trenins et al., https://arxiv.org/abs/2305.11002, Eq. (26). We integrate over
rotations at finite bead count, including the angular width of the Eckart
minimum. No steepest-descent approximation or extra determinant is needed.

Let x and y be the centred, mass-weighted ends. Write the cross term of
-omega^2 |x R - y|^2 / (2 kT) in proper singular frames as tr(F R), with
F = diag(a, b, c), c >= a >= |b|. The sign of b keeps reflections out of the
integration. In ZYZ Euler angles, t = (1 - cos(beta))/2 is uniform on [0, 1].
The sums and differences of the two azimuths have cosine coefficients
(a+b)(1-t) and (a-b)t (up to a sign). Integrating them gives two modified
Bessel functions. Differentiating with respect to the diagonal of F gives
the diagonal of the mean rotation in these frames. Symmetry makes its
off-diagonal entries vanish. This also works for repeated singular values,
where differentiating the singular vectors would be ill-conditioned.
"""

import numpy as np


class _EckartSpring:
    """Energy and forces from an angular integral with Haar measure of total mass one."""

    def __init__(self, kT, omega, device):
        import torch

        self.kT, self.stiffness = kT, omega**2
        nodes, weights = np.polynomial.legendre.leggauss(64)
        self.nodes = torch.as_tensor((nodes + 1) / 2, device=device)
        self.weights = torch.as_tensor(weights / 2, device=device)

    def _integrate(self, c, a, b):
        """Log of the integral relative to its peak and mean diagonal in (c, a, b) order."""
        import torch

        # After factoring out exp(c+a+b), the residual exponential is
        # exp(-2(c+b)t). Truncate only beyond 52 decay lengths. A logarithmic
        # mesh also resolves the small-t Bessel factor when c nearly equals -b.
        rate = 2 * (c + b)
        limit = 52 / rate.clamp_min(52)
        scale = (a - b).clamp_min(1.)
        length = torch.log1p(scale * limit)
        z = length * self.nodes
        t = torch.expm1(z) / scale
        jacobian = torch.exp(z) * length / scale
        minus, plus = (a - b) * t, (a + b) * (1 - t)
        left, right = torch.special.i0e(minus), torch.special.i0e(plus)
        weight = self.weights * jacobian * torch.exp(-rate * t) * left * right
        norm = weight.sum(-1, keepdim=True)
        weight = weight / norm
        l = t * torch.special.i1e(minus) / left
        r = (1 - t) * torch.special.i1e(plus) / right
        moments = torch.stack([(weight * f).sum(-1) for f in (1 - 2 * t, r + l, r - l)], dim=-1)
        return norm.squeeze(-1).log(), moments

    def __call__(self, x, y):
        """Return -kT log of the angular average and negative gradients with respect to x and y."""
        import torch

        xy = (x.transpose(-1, -2) @ y) * (self.stiffness / self.kT)
        u, singular, vh = torch.linalg.svd(xy)
        sign = torch.linalg.det(u @ vh).sign().unsqueeze(-1)
        c, a, b = singular.split(1, dim=-1)
        log_norm, diagonal = self._integrate(c, a, b * sign)
        proper = torch.cat((torch.ones_like(singular[..., :2]), sign), dim=-1)
        frame = u * proper.unsqueeze(-2)
        # Evaluate the residual directly to keep precision for nearly aligned ends.
        residual = x @ (frame @ vh) - y
        energy = .5 * self.stiffness * residual.square().sum((-1, -2)) - self.kT * log_norm
        mean = (frame * diagonal.unsqueeze(-2)) @ vh
        fx = self.stiffness * (y @ mean.transpose(-1, -2) - x)
        fy = self.stiffness * (x @ mean - y)
        return energy, fx, fy
