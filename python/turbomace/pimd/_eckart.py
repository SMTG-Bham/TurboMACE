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



def _check_molecule(atoms, mass, symmetry, inputs, model):
    """The free centre of mass factors out. A pure reorientation cannot exchange internal wells."""
    if np.any(atoms.pbc) or atoms.constraints:
        raise ValueError("project_rotation needs an isolated, unconstrained molecule")
    if inputs["fields"] is not None and np.any(inputs["fields"]):
        raise ValueError("project_rotation needs zero external field")
    if getattr(model, "is_polar", False):
        raise ValueError("project_rotation requires rotational invariance, unavailable for open polar models")
    symmetry.check_inputs(inputs, model)
    x = atoms.positions - np.average(atoms.positions, weights=mass, axis=0)
    image = x[symmetry.perm] @ symmetry.rotation.T
    u, _, vh = np.linalg.svd(image.T @ (mass[:, None] * x))
    u[:, -1] *= np.sign(np.linalg.det(u @ vh))
    if np.allclose(image @ (u @ vh), x, rtol=0., atol=1.e-9):
        raise ValueError("the two wells coincide after a proper rotation")


class _OpenModes:
    """Mass-weighted open modes with a nonlinear angularly projected closing spring.

    Every bead's centre of mass is fixed. For a free molecule all discarded
    translational factors are identical on the two sides of the ratio.
    """

    def __init__(self, atoms, mass, symmetry, beads, xi, replicas, kT, dt, tau, scheme, device):
        import torch

        from .. import units
        from .normal_modes import free_ring_coefficients

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float64, device=device)

        self.beads, self.points, self.replicas = beads, len(xi), replicas
        self.sqrt_m = tensor(np.sqrt(mass))[:, None]
        self.translation = self.sqrt_m / np.sqrt(mass.sum())
        self.centre = tensor(np.average(atoms.positions, weights=mass, axis=0))
        self.perm = torch.as_tensor(symmetry.perm, device=device)
        self.rotation = tensor(symmetry.rotation.T.copy())
        self.xi = tensor(np.repeat(xi, replicas))
        self.kT = beads * kT
        spring = self.kT / units.hbar
        self.link = _EckartSpring(self.kT, spring, device)

        # DCT-II diagonalises the internal links of the open chain.
        k = np.arange(beads)
        c = np.sqrt(2 / beads) * np.cos(np.pi / beads * (k[:, None] + .5) * k)
        c[:, 0] = 1 / np.sqrt(beads)
        self.C, self.ends = tensor(c), tensor(c[[0, -1]])
        omega = tensor(2 * spring * np.sin(np.pi * k / (2 * beads)))
        self.omega2 = omega.square()[:, None, None, None]
        self.inner = max(1, int(np.ceil(spring * dt / .25)))
        self.substep = dt / self.inner
        coeff = free_ring_coefficients(omega[:, None], tensor([1.]), self.substep, scheme)
        self.a, self.b, self.c = [v[..., None] for v in coeff]
        friction = torch.clamp_min(2 * omega[:, None, None, None], 1 / tau)
        self.damp = torch.exp(-dt * friction)
        self.sigma = torch.sqrt(-self.kT * torch.expm1(-2 * dt * friction))

    def project(self, x):
        return x - self.translation * (self.translation * x).sum(-2, keepdim=True)

    @staticmethod
    def product(matrix, x):
        return (matrix @ x.flatten(1)).view(matrix.shape[0], *x.shape[1:])

    def image(self, x):
        return x.index_select(-2, self.perm) @ self.rotation

    def closure(self, q):
        """Energy, mode forces and derivative per bead for each walker."""
        import torch

        first, last = self.product(self.ends, q)
        e, fx, fy = self.link(torch.stack((first, self.image(first))), last)
        weight = self.xi[:, None, None]
        # The inverse action on the force is the same involution.
        f0 = torch.lerp(fx[0], self.image(fx[1]), weight)
        f1 = torch.lerp(fy[0], fy[1], weight)
        f = self.product(self.ends.T, self.project(torch.stack((f0, f1))))
        return torch.lerp(e[0], e[1], self.xi), f, (e[1] - e[0]) / self.beads

    def propagate(self, q, p, link_force):
        """Reversible spring proposal. Inner steps do not call the molecular model."""
        for _ in range(self.inner):
            p = p + (.5 * self.substep) * link_force
            q, p = self.a * q + self.c * p, self.a * p + self.b * q
            link_energy, link_force, derivative = self.closure(q)
            p = p + (.5 * self.substep) * link_force
        return q, p, link_energy, link_force, derivative

    def open_hamiltonian(self, q, p):
        """Open-chain Hamiltonian including the fictitious kinetic energy."""
        return .5 * (p.square() + self.omega2 * q.square()).sum((0, 2, 3))


def _sample_projected(state, forces, modes, dt, steps, skip, seed, run=None):
    """Generalised HMC. Keep the old position and reverse refreshed momentum on rejection."""
    import torch

    rng = torch.Generator(device=state.device).manual_seed(seed)
    shape = (state.P, state.W, -1, 3)
    q = modes.product(modes.C.T, modes.project((state.q.view(shape) - modes.centre) * modes.sqrt_m))
    noise = torch.empty_like(q)
    trace = state.q.new_empty((steps - skip, state.W))
    accepted = state.q.new_zeros(state.W)

    def model(position, initial=False):
        x = modes.product(modes.C, position) / modes.sqrt_m + modes.centre
        if not bool(torch.isfinite(x).all()):
            raise ValueError("non-finite molecular positions in pimd_splitting")
        state.q.copy_(x.reshape_as(state.q))
        rebuild = initial or float(forces.skin_bound(state)) >= forces.skin
        energy, force, _ = forces(state, rebuild=rebuild)
        if run is not None:
            run.record_graph(rebuild)
        if not bool(torch.isfinite(energy).all() & torch.isfinite(force).all()):
            raise ValueError("non-finite model energy or force in pimd_splitting")
        f = modes.project(force.view(shape) / modes.sqrt_m)
        return energy.sum(0), modes.product(modes.C.T, f) * (.5 * dt)

    start = run.start if run is not None else 0
    if start:
        q, p, energy, kick, link, f, derivative, accepted = run.restore(
            rng, trace, q=q, p=q, energy=accepted, kick=q, link=accepted, f=q, derivative=accepted, accepted=accepted)
    else:
        p = modes.project(noise.normal_(generator=rng)) * np.sqrt(modes.kT)
        energy, kick = model(q, initial=True)
        link, f, derivative = modes.closure(q)
    for step in range(start, steps):
        p = modes.damp * p + modes.sigma * modes.project(noise.normal_(generator=rng))
        new_q, new_p, new_link, new_f, new_derivative = modes.propagate(q, p + kick, f)
        new_energy, new_kick = model(new_q)
        new_p = new_p + new_kick
        # Accept per walker, including the change in angular weight. A
        # rejection still contributes the old derivative to the average.
        delta = ((new_energy - energy) + (new_link - link)
                 + (modes.open_hamiltonian(new_q, new_p) - modes.open_hamiltonian(q, p)))
        draw = torch.rand(delta.shape, generator=rng, dtype=delta.dtype, device=delta.device)
        take = modes.kT * draw.log() < -delta
        mask = take[None, :, None, None]
        q = torch.where(mask, new_q, q)
        p = torch.where(mask, new_p, -p)
        f = torch.where(mask, new_f, f)
        kick = torch.where(mask, new_kick, kick)
        energy = torch.where(take, new_energy, energy)
        link = torch.where(take, new_link, link)
        derivative = torch.where(take, new_derivative, derivative)
        if step >= skip:
            trace[step - skip] = derivative
            accepted += take
        if run is not None and run.due(step + 1):
            run.save(step + 1, rng, trace, q=q, p=p, energy=energy, kick=kick, link=link,
                     f=f, derivative=derivative, accepted=accepted)
    shape_out = modes.points, modes.replicas
    return (trace.T.reshape(*shape_out, -1).cpu().numpy(),
            (accepted / (steps - skip)).view(shape_out).cpu().numpy())
