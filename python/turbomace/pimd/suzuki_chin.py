"""Fixed-cell Suzuki–Chin sampling, alpha = 0 (Kapil, Behler and Ceriotti, JCP 145, 234103)."""

from dataclasses import replace

from .. import units
from .forces import BeadForces, _twin


class SuzukiChinForces:
    """Even beads have potential 2V/3. Odd beads have ``4V/3 + sum_i |F_i|²/(9 m_i omega_P²)``.

    The spring and thermostat steps are the ordinary free-ring steps. A symmetric finite difference
    along F/m gives the derivative of the odd-bead correction without model Hessians. Each odd
    bead's largest atomic displacement is epsilon in either direction, independently per walker.
    """

    def __init__(self, model, state, epsilon, skin, **options):
        import torch

        self.main = BeadForces(model, state, skin=skin, **options)
        self.polar = self.main.polar
        self.energy, self.forces = self.main.energy, self.main.forces
        self.epsilon = epsilon
        self.coefficient = (units.hbar / (3 * state.P * state.kt())) ** 2  # 1/(9 omega_P²), per walker
        self.odd_force = torch.empty_like(state.q[1::2])
        self.probe_state = replace(state, q=torch.empty_like(state.q))
        # Independent engine-owned lists for the physical and displaced force calls. The probe lists
        # are built about undisplaced odd beads; two atoms can approach by another 2 epsilon.
        self.probes = BeadForces(_twin(model), self.probe_state, skin=skin + 2 * epsilon, **options)

    @property
    def n_parts(self):
        return self.main.n_parts + self.probes.n_parts

    @property
    def retries(self):
        return self.main.retries + self.probes.retries

    @property
    def rebuilds(self):
        return self.main.rebuilds

    def _centre_probes(self, state):
        self.probe_state.image = state.image
        self.probe_state.q[::2].copy_(state.q[1::2])
        self.probe_state.q[1::2].copy_(state.q[1::2])

    def rebuild(self, state, wrap=True):
        self.main.rebuild(state, wrap=wrap)
        self._centre_probes(state)
        self.probes.rebuild(self.probe_state, wrap=False)

    def skin_bound(self, state):
        import torch

        self._centre_probes(state)
        return torch.maximum(self.main.skin_bound(state), self.probes.skin_bound(self.probe_state))

    def __call__(self, state, virial=False, rebuild=False):
        import torch

        if virial:
            raise ValueError("Suzuki-Chin stress needs the strain derivative of the force-squared term")
        if rebuild or self.main.rebuilds == 0:
            self.rebuild(state)
        energy, force, _ = self.main(state)
        self.odd_force.copy_(force[1::2])
        acceleration = self.odd_force / state.masses[:, None]
        magnitudes = torch.linalg.vector_norm(acceleration, dim=-1)
        scale = magnitudes.new_zeros((state.P // 2, state.W)).scatter_reduce_(
            1, state.walker.expand_as(magnitudes), magnitudes, reduce="amax")
        per_atom = scale[:, state.walker, None]
        # Leave nonfinite physical forces in the action so the driver drops the failing walker;
        # a nonfinite displacement must never be sent to the neighbour search or the model.
        direction = acceleration / torch.where(per_atom > 0, per_atom, 1.0)
        delta = self.epsilon * torch.nan_to_num(direction, nan=0.0, posinf=0.0, neginf=0.0)
        self.probe_state.q[::2].copy_(state.q[1::2] + delta)
        self.probe_state.q[1::2].copy_(state.q[1::2] - delta)
        _, displaced, _ = self.probes(self.probe_state)
        c = self.coefficient
        f2m = (self.odd_force * acceleration).sum(-1)
        energy[::2].mul_(2 / 3)
        energy[1::2].mul_(4 / 3).add_(c * state.walker_sum(f2m.T).T)
        force[::2].mul_(2 / 3)
        force[1::2].mul_(4 / 3).sub_(
            (displaced[::2] - displaced[1::2]) * (c[state.walker, None] * per_atom / self.epsilon))
        return energy, force, None

    def centroid_dipole(self, state):
        """The physical dipole is a position operator on the even beads of the alpha=0 action."""
        return self.main.centroid_dipole(state, slice(None, None, 2))

    def mass_correction(self, state, tensor=False):
        """Per-atom explicit mass derivative of the force-squared action, as energy or energy tensor."""
        import torch

        c = self.coefficient[state.walker] / (state.masses * state.P)
        if tensor:
            return torch.einsum("sia,sib->iab", self.odd_force, self.odd_force) * c[:, None, None]
        return self.odd_force.square().sum((0, 2)) * c

    @staticmethod
    def potential(energy):
        """The potential operator lives on the even beads (action energy there is 2V/3)."""
        return 1.5 * energy[::2].mean(0)

    def log_estimators(self, state, est, energy, force):
        import torch

        dv = state.walker_sum(self.mass_correction(state))
        est["potential_td"] = energy.mean(0) + dv
        est["potential"] = self.potential(energy)
        est["kinetic_prim"] = est["kinetic_prim"] + dv
        est["kinetic_cv"] = est["kinetic_cv"] + dv
        # Eq. C8 uses the full centroid, the physical forces on even beads, and 1/P.
        even_virial = ((state.q[::2] - state.centroid()) * force[::2]).sum((0, 2)) * (1.5 / state.P)
        est["kinetic_op"] = state.walker_sum(1.5 * state.kt_atom() - even_virial)
        est["energy"] = est["potential"] + est["kinetic_cv"]
        est["ti_correction"] = torch.full_like(dv, float("nan"))
