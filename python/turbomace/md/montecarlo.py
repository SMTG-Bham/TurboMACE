"""Monte-Carlo barostat for :func:`turbomace.md.md` (a component of :class:`turbomace.md.NPT`).

Written from the isothermal-isobaric Monte Carlo of D. Frenkel and B. Smit, *Understanding Molecular Simulation*
(2nd ed., Academic Press 2002), Sec. 5.4 (volume moves in ``ln V``, the acceptance rule of their eq. 5.4.13 with the
``N + 1`` of the logarithmic step), used between molecular-dynamics steps as in J. Aqvist, P. Wennerstrom,
M. Nervall, S. Bjelic and B. O. Brandsdal, Chem. Phys. Lett. 384, 288 (2004): the thermostatted dynamics samples the
positions at fixed volume, and every ``interval`` steps one volume move per system samples the volume at fixed scaled
positions. Momenta are not changed by the move, so their distribution stays that of the thermostat.

A move of system ``s`` draws ``ln V' = ln V + d (2 u - 1)`` (``u`` uniform in [0, 1), ``d`` the system's step),
scales the cell and the positions (about the origin) by ``(V'/V)^(1/3)``, evaluates the potential energy ``U'`` there
(energy only: no forces and no virial), and accepts with probability ``min(1, exp(-w / kT))``,

    w = U' - U + P (V' - V) - (N + 1) kT ln(V'/V),

which keeps ``V^N exp(-(U + P V)/kT)`` invariant (the ``+ 1`` is the Jacobian of the logarithmic step). An accepted
move is followed by a force evaluation at the new geometry (the next half kick needs the forces there). The step
``d`` adapts towards an acceptance of about one half (``adapt=True``: every 10 moves, times 1.1 above 0.6 and 0.9
below 0.4, as is usual for Monte-Carlo barostats; the adaptation is a small departure from detailed balance while
it moves, ``adapt=False`` keeps ``d`` fixed).

With position constraints (fixed atoms, components, lines, planes, the centre of mass) and atom-pair
restraints the move scales every atom about the origin, so the constrained atoms keep their place in the reference
frame of the cell (the lines and planes scale with it); the restraints' energy is part of ``U'`` and ``U``, and ``N``
in the rule becomes the position degrees of freedom the constraints leave over three. Bond-length and internal
coordinate constraints (rigid molecules: SHAKE water, X-H bonds) make the move scale the centre of mass of every
bonded cluster, made whole along its bonds, and carry its atoms rigidly with it (molecular scaling, Frenkel and Smit
Sec. 5.4 for molecules), so the bonds keep their lengths and ``N`` in the rule is the number of scaled centres, the
clusters plus the atoms in none. They combine with atom-pair restraints but not with the position
constraints (fixed atoms, lines, planes, the centre of mass: a fixed atom inside a moving cluster has no meaning).
``FixSymmetry`` is refused (not tested with the move).

The random proposal costs an energy-only evaluation plus, when accepted, a full evaluation. The optional
virial-guided proposal needs the virial at both endpoints. The driver retains the trial forces and virial
on acceptance, so this costs one additional full evaluation per attempt.
"""

from __future__ import annotations

import torch
from ase import units

from . import integrators as integ
from .._validation import count
from .component import Barostat, Stage, finite, positive

__all__ = ["MonteCarloBarostat"]


def _strain_basis(cell):
    """One unit of log volume and five orthonormal, traceless symmetric strains."""
    a, b = 2.**-0.5, 6.**-0.5
    return cell.new_tensor([[[1/3, 0, 0], [0, 1/3, 0], [0, 0, 1/3]],
                            [[a, 0, 0], [0, -a, 0], [0, 0, 0]],
                            [[b, 0, 0], [0, b, 0], [0, 0, -2*b]],
                            [[0, a, 0], [a, 0, 0], [0, 0, 0]],
                            [[0, 0, a], [0, 0, 0], [a, 0, 0]],
                            [[0, 0, 0], [0, 0, a], [0, a, 0]]])


def _deform(st, step, basis):
    """Map (H, x, S) to (H exp(S), x exp(S), -S), an involution with row vectors.

    In the flexible-cell measure dH / V² the matrix Jacobian det(exp S)^3
    contributes V'/V after the measure ratio. Together with the positions this
    gives (V'/V)^(N+1), exactly as for a move uniform in log volume. The reverse
    strain is -S, even for a skew input cell. No rotation is removed.
    """
    strain = torch.einsum("sk,kij->sij", step, basis)
    transform = torch.linalg.matrix_exp(strain)
    pos = (st.pos[:, None] @ transform[st.system]).squeeze(1)
    return pos, st.cell @ transform


def _draw(st, dimensions, normal):
    """One trial per system with a separate uniform for the Metropolis test."""
    if st.hash_noise:
        keys = st.sys_keys
        if dimensions == 6:
            keys = (3 * keys[:, None] + torch.arange(3, device=keys.device)).reshape(-1)
        r = integ.hashed_normals(keys, st.nstep, integ.mc_barostat_stream(st.seed)).reshape(st.S, -1)
        u = 0.5 * (1.0 + torch.erf(r[:, :dimensions + 1] / 2.0 ** 0.5))
    elif normal:
        r = torch.randn((st.S, dimensions), dtype=torch.float64, device=st.vel.device, generator=st.gen)
        u = torch.rand((st.S, 1), dtype=torch.float64, device=st.vel.device, generator=st.gen)
    else:
        u = torch.rand((st.S, dimensions + 1), dtype=torch.float64, device=st.vel.device, generator=st.gen)
    return (r[:, :dimensions] if normal else 2.0 * u[:, :-1] - 1.0), u[:, -1]


def _strain_force(virial, pressure_volume, entropy, basis):
    """Negative derivative of U + PV - (N+1) kT ln V for a local strain at this endpoint."""
    force = -torch.einsum("sij,kij->sk", virial.to(basis.dtype), basis)
    force[:, 0] += entropy - pressure_volume
    return force


def _learn_stiffness(cs, step, change, usable, moves):
    """Diagonal secant fit over the warmup, using rejected as well as accepted trials."""
    k = cs["stiffness"]
    learn = cs["tries"][:, None] < moves
    mask = learn & usable[:, None]
    cs["strain2"] += torch.where(mask, step.square(), 0.)
    cs["work"] -= torch.where(mask, step * change, 0.)
    # Keep the estimate positive even when the local curvature is negative. Limit
    # the change per move to a factor of two, stiffening unusably large proposals.
    fit = cs["work"] / cs["strain2"]
    fit = torch.minimum(torch.maximum(fit, .5 * k), 2 * k)
    cs["stiffness"] = torch.where(learn, torch.where(mask, fit, 2 * k), k)


class MonteCarloBarostat(Barostat):
    """Monte-Carlo cell moves every ``interval`` steps (Frenkel and Smit Sec. 5.4; Aqvist et al. 2004).

    Parameters
    ----------
    pressure : float
        Target pressure in GPa (default 0).
    interval : int
        MD steps between volume moves (default 25).
    max_dv : float
        Initial largest change of ``ln V`` per move (about the relative volume change; default 0.01).
    adapt : bool
        Tune random moves towards half acceptance or learn the stiffness for aimed moves
        from changes in the strain force (default ``True``).
    anisotropic : bool
        Also propose five shape changes (default False). Random moves sample the traceless
        strain components and the log-volume change independently up to the current step.
        Use only for solids with a restoring force on cell shape, without constraints
        or biases. Cell and positions are right-multiplied by the exponential of the
        symmetric strain. Successive moves can rotate the box.
    aimed : bool
        Use Gaussian proposals centred on the current strain force divided by an
        estimated stiffness. The initial standard deviation is ``max_dv``. The
        reverse proposal is included in the acceptance probability. This requests
        the virial during MD and evaluates energy, forces and virial once per trial.
        Use only without constraints and biases.
    adapt_moves : int, optional
        Stop adaptation after this many attempted moves. The default is 100 for
        shape or aimed moves. Ordinary isotropic moves retain continuous adaptation.
        Discard the adaptation period before computing equilibrium averages.
    """

    stages = (Stage.POST_STEP,)
    params = ("pressure", "interval", "max_dv", "adapt")
    needs_virial = False
    evaluates = True  # asks the driver for trial energies or derivatives
    # speculative chunks and step graphs end before every move step (the driver's chunk cap): inside them
    # apply() has nothing to do
    graph_safe = True
    state_tags = {"dlnv": "sys", "tries": "sys", "accepted": "sys", "window_tries": "sys", "window_accepted": "sys"}

    anisotropic = False
    aimed = False
    adapt_moves = None

    def __init__(self, pressure: float = 0.0, interval: int = 25, max_dv: float = 0.01, adapt: bool = True, *,
                 anisotropic=False, aimed=False, adapt_moves=None):
        self.pressure = finite("pressure", pressure)
        self.interval = count("interval", interval, types=int)
        self.max_dv = positive("max_dv", max_dv)
        if not isinstance(adapt, bool):
            raise ValueError(f"adapt must be True or False, got {adapt!r}")
        self.adapt = adapt
        if not isinstance(anisotropic, bool):
            raise ValueError("anisotropic must be True or False")
        if anisotropic:
            self.anisotropic = True
            self.params = (*self.params, "anisotropic")
        if not isinstance(aimed, bool):
            raise ValueError("aimed must be True or False")
        if aimed:
            self.aimed = self.needs_virial = True
            self.params = (*self.params, "aimed")
            self.state_tags = dict(self.state_tags, stiffness="sys", strain2="sys", work="sys")
        if adapt_moves is None and (anisotropic or aimed):
            adapt_moves = 100
        if adapt_moves is not None:
            self.adapt_moves = count("adapt_moves", adapt_moves)
            self.params = (*self.params, "adapt_moves")

    def init_state(self, st):
        f64, dev = torch.float64, st.cell.device
        z = torch.zeros(st.S, dtype=f64, device=dev)
        cs = {"dlnv": torch.full((st.S,), self.max_dv, dtype=f64, device=dev), "tries": z.clone(),
              "accepted": z.clone(), "window_tries": z.clone(), "window_accepted": z.clone()}
        if self.aimed:
            # One pseudo-observation per component stabilizes the first secant.
            initial = st.kt[:, None].expand(-1, 6 if self.anisotropic else 1)
            cs.update(stiffness=initial / self.max_dv**2, strain2=torch.full_like(initial, self.max_dv**2),
                      work=initial.clone())
        return cs

    def moves_at(self, nstep: int) -> bool:
        """Whether step ``nstep`` makes a volume move (the driver takes those steps alone)."""
        return nstep % self.interval == 0

    def next_move(self, nstep: int) -> int:
        """The first step from ``nstep`` on that makes a volume move."""
        return -(-nstep // self.interval) * self.interval

    def moves_cell(self, st, stage):
        return not torch.is_tensor(st.nstep) and self.moves_at(int(st.nstep))

    def apply(self, st, stage):
        if torch.is_tensor(st.nstep):  # a captured step graph: the driver never puts a move step in one
            return
        if int(st.nstep) % self.interval:
            return
        cs, f64 = st.cstate, torch.float64
        rigid = st.constraints is not None and st.constraints.has_bonds
        # N of the acceptance rule: the atoms per system, or with position constraints and restraints the position
        # degrees of freedom they leave over three (each free Cartesian coordinate scales with V^(1/3), a fixed atom,
        # line or plane coordinate stays at its place in the reference frame of the cell)
        # (with bonded clusters: the scaled centres, the clusters plus the atoms in none)
        n = st.cached("mc_n_atoms", lambda: st.sum(torch.ones_like(st.mass)) if st.constraints is None
                      else st.constraints.scaled_centres(st).to(st.mass.dtype) if rigid
                      else st.constraints.configuration_dof().to(st.mass.dtype) / 3.0)
        dimensions = 6 if self.anisotropic else 1
        noise, uniform = _draw(st, dimensions, self.aimed)
        pressure = self.pressure * units.GPa
        entropy = (n + 1.0) * st.kt
        if self.anisotropic or self.aimed:
            basis = st.cached("mc_strain_basis", lambda: _strain_basis(st.cell))[:dimensions]
        if self.aimed:
            k = cs["stiffness"]
            force = _strain_force(st.W, pressure * st.volume, entropy, basis)
            sigma = torch.sqrt(st.kt[:, None] / k)
            step = force / k + sigma * noise
        else:
            step = cs["dlnv"][:, None] * noise
        if self.anisotropic or self.aimed:
            # Reject extreme strains instead of building a nearly singular neighbour list.
            # The rejection region is invariant under the reverse move step -> -step.
            safe = (step[:, 0].square() / 3. + step[:, 1:].square().sum(1)) <= 1.
            step = torch.where(safe[:, None], step, 0.)
        dln = step[:, 0]
        if self.anisotropic:
            pos_t, cell_t = _deform(st, step, basis)
        else:
            scale = torch.exp(dln / 3.0)
            if rigid:  # bonded clusters move as rigid bodies: their centres of mass scale
                pos_t = st.constraints.scale_molecules(st, st.pos, st.mass, scale)
            else:
                pos_t = st.pos * scale[st.system][:, None]
            cell_t = st.cell * scale[:, None, None]
        vol_t = st.volume * torch.exp(dln)
        if self.aimed:
            e_t, f_t, W_t = st.trial_derivatives(pos_t, cell_t)
            reverse = _strain_force(W_t, pressure * vol_t, entropy, basis)
            back = (-step - reverse / k) / sigma
            # The covariance is identical in both directions. Hold it fixed until
            # both densities have been evaluated, including during adaptation.
            log_ratio = .5 * (noise.square() - back.square()).sum(1)
            safe &= torch.isfinite(W_t).all(dim=(1, 2)) & torch.isfinite(e_t)
            safe &= st.sum((~torch.isfinite(f_t)).any(1).to(st.mass.dtype)) == 0
            if self.adapt:
                _learn_stiffness(cs, step, reverse - force, safe, self.adapt_moves)
        else:
            e_t = st.trial_energy(pos_t, cell_t)
            log_ratio = 0.
        w = e_t - st.energy + pressure * (vol_t - st.volume) - entropy * dln
        acc = uniform < torch.exp(torch.clamp(-w / st.kt + log_ratio, max=0.0))
        acc = acc & torch.isfinite(e_t)
        if self.anisotropic or self.aimed:
            acc &= safe
        cs["tries"] += 1.0
        cs["accepted"] += acc.to(f64)
        if self.adapt and not self.aimed:
            learning = 1.0 if self.adapt_moves is None else (cs["tries"] <= self.adapt_moves).to(f64)
            cs["window_tries"] += learning
            cs["window_accepted"] += acc.to(f64) * learning
            full = cs["window_tries"] >= 10
            rate = cs["window_accepted"] / cs["window_tries"].clamp_min(1.0)
            one = torch.ones_like(rate)
            factor = torch.where(rate > 0.6, 1.1 * one, torch.where(rate < 0.4, 0.9 * one, one))
            cs["dlnv"] = torch.where(full, cs["dlnv"] * factor, cs["dlnv"])
            cs["window_tries"] = torch.where(full, torch.zeros_like(rate), cs["window_tries"])
            cs["window_accepted"] = torch.where(full, torch.zeros_like(rate), cs["window_accepted"])
        st.pos.copy_(torch.where(acc[st.system][:, None], pos_t, st.pos))
        st.set_cell(torch.where(acc[:, None, None], cell_t, st.cell), torch.where(acc, vol_t, st.volume))
        if self.aimed:
            st.energy = torch.where(acc, e_t, st.energy)
            st.forces = torch.where(acc[st.system][:, None], f_t, st.forces)
            st.W = torch.where(acc[:, None, None], W_t, st.W)
        else:
            st.request_forces(acc)
