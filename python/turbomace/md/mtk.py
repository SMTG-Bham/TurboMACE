"""Martyna-Tobias-Klein (MTK) barostats for :class:`turbomace.md.MD` (components of :class:`turbomace.md.NPT`).

Written from the papers:

* G. J. Martyna, D. J. Tobias and M. L. Klein, J. Chem. Phys. 101, 4177 (1994) (MTK): the isotropic equations of
  motion (cell velocity ``v_eps = p_eps/W`` with ``V = V0 exp(3 eps)``) and the fully flexible ones (cell
  velocity matrix ``v_g = p_g/W_g``), with the ``1/N_f`` kinetic terms that
  make them sample the isothermal-isobaric ensemble, and the barostat masses ``W = (N_f + d) kT tau^2`` and
  ``W_g = (N_f + d) kT tau^2 / d``.
* M. E. Tuckerman, J. Alejandre, R. Lopez-Rendon, A. L. Jochim and G. J. Martyna, J. Phys. A 39, 5629 (2006):
  the measure-preserving, time-reversible integrator (isotropic and flexible cell; restated with equation numbers
  in Shinohara 2026, eqs. 66 and 69): a symmetric Trotter factorisation
  ``NHC_baro(dt/2) L_eps2(dt/2) L_2(dt/2) L_eps1(dt) L_1(dt) L_2(dt/2) L_eps2(dt/2) NHC_baro(dt/2)`` inside the
  particle thermostat's half steps. Here the particle thermostat is the outermost factor (it is the ensemble's
  component and acts after this one at ``POST_STEP``, see :attr:`Component.inner`) and the barostat chain is the
  innermost: a different but equally valid palindromic ordering of the same factors, not the paper's nesting. The barostat momentum is thermostatted by its own Nose-Hoover chain
  (:mod:`turbomace.md._chain`), the particles by the ensemble's thermostat.
* K. Shinohara, arXiv:2603.24061 (2026): the masked variant, where only ``n_c`` cell axes, orthogonal to the other
  axes, fluctuate (``p_g = sum_c p_c e_c e_c^T``, eq. 8; forces eq. 14d / 72; barostat chain eqs. 12c and 13c with
  ``n_c`` barostat degrees of freedom; conserved quantity eq. 17).

How the factorisation maps onto the velocity-Verlet skeleton of :mod:`turbomace.md.stepper` (time-reversible: the
step is a palindrome of exact sub-flows):

* ``PRE_STEP``: barostat chain ``dt/2``; ``p += (dt/2) G``; velocities ``v <- v exp(-A dt/2)`` with
  ``A = v_g + tr(v_g)/N_f I`` (the friction part of ``L_2``); the driver's half kick ``F/m`` follows.
* ``MID`` (between the two half drifts): positions and cell ``x <- x exp(v_g dt)``, ``h <- h exp(v_g dt)``
  (``L_eps1`` and the ``v_g r`` part of ``L_1``). The drift ``v dt`` is the driver's, split into two halves around
  this scaling (``v dt e^{v_g dt/2} cosh(v_g dt/2)``) rather than the exact ``sinh(x)/x`` factor of the paper's
  ``L_1``: still second order, reversible and measure preserving.
* ``POST_STEP`` (after the half kick with the new forces, before the thermostat: :attr:`Component.inner`): the
  mirror image of ``PRE_STEP``.

Positions and cell rows are row vectors (ASE), ``x <- x M`` with ``M`` symmetric. Units: pressure in GPa, times in
fs. The pressure tensor is ``P_int = (2 K - W)/V`` with ``K = sum m v v^T / 2`` and ``W = dE/dstrain``.
"""

from __future__ import annotations

import torch
from ase import units

from . import _chain, _couple, _mat3
from .component import Barostat, Stage, finite, positive
from .schedule import check_positive

__all__ = ["IsotropicMTK", "MTK", "MaskedMTK"]

_ORTHO_TOL = 1e-8  # |cos| between an active cell axis and the other axes (MaskedMTK)


def _row_apply(x, mat, system):
    """``x_i <- x_i mat[system_i]`` for row vectors."""
    return torch.einsum("ni,nij->nj", x, mat[system])


class _MTKBase(Barostat):
    """Shared integrator of the MTK barostats (see the module docstring); subclasses define the cell variable."""

    stages = (Stage.PRE_STEP, Stage.MID, Stage.POST_STEP)
    inner = True
    state_tags = {"p": "sys", "xi": "sys", "pxi": "sys"}
    _divisor = 3.0  # W_g = (N_f + 3) kT tau^2 / 3; isotropic: 1

    @property
    def graph_safe(self):
        """Its matrix functions are CUDA kernels (:mod:`turbomace.md._mat3`) and its state is in the step graphs'
        ring; molecular scaling indexes the clusters."""
        return not self.molecular and _mat3.graph_safe()

    def _init(self, pressure, tau, chain_tau, chain_length, chain_steps, molecular=False):
        self._set_molecular(molecular)
        self.pressure = finite("pressure", pressure)
        self.tau = positive("tau", tau)
        self.chain_tau = None if chain_tau is None else positive("chain_tau", chain_tau)
        _chain.check(chain_length, chain_steps, 3)
        self.chain_length, self.chain_steps = chain_length, chain_steps

    # ---- per-variant pieces
    def _p_shape(self, S):
        raise NotImplementedError

    def _n_baro(self):
        """Number of barostat degrees of freedom (thermostatted by the chain)."""
        raise NotImplementedError

    def _force(self, st, p0):
        """``G``, the force on the barostat momentum (shape of ``p``)."""
        raise NotImplementedError

    def _cell_velocity(self, st, p, wb):
        """The symmetric cell velocity ``v_g`` ``(S, 3, 3)`` (1/ASE time)."""
        raise NotImplementedError

    def _check(self, st):
        pass

    def _mask_t(self, st):
        """The momenta that move (1 or 0), where not all of them do."""
        return None

    # ---- shared
    def _masses(self, st):
        def make():
            tau = self.tau * units.fs
            tc = (self.tau if self.chain_tau is None else self.chain_tau) * units.fs
            wb = (self._dof(st) + 3.0) * st.kt * tau * tau / self._divisor
            nb = torch.full_like(st.kt, float(self._n_baro()))
            return wb, nb, _chain.masses(nb, st.kt, tc, self.chain_length)
        return st.kt_cached(("mtk_masses", type(self).__name__, self.tau, self.chain_tau, self.chain_length,
                             self.molecular), make)

    def init_state(self, st):
        dev = st.kt.device
        self._check_molecular(st)
        check_positive(st, type(self).__name__, " (its barostat mass is (N_f + 3) kT tau^2)")
        if not bool((self._dof(st) > 0).all()):
            raise ValueError(f"{type(self).__name__} needs structures with degrees of freedom")
        self._check(st)
        z = lambda shape: torch.zeros(shape, dtype=torch.float64, device=dev)  # noqa: E731
        return {"p": z(self._p_shape(st.S)), "xi": z((st.S, self.chain_length)),
                "pxi": z((st.S, self.chain_length))}

    def _ke2(self, p, wb):
        return (p * p).reshape(p.shape[0], -1).sum(1) / wb

    def _chain_half(self, st, cs, wb, nb, q):
        scale = _chain.half_step(cs["xi"], cs["pxi"], q, self._ke2(cs["p"], wb), nb, st.kt, 0.5 * st.dt,
                                 self.chain_steps, 3)
        cs["p"].mul_(scale.reshape((-1,) + (1,) * (cs["p"].dim() - 1)))

    def _scale_velocities(self, st, vg, h):
        a = vg + (vg.diagonal(dim1=1, dim2=2).sum(1) / self._dof(st))[:, None, None] * torch.eye(
            3, dtype=vg.dtype, device=vg.device)
        self._scale_velocity(st, _mat3.sym_expm(-a * h))

    def moves_cell(self, st, stage):
        return stage is Stage.MID

    def apply(self, st, stage):
        cs = st.cstate
        wb, nb, q = self._masses(st)
        half = 0.5 * st.dt
        p0 = self.pressure * units.GPa
        if not self.molecular and _couple.mtk(
                st, {Stage.PRE_STEP: _couple.MTK_BEFORE, Stage.MID: _couple.MTK_MOVE}.get(stage, _couple.MTK_AFTER), p0,
                cs["p"], wb, self._n_baro(), cs["xi"], cs["pxi"], q, _chain.sub_steps(half, self.chain_steps, 3),
                self.chain_steps, self._mask_t(st)):
            return
        if stage is Stage.PRE_STEP:
            self._chain_half(st, cs, wb, nb, q)
            cs["p"].add_(self._force(st, p0) * half)  # no fused add: batch-independent bits
            self._scale_velocities(st, self._cell_velocity(st, cs["p"], wb), half)
        elif stage is Stage.MID:
            vg = self._cell_velocity(st, cs["p"], wb)
            m = self._expm_cell(st, cs["p"], wb, vg)
            st.pos.copy_(self._move(st, m))
            tr = vg.diagonal(dim1=1, dim2=2).sum(1)
            st.set_cell(self._orient(st, cs, st.cell @ m), st.volume * torch.exp(tr * st.dt))
        else:
            self._scale_velocities(st, self._cell_velocity(st, cs["p"], wb), half)
            cs["p"].add_(self._force(st, p0) * half)
            self._chain_half(st, cs, wb, nb, q)

    def _expm_cell(self, st, p, wb, vg):
        return _mat3.sym_expm(vg * st.dt)

    def _orient(self, st, cs, cell):
        """The new cell (variants whose steps do not commute rotate the whole system back here)."""
        return cell

    def energy(self, st):
        """``sum p^2/(2W) + P V`` plus the barostat chain's energy (eV per system): the barostat's part of the
        conserved quantity (Martyna et al. 1994; Tuckerman et al. 2006; Shinohara 2026, eq. 17)."""
        cs = st.cstate
        wb, nb, q = self._masses(st)
        return (0.5 * self._ke2(cs["p"], wb) + self.pressure * units.GPa * st.volume
                + _chain.energy(cs["xi"], cs["pxi"], q, nb, st.kt))


_DOC_PARAMS = """
    Parameters
    ----------
    pressure : float
        Target hydrostatic pressure in GPa (default 0).
    tau : float
        Barostat time constant in fs (default 1000) in the barostat mass {mass} (Martyna et al. 1994). It is not
        the period of the volume oscillation: that is about ``2 pi tau sqrt((N_f + 3) kT beta_T / (9 V))``
        (``beta_T`` the isothermal compressibility), much shorter than ``tau`` in a solid (about ``0.2 tau`` for
        SrTiO3 at 300 K with 135 atoms, ``0.4 tau`` for 32 argon atoms at 25 K). Keep that period above about
        twenty time steps or the integration becomes unstable.
    chain_tau : float or None
        Time constant in fs of the Nose-Hoover chain on the barostat momentum (``Q_1 = n_b kT chain_tau^2``,
        ``Q_j = kT chain_tau^2``); ``None`` (default) uses ``tau``.
    chain_length : int
        Thermostats in the barostat's chain (default 3).
    chain_steps : int
        Sub-steps of the chain per half step (default 1), each a third-order Suzuki-Yoshida factorisation.
    molecular : bool
        Scale the rigid molecules (clusters held by ``FixBondLengths`` or ``FixInternals``) by their centres of mass
        instead of every atom (default ``False``): the equations above are those of the centres (``N_f`` counts
        their degrees of freedom, the friction acts on the centre-of-mass velocities, the pressure is the molecular
        one, see :class:`turbomace.md.CRescale`). Needs bond constraints; not with ``domains=``, fixed atoms,
        lines, planes, ``FixCom`` or ``FixSymmetry``.
"""


class IsotropicMTK(_MTKBase):
    __doc__ = """Isotropic MTK barostat (Martyna, Tobias and Klein 1994; integrator of Tuckerman et al. 2006): the cell keeps its shape and its volume follows

    ``dV/dt = 3 V p_eps/W``, ``dp_eps/dt = (1 + 3/N_f) 2K - tr W - 3 V P0 - (p_xi1/Q'_1) p_eps``,

    while ``dx/dt = v + (p_eps/W) x`` and ``dv/dt = F/m - (1 + 3/N_f)(p_eps/W) v`` (plus the thermostat).
    Deterministic and time-reversible with a deterministic thermostat; the conserved quantity (``log["conserved"]``)
    is ``E + K + p_eps^2/(2W) + P0 V`` plus the chains' energies. Needs a positive temperature and structures
    periodic in all three directions.
""" + _DOC_PARAMS.format(mass="``W = (N_f + 3) kT tau^2``")

    params = ("pressure", "tau", "chain_tau", "chain_length", "chain_steps")
    _divisor = 1.0

    def __init__(self, pressure: float = 0.0, tau: float = 1000.0, chain_tau=None, chain_length: int = 3,
                 chain_steps: int = 1, molecular: bool = False):
        self._init(pressure, tau, chain_tau, chain_length, chain_steps, molecular)

    def _p_shape(self, S):
        return (S,)

    def _n_baro(self):
        return 1

    def _force(self, st, p0):
        k2 = 2 * self._kinetic(st)
        tr_w = st.W.diagonal(dim1=1, dim2=2).sum(1)
        return (1 + 3 / self._dof(st)) * k2 - tr_w - 3 * st.volume * p0

    def _cell_velocity(self, st, p, wb):
        return (p / wb)[:, None, None] * torch.eye(3, dtype=p.dtype, device=p.device)

    def _scale_velocities(self, st, vg, h):
        ve = vg[:, 0, 0]
        factor = torch.exp(-(1 + 3 / self._dof(st)) * ve * h)
        if self.molecular:
            self._scale_velocity(st, factor[:, None, None] * torch.eye(3, dtype=factor.dtype, device=factor.device))
            return
        st.vel.mul_(factor[st.system][:, None])

    def _expm_cell(self, st, p, wb, vg):
        return torch.exp(vg[:, 0, 0] * st.dt)[:, None, None] * torch.eye(3, dtype=p.dtype, device=p.device)


class MTK(_MTKBase):
    __doc__ = """Fully flexible MTK barostat (Martyna, Tobias and Klein 1994; integrator of Tuckerman et al. 2006;
    the equations as Shinohara 2026, eqs. 14a-d with every axis active): every cell length and angle fluctuates,

    ``dh/dt = (p_g/W_g) h``, ``dp_g/dt = V (P_int - P0 I) + (2K/N_f) I - (p_xi1/Q'_1) p_g``,

    with ``dx/dt = v + (p_g/W_g) x`` and ``dv/dt = F/m - (p_g + tr(p_g)/N_f I) v / W_g``. The cell momentum is kept
    symmetric (the force is symmetrised) and its chain thermostats the 6 independent components; the slow rotation
    that products of non-commuting symmetric steps still accumulate is removed after each step by rotating the
    whole system back to the input cell's orientation (polar decomposition, as ``CRescale(anisotropic=True)``). Positions, cell and velocities move by matrix exponentials of the symmetric ``v_g``.
""" + _DOC_PARAMS.format(mass="``W_g = (N_f + 3) kT tau^2 / 3``")

    params = ("pressure", "tau", "chain_tau", "chain_length", "chain_steps")

    def __init__(self, pressure: float = 0.0, tau: float = 1000.0, chain_tau=None, chain_length: int = 3,
                 chain_steps: int = 1, molecular: bool = False):
        self._init(pressure, tau, chain_tau, chain_length, chain_steps, molecular)

    def _p_shape(self, S):
        return (S, 3, 3)

    def _n_baro(self):
        return 6

    def _force(self, st, p0):
        k2t = 2 * self._kinetic_tensor(st)
        w = 0.5 * (st.W + st.W.transpose(1, 2))
        eye = torch.eye(3, dtype=w.dtype, device=w.device)
        k2 = k2t.diagonal(dim1=1, dim2=2).sum(1)
        return k2t - w + (k2 / self._dof(st) - st.volume * p0)[:, None, None] * eye

    def _cell_velocity(self, st, p, wb):
        return p / wb[:, None, None]

    def _orient(self, st, cs, cell):
        # products of exponentials of non-commuting symmetric v_g turn the box slowly; rotate the whole system
        # (cell, positions, velocities, the cell momentum p_g -> Q^T p_g Q) back to the input cell's orientation.
        # A rigid rotation changes neither the energy nor the conserved quantity.
        q = _mat3.unrotate(cell, st.cell_ref)
        for x in (st.pos, st.vel):  # a rigid rotation of everything (molecules stay rigid)
            x.copy_(_row_apply(x, q, st.system))
        cs["p"].copy_(q.transpose(1, 2) @ cs["p"] @ q)
        return cell @ q


class MaskedMTK(_MTKBase):
    __doc__ = """MTK barostat with restricted cell degrees of freedom (Shinohara, arXiv:2603.24061): only the cell
    axes selected by ``mask`` fluctuate (their lengths; directions fixed), the others stay as they are.

    Each active axis ``c`` (unit vector ``e_c`` along cell row ``c``) has a momentum ``p_c`` with
    ``p_g = sum_c p_c e_c e_c^T`` (eq. 8), ``dp_c/dt = e_c^T (2 K - W) e_c - V P0 + 2K/N_f - (p_xi1/Q'_1) p_c``
    (eq. 14d) and ``dlambda_c/dt = lambda_c p_c/W_g`` (eq. 16); positions and velocities follow eqs. 14a-b. The
    barostat chain thermostats ``n_c`` degrees of freedom (eqs. 12c, 13c). Every active axis must be orthogonal to
    the other two cell vectors (eq. 9; ``ValueError`` otherwise), e.g. ``mask=(False, False, True)`` for a slab or
    interface normal to ``c`` in an orthorhombic or monoclinic-in-plane cell.

    With two or three active axes the cell's shape can change at constant volume. Nothing restores it in an ideal gas
    (and only weakly in a liquid): the ratio of the axis lengths drifts without bound, one axis can shrink far below
    the cutoff, and the number of periodic images in the neighbour list, with the cost per step, then grows over the
    run. Use one active axis, or :class:`IsotropicMTK`, for such systems.

    Parameters
    ----------
    mask : tuple of three bool
        The cell axes (rows) whose length fluctuates (default ``(False, False, True)``).
""" + _DOC_PARAMS.format(mass="``W_g = (N_f + 3) kT tau^2 / 3``").split("Parameters\n    ----------\n", 1)[1]

    params = ("mask", "pressure", "tau", "chain_tau", "chain_length", "chain_steps")

    def __init__(self, mask=(False, False, True), pressure: float = 0.0, tau: float = 1000.0, chain_tau=None,
                 chain_length: int = 3, chain_steps: int = 1, molecular: bool = False):
        try:
            m = tuple(mask)
        except TypeError:
            raise ValueError(f"mask must be three booleans, got {mask!r}") from None
        if len(m) != 3 or not all(type(x).__name__ in ("bool", "bool_") for x in m):
            raise ValueError(f"mask must be three booleans, got {mask!r}")
        m = tuple(bool(x) for x in m)
        if not any(m):
            raise ValueError("mask must select at least one cell axis")
        self.mask = m
        self._init(pressure, tau, chain_tau, chain_length, chain_steps, molecular)

    def to_dict(self):
        d = super().to_dict()
        d["mask"] = list(self.mask)
        return d

    def _p_shape(self, S):
        return (S, 3)

    def _n_baro(self):
        return sum(self.mask)

    def _mask_t(self, st):
        return st.cached(("mtk_mask", self.mask),
                         lambda: torch.tensor(self.mask, dtype=torch.float64, device=st.kt.device))

    def _axes(self, st):
        c = st.cell
        return c / torch.linalg.vector_norm(c, dim=2, keepdim=True)

    def _check(self, st):
        e = self._axes(st)
        cos = (e @ e.transpose(1, 2)).abs()
        for c in range(3):
            if not self.mask[c]:
                continue
            others = [k for k in range(3) if k != c]
            if bool((cos[:, c, others] > _ORTHO_TOL).any()):
                raise ValueError(f"MaskedMTK: cell axis {c} fluctuates but is not orthogonal to the other cell "
                                 "vectors (Shinohara 2026, eq. 9)")
        cons = getattr(st, "constraints", None)
        if cons is not None and cons.has_cell and not bool(cons.axes_invariant(e, self.mask).all()):
            raise ValueError(f"MaskedMTK(mask={self.mask}) with FixSymmetry: an operation of the space group maps a "
                             "fluctuating cell axis onto a fixed one, so the symmetrised cell move would not be the "
                             "barostat's own; choose a mask the group leaves invariant")

    def _force(self, st, p0):
        e = self._axes(st)
        k2t = 2 * self._kinetic_tensor(st)
        k2 = k2t.diagonal(dim1=1, dim2=2).sum(1)
        w = 0.5 * (st.W + st.W.transpose(1, 2))
        proj = torch.einsum("sci,sij,scj->sc", e, k2t - w, e)
        return (proj + (k2 / self._dof(st) - st.volume * p0)[:, None]) * self._mask_t(st)

    def _cell_velocity(self, st, p, wb):
        e = self._axes(st)
        vc = p / wb[:, None] * self._mask_t(st)
        return torch.einsum("sci,sc,scj->sij", e, vc, e)

    def _expm_cell(self, st, p, wb, vg):
        # exp(v_g dt) = I + sum_c (exp(v_c dt) - 1) e_c e_c^T exactly (the active axes are orthonormal and v_g
        # vanishes on the rest), so the inactive rows of the cell do not move by rounding
        e = self._axes(st)
        vc = p / wb[:, None] * self._mask_t(st)
        eye = torch.eye(3, dtype=p.dtype, device=p.device)
        return eye + torch.einsum("sci,sc,scj->sij", e, torch.expm1(vc * st.dt), e)

    def _scale_velocities(self, st, vg, h):
        e = self._axes(st)
        vc = st.cstate["p"] / self._masses(st)[0][:, None] * self._mask_t(st)
        tr = vc.sum(1) / self._dof(st)
        eye = torch.eye(3, dtype=vc.dtype, device=vc.device)
        m = torch.exp(-tr * h)[:, None, None] * (eye + torch.einsum("sci,sc,scj->sij", e, torch.expm1(-vc * h), e))
        self._scale_velocity(st, m)

