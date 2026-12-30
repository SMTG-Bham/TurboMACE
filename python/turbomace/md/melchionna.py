"""Melchionna NpT for :class:`turbomace.md.MD`: a Hoover-type barostat on a shape-varying cell
(:class:`Melchionna`) and the Nose-Hoover thermostat it is coupled with (:class:`MelchionnaThermostat`).

Written from S. Melchionna, G. Ciccotti and B. L. Holian, Mol. Phys. 78, 533 (1993) ("MCH") and S. Melchionna,
Phys. Rev. E 61, 6165 (2000). MCH write Hoover's isothermal-isobaric equations of motion with the dilation acting
on positions relative to the centre of mass ``R0`` (so they are translation invariant) and extend them to a cell
that changes shape. In column-vector form, with ``h`` the matrix whose columns are the cell vectors::

    dr/dt   = p/m + eta (r - R0)
    dp/dt   = F - (eta + zeta) p
    dh/dt   = eta h
    dzeta/dt = (2K - g kT0) / Q                      = (T/T0 - 1) / tau_T^2       (Q = g kT0 tau_T^2)
    deta/dt  = V (P - P0 1) / W                      (projected on the allowed components of eta)

with ``P = (sum p p^T/m - dE/dstrain) / V`` the pressure tensor, ``g`` the number of degrees of freedom of the
momenta and ``W`` the barostat mass. Along the exact flow

    H' = E_pot + K + P0 V + (W/2) eta:eta + (Q/2) zeta^2 + g kT0 xi,      dxi/dt = zeta,

is conserved (``dK/dt + dE/dt = -V eta:P - 2 zeta K``; the barostat and thermostat terms cancel these, and the
projection on a subspace of ``eta`` keeps the cancellation because ``eta`` lies in it). :meth:`Melchionna.energy`
and :meth:`MelchionnaThermostat.energy` return the extra terms per system, for monitoring ``H'``.

This module dilates about the origin instead, ``dr/dt = p/m + eta r`` (Hoover's original form). The two flows differ
only by a uniform translation of every atom: the difference ``d = r - r_MCH`` obeys ``dd/dt = eta d + eta R0``,
the same for all atoms, and forces, the virial, the momenta and ``H'`` do not depend on a uniform translation of a
periodic system. Dilating about the origin keeps each atom's fractional coordinates fixed under the cell change,
so the strain-aware neighbour-list skin rule (:func:`turbomace.neighbors.skin_bound`, measured against the affine
map about the origin) sees no spurious displacement and the domains see no migration from the dilation; dilating
about ``R0`` would move every atom by ``R0 (exp(eta dt) - 1)``, which grows with the box and multiplies the
neighbour-list rebuilds. The trajectory is the MCH one up to that uniform translation.

Rotations of the cell are excluded as MCH do, by keeping ``h`` triangular: here ``eta`` is upper triangular in row
convention (``cell_dot = cell eta^T``) in a frame fixed by the input cell (its third vector along ``z``, the second
in the ``yz`` plane, as ASE's upper-triangular boxes). An input cell in any orientation keeps that orientation: its
third vector keeps its direction and the second stays in the plane of the second and third.

Integration (this module, not taken from the papers or from other codes): a symmetric Trotter splitting of the
flow above into pieces that are each integrated exactly, fitted to the stages of :class:`turbomace.md.MDStepper`::

    PRE_STEP   barostat:   eta += dt/4 F_eta;  p <- p exp(-eta dt/2);  eta += dt/4 F_eta
               thermostat: zeta += dt/4 F_zeta; p <- p exp(-zeta dt/2); xi += zeta dt/2; zeta += dt/4 F_zeta
    kick       p += dt/2 F
    drift      r += dt/2 p/m;  MID: r <- r exp(eta dt), h <- h exp(eta dt);  r += dt/2 p/m
    forces, virial
    kick       p += dt/2 F
    POST_STEP  thermostat, then barostat (the mirror of PRE_STEP)

(PRE_STEP runs the components in reverse order, :class:`turbomace.md.Stage`, so the step is time reversible.)
The barostat mass is ``W = V0 tau_P^2 / beta_T`` (``V0`` the volume when the run starts, ``beta_T`` the
``compressibility`` argument): for a solid of compressibility ``beta_T`` a small isotropic strain then oscillates
with angular frequency ``sqrt(3)/tau_P``. MCH write ``W = N k T0 tau_P^2`` instead (their ``tau_P`` is then
``tau_P sqrt(V0 / (beta_T N k T0))`` of this one), and ASE's ``pfactor`` is ``tau_P^2 / beta_T``.

Ensemble: the phase-space compressibility of the flow is ``2 tr(eta) - g zeta`` for a full ``h`` (MCH), so the
invariant measure is ``V^-2 exp(-H'/kT0)`` with ``g`` the degrees of freedom of the momenta; the Melchionna
equations sample the isothermal-isobaric ensemble up to corrections of relative order ``1/N`` in the volume
distribution (Melchionna 2000; the MTK equations remove them). For sampling small cells prefer
:class:`turbomace.md.CRescale`.

Units: pressure in GPa, compressibility in 1/GPa, times in fs.
"""

from __future__ import annotations

import numpy as np
import torch
from ase import units

from . import _couple, _mat3
from .component import Barostat, Stage, Thermostat, finite, positive

__all__ = ["Melchionna", "MelchionnaThermostat"]


class MelchionnaThermostat(Thermostat):
    """The Nose-Hoover thermostat of the Melchionna NpT equations (MCH 1993; Hoover form).

    One friction ``zeta`` per system with ``dzeta/dt = (T/T0 - 1)/tau^2`` (thermostat mass ``Q = g kT0 tau^2``,
    ``g`` the degrees of freedom), acting on the momenta as ``dp/dt = ... - zeta p``. Integrated by the exact
    sub-steps of a symmetric splitting at ``PRE_STEP`` and ``POST_STEP`` (see :mod:`turbomace.md.melchionna`), so
    with velocity Verlet it is time reversible and conserves ``E_pot + K + energy(state)`` to ``O(dt^2)``. It
    can drive :class:`turbomace.md.NVT` too; deterministic (a single Nose-Hoover thermostat is not ergodic for
    small or harmonic systems: use :class:`Melchionna` with it, or a stochastic thermostat, for those).

    Parameters
    ----------
    tau : float
        Thermostat time ``tau_T`` in fs (default 25).
    """

    stages = (Stage.PRE_STEP, Stage.POST_STEP)
    params = ("tau",)
    graph_safe = True
    state_tags = {"zeta": "sys", "xi": "sys"}

    def __init__(self, tau: float = 25.0):
        self.tau = positive("tau", tau)

    def init_state(self, st):
        z = torch.zeros(st.S, dtype=torch.float64, device=st.vel.device)
        return {"zeta": z, "xi": z.clone()}

    def _mass(self, st):
        return st.dof * st.kt * (self.tau * units.fs) ** 2

    def _force(self, st, q):
        ok = q > 0
        f = (2 * st.kinetic() - st.dof * st.kt) / torch.where(ok, q, torch.ones_like(q))
        return torch.where(ok, f, torch.zeros_like(f))

    def apply(self, st, stage):
        q, s, quarter = self._mass(st), st.cstate, 0.25 * st.dt
        if _couple.hoover(st, s["zeta"], s["xi"], q):
            return
        s["zeta"] += quarter * self._force(st, q)
        st.vel.mul_(torch.exp(-0.5 * st.dt * s["zeta"])[st.system][:, None])
        s["xi"] += 0.5 * st.dt * s["zeta"]
        s["zeta"] += quarter * self._force(st, q)

    def energy(self, st):
        """The thermostat's terms of the conserved quantity per system (eV): ``Q zeta^2/2 + g kT0 xi``
        (:meth:`turbomace.md.component.Component.energy`; summed into the log's ``conserved``)."""
        cstate = st.cstate
        return 0.5 * self._mass(st) * cstate["zeta"] ** 2 + st.dof * st.kt * cstate["xi"]


def _mask(mask):
    """``mask`` as a symmetric 3x3 tuple of 0/1 (validated); its upper triangle selects the components of
    ``eta``."""
    if mask is None:
        return ((1, 1, 1), (1, 1, 1), (1, 1, 1))
    try:
        m = np.asarray(mask, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"mask must be 3 or 3x3 zeros and ones, got {mask!r}") from None
    if m.shape == (3,):
        m = np.outer(m, m)
    if m.shape != (3, 3) or not np.isin(m, (0, 1)).all():
        raise ValueError(f"mask must be 3 or 3x3 zeros and ones, got {mask!r}")
    if not np.array_equal(m, m.T):
        raise ValueError(f"a 3x3 mask must be symmetric (it selects strain components), got {mask!r}")
    if not m.any():
        raise ValueError("mask fixes every cell component: use NVT")
    return tuple(tuple(int(x) for x in row) for row in m)


def triangular_frame(cell):
    """Rotations ``R`` ``(S, 3, 3)`` (columns: the frame axes) with ``cell @ R`` upper triangular: the third
    cell vector along the frame's ``z``, the second in its ``yz`` plane."""
    ez = cell[:, 2] / torch.linalg.vector_norm(cell[:, 2], dim=1, keepdim=True)
    b = cell[:, 1]
    ey = b - (b * ez).sum(1, keepdim=True) * ez
    ey = ey / torch.linalg.vector_norm(ey, dim=1, keepdim=True)
    ex = torch.linalg.cross(ey, ez, dim=1)
    return torch.stack([ex, ey, ez], dim=2)


class Melchionna(Barostat):
    """Melchionna NpT barostat on a shape-varying cell (Melchionna, Ciccotti and Holian 1993; Melchionna 2000).

    Hoover-type deterministic barostat: an upper-triangular strain rate ``eta`` per system (in the frame of the
    input cell, see :mod:`turbomace.md.melchionna`) driven by the difference between the pressure tensor and the
    hydrostatic target, ``deta/dt = V (P - P0 1)/W``; the cell and the positions (about the origin: the MCH
    dynamics up to a uniform translation) follow ``eta``, and the momenta feel the friction ``-eta p``. All six components of the triangular cell
    fluctuate unless ``mask`` fixes some. The cell keeps the input orientation. Pair it with
    :class:`MelchionnaThermostat` for the Melchionna NpT equations (deterministic, with the conserved quantity
    ``E_pot + K + thermostat.energy + barostat.energy``); a stochastic thermostat also works. Needs structures
    periodic in all three directions.

    Parameters
    ----------
    pressure : float
        Target hydrostatic pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa (default 0.01; it sets the mass
        ``W = V0 tau^2 / compressibility`` and so the frequency of the volume oscillation, not the ensemble).
    tau : float
        Barostat time ``tau_P`` in fs (default 75): a small isotropic strain oscillates with angular frequency
        ``sqrt(3)/tau`` when ``compressibility`` is the real one.
    mask : sequence or None
        Which strain components may change, in the frame of the input cell (whose ``x``, ``y``, ``z`` axes are
        the Cartesian ones for an upper-triangular, e.g. orthorhombic, cell): three 0/1 values (axis ``i`` and
        ``j`` free allows ``eta_ij``; ``(1, 1, 0)`` keeps the ``z`` length and the ``xz``, ``yz`` shears) or a
        symmetric 3x3 array of 0/1 (default ``None``: all of them).
    molecular : bool
        Must stay ``False``: molecular scaling of rigid molecules is not implemented for this barostat
        (``NotImplementedError``).
    """

    stages = (Stage.PRE_STEP, Stage.MID, Stage.POST_STEP)
    params = ("pressure", "compressibility", "tau", "mask")
    state_tags = {"eta": "sys", "wmass": "sys", "frame": "sys"}

    @property
    def graph_safe(self):
        """Its matrix functions are CUDA kernels (:mod:`turbomace.md._mat3`) and its state is in the step graphs'
        ring."""
        return _mat3.graph_safe()

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.01, tau: float = 75.0, mask=None,
                 molecular: bool = False):
        if molecular:  # the other barostats take molecular=True; this one scales every atom
            raise NotImplementedError("Melchionna(molecular=True) is not implemented: its scaling of every atom "
                                      "with the strain-rate velocity cannot be restricted to the centres of mass; "
                                      "use CRescale, BerendsenBarostat, MTK, MaskedMTK, LangevinPiston or "
                                      "MonteCarloBarostat for rigid molecules")
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)
        self.mask = None if mask is None else _mask(mask)

    def to_dict(self):
        d = super().to_dict()
        if self.mask is not None:
            d["mask"] = [list(r) for r in self.mask]
        return d

    def init_state(self, st):
        f64, dev = torch.float64, st.vel.device
        vol = torch.as_tensor(st.volume, dtype=f64, device=dev).reshape(-1)
        w = vol * (self.tau * units.fs) ** 2 / (self.compressibility / units.GPa)
        frame = triangular_frame(torch.as_tensor(st.cell_ref, dtype=f64, device=dev).reshape(-1, 3, 3))
        return {"eta": torch.zeros((st.S, 3, 3), dtype=f64, device=dev), "wmass": w, "frame": frame}

    def _allowed(self, st):
        return st.cached(("melchionna_mask", self.mask),
                         lambda: torch.tensor(np.triu(_mask(self.mask)), dtype=torch.float64,
                                                      device=st.vel.device))

    def _force(self, st):
        """``V (P - P0 1)/W`` in the triangular frame, projected on the allowed components."""
        s = st.cstate
        v = st.volume[:, None, None]
        p = (2 * st.kinetic_tensor() - st.W) / v
        p = 0.5 * (p + p.transpose(1, 2))
        r = s["frame"]
        p = r.transpose(1, 2) @ p @ r
        eye = torch.eye(3, dtype=p.dtype, device=p.device)
        return v * (p - (self.pressure * units.GPa) * eye) / s["wmass"][:, None, None] * self._allowed(st)

    def _lab(self, st):
        r = st.cstate["frame"]
        return r @ st.cstate["eta"] @ r.transpose(1, 2)

    def moves_cell(self, st, stage):
        return stage is Stage.MID

    def apply(self, st, stage):
        s, dt = st.cstate, st.dt
        if _couple.melchionna(st, stage is Stage.MID, self.pressure * units.GPa, s["eta"], s["wmass"], s["frame"],
                              self._allowed(st)):
            return
        if stage is Stage.MID:
            # (S,3,3), row convention: x <- x e. About the origin, not the centre of mass (module docstring): the
            # same dynamics up to a uniform translation, and fractional coordinates stay fixed for the skin rule.
            e = _mat3.expm(self._lab(st) * dt)
            st.pos.copy_(self._move(st, e))
            cell = st.cell @ e
            st.set_cell(cell, st.volume * _mat3.det(e))
            return
        s["eta"] += (0.25 * dt) * self._force(st)
        self._scale_velocity(st, _mat3.expm(-0.5 * dt * self._lab(st)))
        s["eta"] += (0.25 * dt) * self._force(st)

    def energy(self, st):
        """The barostat's terms of the conserved quantity per system (eV): ``P0 V + (W/2) eta:eta``
        (:meth:`turbomace.md.component.Component.energy`; summed into the log's ``conserved``)."""
        s = st.cstate
        return (self.pressure * units.GPa) * st.volume + 0.5 * s["wmass"] * (s["eta"] ** 2).sum((1, 2))
