"""Harmonically mapped averaging (HMA) of the potential energy and the pressure of crystals.

``MD(model, ensemble=NVT(...), hma=HMA(reference)).run(crystal)`` adds three per-system fields to the log:
``energy_hma`` (eV), ``pressure_hma`` (GPa) and ``hma_fdr`` (eV, the sum ``F . dr`` below). Their means are those of
``energy`` and ``pressure``, but for a crystal their fluctuations are much smaller, so the averages converge with
fewer samples. The method is that of Moustafa, Schultz and Kofke, "Very fast averaging of thermal properties of
crystals by molecular simulation", Phys. Rev. E 92, 043303 (2015); the formulas below were derived from first
principles (the text of the paper was not available when this was written) and agree with the estimators the
paper's authors give for LAMMPS's ``compute hma``.

Derivation (configurational averages of the canonical ensemble, fixed cell)
----------------------------------------------------------------------------
Let ``Z(l) = int exp(-H(r; l)) dr`` with ``H = beta U``. For any smooth vector field ``v(r)`` ("mapping velocity",
``dr/dl``) with no flux through the boundary of the sampled region, ``int div(v exp(-H)) dr = 0``, so

    -d ln Z / dl = < dH/dl >  = < dH/dl + v . grad H - div v >.                                    (1)

The added term has zero mean for *any* ``v``: every choice is unbiased, and ``v`` is picked so that the estimator is
constant for a harmonic crystal. Write ``dr = r - r_lat`` for the displacement of every atom from its lattice site,
less the mass-weighted mean displacement of its system, so that ``dr`` lives in the ``D = 3 (N - 1)`` dimensional
space without the centre of mass (the potential does not depend on it, and ``sum_i F_i = 0`` makes ``F . dr`` the
same with or without the subtraction up to rounding).

Energy, ``l = beta``. ``<U> = -d ln Z / d beta``. A harmonic crystal's displacements scale as ``beta^(-1/2)``, so
``v = -dr / (2 beta)``, ``div v = -D / (2 beta)``, ``grad H = -beta F``, and (1) gives

    <U> = D kT / 2 + < U + F . dr / 2 >.                                                            (2)

For ``U = U_lat + dr^T K dr / 2`` (any K, translation invariant), ``F = -K dr`` and ``U + F . dr / 2 = U_lat``: the
estimator has no variance. ``energy_hma = U + (F . dr + D kT) / 2``; ``kT`` is the thermostat's target.

Pressure, ``l = V``. In scaled coordinates ``s = r / L`` (``V = L^3``), ``Z = V^N int exp(-beta U(L s)) ds`` and
``P = kT d ln Z / dV = N kT / V + <P_vir>``, ``P_vir = -dU/dV|_s = -tr(W) / (3 V)`` with ``W = dE/dstrain``. Take the
mapping in which the lattice sites follow the cell and the displacements scale as ``dr -> (1 + f dV) dr``, i.e. in
scaled coordinates ``v_s = (f - 1/(3V)) dr / L``, ``div_s v_s = D (f - 1/(3V))``; (1) gives

    P = N kT / V + D kT g + < P_vir + g F . dr >,      g = f - 1 / (3 V),                            (3)

for any constant ``g``. With ``g = (beta dP - rho) / D`` (``rho = N / V``) this is the paper's form
``P = dP + < P_vir + (beta dP - rho) / D  F . dr >``: ``dP`` is a free parameter, and the variance is smallest when it
is the quasi-harmonic pressure less the lattice pressure (zero for a harmonic crystal whose force constants scale
with one Grueneisen parameter ``gamma``: then ``g = (gamma - 1/3) / V``). Because ``<F . dr> = -D kT`` exactly,
(3) is the conventional pressure plus the zero-mean control variate ``g (F . dr + D kT)``. The driver logs

    pressure_hma = dof kT / (3 V) + P_vir + g (F . dr + D kT),

with the ideal term written as the mean of the logged kinetic term ``2 K / (3 V)`` (``dof`` = the thermostat's degrees
of freedom, ``3 N - 3`` with ``fix_com``), so ``<pressure_hma> = <pressure>`` for exact sampling (a finite time
step biases the logged kinetic temperature, and so ``pressure``, but not ``pressure_hma``); the paper's ``N kT / V`` and
this differ by ``kT / V`` with a fixed centre of mass, a finite-size convention, not an estimator difference.
``pressure_shift=None`` uses ``g = 0`` (only the kinetic noise is removed); :meth:`HMA.fit_pressure_shift` gives the
``dP`` with the smallest variance from a pilot run's log.

Limits
------
Valid only for a localised crystal sampled canonically at a fixed cell: the zero-flux condition behind (1) fails when
atoms diffuse or the crystal melts (``dr`` grows without bound, the mean is biased and the variance explodes), and the
mapping assumes the canonical distribution at the thermostat's target (``NVT`` with a canonical thermostat; not
``NVE``, a barostat, a temperature ramp, constraints or ``domains=``). The reference lattice should be the relaxed
structure: any reference gives the right mean, but one off the minimum costs variance.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import integrators as integ

# fields appended to the MD log with hma=HMA(...)
HMA_FIELDS = (("energy_hma", np.float64), ("pressure_hma", np.float64), ("hma_fdr", np.float64))


class HMA:
    """Harmonically mapped averaging estimators for crystals in fixed-cell NVT (opt-in log fields).

    Parameters
    ----------
    reference : None, ase.Atoms, array or a sequence of them, optional
        Lattice sites of the relaxed structure. A position array has shape ``(n_atoms, 3)``.
        ``None`` (default) uses each structure's starting positions (pass
        the relaxed crystal as the structure, not a thermalised one); one ``Atoms`` or array is used for every
        structure (replicas); a sequence gives one per structure (single device; not with ``MultiGPU``). Positions
        are Cartesian, in the same frame and atom order as the structure, not wrapped (the driver's positions are
        unwrapped).
    pressure_shift : float, optional
        ``dP`` of the pressure estimator (GPa): the quasi-harmonic minus the lattice pressure. Any value gives the
        right mean; the variance is smallest at the true value. ``None`` (default) uses ``g = 0``: the pressure is
        the conventional one with the kinetic term at its mean. :meth:`fit_pressure_shift` finds it from a pilot run.

    Notes
    -----
    The log gains ``energy_hma`` (eV), ``pressure_hma`` (GPa, NaN where ``pressure`` is) and ``hma_fdr`` (eV,
    ``sum_i F_i . dr_i``, whose mean is ``-3 (N - 1) kT`` for a crystal). The derivation and limits are in the module
    docstring and the MD guide.
    """

    def __init__(self, reference=None, pressure_shift=None):
        if pressure_shift is not None:
            if isinstance(pressure_shift, bool) or not math.isfinite(float(pressure_shift)):
                raise ValueError("pressure_shift must be a finite pressure in GPa or None")
            pressure_shift = float(pressure_shift)
        self.reference = reference
        self.pressure_shift = pressure_shift

    def __repr__(self):
        ref = "start" if self.reference is None else type(self.reference).__name__
        return f"HMA(reference={ref}, pressure_shift={self.pressure_shift})"

    @property
    def per_structure(self) -> bool:
        """Whether ``reference`` is a sequence with one entry per structure."""
        r = self.reference
        if r is None or hasattr(r, "get_positions"):
            return False
        if isinstance(r, np.ndarray):
            return r.ndim != 2
        return len(r) > 0 and (hasattr(r[0], "get_positions") or np.ndim(r[0]) == 2)

    def references(self, structures):
        """The reference positions ``(n, 3)`` of every structure (checked against its atom count)."""
        r = self.reference
        if r is None:
            refs = [np.array(at.positions, dtype=np.float64) for at in structures]
        elif self.per_structure:
            r = list(r)
            if len(r) != len(structures):
                raise ValueError(f"HMA reference: {len(r)} references for {len(structures)} structures")
            refs = [_positions(x) for x in r]
        else:
            refs = [_positions(r)] * len(structures)
        for i, (at, x) in enumerate(zip(structures, refs)):
            if x.shape != (len(at), 3):
                raise ValueError(f"HMA reference of structure {i} has shape {x.shape}, the structure {len(at)} atoms")
            if not np.isfinite(x).all():
                raise ValueError(f"HMA reference of structure {i} is not finite")
            if hasattr(r, "numbers") and not self.per_structure and not np.array_equal(r.numbers, at.numbers):
                raise ValueError(f"HMA reference atoms differ from structure {i} (numbers or order)")
        return refs

    def columns(self, b, kB, GPa):
        """``(S, 3)``: ``energy_hma``, ``pressure_hma``, ``hma_fdr`` of the batch state ``b`` (device, no sync)."""
        f64 = torch.float64
        d = b.pos - b.hma_ref
        com = integ.system_sum(b.mass[:, None] * d, b.segments, b.S) / b.total_mass[:, None]
        d = d - com[b.system]
        fdr = integ.system_sum((b.forces * d).sum(1), b.segments, b.S)
        kt = b.kt
        dD = b.hma_dims  # 3 (N - 1) per system
        y = fdr + dD * kt  # zero mean for a crystal
        energy = b.energy + 0.5 * y
        if b.W is not None:
            vol = b.volume
            p_vir = -b.W.diagonal(dim1=1, dim2=2).sum(1) / (3 * vol)
            p = b.dof.to(f64) * kt / (3 * vol) + p_vir
            if self.pressure_shift is not None:
                g = (self.pressure_shift * GPa / kt - b.hma_n / vol) / dD.clamp_min(1)
                g = torch.where(kt > 0, g, torch.zeros_like(g))
                p = p + g * y
            pressure = p / GPa
        else:
            pressure = torch.full_like(energy, float("nan"))
        return torch.stack([energy, pressure, fdr], 1)

    def fit_pressure_shift(self, results, discard: int = 0) -> float:
        """The ``pressure_shift`` (GPa) that minimises the variance of ``pressure_hma`` over ``results``.

        ``results``: an :class:`~turbomace.md.MDResult` or a list of them (pooled; same structure and temperature),
        from a run with this ``HMA`` (any ``pressure_shift``). ``discard``: log rows to skip at the start of each
        (equilibration). Fit on a pilot run and use the value in a separate production run: fitted on the same data
        the estimator's mean is biased by about ``1/n``."""
        from ase import units

        rs = results if isinstance(results, (list, tuple)) else [results]
        p, y, fac = [], [], []
        for r in rs:
            log = r.log[discard:]
            if "hma_fdr" not in log.dtype.names:
                raise ValueError("fit_pressure_shift needs logs of a run with hma=HMA(...)")
            n = len(r.atoms)
            kt = units.kB * log["target_temperature"]
            dims = 3.0 * (n - 1)
            p.append(log["pressure_hma"])
            y.append((log["hma_fdr"] + dims * kt) / log["volume"] / units.GPa)  # GPa per unit of g * V
            fac.append((kt, n / log["volume"], dims, log["volume"]))
        P, Y = np.concatenate(p), np.concatenate(y)
        ok = np.isfinite(P) & np.isfinite(Y)
        if ok.sum() < 3 or np.var(Y[ok]) == 0:
            raise ValueError("fit_pressure_shift needs at least 3 finite logged pressures that fluctuate")
        # pressure_hma(g) = pressure_hma(g0) + (g - g0) V Y: the best g V is g0 V - cov(P, Y) / var(Y)
        kt, rho, dims, vol = (np.concatenate([np.broadcast_to(f[q], f[3].shape) for f in fac])[ok] for q in range(4))
        g0v = 0.0
        if self.pressure_shift is not None:
            g0v = float(np.mean((self.pressure_shift * units.GPa / kt - rho) / dims * vol))
        c = np.cov(P[ok], Y[ok])
        gv = g0v - c[0, 1] / c[1, 1]
        # g = (beta dP - rho) / D  ->  dP = kT (rho + D g)
        return float(np.mean(kt * (rho + dims * gv / vol)) / units.GPa)


def _positions(x):
    if hasattr(x, "get_positions"):
        return np.array(x.get_positions(), dtype=np.float64)
    return np.array(x, dtype=np.float64)


def check_hma(hma, ensemble, ramps, bound, domains):
    """Refuse the runs the estimators do not apply to (see the module docstring)."""
    from .ensembles import NVT
    from .gle import GLE
    from .qtb import QTB

    if not isinstance(hma, HMA):
        raise TypeError("hma must be a turbomace.md.HMA or None")
    if domains is not None:
        raise NotImplementedError("hma with domains= is not implemented (single device and MultiGPU only)")
    if not isinstance(ensemble, NVT) or ensemble.varies_cell:
        raise ValueError(f"hma needs a fixed-cell NVT ensemble (the canonical distribution at the target "
                         f"temperature), not {ensemble!r}")
    bath = ensemble.thermostat
    if isinstance(bath, QTB):
        raise ValueError("hma requires a canonical thermostat; QTB samples frequency-dependent quantum energies")
    if isinstance(bath, GLE):
        # An invariant physical Boltzmann density factors the physical momentum from the auxiliaries.
        physical = np.asarray(bath.C)[0]
        if not (np.isclose(physical[0], bath.temperature) and np.allclose(physical[1:], 0.0)):
            raise ValueError("hma requires a canonical GLE with C[0,0] = T and uncoupled equilibrium momenta")
    if type(ensemble.thermostat).__name__ == "Berendsen":
        import warnings

        warnings.warn("hma with Berendsen: the weak-coupling thermostat does not sample the canonical ensemble, "
                      "so the HMA means differ from the conventional ones", UserWarning, stacklevel=3)
    if ramps:
        raise ValueError("hma needs a constant target temperature, not a Ramp")
    if any(bound):
        raise NotImplementedError("hma with constraints is not implemented")
