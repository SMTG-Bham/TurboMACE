"""Economised (Eco) ring-polymer spring frequencies (#373).

Zeng and Manolopoulos, J. Chem. Phys. 165, 134104 (2026) (arXiv:2607.06414): any spring matrix that is a real
symmetric circulant with a zero centroid eigenvalue is diagonalised by the Trotter normal-mode transform
(:func:`~turbomace.pimd.normal_modes.transform`) and keeps the Trotter estimators (centroid virial, bead averages),
so its ``floor(P/2)`` independent internal-mode frequencies are free parameters. Eco fits them to the exact
radius of gyration of harmonic ring polymers with physical frequencies ``0 <= omega <= omega_max``.

In reduced units ``x = beta hbar omega`` and ``y_k = beta hbar omega_k``, a ``P``-bead path with free ring-polymer
frequencies ``y_k`` gives the fraction ``f(x) sum_{k=1}^{P-1} 1/(x^2 + y_k^2)`` of the exact squared radius of
gyration of an oscillator, with ``f(x) = x^2 / ((x/2) coth(x/2) - 1)`` (Eqs. 14 and 16; the same fraction of its
quantum energy shift, Eq. 15). The fit minimises the mean squared fractional error

``s(y) = 1/2 < (f(x) sum_{k=1}^{l} w_k / (x^2 + y_k^2) - 1)^2 >`` (Eq. 17),

over ``0 < x <= x_max = beta hbar omega_max``, with ``l = floor(P/2)`` and ``w_k = 2`` for the degenerate pairs
``k, P - k`` (``w_l = 1`` for the single mode ``k = P/2`` of even ``P``). Its rms fractional error is ``sqrt(2 s)``.

**Solver.** The paper's regularised Newton method, started from the Trotter frequencies and keeping
``0 < y_1 <= ... <= y_l``. The details follow the reference program in the paper's supplementary material: a
midpoint grid of 10 points per unit of ``x``, the Hessian shifted by ``max(1e-16 d_max, -2 d_min)`` (its extreme
eigenvalues) so that every step goes downhill, and steps halved until they keep the order and do not raise ``s``.
The authors found canned least-squares solvers less robust. The fit stops at the first of:

* ``"stall"``: a step no longer lowers ``s`` (the reference program's rule);
* ``"target"``: the rms error is at most :data:`RMS_TARGET` (1e-7);
* ``"cap"``: :data:`MAX_ITERATIONS` (10 000) steps.

The target is TurboMACE's addition. Above about ``P = 3 x_max`` most modes lie far above ``x_max``, where ``s`` is
nearly flat: many tables fit to better than 1e-7, and the reference iteration crawls through them (P = 96,
``x_max = 19``: still moving after 200 000 steps). Stopping at 1e-7, far below any sampling error, bounds the time
(a few seconds at P = 256 and 512 here) without a measurable change. In that regime the table depends on the
stopping rule (and on the eigensolver's rounding), so :func:`turbomace.pimd.pimd` stores the table it used in its
configuration and a restart reuses it instead of fitting again. Where the fit converges by itself (rms above 1e-7;
up to P = 64 at ``x_max = 19`` and P = 128 at ``x_max = 58``), the minimum is the same from the Trotter and the
Matsubara starts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import units

__all__ = ["EcoFit", "MAX_ITERATIONS", "RMS_TARGET", "eco_fit", "reduced_cutoff"]

#: The fit stops once its rms fractional error in ``R^2(omega)`` is at most this.
RMS_TARGET = 1e-7
#: Most Newton steps of a fit.
MAX_ITERATIONS = 10000
#: Midpoint-grid points per unit of ``x = beta hbar omega``.
GRID_DENSITY = 10
#: Identifies the solver and its settings in a run's configuration.
SOLVER = {"method": "eco-newton", "rms_target": RMS_TARGET, "max_iterations": MAX_ITERATIONS,
          "grid_density": GRID_DENSITY}
_HALVINGS = 60


@dataclass(frozen=True)
class EcoFit:
    """Eco frequencies of a ``P``-bead path for one ``x_max``.

    Attributes
    ----------
    ratios : numpy.ndarray
        ``omega_k / omega_P`` for ``k = 0, ..., P-1`` (``omega_P = P kB T / hbar``): zero for the centroid, equal for
        the pair ``k, P - k`` and non-decreasing in ``min(k, P - k)``, as
        :func:`turbomace.pimd.normal_modes.frequencies` is for Trotter.
    x_max : float
        ``beta hbar omega_max``.
    rms, rms_trotter : float
        The rms fractional error in ``R^2(omega)`` over ``0 < x <= x_max`` of the Eco and the Trotter frequencies.
    iterations : int
        Newton steps taken.
    stop : str
        ``"stall"``, ``"target"`` or ``"cap"`` (module docstring); ``"descent"`` if no shorter step went downhill;
        ``"classical"`` for ``P = 1``.
    """

    ratios: np.ndarray
    x_max: float
    rms: float
    rms_trotter: float
    iterations: int
    stop: str


def reduced_cutoff(omega_max, temperature) -> float:
    """``x_max = beta hbar omega_max`` for the wavenumber ``omega_max`` (cm^-1) at ``temperature`` (K), with the
    constants :func:`turbomace.pimd.spectrum` uses."""
    from .rpmd import C_CM_PER_FS

    omega = 2.0 * math.pi * C_CM_PER_FS * float(omega_max)  # rad/fs
    return (units.hbar / units.fs) * omega / (units.kB * float(temperature))


def _inverse_rg2(x):
    """``f(x) = x^2 / ((x/2) coth(x/2) - 1)``, by its series below ``x = 0.1`` (no cancellation; the first omitted
    term is below 1e-13 relative there)."""
    out = np.empty_like(x)
    small = x < 0.1
    u = x[small] ** 2
    out[small] = 1.0 / (1.0 / 12 - u / 720 + u * u / 30240 - u ** 3 / 1209600)
    xl = x[~small]
    out[~small] = xl * xl / (0.5 * xl / np.tanh(0.5 * xl) - 1.0)
    return out


class _Objective:
    """``s(y)`` (Eq. 17) on the midpoint grid of ``(0, x_max]``, with its gradient and Hessian."""

    def __init__(self, P: int, x_max: float):
        m = max(1, int(round(GRID_DENSITY * x_max)))
        x = (np.arange(m) + 0.5) * (x_max / m)
        self.x2 = (x * x)[:, None]
        self.f = _inverse_rg2(x)[:, None]
        half = P // 2
        self.w = np.full(half, 2.0)
        if 2 * half == P:
            self.w[-1] = 1.0
        self.m = m

    def value(self, y):
        d = 1.0 / (self.x2 + y * y)
        r = (self.f * self.w * d).sum(1) - 1.0
        return 0.5 * float(r @ r) / self.m

    def full(self, y):
        d = 1.0 / (self.x2 + y * y)
        e = self.f * self.w * d  # [m, l]
        r = e.sum(1) - 1.0
        dr = -2.0 * y * d * e  # dr_j / dy_k
        d2r = 2.0 * d * d * e * (3.0 * y * y - self.x2)  # d2 r_j / dy_k2
        s = 0.5 * float(r @ r) / self.m
        g = (r @ dr) / self.m
        h = (dr.T @ dr) / self.m
        h[np.diag_indices_from(h)] += (r @ d2r) / self.m
        return s, g, h


def _newton_step(obj, y, s, g, h):
    """One downhill step: ``(y, s)`` after it, or ``None`` if no halving of the shifted Newton step keeps
    ``0 < y_1 <= ... <= y_l`` without raising ``s``."""
    d, v = np.linalg.eigh(h)
    shift = max(1e-16 * d[-1], -2.0 * d[0])
    if not shift > 0:  # a zero Hessian: no curvature information, keep the step finite
        shift = 1e-300
    step = v @ (-(v.T @ g) / (d + shift))
    c = 1.0
    for _ in range(_HALVINGS):
        z = y + c * step
        if z[0] > 0 and bool(np.all(z[1:] >= z[:-1])):
            sz = obj.value(z)
            if sz <= s:
                return z, sz
        c *= 0.5
    return None


def _limited_threads():
    """A context that runs BLAS single-threaded when ``threadpoolctl`` is installed: the fit's matrices are small, a
    threaded BLAS only slows it, and one thread keeps its rounding independent of the machine's core count."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        import contextlib

        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def eco_fit(P: int, x_max: float) -> EcoFit:
    """The Eco frequencies of ``P`` beads for ``x_max = beta hbar omega_max`` (module docstring). Deterministic for a
    given NumPy and LAPACK; not cached."""
    from .._validation import count, number

    P = count("P", P)
    x_max = number("x_max", x_max)
    half = P // 2
    if half == 0:
        return EcoFit(ratios=np.zeros(1), x_max=x_max, rms=1.0, rms_trotter=1.0, iterations=0, stop="classical")
    obj = _Objective(P, x_max)
    y = 2.0 * P * np.sin(np.arange(1, half + 1) * math.pi / P)  # Trotter: beta hbar omega_k = 2 P sin(pi k/P)
    s_target = 0.5 * RMS_TARGET ** 2
    with _limited_threads():
        s, g, h = obj.full(y)
        rms_trotter = math.sqrt(2.0 * s)
        stop, it = "cap", 0
        while it < MAX_ITERATIONS:
            if s <= s_target:
                stop = "target"
                break
            new = _newton_step(obj, y, s, g, h)
            if new is None:
                stop = "descent"
                break
            it += 1
            y, s_new = new
            if s_new >= s:
                s = s_new
                stop = "stall"
                break
            s, g, h = obj.full(y)
    if not (np.isfinite(y).all() and math.isfinite(s)):
        raise FloatingPointError(f"the Eco fit for P = {P}, x_max = {x_max:g} gave non-finite frequencies")
    ratios = np.zeros(P)
    ratios[1:half + 1] = y / P
    ratios[half + 1:] = ratios[1:P - half][::-1]
    return EcoFit(ratios=ratios, x_max=x_max, rms=math.sqrt(2.0 * s), rms_trotter=rms_trotter, iterations=it,
                  stop=stop)


class EcoSprings:
    """The Eco frequency tables of one run, by walker temperature (K): fitted on first use, or taken from a saved
    configuration (:meth:`seed`) so that a restart reuses the table it ran with."""

    def __init__(self, P: int, omega_max: float):
        self.P, self.omega_max = int(P), float(omega_max)
        self.tables = {}

    def seed(self, entries):
        for e in entries or ():
            if len(e["ratios"]) != self.P:
                raise ValueError(f"a saved Eco table has {len(e['ratios'])} modes, not {self.P}")
            self.tables[float(e["temperature"])] = dict(e)

    def entry(self, temperature) -> dict:
        t = float(temperature)
        if t not in self.tables:
            fit = eco_fit(self.P, reduced_cutoff(self.omega_max, t))
            self.tables[t] = {"temperature": t, "x_max": fit.x_max, "ratios": fit.ratios.tolist(), "rms": fit.rms,
                              "rms_trotter": fit.rms_trotter, "iterations": fit.iterations, "stop": fit.stop,
                              "solver": dict(SOLVER)}
        return self.tables[t]

    def ratios(self, temperatures) -> np.ndarray:
        """``omega_k / omega_P`` ``[W, P]`` for the walkers' temperatures ``[W]``."""
        return np.array([self.entry(t)["ratios"] for t in np.asarray(temperatures, dtype=np.float64).tolist()],
                        dtype=np.float64).reshape(-1, self.P)

    def describe(self, temperatures) -> list:
        """The tables of ``temperatures`` (one entry per distinct temperature, in increasing order)."""
        return [self.entry(t) for t in sorted({float(t) for t in temperatures})]
