"""Minima hopping (Goedecker 2004) for :func:`turbomace.search.search`.

S. Goedecker, "Minima hopping: An efficient search method for the global minimum of the potential energy surface of
complex molecular systems", J. Chem. Phys. 120, 9911 (2004), https://doi.org/10.1063/1.1724816
(arXiv:cond-mat/0402136; section numbers below are the preprint's).

The method (Sec. 4 and its flowchart) has an inner part, an escape from the current minimum by a short molecular
dynamics run followed by a local relaxation, and an outer part that accepts or rejects the new minimum by
thresholding:

* The MD starts from the current minimum with Boltzmann-distributed velocities scaled to the kinetic energy
  ``E_kinetic`` and stops "as soon as the potential energy has crossed ``mdmin`` maxima and reached the ``mdmin``-th
  minimum along the trajectory"; the geometry there is relaxed into the minimum ``M``.
* ``M`` equal to the current minimum: ``E_kinetic *= beta1`` (``beta1 > 1``) and a new escape trial starts, without
  an acceptance step. ``M`` in the history (the minima accepted before): ``E_kinetic *= beta2`` (``beta2 > 1``).
  ``M`` new: ``E_kinetic *= beta3`` (``beta3 < 1``).
* Accept ``M`` if ``E(M) - E(current) < E_diff``: it becomes the current minimum and enters the history, and
  ``E_diff *= alpha1`` (``alpha1 < 1``); otherwise ``E_diff *= alpha2`` (``alpha2 > 1``).

The paper's values are ``beta1 = beta2 = 1/beta3 = 1.02`` and ``alpha1 = 1/alpha2``, with 1.05 printed for the
latter; since the flowchart requires ``alpha1 < 1 < alpha2``, the defaults are ``alpha1 = 1/1.05``,
``alpha2 = 1.05``. Table 1 uses ``mdmin`` 1 and 2 (2 is the default here).

``E_kinetic`` is expressed as a temperature ``T``: the velocities are drawn from the Maxwell-Boltzmann distribution
at ``T``, the centre-of-mass motion is removed and they are scaled so that the kinetic energy is exactly
``(3n - 3) k_B T / 2``. The escape MD is NVE velocity Verlet (:func:`turbomace.md.md` with ``NVE()``) at the
current minimum's cell, run for all walkers in one batched call per ``md_chunk`` steps; a walker that has not
reached its ``mdmin``-th minimum after ``md_max_steps`` steps is relaxed from its last MD frame.
"""

from __future__ import annotations

import math

import numpy as np
from ase import units

from ..relax.filters import NoCell
from ..relax.optimizers import LBFGS
from .base import CURRENT, FAILED, NEW, REVISITED, GlobalSearch, number

__all__ = ["MinimaHopping"]


class MinimaHopping(GlobalSearch):
    """Minima hopping, Goedecker, J. Chem. Phys. 120, 9911 (2004), batched over walkers.

    Parameters
    ----------
    temperature : float
        Initial escape kinetic energy as a temperature in K (default 1000; the kinetic energy is
        ``(3n - 3) k_B T / 2``). Adapted per walker by ``beta1``, ``beta2``, ``beta3``.
    ediff : float
        Initial acceptance threshold ``E_diff`` in eV (default 0.5). Adapted per walker by ``alpha1``, ``alpha2``.
    mdmin : int
        The escape MD stops at the ``mdmin``-th minimum of the potential energy along the trajectory (default 2).
    timestep : float
        MD time step in fs (default 1).
    md_chunk : int
        MD steps per batched :func:`turbomace.md.md` call (default 100); walkers that have not reached ``mdmin``
        minima continue in the next call.
    md_max_steps : int
        Longest escape MD in steps (default 2000).
    alpha1, alpha2 : float
        ``E_diff`` factors after an acceptance (``alpha1 < 1``, default 1/1.05) and a rejection (``alpha2 > 1``,
        default 1.05).
    beta1, beta2, beta3 : float
        ``E_kinetic`` factors when the escape fell back into the current minimum (``beta1 > 1``, default 1.02),
        reached a minimum of the history (``beta2 > 1``, default 1.02) or a new one (``beta3 < 1``, default 1/1.02).
    optimizer, cell, fmax, relax_steps, energy_tol, distance_tol :
        Local relaxation and minimum identity (see :class:`turbomace.search.GlobalSearch`): defaults ``LBFGS()``,
        ``NoCell()``, 0.01 eV/Angstrom, 1000 steps, 1e-3 eV, 0.05 Angstrom.
    """

    params = ("temperature", "ediff", "mdmin", "timestep", "md_chunk", "md_max_steps", "alpha1", "alpha2", "beta1",
              "beta2", "beta3") + GlobalSearch.common
    state_tags = {"temperature": "walker", "ediff": "walker"}

    def __init__(self, temperature=1000.0, ediff=0.5, mdmin=2, timestep=1.0, md_chunk=100, md_max_steps=2000,
                 alpha1=1 / 1.05, alpha2=1.05, beta1=1.02, beta2=1.02, beta3=1 / 1.02, optimizer=LBFGS(),
                 cell=NoCell(), fmax=0.01, relax_steps=1000, energy_tol=1e-3, distance_tol=0.05):
        self.temperature = number("temperature", temperature)
        self.ediff = number("ediff", ediff)
        self.mdmin = number("mdmin", mdmin, integer=True)
        self.timestep = number("timestep", timestep)
        self.md_chunk = number("md_chunk", md_chunk, integer=True)
        self.md_max_steps = number("md_max_steps", md_max_steps, integer=True)
        self.alpha1 = number("alpha1", alpha1, maximum=1, open_max=True)
        self.alpha2 = number("alpha2", alpha2, minimum=1)
        self.beta1 = number("beta1", beta1, minimum=1)
        self.beta2 = number("beta2", beta2, minimum=1)
        self.beta3 = number("beta3", beta3, maximum=1, open_max=True)
        for name in ("alpha2", "beta1", "beta2"):
            if getattr(self, name) == 1:
                raise ValueError(f"{name} must be greater than 1")
        self._init_common(optimizer, cell, fmax, relax_steps, energy_tol, distance_tol)

    def init_state(self, run):
        return {"temperature": np.full(run.n, self.temperature), "ediff": np.full(run.n, self.ediff)}

    def _velocities(self, atoms, temperature, rng):
        """Maxwell-Boltzmann velocities at ``temperature`` without centre-of-mass motion, scaled to the kinetic
        energy ``dof k_B T / 2`` exactly (Angstrom per ASE time unit)."""
        m = np.asarray(atoms.get_masses(), dtype=np.float64)
        n = len(m)
        kt = units.kB * temperature
        v = rng.standard_normal((n, 3)) * np.sqrt(kt / m)[:, None]
        if n > 1:
            v -= (m[:, None] * v).sum(0) / m.sum()
        dof = 3 * n - 3 if n > 1 else 3 * n
        k = 0.5 * float((m[:, None] * v * v).sum())
        if k > 0:
            v *= math.sqrt(0.5 * dof * kt / k)
        return v

    def propose(self, run, active, rngs):
        from ..md import NVE

        walkers = active.tolist()
        state = {}
        pending = []
        for w in walkers:
            at = run.current[w].atoms.copy()
            at.calc = None
            at.set_velocities(self._velocities(at, run.state["temperature"][w], rngs[w]))
            state[w] = {"atoms": at, "tail": [], "count": 0, "steps": 0, "x": None}
            pending.append(w)
        while pending:
            n_steps = [min(self.md_chunk, self.md_max_steps - state[w]["steps"]) for w in pending]
            chunk = min(n_steps)
            res = run.md([state[w]["atoms"] for w in pending], ensemble=NVE(), timestep=self.timestep, steps=chunk,
                         temperature=[run.state["temperature"][w] for w in pending], log_interval=1,
                         trajectory_interval=1, fix_com=True, seed=run.seed)
            nxt = []
            for w, r in zip(pending, res):
                s = state[w]
                if r.failed:
                    s["x"] = None  # exploded or non-finite: the trial fails in the relaxation below
                    continue
                frames = dict(zip(r.trajectory_steps.tolist(), r.trajectory))
                frames.setdefault(0, np.array(s["atoms"].positions))  # frames start after step 0
                for row in r.log:
                    k = int(row["step"])
                    if s["steps"] > 0 and k == 0:
                        continue  # the start of a continued chunk repeats the end of the previous one
                    tail = s["tail"]
                    tail.append((float(row["energy"]), frames[k]))
                    if len(tail) == 3:
                        (ea, _), (eb, xb), (ec, _) = tail
                        if ea > eb <= ec:
                            s["count"] += 1
                            if s["count"] == self.mdmin:
                                s["x"] = xb
                                break
                        tail.pop(0)
                s["steps"] += chunk
                if s["x"] is not None:
                    continue
                if s["steps"] >= self.md_max_steps:
                    s["x"] = np.array(r.atoms.positions)  # no mdmin-th minimum: relax the last frame
                    continue
                s["atoms"] = r.atoms.copy()
                s["atoms"].calc = None
                nxt.append(w)
            pending = nxt
        trials = []
        for w in walkers:
            at = run.current[w].atoms.copy()
            at.calc = None
            x = state[w]["x"]
            if x is None:  # failed MD: relax a structure that fails at once
                x = np.full_like(at.positions, np.nan)
            at.positions = x
            run.trial_x[w] = x
            trials.append(at)
        ok = [k for k, w in enumerate(walkers) if state[w]["x"] is not None]
        out = [_Failed(trials[k]) for k in range(len(walkers))]
        if ok:
            for k, r in zip(ok, run.relax([trials[k] for k in ok])):
                out[k] = r
        return out

    def decide(self, run, w, energy, outcome, rng):
        st = run.state
        if outcome == FAILED:
            return False
        if outcome == CURRENT:
            st["temperature"][w] *= self.beta1
            return False
        st["temperature"][w] *= self.beta2 if outcome == REVISITED else self.beta3
        assert outcome in (NEW, REVISITED)
        if energy - run.current[w].energy < st["ediff"][w]:
            st["ediff"][w] *= self.alpha1
            return True
        st["ediff"][w] *= self.alpha2
        return False

    def log_fields(self, run, w):
        return {"temperature": float(run.state["temperature"][w]), "ediff": float(run.state["ediff"][w])}


class _Failed:
    """Stands in for the relaxation result of a walker whose escape MD failed."""

    failed = True
    energy = float("nan")
    converged = False
    steps = 0

    def __init__(self, atoms):
        self.atoms = atoms
