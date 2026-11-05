"""Basin hopping (Wales and Doye 1997) for :func:`turbomace.search.search`.

D. J. Wales and J. P. K. Doye, "Global optimization by basin-hopping and the lowest energy structures of
Lennard-Jones clusters containing up to 110 atoms", J. Phys. Chem. A 101, 5111 (1997),
https://doi.org/10.1021/jp970984n (arXiv:cond-mat/9803344).

The method is a canonical Monte Carlo walk on the transformed energy of eq. 2, ``E~(X) = min{E(X)}``: the energy of
any configuration ``X`` is that of the local minimum a geometry optimisation started from ``X`` reaches. A step
displaces every coordinate by a uniform random number in ``[-1, 1]`` times the step size, relaxes the result and
accepts it with the Metropolis probability ``min(1, exp(-(E~_new - E~_cur) / kT))``; the step size is adjusted to an
acceptance ratio of 0.5 (Sec. II). The paper's optimisations ran inside a spherical container to stop clusters
dissociating (Sec. II); here ``container`` moves displaced atoms outside the sphere back onto it, and a trial
minimum with an atom outside it is rejected (the relaxation itself runs unconfined).
"""

from __future__ import annotations

import dataclasses

import numpy as np
from ase import units

from ..relax.filters import NoCell
from ..relax.optimizers import LBFGS
from .base import CURRENT, FAILED, GlobalSearch, number, optional

__all__ = ["BasinHopping"]


class BasinHopping(GlobalSearch):
    """Basin hopping, Wales and Doye, J. Phys. Chem. A 101, 5111 (1997), batched over walkers.

    Parameters
    ----------
    temperature : float
        Metropolis temperature in K (default 100): a trial minimum ``dE`` eV above the current one is accepted
        with probability ``exp(-dE / (k_B T))``. Wales and Doye used ``k_B T = 0.8 epsilon`` for Lennard-Jones
        clusters.
    step : float
        Initial step size in Angstrom (default 0.5): every Cartesian coordinate moves by ``U(-1, 1) * step``
        (Wales and Doye: 0.36-0.40 sigma).
    from_minimum : bool
        Displace the unrelaxed configuration ``X`` the current minimum was relaxed from (``False``, default: the
        Monte Carlo walk on ``X`` of eq. 2 as written), or the current local minimum itself (``True``: the Monte
        Carlo-minimisation form, Li and Scheraga, Proc. Natl. Acad. Sci. USA 84, 6611 (1987)). On LJ7 with
        ``step = 0.4 sigma`` near ``T = 0``, about 30% of the trials from the global minimum return to it with
        ``False`` and about 80% with ``True``.
    container : float or None
        Radius in Angstrom of a sphere about the centroid of the displaced configuration (default ``None``: no
        container): atoms displaced outside it are moved radially onto it, and a minimum with an atom farther
        than this from its centroid is rejected (Wales and Doye, Sec. II). For clusters only.
    target_acceptance : float or None
        Adjust each walker's step size towards this acceptance ratio (default 0.5, as in the paper); ``None``
        keeps ``step`` fixed.
    adjust_interval : int
        Trials between step-size adjustments (default 10): the step is divided by ``adjust_factor`` when the
        walker's acceptance over the last ``adjust_interval`` trials was above ``target_acceptance``, else
        multiplied by it.
    adjust_factor : float
        In (0, 1) (default 0.9).
    optimizer, cell, fmax, relax_steps, energy_tol, distance_tol :
        Local relaxation and minimum identity (see :class:`turbomace.search.GlobalSearch`): defaults ``LBFGS()``,
        ``NoCell()``, 0.01 eV/Angstrom, 1000 steps, 1e-3 eV, 0.05 Angstrom.
    """

    params = ("temperature", "step", "from_minimum", "container", "target_acceptance", "adjust_interval",
              "adjust_factor") + GlobalSearch.common
    state_tags = {"step": "walker", "window_trials": "walker", "window_accepted": "walker"}

    def __init__(self, temperature=100.0, step=0.5, from_minimum=False, container=None, target_acceptance=0.5,
                 adjust_interval=10, adjust_factor=0.9, optimizer=LBFGS(), cell=NoCell(), fmax=0.01,
                 relax_steps=1000, energy_tol=1e-3, distance_tol=0.05):
        self.temperature = number("temperature", temperature, positive=False, minimum=0)
        self.step = number("step", step)
        if not isinstance(from_minimum, bool):
            raise ValueError(f"from_minimum must be True or False, got {from_minimum!r}")
        self.from_minimum = from_minimum
        self.container = optional("container", container)
        self.target_acceptance = optional("target_acceptance", target_acceptance, maximum=1, open_max=True)
        self.adjust_interval = number("adjust_interval", adjust_interval, integer=True)
        self.adjust_factor = number("adjust_factor", adjust_factor, maximum=1, open_max=True)
        self._init_common(optimizer, cell, fmax, relax_steps, energy_tol, distance_tol)

    def init_state(self, run):
        return {"step": np.full(run.n, self.step), "window_trials": np.zeros(run.n, dtype=np.int64),
                "window_accepted": np.zeros(run.n, dtype=np.int64)}

    def propose(self, run, active, rngs):
        trials = []
        for w in active.tolist():
            cur = run.current[w].atoms
            base = np.array(cur.positions) if self.from_minimum else np.array(run.current_x[w])
            x = base + rngs[w].uniform(-1.0, 1.0, size=base.shape) * run.state["step"][w]
            if self.container is not None:
                c = x.mean(0)
                r = np.linalg.norm(x - c, axis=1)
                out = r > self.container
                x[out] = c + (x[out] - c) * (self.container / r[out])[:, None]
            at = cur.copy()
            at.calc = None
            at.positions = x
            run.trial_x[w] = x
            trials.append(at)
        results = run.relax(trials)
        if self.container is not None:
            for k, r in enumerate(results):
                p = r.atoms.positions
                if not r.failed and np.linalg.norm(p - p.mean(0), axis=1).max() > self.container:
                    results[k] = dataclasses.replace(r, failed=True)  # dissociated: rejected
        return results

    def decide(self, run, w, energy, outcome, rng):
        st = run.state
        if outcome == FAILED:
            acc = False
        else:
            de = energy - run.current[w].energy
            kt = units.kB * self.temperature
            acc = bool(de <= 0 or outcome == CURRENT or (kt > 0 and rng.random() < np.exp(-de / kt)))
        if self.target_acceptance is not None:
            st["window_trials"][w] += 1
            st["window_accepted"][w] += acc
            if st["window_trials"][w] >= self.adjust_interval:
                ratio = st["window_accepted"][w] / st["window_trials"][w]
                st["step"][w] *= 1 / self.adjust_factor if ratio > self.target_acceptance else self.adjust_factor
                st["window_trials"][w] = st["window_accepted"][w] = 0
        return acc

    def log_fields(self, run, w):
        return {"step_size": float(run.state["step"][w]), "temperature": self.temperature}
