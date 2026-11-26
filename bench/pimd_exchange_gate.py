"""Orientationally gated double well and finite-bead equilibrium starts for the exchange benchmark."""

import numpy as np
import torch

from support.pimd_helpers import PairDoubleWell
from turbomace import units
from turbomace.pimd.normal_modes import frequencies, transform


def _terms(r, u, barrier, module):
    # The radial well favoured by the molecular orientation changes across r=1.5 Å.
    # Rotation between channels is activated in the middle and easier in the outer wells.
    x = (r - 1.5) / .5
    y = (r - 1.5) / .38
    gate = .20 * module.exp(-y**4)
    tilt = module.tanh((r - 1.5) / .16)
    energy = barrier * (x*x - 1)**2 + gate * (1-u*u) + .075 * (1 + tilt*u)
    radial = 8 * barrier * x * (x*x-1) - (4/.38)*y**3*gate*(1-u*u) + (.075/.16)*(1-tilt**2)*u
    angular = -2*gate*u + .075*tilt
    return energy, radial, angular


class GatedDoubleWell(PairDoubleWell):
    """A polar dimer with a radial barrier and two slowly exchanging orientations."""

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kwargs):
        self.calls += 1
        pairs = positions.reshape(n_systems, 2, 3)
        d = pairs[:, 1] - pairs[:, 0]
        r = torch.linalg.vector_norm(d, dim=1)
        axis = d / r[:, None]
        u = axis[:, 2]
        energy, radial, angular = _terms(r, u, self.v0, torch)
        grad = (radial - angular*u/r)[:, None] * axis
        grad[:, 2] += angular/r
        out = {"energy": energy, "forces": torch.stack((grad, -grad), dim=1).reshape(-1, 3)}
        if virial:
            out["dE_dstrain"] = d[:, :, None]*grad[:, None, :]
        return out


def _radii(rng, c, sigma, n):
    """Sample r² exp[-(r-c)²/2sigma²], r>0, via a normal/Maxwell proposal for r-c."""
    x = rng.standard_normal(n)
    tail = rng.random(n) < sigma**2 / (c*c + sigma**2)
    x[tail] = rng.choice([-1., 1.], tail.sum()) * np.sqrt(rng.chisquare(3, tail.sum()))
    x *= sigma
    r = c + x
    return r[(r > 0.) & (rng.random(n) < r*r/(2*(c*c + x*x)))]


def equilibrium_paths(centres, groups, beads, kappa, barrier, seed, masses):
    """Independent finite-P samples per window. Fix the free overall centroid translation at the origin.

    The proposal samples the relative centroid under its radial umbrella, uniformly oriented, and the free
    internal modes for both particles. Rejection by exp(-mean(V)/kT) includes the full gated bead potential.
    """
    rng = np.random.default_rng(seed)
    kT = units.kB * 300.
    transform_internal = transform(beads)[:, 1:]
    nu = frequencies(beads)[1:] * beads * kT / units.hbar
    reduced_mass = 1 / np.sum(1 / masses)

    def free_modes(n, mass):
        normal = rng.standard_normal((n, beads-1, 3))
        return transform_internal @ (normal * (np.sqrt(beads*kT/mass)/nu)[:, None])

    windows = []
    for c in centres:
        selected = []
        batches = 0
        while len(selected) < groups:
            batches += 1
            if batches > max(500, 100 * groups):
                raise RuntimeError(f"insufficient equilibrium acceptance at window {c:g}; check umbrella coverage")
            r = _radii(rng, c, np.sqrt(kT/kappa), 2048)
            unit = rng.standard_normal((len(r), 3))
            unit /= np.linalg.norm(unit, axis=1, keepdims=True)
            d = (r[:, None] * unit)[:, None, :] + free_modes(len(r), reduced_mass)
            length = np.linalg.norm(d, axis=2)
            energy, _, _ = _terms(length, d[..., 2]/length, barrier, np)
            selected.extend(d[rng.random(len(r)) < np.exp(-energy.mean(1)/kT)])
        d = np.asarray(selected[:groups])
        com = free_modes(groups, masses.sum())
        windows.append(np.stack((com-d*(masses[1]/masses.sum()), com+d*(masses[0]/masses.sum())), axis=2))
    # The driver orders windows inside independent ladders.
    return np.stack(windows, axis=1).reshape(-1, beads, 2, 3)


def barrier_reference(edges, beads, barrier, masses, seed):
    """Independent shell integral of the probability in the two equal-width bins (finite P)."""
    rng = np.random.default_rng(seed)
    kT = units.kB * 300.
    nu = frequencies(beads)[1:] * beads * kT / units.hbar
    sigma = np.sqrt(beads*kT*np.sum(1/masses))/nu
    grid = (edges[1:]+edges[:-1])/2
    log_probs, errors = [], []
    for centre in (1.5, 2.0):
        lo = int(np.argmin(abs(grid-centre)))
        a, b = edges[lo:lo+2]
        averages = []
        for _ in range(40):
            r = rng.uniform(a**3, b**3, 2048)**(1/3)
            direction = rng.standard_normal((len(r), 3))
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            d = (r[:, None]*direction)[:, None, :] + transform(beads)[:, 1:] @ (
                rng.standard_normal((len(r), beads-1, 3)) * sigma[:, None])
            length = np.linalg.norm(d, axis=2)
            energy, _, _ = _terms(length, d[..., 2]/length, barrier, np)
            averages.append(np.mean(np.exp(-energy.mean(1)/kT)))
        log_probs.append(np.log((b**3 - a**3)*np.mean(averages)))
        errors.append(np.std(averages, ddof=1)/np.sqrt(len(averages))/np.mean(averages))
    return dict(barrier_eV=float(kT*(log_probs[1]-log_probs[0])), se_eV=float(kT*np.linalg.norm(errors)))
