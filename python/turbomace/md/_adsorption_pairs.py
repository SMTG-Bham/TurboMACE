"""Frozen radial pair proposal for rigid grand canonical sampling."""

from dataclasses import dataclass, field

import numpy as np

from .._validation import count, number


class _Pairs:
    """Piecewise linear radial functions, separate for host contacts and other guests."""

    def __init__(self, box, cutoff, knots):
        self.box = box
        self.cutoff = number("cutoff", cutoff)
        self.knots = count("knots", knots)
        host, h = np.unique(box.host.numbers, return_inverse=True)
        guest, g = np.unique(box.guest.numbers, return_inverse=True)
        self.contacts = (g[:, None] * len(host) + h).ravel()
        self.guest = g
        self.offset = len(host) * len(guest)
        self.size = self.knots * (self.offset + len(guest) * (len(guest) + 1) // 2)
        # After rounding the fractional difference into [-1/2, 1/2], bound
        # the remaining image offsets with the reciprocal lattice norms.
        extents = np.floor(.5 + self.cutoff * np.linalg.norm(box.inverse, axis=0)).astype(int)
        self.images = np.indices(2 * extents + 1).reshape(3, -1).T - extents

    def _add(self, out, delta, channel):
        # One row per distinct basis-atom pair, summed over its periodic images.
        f = delta.reshape(-1, 3) @ self.box.inverse
        f -= np.rint(f)
        d = (f[:, None] + self.images) @ self.box.cell
        r2 = np.einsum("ijk,ijk->ij", d, d)
        pair, image = np.nonzero(r2 < self.cutoff**2)
        x = np.sqrt(r2[pair, image]) * (self.knots / self.cutoff)
        left = np.minimum(x.astype(int), self.knots - 1)
        fraction = x - left
        start = channel[pair] * self.knots + left
        # The value at the cutoff is fixed to zero.
        out += np.bincount(start, weights=1 - fraction, minlength=self.size)
        inside = left + 1 < self.knots
        out += np.bincount(start[inside] + 1, weights=fraction[inside], minlength=self.size)

    def __call__(self, xyz):
        features = np.zeros(self.size)
        if len(xyz):
            pos = xyz.reshape(-1, 3)
            if len(self.contacts):
                self._add(features, pos[:, None] - self.box.host.positions, np.tile(self.contacts, len(xyz)))
            if len(xyz) > 1:
                # Distinct molecules only. The model correction includes any
                # interaction with a guest's own periodic images.
                i, j = np.triu_indices(len(pos), k=1)
                other = i // len(self.guest) != j // len(self.guest)
                i, j = i[other], j[other]
                species = np.tile(self.guest, len(xyz))
                a, b = species[i], species[j]
                hi = np.maximum(a, b)
                channel = self.offset + hi * (hi + 1) // 2 + np.minimum(a, b)
                self._add(features, pos[i] - pos[j], channel)
        return features


@dataclass(frozen=True)
class AdsorptionPairFit:
    """Callable interaction energy in eV fitted by :meth:`turbomace.md.GrandCanonicalMonteCarlo.fit`.

    ``samples`` is the number of independent pilot configurations, ``rmse`` the
    unweighted root mean square residual in eV (including overlaps) and
    ``seconds`` the wall time for pilot energies and fitting. The radial pair
    energies are fixed throughout sampling.
    """

    samples: int
    rmse: float
    seconds: float
    _pairs: _Pairs = field(repr=False)
    _weights: np.ndarray = field(repr=False)

    def __call__(self, xyz):
        return float(self._pairs(xyz) @ self._weights)

    def _check(self, box):
        ref = self._pairs.box
        if (not np.array_equal(ref.cell, box.cell) or not np.array_equal(ref.host.numbers, box.host.numbers)
                or not np.array_equal(ref.host.positions, box.host.positions)
                or not np.array_equal(ref.guest.numbers, box.guest.numbers)):
            raise ValueError("the pair fit requires the same host, cell and guest elements")


def _fit_pairs(pairs, xyz, energies, ridge, scale):
    # Highly repulsive random insertions can be thousands of eV above normal
    # loadings. Fit relative errors there and absolute errors near zero.
    design = np.stack([pairs(x) for x in xyz])
    weights = 1 / np.hypot(1., energies / scale)
    x = np.vstack((weights[:, None] * design, np.sqrt(ridge) * np.eye(pairs.size)))
    y = np.concatenate((weights * energies, np.zeros(pairs.size)))
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    coefficients.flags.writeable = False
    return coefficients, float(np.sqrt(np.mean((energies - design @ coefficients)**2)))
