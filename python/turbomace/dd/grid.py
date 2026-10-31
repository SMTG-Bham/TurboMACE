"""3D domain grid over a periodic cell (#39).

Ranks form a ``Px x Py x Pz`` grid in fractional coordinates (rank = (ix * Py + iy) * Pz + iz); rank ``(i, j, k)``
owns ``[i/Px, (i+1)/Px) x [j/Py, ...) x [k/Pz, ...)``. Direction ``d`` (26 of them, every offset in {-1, 0, 1}^3
but zero) points at the neighbouring domain ``coords + d`` (wrapped); ``image[d]`` is how many periods that
wraps per axis. A rank sends direction ``d`` the owned atoms within one cutoff of that neighbour's domain,
shifted into its frame by ``-image[d] @ cell``, and receives direction ``d`` from ``coords - d``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["Grid", "choose_grid", "DIRECTIONS"]

DIRECTIONS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], dtype=np.int64)


def choose_grid(P: int, lengths) -> tuple:
    """``(Px, Py, Pz)`` with ``Px*Py*Pz = P`` that makes the domains closest to cubes (least surface)."""
    lengths = np.asarray(lengths, dtype=np.float64)
    best, best_cost = None, math.inf
    for px in range(1, P + 1):
        if P % px:
            continue
        for py in range(1, P // px + 1):
            if (P // px) % py:
                continue
            pz = P // (px * py)
            d = lengths / np.array([px, py, pz])
            cost = d[0] * d[1] + d[1] * d[2] + d[0] * d[2]  # surface of one domain
            if cost < best_cost - 1e-12:
                best, best_cost = (px, py, pz), cost
    return best


class Grid:
    """The domains of a periodic cell on ``P`` ranks.

    Parameters
    ----------
    cell : (3, 3) array
        Row-vector cell (periodic in all three directions).
    P : int
        Number of ranks.
    cutoff : float
        Halo width (the model cutoff, plus the neighbour-list skin in MD).
    dims : tuple, optional
        ``(Px, Py, Pz)``; default :func:`choose_grid` on the plane spacings.
    """

    def __init__(self, cell, P: int, cutoff: float, dims=None):
        self.cell = np.asarray(cell, dtype=np.float64)
        self.cinv = np.linalg.inv(self.cell)
        self.spacing = 1.0 / np.linalg.norm(self.cinv, axis=0)  # lattice-plane spacing per direction
        self.P = int(P)
        self.dims = tuple(int(x) for x in (dims if dims is not None else choose_grid(P, self.spacing)))
        if int(np.prod(self.dims)) != self.P:
            raise ValueError(f"grid {self.dims} does not have {P} ranks")
        self.cutoff = float(cutoff)
        self.halo = self.cutoff / self.spacing  # cutoff in fractional units per axis
        # an axis with one domain stays periodic in the local neighbour list (no ghost images of own atoms);
        # only directions across split axes exchange atoms
        self.periodic_local = np.array(self.dims) == 1
        self.directions = np.array([d for d in DIRECTIONS if not np.any(d[self.periodic_local] != 0)],
                                   dtype=np.int64).reshape(-1, 3)
        thick = 1.0 / np.array(self.dims)
        if np.any((thick < self.halo) & ~self.periodic_local):
            raise ValueError(f"domains of {np.round(thick * self.spacing, 2)} A are thinner than the {cutoff} A halo: "
                             "use fewer ranks along that direction or a larger cell")

    def coords(self, rank: int) -> np.ndarray:
        Px, Py, Pz = self.dims
        return np.array([rank // (Py * Pz), (rank // Pz) % Py, rank % Pz], dtype=np.int64)

    def rank_of(self, c) -> int:
        Px, Py, Pz = self.dims
        c = np.mod(np.asarray(c, dtype=np.int64), self.dims)
        return int((c[0] * Py + c[1]) * Pz + c[2])

    def bounds(self, rank: int):
        """``(lo, hi)`` fractional corners of the rank's domain."""
        c = self.coords(rank)
        d = np.array(self.dims, dtype=np.float64)
        return c / d, (c + 1) / d

    def owner(self, frac: np.ndarray) -> np.ndarray:
        """Owning rank of wrapped fractional coordinates ``(N, 3)`` (numpy or torch)."""
        import torch

        if torch.is_tensor(frac):
            dims = torch.as_tensor(self.dims, device=frac.device)
            c = torch.clamp((frac * dims).floor().to(torch.int64), min=0)
            c = torch.minimum(c, dims - 1)
            return (c[:, 0] * self.dims[1] + c[:, 1]) * self.dims[2] + c[:, 2]
        c = np.clip(np.floor(frac * self.dims).astype(np.int64), 0, np.array(self.dims) - 1)
        return (c[:, 0] * self.dims[1] + c[:, 1]) * self.dims[2] + c[:, 2]

    def neighbours(self, rank: int):
        """Per direction: the rank sent to, the rank received from and the image shift of the sent atoms."""
        c = self.coords(rank)
        send, recv, image = [], [], []
        for d in self.directions:
            to = c + d
            send.append(self.rank_of(to))
            recv.append(self.rank_of(c - d))
            image.append(np.floor_divide(to, self.dims))  # periods the target wraps per axis
        return send, recv, np.array(image, dtype=np.int64)

    def send_mask(self, rank: int, frac):
        """Per direction, which owned atoms (wrapped fractional ``(N, 3)`` torch tensor) lie within the halo of
        the neighbouring domain."""
        import torch

        lo, hi = self.bounds(rank)
        lo_t = torch.as_tensor(lo + self.halo, dtype=frac.dtype, device=frac.device)
        hi_t = torch.as_tensor(hi - self.halo, dtype=frac.dtype, device=frac.device)
        near_lo = frac < lo_t  # within one halo of the lower face, per axis
        near_hi = frac >= hi_t
        masks = []
        for d in self.directions:
            m = torch.ones(frac.shape[0], dtype=torch.bool, device=frac.device)
            for a in range(3):
                if d[a] < 0:
                    m &= near_lo[:, a]
                elif d[a] > 0:
                    m &= near_hi[:, a]
            masks.append(m)
        return masks
