"""3D domain grid over a periodic cell.

Ranks form a ``Px x Py x Pz`` grid in fractional coordinates (rank = (ix * Py + iy) * Pz + iz); rank ``(i, j, k)``
owns ``[cuts[0][i], cuts[0][i+1]) x [cuts[1][j], ...) x [cuts[2][k], ...)``. The cut planes are even (``i/Px``) by
default; :meth:`Grid.balance` moves them so every slab of ranks along an axis has the same work. The grid
can also stagger the second split axis by slab, keeping the same neighbour stencil. Direction ``d`` (26 of them, every offset in {-1, 0, 1}^3
but zero) points at the neighbouring domain ``coords + d`` (wrapped); ``image[d]`` is how many periods that
wraps per axis. A rank sends direction ``d`` the owned atoms within one cutoff of that neighbour's domain,
shifted into its frame by ``-image[d] @ cell``, and receives direction ``d`` from ``coords - d``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["Grid", "choose_grid", "balanced_cuts", "DIRECTIONS"]

DIRECTIONS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], dtype=np.int64)


def _bounds(dims, rank: int, cuts=None):
    """Fractional corners of a rank's domain; ``cuts=None`` means evenly spaced planes."""
    Px, Py, Pz = dims
    c = np.array([rank // (Py * Pz), (rank // Pz) % Py, rank % Pz], dtype=np.int64)
    if cuts is None:
        d = np.array(dims, dtype=np.float64)
        return c / d, (c + 1) / d
    first = next((a for a, n in enumerate(dims) if n > 1 and np.ndim(cuts[a]) == 1), 0)
    planes = [x[c[first]] if np.ndim(x) == 2 else x for x in cuts]
    return (np.array([x[i] for x, i in zip(planes, c)], dtype=np.float64),
            np.array([x[i + 1] for x, i in zip(planes, c)], dtype=np.float64))


def _clearance(cuts):
    # Any two rows, including periodic neighbours, must have at least a
    # halo between plane i and plane i+1. Then a two-index hop is impossible.
    rows = np.atleast_2d(cuts)
    return np.min(rows[:, 1:].min(axis=0) - rows[:, :-1].max(axis=0))


def choose_grid(P: int, lengths, halo: float = 0.0) -> tuple:
    """``(Px, Py, Pz)`` with ``Px*Py*Pz = P`` whose domains hold the fewest ghost atoms per owned atom.

    ``lengths`` are the cell's plane spacings and ``halo`` the halo width (cutoff plus skin), both in Angstrom. A
    domain's ghosts fill a shell ``halo`` thick on the axes that are split; an axis with one domain stays periodic on
    the rank and has no ghosts or exchanges, so its faces cost nothing. The cost is the ghost volume over the domain
    volume, ``prod(d + 2 halo [split]) / prod(d) - 1``, so the
    shell's edges and corners count; with ``halo=0`` it is the first-order term, the area of the exchanged faces
    over the volume. Grids whose split axes are thinner than ``halo`` are skipped while another fits (``Grid``
    raises for one that does not). Ties go to the first in order of increasing Px, then Py."""
    lengths = np.asarray(lengths, dtype=np.float64)
    h = float(halo)
    best, best_key = None, (True, math.inf)
    for px in range(1, P + 1):
        if P % px:
            continue
        for py in range(1, P // px + 1):
            if (P // px) % py:
                continue
            pz = P // (px * py)
            n = np.array([px, py, pz])
            d = lengths / n
            split = n > 1
            if h > 0:
                cost = float(np.prod(np.where(split, d + 2 * h, d) / d)) - 1.0
            else:
                cost = float(np.sum(np.where(split, 2.0 / d, 0.0)))
            key = (bool(np.any(split & (d < h))), cost)  # grids that fit the halo first
            if key[0] < best_key[0] or (key[0] == best_key[0] and cost < best_key[1] * (1 - 1e-12) - 1e-15):
                best, best_key = (px, py, pz), key
    return best


def balanced_cuts(hist, n: int, halo: float, margin: float = 1e-9):
    """Cut planes ``[0, c1, ..., 1]`` that split a work histogram ``hist`` (equal bins over ``[0, 1)``) into ``n``
    slabs of equal work (work spread evenly inside a bin), each at least ``halo`` thick (fractional units)."""
    width = 1.0 / n
    if float(halo) > width:
        raise ValueError(f"{n} slabs at least {halo} thick do not fit in the cell")
    h = float(halo) + margin
    if h >= width:
        # The halo fits, but there is no room to move a cut with the requested safety margin.
        return np.arange(n + 1, dtype=np.float64) / n
    hist = np.asarray(hist, dtype=np.float64)
    B = len(hist)
    cdf = np.concatenate([[0.0], np.cumsum(hist)])
    total = cdf[-1]
    edges = np.linspace(0.0, 1.0, B + 1)
    if total <= 0:
        cuts = np.arange(n + 1) / n
    else:  # inverse of the piecewise-linear cumulative work
        cuts = np.interp(total * np.arange(n + 1) / n, cdf, edges)
        # flat stretches of the cdf: np.interp takes the first x; keep the ends exact
        cuts[0], cuts[-1] = 0.0, 1.0
    for k in range(1, n):  # at least one halo per slab: push up, then pull down
        cuts[k] = max(cuts[k], cuts[k - 1] + h)
    for k in range(n - 1, 0, -1):
        cuts[k] = min(cuts[k], cuts[k + 1] - h)
    return cuts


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
        ``(Px, Py, Pz)``; default :func:`choose_grid` on the plane spacings and ``cutoff`` (fewest ghosts per atom).
    cuts : sequence of three arrays, optional
        For staggered partitions one split axis has a row of cuts per slab of the other axis.
        Fractional cut planes per axis (``dims[a] + 1`` increasing values from 0 to 1); default even.
    """

    def __init__(self, cell, P: int, cutoff: float, dims=None, cuts=None):
        self.cell = np.asarray(cell, dtype=np.float64)
        self.cinv = np.linalg.inv(self.cell)
        self.spacing = 1.0 / np.linalg.norm(self.cinv, axis=0)  # lattice-plane spacing per direction
        self.P = int(P)
        self.dims = tuple(int(x) for x in (dims if dims is not None else choose_grid(P, self.spacing, cutoff)))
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
        self._split = tuple(a for a, n in enumerate(self.dims) if n > 1)
        self.set_cuts(cuts)

    def set_cell(self, cell):
        """A deformed cell (NpT, variable-cell relaxation): the domains keep their fractional bounds; the halo in
        fractional units follows the new plane spacings. Raises if a domain becomes thinner than the halo, or if the
        cell is not finite, singular (``|det| <= 1e-12``) or so thin that the cutoff spans more than 2^20 lattice
        planes, which the neighbour search would reject (a collapsed NpT cell)."""
        cell = np.asarray(cell, dtype=np.float64)
        with np.errstate(all="ignore"):
            det = np.linalg.det(cell)
            if not (np.isfinite(cell).all() and abs(det) > 1e-12):
                raise ValueError(f"the cell is not finite or singular (determinant {det:.3g})")
            cinv = np.linalg.inv(cell)
            spacing = 1.0 / np.linalg.norm(cinv, axis=0)
            halo = self.cutoff / spacing
        if not np.all(halo <= 2**20):
            raise ValueError(f"the cell collapsed: the cutoff spans {halo.max():.3g} lattice planes (at most 2^20)")
        thick = np.array([_clearance(c) for c in self.cuts])
        if np.any((thick < halo * (1 - 1e-12)) & ~self.periodic_local):
            raise ValueError("the cell shrank until a domain is thinner than the halo (cutoff plus skin): "
                             "use fewer ranks along that direction")
        self.cell, self.cinv, self.spacing, self.halo = cell, cinv, spacing, halo

    def set_cuts(self, cuts=None):
        """Use these cut planes (``None``: even). Each slab must be at least one halo thick."""
        if cuts is None:
            self.cuts = [np.arange(n + 1, dtype=np.float64) / n for n in self.dims]
            self.staggered = False
            self.uniform = True
            return
        cuts = [np.asarray(c, dtype=np.float64).copy() for c in cuts]
        if len(cuts) != 3:
            raise ValueError("cuts must contain one array for each of the three axes")
        if sum(c.ndim == 2 for c in cuts) > 1:
            raise ValueError("only one split axis can have rows of cut planes")
        for a, (c, n) in enumerate(zip(cuts, self.dims)):
            axes = self._split
            if len(axes) == 2 and a == axes[0]:
                axes = axes[::-1]
            row_cuts = (len(axes) > 1 and a == axes[1]
                        and c.shape == (self.dims[axes[0]], n + 1))
            if ((not row_cuts and c.shape != (n + 1,)) or not np.isfinite(c).all()
                    or np.any(c[..., 0] != 0.0) or np.any(c[..., -1] != 1.0)
                    or np.any(np.diff(c) <= 0)):
                raise ValueError(f"cuts along axis {a} must be {n + 1} finite increasing values from 0 to 1")
            if n > 1 and _clearance(c) < self.halo[a] * (1 - 1e-12):
                raise ValueError(f"a domain along axis {a} is thinner than the halo ({self.cutoff} A)")
        self.cuts = cuts
        self.staggered = any(c.ndim == 2 for c in cuts)
        self.uniform = all(np.array_equal(c, np.arange(n + 1) / n) for c, n in zip(cuts, self.dims))

    def balance(self, frac, weights, comm=None, bins: int = 4096, *, staggered: bool | str = False):
        """Cut planes that give every slab of ranks along each axis the same total ``weights``.

        ``frac`` (wrapped fractional coordinates, ``(N, 3)`` torch tensor) and ``weights`` (``(N,)``) are this
        rank's atoms; with ``comm`` the per-axis work histograms are summed over the ranks, so every rank gets
        the same cuts. With staggered=True, split the second axis independently within each first-axis
        slab, limiting the offset so no halo reaches a non-neighbour. On a two-axis four-rank grid
        ``"auto"`` compares both orientations against shared cuts. Apply the result with :meth:`set_cuts`."""
        import torch

        cuts = []
        for a, n in enumerate(self.dims):
            if n == 1:
                cuts.append(np.array([0.0, 1.0]))
                continue
            idx = torch.clamp((frac[:, a] * bins).floor().to(torch.int64), 0, bins - 1)
            h = torch.zeros(bins, dtype=torch.float64, device=frac.device)
            h.index_add_(0, idx, weights.to(torch.float64))
            if comm is not None:
                comm.allreduce(h)
            cuts.append(balanced_cuts(h.cpu().numpy(), n, self.halo[a]))
        if staggered == "auto":
            if len(self._split) == 2 and self.P == 4:
                candidates = [cuts]
                for a, b in (self._split, self._split[::-1]):
                    alternative = self._conditional(cuts.copy(), frac, weights, comm, bins, a, b)
                    if alternative[b].ndim == 2:
                        candidates.append(alternative)
                if len(candidates) > 1:
                    return self._select(candidates, frac, weights, comm)
        elif staggered is True and len(self._split) >= 2:
            return self._conditional(cuts, frac, weights, comm, bins, *self._split[:2])
        elif staggered is not False and staggered is not True:
            raise ValueError("staggered must be True, False or 'auto'")
        return cuts

    def _conditional(self, cuts, frac, weights, comm, bins, a, b):
        import torch

        rows, n = self.dims[a], self.dims[b]
        slab = torch.searchsorted(torch.as_tensor(cuts[a][1:-1], dtype=frac.dtype, device=frac.device),
                                  frac[:, a].contiguous(), right=True)
        col = (frac[:, b] * bins).floor().long().clamp_(0, bins - 1)
        h = torch.zeros(rows * bins, dtype=torch.float64, device=frac.device)
        h.index_add_(0, slab * bins + col, weights.to(torch.float64))
        if comm is not None:
            comm.allreduce(h)
        # Reserve a halo around the midpoint of each global slab.
        # This gives all rows the same admissible band for each cut.
        common = cuts[b]
        gap = np.maximum(0., np.diff(common) - self.halo[b] - 1.e-9) * 0.5
        # Outer boundaries at 0 and 1 are fixed, so the adjacent cuts
        # can use all available clearance on the corresponding side.
        gap[[0, -1]] *= 2
        local = np.stack([balanced_cuts(row, n, self.halo[b]) if row.any() else common
                          for row in h.view(rows, bins).cpu().numpy()])
        local[:, 1:-1] = np.clip(local[:, 1:-1], common[1:-1] - gap[:-1], common[1:-1] + gap[1:])
        if not np.all(local == local[0]):
            cuts[b] = local
        else:
            cuts[b] = local[0]
        return cuts

    def _select(self, candidates, frac, weights, comm):
        """Estimate rank work, incoming ghost rows and migration before moving any atoms."""
        import torch

        # For this small grid each column represents one target box. Count
        # periodic replicas separately, including both faces of a two-way split.
        boxes = np.array([_bounds(self.dims, r, cuts) for cuts in candidates for r in range(self.P)])
        lo, hi = torch.as_tensor(boxes, dtype=frac.dtype, device=frac.device).unbind(1)
        halo = torch.as_tensor(self.halo, dtype=frac.dtype, device=frac.device)
        totals = torch.zeros((4, len(boxes)), dtype=torch.float64, device=frac.device)
        incoming = torch.arange(len(boxes), device=frac.device) % self.P != (comm.rank if comm else 0)
        for start in range(0, len(frac), 65536):
            x = frac[start:start + 65536, None, :]
            own = ((x >= lo) & (x < hi)).all(-1)
            copies = 1
            for a in self._split:
                z = x[..., a]
                lower, upper = lo[:, a] - halo[a], hi[:, a] + halo[a]
                copies = copies * (((z >= lower) & (z <= upper)).int()
                                   + (z + 1 <= upper) + (z - 1 >= lower))
            n = own.sum(0)
            totals[0] += (own * weights[start:start + 65536, None]).sum(0, dtype=torch.float64)
            totals[1] += n
            totals[2] += copies.sum(0) - n
            if comm is not None:
                totals[3] += incoming * n
        if comm is not None:
            comm.allreduce(totals)
        work, counts, ghosts, moved = totals.cpu().numpy().reshape(4, len(candidates), self.P)
        if work[0].sum() <= 0 or counts[0].sum() <= 0:
            return candidates[0]
        # Conservative heuristic, in units of average rank work. Charge
        # half a local row per received ghost and amortise migration over
        # 16 calls. Reject marginal gains and candidates creating empty ranks.
        mean = counts[0].mean()
        peak = work.max(1) / work[0].mean()
        cost = peak + (.5 * ghosts.max(1) + moved.max(1) / 16) / mean
        cost[1:][(counts[1:].min(1) == 0) | (peak[1:] >= .9 * peak[0])] = np.inf
        best = int(np.argmin(cost))
        return candidates[best if cost[best] < .90 * cost[0] else 0]

    def coords(self, rank: int) -> np.ndarray:
        Px, Py, Pz = self.dims
        return np.array([rank // (Py * Pz), (rank // Pz) % Py, rank % Pz], dtype=np.int64)

    def rank_of(self, c) -> int:
        Px, Py, Pz = self.dims
        c = np.mod(np.asarray(c, dtype=np.int64), self.dims)
        return int((c[0] * Py + c[1]) * Pz + c[2])

    def bounds(self, rank: int):
        """``(lo, hi)`` fractional corners of the rank's domain."""
        return _bounds(self.dims, rank, None if self.uniform else self.cuts)

    def owner(self, frac: np.ndarray) -> np.ndarray:
        """Owning rank of wrapped fractional coordinates ``(N, 3)`` (numpy or torch)."""
        import torch

        if self.staggered:
            return self._staggered_owner(frac)
        if torch.is_tensor(frac):
            if self.uniform:
                dims = torch.as_tensor(self.dims, device=frac.device)
                c = torch.clamp((frac * dims).floor().to(torch.int64), min=0)
                c = torch.minimum(c, dims - 1)
            else:  # slab index: inner planes at or below the coordinate
                c = torch.stack([torch.searchsorted(torch.as_tensor(self.cuts[a][1:-1], dtype=frac.dtype,
                                                                    device=frac.device),
                                                    frac[:, a].contiguous(), right=True) for a in range(3)], dim=1)
            return (c[:, 0] * self.dims[1] + c[:, 1]) * self.dims[2] + c[:, 2]
        if self.uniform:
            c = np.clip(np.floor(frac * self.dims).astype(np.int64), 0, np.array(self.dims) - 1)
        else:
            c = np.stack([np.searchsorted(self.cuts[a][1:-1], frac[:, a], side="right") for a in range(3)], axis=1)
        return (c[:, 0] * self.dims[1] + c[:, 1]) * self.dims[2] + c[:, 2]

    def _staggered_owner(self, frac):
        import torch

        first = next(a for a in self._split if self.cuts[a].ndim == 1)
        indices = [None] * 3
        for a in sorted(range(3), key=lambda i: self.cuts[i].ndim):
            c = self.cuts[a]
            if torch.is_tensor(frac):
                planes = torch.as_tensor(c[..., 1:-1], dtype=frac.dtype, device=frac.device)
                lower = planes.amin(dim=0) if c.ndim == 2 else planes
                idx = torch.searchsorted(lower, frac[:, a].contiguous(), right=True)
            else:
                planes = c[..., 1:-1]
                lower = planes.min(axis=0) if c.ndim == 2 else planes
                idx = np.searchsorted(lower, frac[:, a], side="right")
            if c.ndim == 2:
                # Non-overlapping cut bands let us correct at most one index,
                # without allocating an atoms-by-cuts array. At idx=0 the
                # last plane is read but cannot change the result.
                left = frac[:, a] < planes[indices[first], idx - 1]
                correct = (idx > 0) & left
                idx = idx - (correct.long() if torch.is_tensor(frac) else correct)
            indices[a] = idx
        return (indices[0] * self.dims[1] + indices[1]) * self.dims[2] + indices[2]

    def neighbours(self, rank: int):
        """Per direction: the rank sent to, the rank received from and the image shift of the sent atoms."""
        c = self.coords(rank)
        send, recv, image = [], [], []
        for d in self.directions:
            to = c + d
            send.append(self.rank_of(to))
            recv.append(self.rank_of(c - d))
            image.append(np.floor_divide(to, self.dims))  # periods the target wraps per axis
        return send, recv, np.array(image, dtype=np.int64).reshape(-1, 3)  # (0, 3) for a single domain

    def send_mask(self, rank: int, frac):
        """Per direction, which owned atoms (wrapped fractional ``(N, 3)`` torch tensor) lie within the halo of
        the neighbouring domain."""
        import torch

        if self.staggered:
            # A neighbour's side walls can differ even when that direction
            # has zero offset. Test each target box in its unwrapped image.
            send, _, images = self.neighbours(rank)
            boxes = np.array([self.bounds(peer) for peer in send]) + images[:, None, :]
            low = torch.as_tensor(boxes[:, 0] - self.halo, device=frac.device, dtype=frac.dtype)
            high = torch.as_tensor(boxes[:, 1] + self.halo, device=frac.device, dtype=frac.dtype)
            return [((frac >= lo) & (frac <= hi)).all(dim=1) for lo, hi in zip(low.unbind(), high.unbind())]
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
