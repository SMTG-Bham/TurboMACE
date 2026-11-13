"""Collective variables of the centroid for constrained sampling and RPMD dividing surfaces (#66).

A collective variable ``xi(q_c)`` is a function of the centroid positions of one walker; the same atom indices apply
in every walker (like :class:`~turbomace.pimd.bias.DistanceRestraint`). :func:`~turbomace.pimd.pimd` holds one at a
fixed value with ``constrain_centroid=(cv, at)`` (RATTLE on the centroid), and
:func:`~turbomace.pimd.rpmd_rate` takes one as its reaction coordinate with ``cv=``.

The constrained ensemble (``xi`` fixed and ``d xi / dt = 0``) weights a configuration by ``Z^(1/2)`` relative to
the ensemble on the surface ``delta(xi(q_c) - s)`` (the blue-moon factor; Carter, Ciccotti, Hynes and Kapral,
Chem. Phys. Lett. 156, 472 (1989)), with ``Z = sum_i |grad_i xi|^2 / m_i``. Averages on the surface are therefore
``<Z^(-1/2) A>_c / <Z^(-1/2)>_c``. The mean force is ``dF/ds = <grad V . b - kB T div b>`` on the surface for any
``b`` with ``b . grad xi = 1`` (den Otter, J. Chem. Phys. 112, 7283 (2000)); here ``b = grad xi / |grad xi|^2``,
with ``grad V`` the bead-averaged gradient (minus ``PIMDResult.centroid_forces``).
"""

from __future__ import annotations

import numbers

import numpy as np

__all__ = ["CartesianCV", "DistanceCV"]


def _index(v, name):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral) or int(v) < 0:
        raise ValueError(f"{name} must be a non-negative integer atom index, got {v!r}")
    return int(v)


class CentroidCV:
    """Base class: ``value``, ``gradient`` and ``divergence`` of ``xi`` at centroid positions ``x [..., n, 3]``."""

    def check(self, n_atoms: int):
        if self.atoms().max() >= n_atoms:
            raise ValueError(f"{self!r} needs atom {self.atoms().max()}, but the structure has {n_atoms} atoms")

    def atoms(self) -> np.ndarray:
        raise NotImplementedError

    def value(self, x):
        raise NotImplementedError

    def gradient(self, x):
        raise NotImplementedError

    def divergence(self, x):
        """``div (grad xi / |grad xi|^2)`` [...] (1/A^2 for a distance)."""
        raise NotImplementedError

    def metric(self, x, masses):
        """``Z = sum_i |grad_i xi|^2 / m_i`` [...] (1/amu for a distance)."""
        g = self.gradient(x)
        return np.einsum("...ia,...ia,i->...", g, g, 1.0 / np.asarray(masses, dtype=np.float64))

    def place(self, x, masses, value, iterations: int = 100):
        """Positions ``x [n, 3]`` moved along ``M^-1 grad xi`` onto ``xi = value`` (Newton steps, the direction
        updated at each, at most 0.2 A of the lightest atom per step)."""
        x = np.array(x, dtype=np.float64)
        inv_m = 1.0 / np.asarray(masses, dtype=np.float64)[:, None]
        for _ in range(int(iterations)):
            r = float(self.value(x)) - float(value)
            if abs(r) < 1e-12:
                return x
            g = self.gradient(x)
            mg = g * inv_m
            den = float(np.sum(g * mg))
            if den == 0.0:
                break
            step = (r / den) * mg
            longest = float(np.sqrt((step * step).sum(-1)).max())
            x -= step * min(1.0, 0.2 / longest)
        if abs(float(self.value(x)) - float(value)) > 1e-9:
            raise ValueError(f"cannot place the structure at {self!r} = {value}")
        return x

    # torch, batched over walkers: qc [A, 3] centroids of all walkers, base [W] each walker's first atom
    def torch_terms(self, qc, base):
        """``xi [W]`` and ``grad xi [A, 3]`` (zero away from the variable's atoms). The first call on a device
        copies the variable's indices there, so make it before any CUDA-graph capture."""
        raise NotImplementedError


class CartesianCV(CentroidCV):
    """``xi = q_c[atom, axis]``: one Cartesian component of one atom's centroid (A)."""

    def __init__(self, atom: int, axis: int):
        self.atom = _index(atom, "atom")
        if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, numbers.Integral) or int(axis) not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
        self.axis = int(axis)

    def __repr__(self):
        return f"CartesianCV(atom={self.atom}, axis={self.axis})"

    def to_dict(self):
        return {"type": "CartesianCV", "atom": self.atom, "axis": self.axis}

    def atoms(self):
        return np.array([self.atom])

    def value(self, x):
        return np.asarray(x, dtype=np.float64)[..., self.atom, self.axis]

    def gradient(self, x):
        g = np.zeros(np.shape(x), dtype=np.float64)
        g[..., self.atom, self.axis] = 1.0
        return g

    def divergence(self, x):
        return np.zeros(np.shape(x)[:-2], dtype=np.float64)

    def torch_terms(self, qc, base):
        idx = base + self.atom
        g = qc.new_zeros(qc.shape)
        g[:, self.axis].index_fill_(0, idx, 1.0)  # (a scalar kernel argument: no host copy inside a CUDA graph)
        return qc[idx, self.axis], g


class DistanceCV(CentroidCV):
    """``xi = sum_k c_k |q_c[j_k] - q_c[i_k]|``: a linear combination of centroid distances (A).

    ``DistanceCV([(0, 1)])`` is one distance; ``DistanceCV([(0, 1), (1, 2)], [1, -1])`` the bond-distance difference
    ``r_01 - r_12`` of a transfer of atom 1 from atom 0 to atom 2. Distances are between the continuous centroids
    (no minimum image).
    """

    def __init__(self, pairs, coefficients=None):
        pairs = [tuple(p) for p in pairs]
        if not pairs or any(len(p) != 2 for p in pairs):
            raise ValueError(f"pairs must be a non-empty sequence of (i, j) atom pairs, got {pairs!r}")
        self.pairs = np.array([(_index(i, "i"), _index(j, "j")) for i, j in pairs], dtype=np.int64)
        if (self.pairs[:, 0] == self.pairs[:, 1]).any():
            raise ValueError("each pair needs two different atoms")
        c = np.ones(len(pairs)) if coefficients is None else np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if c.shape != (len(pairs),) or not np.isfinite(c).all() or not c.any():
            raise ValueError(f"coefficients must be finite, one per pair and not all zero, got {coefficients!r}")
        self.coefficients = c

    def __repr__(self):
        return f"DistanceCV({self.pairs.tolist()}, {self.coefficients.tolist()})"

    def to_dict(self):
        return {"type": "DistanceCV", "pairs": self.pairs.tolist(), "coefficients": self.coefficients.tolist()}

    def atoms(self):
        return np.unique(self.pairs)

    def _geometry(self, x):
        x = np.asarray(x, dtype=np.float64)
        d = x[..., self.pairs[:, 1], :] - x[..., self.pairs[:, 0], :]  # [..., K, 3]
        r = np.linalg.norm(d, axis=-1)
        return d, r

    def value(self, x):
        _, r = self._geometry(x)
        return r @ self.coefficients

    def gradient(self, x):
        d, r = self._geometry(x)
        cu = self.coefficients[:, None] * d / r[..., None]
        g = np.zeros(np.shape(x), dtype=np.float64)
        for k, (i, j) in enumerate(self.pairs):
            g[..., j, :] += cu[..., k, :]
            g[..., i, :] -= cu[..., k, :]
        return g

    def divergence(self, x):
        # div (g / |g|^2) = lap xi / |g|^2 - 2 g.H.g / |g|^4; per pair H = c (I - u u^T) / r on (q_j - q_i)
        d, r = self._geometry(x)
        g = self.gradient(x)
        g2 = np.einsum("...ia,...ia->...", g, g)
        lap = (4.0 * self.coefficients / r).sum(-1)
        u = d / r[..., None]
        dg = g[..., self.pairs[:, 1], :] - g[..., self.pairs[:, 0], :]  # [..., K, 3]
        dgu = np.einsum("...ka,...ka->...k", dg, u)
        ghg = (self.coefficients * (np.einsum("...ka,...ka->...k", dg, dg) - dgu ** 2) / r).sum(-1)
        return lap / g2 - 2.0 * ghg / g2 ** 2

    def torch_terms(self, qc, base):
        import torch

        if not hasattr(self, "_t") or self._t[0].device != qc.device:
            self._t = (torch.as_tensor(self.pairs, device=qc.device),
                       torch.as_tensor(self.coefficients, dtype=qc.dtype, device=qc.device))
        pairs, c = self._t
        ia = base[:, None] + pairs[None, :, 0]  # [W, K]
        ja = base[:, None] + pairs[None, :, 1]
        d = qc[ja] - qc[ia]
        r = torch.linalg.vector_norm(d, dim=-1)
        cu = (c[None, :, None] * d / r[..., None]).reshape(-1, 3)
        g = qc.new_zeros(qc.shape)
        g.index_add_(0, ja.reshape(-1), cu)
        g.index_add_(0, ia.reshape(-1), cu, alpha=-1.0)
        return r @ c, g


def cv_from_dict(d: dict) -> CentroidCV:
    kind = d.get("type")
    if kind == "CartesianCV":
        return CartesianCV(d["atom"], d["axis"])
    if kind == "DistanceCV":
        return DistanceCV(d["pairs"], d["coefficients"])
    raise ValueError(f"unknown collective variable {kind!r}")
