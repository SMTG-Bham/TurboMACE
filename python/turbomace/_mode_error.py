"""Bounds on the change of an ordered spectrum between two displacement calculations."""

from dataclasses import dataclass

import numpy as np

from . import units
from ._validation import number


def _signed_square(energies):
    e = np.asarray(energies)
    if np.iscomplexobj(e):
        if np.any((e.real != 0) & (e.imag != 0)) or np.any(e.imag < 0):
            raise ValueError("expected real or positive imaginary mode energies")
        e = e.real - e.imag
    e = np.asarray(e, dtype=float)
    with np.errstate(over="ignore"):
        squared = e * np.abs(e)
    if not np.isfinite(squared).all():
        raise ValueError("expected finite squared mode energies")
    return squared


@dataclass(frozen=True)
class ModeErrorBound:
    """Uniform bound on absolute differences of ordered, signed squared energies in eV².

    Compare the same wave vector or the same molecular subspace on both sides.
    The bound concerns the assembled matrices in exact arithmetic. It excludes
    roundoff, model error and errors common to both calculations.
    """

    squared_energy: float

    def __post_init__(self):
        object.__setattr__(self, "squared_energy", number("squared_energy", self.squared_energy,
                                                          positive=False, minimum=0))

    def intervals(self, energies):
        """Lower and upper signed energies (eV) on the other side of the comparison.

        Pass either result's signed energies or ASE's complex vibration energies.
        Negative endpoints indicate imaginary modes. A zero endpoint leaves the
        sign undecided.
        """
        x = _signed_square(energies)

        def root(y):
            if not np.isfinite(y).all():
                raise ValueError("mode interval overflow")
            return np.sign(y) * np.sqrt(np.abs(y))

        with np.errstate(over="ignore"):
            return root(x - self.squared_energy), root(x + self.squared_energy)

    def uncertain(self, energies):
        """Mask of modes whose intervals include zero, including exact zero modes."""
        return np.abs(_signed_square(energies)) <= self.squared_energy

    def instability_counts(self, energies, threshold=0.):
        """Bound the number of modes below ``-threshold`` eV in the other spectrum.

        Accept signed energies or ASE's complex vibration energies. Count along the
        last axis, separately for each wave vector. Return the number guaranteed
        below the cut and the number that could be below it. A mode exactly at
        the cut is excluded. Both sets of force constants are still needed to
        construct the bound, but only one set of energies is needed here.
        """
        t = number("threshold", threshold, positive=False, minimum=0)
        cut = -t * t
        x = _signed_square(energies)
        if x.ndim == 0:
            raise ValueError("expected a mode axis")
        with np.errstate(over="ignore"):
            lo, hi = x - self.squared_energy, x + self.squared_energy
        if not (np.isfinite(cut) and np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("mode interval or threshold overflow")
        return np.count_nonzero(hi < cut, axis=-1), np.count_nonzero(lo < cut, axis=-1)


def _same_atoms(a, b):
    masses = a.get_masses()
    if (not np.array_equal(a.numbers, b.numbers) or not np.array_equal(a.positions, b.positions)
            or not np.array_equal(a.pbc, b.pbc) or not np.array_equal(a.cell.array, b.cell.array)
            or not np.array_equal(masses, b.get_masses())):
        raise ValueError("mode comparison needs identical atoms, order, positions, cell, PBC and masses")
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("mode comparison needs finite positive masses")
    return masses


def _row_limit(envelope, iterations):
    """Bound the form by max_i (B w)_i / w_i for a positive vector w."""
    rows = envelope.sum(axis=1)
    limit = rows.max()
    if not iterations or not 0 < limit < np.inf:
        return limit
    weights = np.ones_like(rows)
    for _ in range(iterations):
        # A half step avoids oscillating between the two sides of a
        # bipartite graph and keeps isolated coordinates strictly positive.
        updated = .5 * (weights + rows / limit)
        if updated.min() <= 0 or np.array_equal(updated, weights):
            break
        weights = updated
        rows = np.einsum("ij,j->i", envelope, weights)
        candidate = np.max(rows / weights)
        # A tie can improve later as the new weights reach other rows.
        # Never enlarge the bound due to roundoff.
        if not 0 < candidate <= limit:
            break
        limit = candidate
    return limit


def _bound(a, b, masses, *, iterations=8):
    """Sum absolute differences before the Fourier phases, then enclose either Hermitian triangle."""
    iterations = number("iterations", iterations, positive=False, integer=True, minimum=0)
    n = len(masses)
    if (not n or a.ndim != 3 or not len(a) or a.shape[1:] != (n, n) or a.shape != b.shape
            or not np.isrealobj(a) or not np.isrealobj(b)):
        raise ValueError("expected matching real force-constant matrices")
    envelope = np.zeros((n, n))
    inv = masses**-.5
    with np.errstate(over="ignore", invalid="ignore"):
        for left, right in zip(a, b):
            envelope += np.abs(np.subtract(left, right, dtype=float))
        # Off-grid, unpaired lattice images can make the Fourier sum
        # non-Hermitian. Either triangle can define the Hermitian matrix.
        envelope = np.maximum(envelope, envelope.T)
        envelope *= inv[:, None]
        envelope *= inv[None, :]
        limit = _row_limit(envelope, iterations) * units.hbar**2
    if not np.isfinite(limit):
        raise ValueError("expected finite mass-weighted force-constant differences")
    return ModeErrorBound(float(limit))


def phonon_bound(result, reference, *, iterations):
    left, right = result._require_analysis(), reference._require_analysis()
    masses = _same_atoms(result.atoms, reference.atoms)

    def averaged(analysis):
        return (getattr(analysis, "use_mean_minimum_images", False)
                or getattr(analysis, "_use_mean_minimum_images", False))

    def lattice(analysis):
        _same_atoms(result.atoms, analysis.atoms)
        if not np.array_equal(analysis.indices, np.arange(len(masses))):
            raise ValueError("mode comparison needs the full cell in atom order")
        return (analysis.get_lattice_vectors() if hasattr(analysis, "get_lattice_vectors")
                else analysis.compute_lattice_vectors().T)

    # A mean of unit phases has modulus at most one. For the difference
    # of the blocks to factor out, both sides must use the same phases.
    if averaged(left) != averaged(right):
        raise ValueError("mode comparison needs the same image convention")
    if not np.array_equal(lattice(left), lattice(right)):
        raise ValueError("mode comparison needs matching lattice images")
    return _bound(result._force_constant_blocks(), reference._force_constant_blocks(),
                  np.repeat(masses, 3), iterations=iterations)


def vibration_bound(result, reference, *, iterations):
    from ._constrained_vibrations import ConstrainedVibrationsData

    left, right = result._require_data(), reference._require_data()
    masses = _same_atoms(result.atoms, reference.atoms)

    def coordinates(data):
        if isinstance(data, ConstrainedVibrationsData):
            _same_atoms(result.atoms, data._atoms)
            return np.array([a for a, _ in data.dofs]), np.array([v for _, v in data.dofs])
        _same_atoms(result.atoms, data.get_atoms())
        indices = data.get_indices()
        return np.repeat(indices, 3), np.tile(np.eye(3), (len(indices), 1))

    i, u = coordinates(left)
    j, v = coordinates(right)
    if not np.array_equal(i, j) or not np.array_equal(u, v):
        raise ValueError("mode comparison needs identical ordered displacement directions")
    return _bound(left.get_hessian_2d()[None], right.get_hessian_2d()[None], masses[i], iterations=iterations)
