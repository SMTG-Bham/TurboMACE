"""Biases on the ring-polymer centroid.

A physical bias ``B`` on the Cartesian centroids ``qbar = (1/P) sum_s q_s`` enters the path-integral Hamiltonian
as ``H_P + P B(qbar)``. Sampled at ``exp(-beta H_P / P)`` this weights the centroid by ``exp(-beta B(qbar))``, the
physical bias at the physical temperature, and the force on every bead is ``-d(P B)/dq_s = -dB/dqbar``: **the full
centroid force on every bead, not divided by P**. The physical ``B`` is reported (log field ``bias``) separately
from ``P B`` (``bias_ext``). A free-energy profile along a CV of the centroids is a centroid PMF, which in general
differs from the profile of the same CV evaluated bead by bead.

The driver calls a bias at fixed points of each step (:func:`turbomace.pimd.pimd`):

1. ``setup(state, timestep_fs, restart)`` once, after the walkers are known;
2. ``evaluate(step, state, checkpoint, centroids=None)`` once per step, after the model's forces (including any
   force-only retries) and before the second half kick: the bias energy ``[W]`` and the force on each centroid
   ``[A, 3]`` (device tensors), plus ``dB/dstrain`` ``[W, 3, 3]`` or ``None``; ``checkpoint`` asks
   history-keeping biases to flush;
3. ``commit(step)`` exactly once per step, after the momenta and the thermostat are final: the bias may now change
   its state (deposit a hill); the force already used is never recomputed; then ``stopped()`` lists the walkers
   that asked to stop there (a PLUMED ``COMMITTOR``), which the driver ends at this step as finished and drops;
4. at checkpoints, ``outputs()`` (files whose size must be restored on restart) and ``snapshots()`` (files copied
   into the checkpoint); on restart ``restore(files, sizes, step, state, timestep_fs)`` instead of ``setup``;
5. ``drop(walkers)`` when walkers stop, ``close()`` at the end (also on errors).

:class:`DistanceRestraint` is a harmonic restraint on one centroid distance per walker, evaluated on the device;
:class:`turbomace.pimd.plumed.PlumedBias` drives PLUMED.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CentroidBias", "DistanceRestraint"]


class CentroidBias:
    """Base of centroid biases (see the module docstring for the call sequence).

    Device evaluation and speculative execution are independent capabilities. A chunk-safe bias
    commits on device and exposes mutable state for rollback. It cannot issue stop requests."""

    on_device = False
    chunk_safe = False

    def rollback_tensors(self):
        """Persistent tensors to save at chunk entry and restore before replay."""
        return ()

    def checkpoint_tensors(self):
        """Additional device state saved after commit and loaded after restore."""
        return {}

    def describe(self) -> dict:
        """JSON record for the run configuration (a restart refuses a different one)."""
        return {"type": type(self).__name__}

    def describe_run(self, structures) -> dict:
        """The checkpoint identity of the bias for these walkers."""
        return self.describe()

    def setup(self, state, timestep_fs: float, restart: bool = False, alive=None) -> None:
        """Prepare a run over ``state``'s walkers. ``alive`` (a restart after failures) is a boolean mask over the
        call's original walkers, whose ``True`` entries are ``state``'s walkers in order; per-walker data given to
        the constructor are indexed by the original walkers. The constructor's arguments are not changed,
        so one bias can drive several calls."""

    def evaluate(self, step: int, state, checkpoint: bool = False, centroids=None):
        """``(energy [W], force on each centroid [A, 3], dB/dstrain [W, 3, 3] or None)`` on the device. A host-side
        bias may be handed the centroids already on the host (``centroids``, ``[A, 3]`` float64), which the driver
        copies together with its own checks in one transfer."""
        raise NotImplementedError

    def evaluate_with_model(self, step, state, energy, forces, checkpoint=False, centroids=None):
        """Evaluate after the model, with its physical energies [P,W] and forces [P,A,3] available. An override
        that also takes ``virial`` is given the model's dE/dstrain [P,W,3,3] (None unless the run computes it).

        Ordinary centroid biases need only the positions. A one-bead mixed Hamiltonian can reuse the model
        evaluation here to form an energy and force difference.
        """
        return self.evaluate(step, state, checkpoint, centroids=centroids)

    def commit(self, step: int) -> None:
        pass

    def stopped(self) -> list:
        """Positions of the walkers that asked to stop at the last :meth:`commit` (a PLUMED ``COMMITTOR``): the
        driver ends them at that step as finished, not failed, and drops them (:meth:`drop`)."""
        return []

    def outputs(self) -> dict:
        return {}

    def snapshots(self) -> dict:
        return {}

    def restore(self, files: dict, sizes: dict, step: int, state, timestep_fs: float = None, alive=None):
        """Resume at checkpoint ``step`` (``alive`` as in :meth:`setup`): a stateless bias only sets itself up
        again. A bias that evaluates itself again at the checkpoint returns that energy per walker (NaN where it
        cannot be compared), and the driver raises unless it equals the checkpoint's; ``None`` skips the check."""
        self.setup(state, timestep_fs, restart=True, alive=alive)

    def drop(self, walkers) -> None:
        """Stop the walkers at positions ``walkers`` of the current run."""

    def close(self) -> None:
        pass


def original_walkers(n: int, state, alive, what: str):
    """``(number of original walkers, indices of state's walkers among them)`` for per-walker data of length ``n``
    (1 means shared); ``ValueError`` naming ``what`` if ``n`` matches neither."""
    if alive is None:
        total, idx = state.W, np.arange(state.W)
    else:
        alive = np.asarray(alive, dtype=bool)
        total, idx = len(alive), np.nonzero(alive)[0]
        if len(idx) != state.W:
            raise ValueError(f"alive marks {len(idx)} walkers for a state of {state.W}")
    if n not in (1, total):
        raise ValueError(f"{what} must have one value or one per walker ({total}), got {n}")
    return total, idx


def _skew(cell):
    """Whether any pair of cell vectors is nonorthogonal within floating-point precision."""
    metric = cell @ cell.T
    lengths = np.sqrt(np.diag(metric))
    return bool(np.any(abs(np.triu(metric, 1)) > 8 * np.finfo(float).eps * np.outer(lengths, lengths)))


class DistanceRestraint(CentroidBias):
    """``kappa/2 (|qbar_j - qbar_i| - at)^2`` on the distance between the centroids of atoms ``i`` and ``j``
    (0-based, the same in every walker).

    Parameters
    ----------
    i, j : int
        Atom indices within each walker.
    at : float or sequence of float
        Centre (Angstrom), one or one per walker (umbrella windows without PLUMED).
    kappa : float or sequence of float
        Force constant (eV/Angstrom^2), one or one per walker.
    pbc : bool
        Use the minimum image in periodic walkers (default ``False``: the plain distance of the continuous
        centroids, like PLUMED's ``NOPBC``).
    """

    def __init__(self, i: int, j: int, at, kappa, pbc: bool = False):
        import numbers

        from .._validation import positive

        for v in (i, j):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral):
                raise ValueError(f"i and j must be integer atom indices, got {v!r}")
        if int(i) == int(j) or int(i) < 0 or int(j) < 0:
            raise ValueError("i and j must be two different non-negative atom indices")
        self.i, self.j = int(i), int(j)
        self.at = np.atleast_1d(np.asarray(at, dtype=np.float64))
        if self.at.ndim != 1 or not (np.isfinite(self.at).all() and (self.at > 0).all()):
            raise ValueError(f"at must be positive and finite distances (Angstrom), one or one per walker, got {at!r}")
        if np.ndim(kappa) == 0:
            self.kappa = positive("kappa", kappa)
        else:
            k = np.asarray(kappa, dtype=np.float64)
            if k.ndim != 1 or not k.size or not np.all(np.isfinite(k) & (k > 0)):
                raise ValueError("kappa must be positive finite force constants, one or one per walker")
            self.kappa = k.tolist()
        self.pbc = bool(pbc)
        self._at = None

    on_device = True
    chunk_safe = True

    def describe(self) -> dict:
        return {"type": "DistanceRestraint", "i": self.i, "j": self.j, "at": self.at.tolist(), "kappa": self.kappa,
                "pbc": self.pbc}

    def describe_run(self, structures):
        record = self.describe()
        if self.pbc and any(at.pbc.all() and _skew(at.cell.array) for at in structures):
            record["minimum_image"] = "minkowski"
        return record

    def setup(self, state, timestep_fs, restart=False, alive=None):
        import torch

        if (state.counts() <= max(self.i, self.j)).any():
            raise ValueError("a walker has fewer atoms than the restraint's indices")
        total, idx = original_walkers(len(self.at), state, alive, "at")
        at = np.ascontiguousarray(np.broadcast_to(self.at, (total,))[idx])
        self._at = torch.as_tensor(at, dtype=torch.float64, device=state.device)
        kvals = np.atleast_1d(self.kappa)
        total, idx = original_walkers(len(kvals), state, alive, "kappa")
        self._kappa = torch.as_tensor(np.broadcast_to(kvals, (total,))[idx].copy(), device=state.device)
        self._counts = torch.as_tensor(state.counts(), device=state.device)
        self._offsets = torch.as_tensor(state.offsets[:-1], device=state.device)
        self._periodic = self._reduction = None
        if self.pbc and state.pbc.any():
            from itertools import product
            from ase.geometry import minkowski_reduce

            self._periodic = torch.as_tensor(state.pbc, device=state.device)[:, None, None]
            self._identity = torch.eye(3, dtype=state.q.dtype, device=state.device)
            cells = state.cells.detach().cpu().numpy()
            skew = [w for w in range(state.W) if state.pbc[w] and _skew(cells[w])]
            if skew:
                # The integer change of basis survives isotropic cell rescaling. Each evaluation applies
                # it to the current cell, including a cell received from a same-shape exchange partner.
                reductions = np.tile(np.eye(3), (state.W, 1, 1))
                for w in skew:
                    reductions[w] = minkowski_reduce(cells[w])[1]
                self._reduction = state.q.new_tensor(reductions)
                self._shifts = state.q.new_tensor(list(product((0, -1, 1), repeat=3)))

    def _vectors(self, state, centroids):
        """The centroid vectors ``qbar_j - qbar_i`` of every walker ``[W, 3]`` (minimum images with ``pbc``)."""
        import torch

        d = centroids[self._offsets + self.j] - centroids[self._offsets + self.i]
        if self._periodic is None:
            return d
        cells = torch.where(self._periodic, state.cells, self._identity)
        if self._reduction is not None:
            cells = self._reduction @ cells
        inverse = torch.linalg.inv_ex(cells).inverse  # validated cells; no CUDA error-check synchronization
        frac = d[:, None, :] @ inverse
        wrapped = d - (frac.round() @ cells).squeeze(1)
        if self._reduction is not None:
            # A Minkowski-reduced basis contains the Voronoi neighbours among these 27 shifts.
            # The zero shift comes first to preserve the orthogonal rounding convention at ties.
            candidates = wrapped[:, None, :] + self._shifts @ cells
            closest = candidates.square().sum(-1).argmin(1)
            wrapped = candidates.gather(1, closest[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return torch.where(self._periodic.squeeze(-1), wrapped, d)

    def distances(self, state):
        """The restrained centroid distance of every walker ``[W]`` (Angstrom)."""
        import torch

        return torch.linalg.vector_norm(self._vectors(state, state.centroid()), dim=-1)

    def centres(self):
        """Every walker's centre ``at`` ``[W]`` (after :meth:`setup`)."""
        return self._at

    def window_terms(self, state):
        return self.distances(state), self._at, self._kappa

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        import torch

        c = state.centroid()
        d = self._vectors(state, c)
        r = torch.linalg.vector_norm(d, dim=-1)
        x = r - self._at
        energy = 0.5 * self._kappa * x * x
        g = (self._kappa * x / r)[:, None] * d  # dB/d(qbar_j)
        forces = torch.zeros_like(c)
        forces.index_add_(0, self._offsets + self.j, -g)
        forces.index_add_(0, self._offsets + self.i, g)
        strain = d[:, :, None] * g[:, None, :]
        return energy, forces, 0.5 * (strain + strain.transpose(1, 2))

    def drop(self, walkers):
        keep = np.setdiff1d(np.arange(len(self._at)), np.asarray(walkers, dtype=np.int64)).tolist()
        self._at, self._kappa = self._at[keep], self._kappa[keep]
        self._counts = self._counts[keep]
        self._offsets = self._counts.cumsum(0) - self._counts
        if self._periodic is not None:
            self._periodic = self._periodic[keep]
        if self._reduction is not None:
            self._reduction = self._reduction[keep]
