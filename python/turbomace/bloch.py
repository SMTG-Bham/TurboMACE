"""Phonon force constants at any wave vector from the primitive cell (#783).

The force-constant matrix at a wave vector ``q`` (fractional reciprocal coordinates),
``Phi_{a i, b j}(q) = sum_R d^2 E / du_{a i}(0) du_{b j}(R) exp(2 pi i q.R)``, is the second derivative of the energy
for a displacement pattern ``u_b(R) = Re[v_b exp(2 pi i q.R)]``. Such a pattern needs a supercell commensurate with
``q`` (:class:`turbomace.phonons.Phonons`); here it is the primitive cell's graph, whose message passing carries the
phase instead. Every gather of a node quantity from an edge's sender (the edge vector's start, the convolution's
input, an attention term) takes it from the sender's image ``R = -shift . cell^-1``, rotated by ``2 pi q.R``.

The tangent method runs the energy and force calculation once in the primitive cell.
It differentiates the force graph with two real seeds per complex direction. The
linearisation of a sender gather rotates the two components by the Bloch phase
and the reverse operation by its conjugate. Several wave vectors and directions
share a batch of products.

The copies method uses three copies of the cell mixed at each gather by
``P = D + cos t (I - D) + sin t (s c^T - c s^T)``, with ``D = 11^T / 3``,
``c = (2, -1, -1) / sqrt 6``, ``s = (0, 1, -1) / sqrt 2``, ``t = 2 pi q.R``.
The common mode carries the unperturbed structure. The real and imaginary
parts of a Bloch amplitude are the components along c and s. Automatic
differentiation supplies the conjugate rotation in the backward pass.

The evaluation is the reference executor's (plain PyTorch, exact radial MLP): a check and a tool for a few q-points or
selected modes, much slower than the engine.
"""

from __future__ import annotations

import math
import os
from functools import wraps
from typing import Optional

import numpy as np
import torch

from .program import Program
from .reference.executor import ReferenceExecutor

__all__ = ["BlochHessian", "force_constants", "dynamical_matrices", "gamma_limit"]

# ops whose gathers from senders are routed through ReferenceExecutor._sender, and which need no per-structure inputs
_OPS = {"embed", "radial", "zbl", "linear", "elem_linear", "conv", "edge_sum", "node_div", "add", "act", "edge_mlp",
        "gate", "symcon", "energy"}
_C = np.array([2.0, -1.0, -1.0]) / math.sqrt(6.0)
_S = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)
_D = np.full((3, 3), 1.0 / 3.0)


def _with_derivatives(method):
    """Build and reuse the force graph even when the caller disables autograd."""
    @wraps(method)
    def differentiated(*args, **kwargs):
        with torch.inference_mode(False), torch.enable_grad():
            return method(*args, **kwargs)
    return differentiated


class _BlochExecutor(ReferenceExecutor):
    """The reference executor on ``nq x 3`` copies of one graph, mixing the three copies of each q-point at every
    sender gather by that edge's rotation ``P[q, e]``."""

    def __init__(self, program, P, n_atoms, n_edges, **kw):
        super().__init__(program, **kw)
        self.P = P  # [nq, E, 3, 3]
        self.n_atoms, self.n_edges = n_atoms, n_edges

    def _sender(self, x, snd):
        nq, n, e = self.P.shape[0], self.n_atoms, self.n_edges
        base = snd[:e]  # the copies' edges are the first copy's, offset by whole copies
        xs = x.reshape(nq, 3, n, *x.shape[1:])[:, :, base]  # [nq, 3, E, ...]
        mixed = torch.einsum("qekl,qle...->qke...", self.P, xs)
        return mixed.reshape(nq * 3 * e, *x.shape[1:])


class BlochHessian:
    """Force constants ``Phi(q)`` of a structure at several wave vectors, from its primitive-cell graph.

    Parameters
    ----------
    program : Program, TurboMACE, str or os.PathLike
        A program (or a loaded model's, or a ``.tmace`` path) with local message passing only: no long-range,
        field, joint-embedding or multi-head inputs.
    atoms : ase.Atoms
        The (primitive) cell, periodic in all three directions, at the geometry to expand around (normally relaxed).
    qpoints : array_like
        Wave vectors ``(nq, 3)`` in fractional reciprocal coordinates (``q = (0.5, 0, 0)`` is the zone boundary
        along the first reciprocal vector).
    dtype : torch.dtype, optional
        ``torch.float64`` (default) or ``torch.float32``.
    device : str or torch.device, optional
        Where to evaluate (default the CPU).
    method : {"copies", "tangent"}, optional
        The three-copy reference or batched complex directions on a single
        primitive-cell energy and force graph.
    batch_size : int, optional
        Maximum number of (wave vector, direction) pairs per tangent batch.
        Smaller batches use less temporary memory. Ignored by the copies method.

    Notes
    -----
    The energy and its derivatives come from :class:`turbomace.reference.executor.ReferenceExecutor` with the exact
    radial MLP. The forward pass is shared by every q-point and every product.
    """

    @_with_derivatives
    def __init__(self, program, atoms, qpoints, *, dtype=torch.float64, device=None, method="copies", batch_size=4):
        from ._validation import count
        from .neighbors import build_graph

        if method not in ("copies", "tangent"):
            raise ValueError("method must be 'copies' or 'tangent'")
        self.method = method
        self.batch_size = count("batch_size", batch_size)
        if not isinstance(program, Program):
            program = Program.load(os.fspath(program)) if isinstance(program, (str, os.PathLike)) else program.program
        from .embedding import program_heads

        if program_heads(program):
            raise NotImplementedError("Bloch force constants do not take a head: export the model with one head")
        bad = sorted({op.op for op in program.ops} - _OPS)
        if bad:
            raise NotImplementedError(f"Bloch force constants support local message passing only, not the ops {bad}")
        if not np.all(atoms.pbc):
            raise ValueError("Bloch force constants need a cell periodic in all three directions")
        q = np.atleast_2d(np.asarray(qpoints, dtype=np.float64))
        if q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all():
            raise ValueError("qpoints must be finite fractional wave vectors of shape (nq, 3)")
        numbers = [int(z) for z in program.meta["atomic_numbers"]]
        missing = sorted(set(atoms.numbers.tolist()) - set(numbers))
        if missing:
            raise ValueError(f"the structure has elements {missing} the model lacks")
        index = {z: i for i, z in enumerate(numbers)}
        g, cells, _ = build_graph([atoms], float(program.meta["r_max"]),
                                  lambda zs: np.array([index[int(z)] for z in zs], dtype=np.int32))
        n, e, nq = len(atoms), len(g.sender), len(q)
        self.atoms, self.qpoints, self.n_atoms = atoms, q, n
        self.dtype, self.device = dtype, torch.device(device) if device is not None else torch.device("cpu")
        shifts = np.asarray(g.shifts, dtype=np.float64)
        # Both q and q + G describe the same mode for any reciprocal lattice
        # vector G. Recover the integer translations before multiplying, and
        # reduce in turns before casting anything to the working precision.
        images = np.rint(-shifts @ np.linalg.inv(cells[0]))
        turns = (q - np.rint(q)) @ images.T
        turns -= np.rint(turns)
        theta = 2.0 * math.pi * turns
        cosine, sine = np.cos(theta), np.sin(theta)
        sine[np.abs(turns) == .5] = 0.  # the phase is exactly real at a half turn
        t = lambda a, dt=dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.device)  # noqa: E731
        if method == "tangent":
            from ._bloch_tangent import TangentExecutor

            copies = 1
            self._executor = TangentExecutor(program, t(cosine), t(sine), dtype=dtype, device=self.device)
        else:
            copies = nq * 3
            P = (_D[None, None] + cosine[..., None, None] * (np.eye(3) - _D)[None, None]
                 + sine[..., None, None] * (np.outer(_S, _C) - np.outer(_C, _S))[None, None])
            self._executor = _BlochExecutor(program, t(P), n, e, dtype=dtype, device=self.device)
            self._c, self._s = t(_C), t(_S)
        offsets = (np.arange(copies) * n)[:, None]
        sender = (np.asarray(g.sender, np.int64)[None] + offsets).reshape(-1)
        receiver = (np.asarray(g.receiver, np.int64)[None] + offsets).reshape(-1)
        self._species = t(np.tile(np.asarray(g.species, np.int64), copies), torch.long)
        self._edges = torch.stack([t(sender, torch.long), t(receiver, torch.long)])
        self._shifts = t(np.tile(shifts, (copies, 1)))
        self._batch = t(np.repeat(np.arange(copies), n), torch.long)
        self._positions = t(np.tile(np.asarray(g.positions, np.float64), (copies, 1))).requires_grad_(True)
        energy = self._executor.energy(self._positions, self._species, self._edges, self._shifts, self._batch,
                                       copies).sum()
        self._gradient, = torch.autograd.grad(energy, self._positions, create_graph=True)
        self.energy = float(energy.detach()) / copies  # the cell's energy (eV)

    @_with_derivatives
    def matvec(self, vectors) -> np.ndarray:
        """``Phi(q) v`` for every q-point: ``vectors`` ``(3n,)`` or ``(3n, k)`` (complex), one set for all q-points or
        ``(nq, 3n[, k])`` per q-point (a square ``(3n, 3n)`` array is read per q-point if ``nq == 3n``). Returns ``(nq, 3n,
        k)`` complex in eV/Angstrom^2 (``k`` = 1 for a vector)."""
        v = np.asarray(vectors)
        nq, m = len(self.qpoints), 3 * self.n_atoms
        if v.ndim == 1 and v.shape == (m,):
            v = v[None, :, None]
        elif v.ndim == 2 and v.shape[0] == m and v.shape != (nq, m):
            v = v[None]
        elif v.ndim == 2:
            v = v[..., None]
        if v.ndim == 3 and v.shape[0] == 1:
            v = np.broadcast_to(v, (nq,) + v.shape[1:])
        if v.ndim != 3 or v.shape[:2] != (nq, m) or v.shape[2] == 0:
            raise ValueError(f"vectors must be (3n,), (3n, k), (nq, 3n) or (nq, 3n, k) with 3n = {m}, nq = {nq}")
        if self.method == "tangent":
            return self._executor.products(self._gradient, self._positions, v, self.batch_size)
        # The same real rotation carries both parts, so one product suffices
        # even for a complex vector. Keep the independent three-copy reference.
        out = np.zeros(v.shape, dtype=np.complex128)
        for column in range(v.shape[2]):
            vec = v[:, :, column]
            if not np.any(vec):
                continue
            components = torch.as_tensor(np.stack((vec.real, vec.imag)), dtype=self.dtype, device=self.device)
            seed = (self._c[:, None] * components[0, :, None, :]
                    + self._s[:, None] * components[1, :, None, :])
            hv, = torch.autograd.grad(self._gradient, self._positions, grad_outputs=seed.reshape(-1, 3),
                                      retain_graph=True)
            hv = hv.reshape(nq, 3, m).double()
            out[:, :, column] = (torch.einsum("k,qka->qa", self._c.double(), hv)
                                 + 1j * torch.einsum("k,qka->qa", self._s.double(), hv)).cpu().numpy()
        return out

    def matrices(self) -> np.ndarray:
        """``Phi(q)`` for every q-point, ``(nq, 3n, 3n)`` complex in eV/Angstrom^2 (rows and columns atom-major,
        ``3 a + i``): all columns use the same forward pass."""
        m = 3 * self.n_atoms
        # When nq == m, a 2-D square input means a different vector per q.
        phi = self.matvec(np.eye(m)[None])
        return 0.5 * (phi + phi.conj().transpose(0, 2, 1))  # Hermitian up to rounding


def force_constants(program, atoms, qpoints, **kw) -> np.ndarray:
    """``Phi(q)`` ``(nq, 3n, 3n)`` complex, eV/Angstrom^2: :meth:`BlochHessian.matrices`."""
    return BlochHessian(program, atoms, qpoints, **kw).matrices()


def dynamical_matrices(program, atoms, qpoints, masses: Optional[np.ndarray] = None, **kw):
    """Mass-weighted ``D(q) = M^-1/2 Phi(q) M^-1/2`` and the phonon energies at each q-point.

    Returns
    -------
    D : numpy.ndarray
        ``(nq, 3n, 3n)`` complex, eV / (Angstrom^2 amu).
    energies : numpy.ndarray
        ``(nq, 3n)`` phonon energies in eV, ascending; an unstable mode has a negative value (``-hbar |omega|``).
    """
    from ase.units import _hbar, _amu, _e

    m = np.asarray(atoms.get_masses() if masses is None else masses, dtype=np.float64)
    if m.shape != (len(atoms),) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("masses must contain one positive finite value per atom")
    phi = force_constants(program, atoms, qpoints, **kw)
    w = np.repeat(m ** -0.5, 3)
    D = phi * w[None, :, None] * w[None, None, :]
    eig = np.linalg.eigvalsh(D)  # eV / (A^2 amu)
    scale = _hbar * math.sqrt(_e / _amu) * 1e10 / _e  # hbar sqrt(eV / (A^2 amu)) in eV
    return D, np.sign(eig) * np.sqrt(np.abs(eig)) * scale


def gamma_limit(program, atoms, direction, *, becs, dielectric, modes=False, **kw):
    """Phonon energies of a polar insulator as ``q`` approaches Gamma along a Cartesian ``direction``.

    Message passing reaches a few cutoffs, so ``Phi(q)`` of a local model is continuous at Gamma and has no splitting of
    longitudinal and transverse optical modes. This adds the dipole-dipole term of the limit to ``Phi(0)``, in the same
    conventions as :meth:`turbomace.phonons.PhononResult.gamma_limit`. No other wave vector is corrected.

    Parameters
    ----------
    program, atoms
        As for :class:`BlochHessian`. The cell must be neutral; its masses enter the modes.
    direction : array_like
        Nonzero Cartesian direction (3,). For fractional reciprocal coordinates use ``hkl @ atoms.cell.reciprocal()``.
    becs : array_like
        Born effective charges (n, 3, 3) in e, field axis first, that sum to zero over the atoms.
    dielectric : array_like
        Clamped-ion relative dielectric tensor (3, 3).
    modes : bool
        Also return Cartesian displacements (3n, n, 3), normalised to unit mass norm.
    **kw
        ``dtype``, ``device``, ``method`` and ``batch_size`` of :class:`BlochHessian`.

    Returns
    -------
    energies : numpy.ndarray
        ``(3n,)`` in eV, ascending; an unstable mode is negative.
    """
    from .phonons import _gamma_limit

    return _gamma_limit(atoms, lambda: force_constants(program, atoms, [[0.0, 0.0, 0.0]], **kw)[0].real, direction,
                        becs, dielectric, modes)
