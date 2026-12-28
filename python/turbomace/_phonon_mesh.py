"""Real force constants on a regular Monkhorst-Pack mesh."""

from math import prod

import numpy as np

from . import units
from ._validation import count

_WORK_BYTES = 64 << 20


def _mesh(kpts):
    mesh = tuple(count("kpts", x) for x in kpts)
    if len(mesh) != 3:
        raise ValueError("kpts needs three positive integers")
    return mesh


def _frequencies(d):
    # The upper triangle defines the Hermitian matrix, also when an
    # even repeat has an unpaired lattice image off its commensurate grid.
    w2 = np.linalg.eigvalsh(d, UPLO="U")
    return units.hbar * np.sign(w2) * np.sqrt(np.abs(w2))


def _fft(d, lattice, mesh, stop):
    # The mesh is i/n + (1-n)/(2n). Put the shift on the real-space
    # coefficients before folding repeated grid indices into the FFT box.
    grid = np.zeros((*mesh, *d.shape[1:]), dtype=complex)
    shift = .5 / np.asarray(mesh) - .5
    prefactor = np.exp(-2j * np.pi * (lattice @ shift))
    for r, w, block in zip(lattice % mesh, prefactor, d):
        grid[tuple(r)] += w * block
    full = np.fft.fftn(grid, axes=(0, 1, 2))
    return _frequencies(full.reshape(-1, *d.shape[1:])[:stop])


def _direct(d, lattice, mesh, stop):
    # Work in panels when keeping a full q-grid of matrices would be too large.
    ndof = d.shape[-1]
    batch = max(1, _WORK_BYTES // (32 * (len(d) + ndof**2)))
    out = np.empty((stop, ndof))
    for lo in range(0, stop, batch):
        hi = min(lo + batch, stop)
        ijk = np.stack(np.unravel_index(np.arange(lo, hi), mesh), axis=1)
        q = (ijk + .5) / np.asarray(mesh) - .5
        phase = np.exp(-2j * np.pi * (q @ lattice.T))
        out[lo:hi] = _frequencies(np.einsum("qc,cij->qij", phase, d))
    return out


def mesh_energies(result, kpts, method, becs, dielectric):
    mesh = _mesh(kpts)
    n = prod(mesh)
    analysis = result._require_analysis()
    if method not in ("auto", "fft", "direct", "ase"):
        raise ValueError("mesh method must be 'auto', 'fft', 'direct' or 'ase'")
    special = (becs is not None or dielectric is not None or getattr(analysis, "use_mean_minimum_images", False)
               or getattr(analysis, "_use_mean_minimum_images", False))
    if method == "ase" or (special and method == "auto"):
        from ase.dft.kpoints import monkhorst_pack

        return result.band_structure(monkhorst_pack(mesh), becs=becs, dielectric=dielectric)
    if special:
        raise ValueError("polar or averaged minimum images require mesh method 'auto' or 'ase'")
    r = (analysis.get_lattice_vectors() if hasattr(analysis, "get_lattice_vectors")
         else analysis.compute_lattice_vectors().T)
    r = np.asarray(r)
    blocks = result._force_constant_blocks()
    masses = result.atoms.get_masses()
    ndof = 3 * len(masses)
    if (r.shape != (len(blocks), 3) or not np.array_equal(r, r.round()) or not np.isrealobj(blocks)
            or blocks.shape[1:] != (ndof, ndof) or not np.isfinite(masses).all() or (masses <= 0).any()):
        raise ValueError("expected real force constants on an integer lattice with positive masses")
    inv = np.repeat(masses**-.5, 3)
    d = blocks * inv[:, None] * inv[None, :]
    if method == "auto":
        method = "fft" if 48 * n * ndof**2 <= _WORK_BYTES else "direct"
    # Real force constants imply D(-q) = conj(D(q)). Opposite points
    # occur at reversed flat indices, with Gamma unpaired for odd n.
    stop = (n + 1) // 2
    evaluate = _fft if method == "fft" else _direct
    first = evaluate(d, r.astype(np.int64), mesh, stop)
    return np.concatenate((first, first[:n // 2][::-1]))
