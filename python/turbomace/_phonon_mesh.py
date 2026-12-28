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
    grid = np.zeros((prod(mesh), *d.shape[1:]), dtype=complex)
    shift = .5 / np.asarray(mesh) - .5
    prefactor = np.exp(-2j * np.pi * (lattice @ shift))
    sites = np.ravel_multi_index(lattice.T, mesh, mode="wrap")
    unique = len(sites) <= len(grid) and len(np.unique(sites)) == len(sites)
    # Shift before folding. Repeated flat indices need unbuffered adds.
    # Bound the temporary even for a fine real-space grid and a small mesh.
    batch = max(1, _WORK_BYTES // (48 * d.shape[-1]**2))
    for i in range(0, len(d), batch):
        span = slice(i, i + batch)
        terms = prefactor[span, None, None] * d[span]
        if unique:
            grid[sites[span]] = terms
        else:
            np.add.at(grid, sites[span], terms)
    del terms
    full = np.fft.fftn(grid.reshape(*mesh, *d.shape[1:]), axes=(0, 1, 2))
    return _frequencies(full.reshape(-1, *d.shape[1:])[:stop])


def _direct(d, lattice, mesh, stop):
    # Work in panels when keeping a full q-grid of matrices would be too large.
    ndof = d.shape[-1]
    batch = max(1, _WORK_BYTES // (64 * (len(d) + ndof**2)))
    # Separate along the three mesh axes. Each phase factor now needs
    # only one exponential per axis index and real-space site.
    factors = None
    if 16 * sum(mesh) * len(d) <= _WORK_BYTES // 8:
        factors = [np.exp(-2j * np.pi * (((np.arange(n) + .5) / n - .5)[:, None] * r))
                   for n, r in zip(mesh, lattice.T)]
    # A single complex multiply avoids recasting the real blocks per panel.
    # With larger blocks keep them real and use two real matrix products.
    blocks = d.reshape(len(d), -1)
    if d.nbytes <= _WORK_BYTES // 16:
        blocks = blocks.astype(complex)
    out = np.empty((stop, ndof))
    for lo in range(0, stop, batch):
        hi = min(lo + batch, stop)
        ijk = np.unravel_index(np.arange(lo, hi), mesh)
        if factors is not None:
            phase = factors[0][ijk[0]]
            phase *= factors[1][ijk[1]]
            phase *= factors[2][ijk[2]]
        else:
            q = (np.stack(ijk, axis=1) + .5) / np.asarray(mesh) - .5
            phase = np.exp(-2j * np.pi * (q @ lattice.T))
        if np.iscomplexobj(blocks):
            values = phase @ blocks
        else:
            values = np.empty((hi - lo, ndof**2), dtype=complex)
            values.real = np.ascontiguousarray(phase.real) @ blocks
            values.imag = np.ascontiguousarray(phase.imag) @ blocks
        out[lo:hi] = _frequencies(values.reshape(-1, ndof, ndof))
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
    if (not len(blocks) or r.shape != (len(blocks), 3) or not np.array_equal(r, r.round()) or not np.isrealobj(blocks)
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


def _selection(indices, n):
    a = np.asarray(indices)
    if a.ndim != 1:
        raise ValueError("provide one list of atom indices per projection")
    if a.dtype.kind == "b" and a.shape == (n,):
        return np.flatnonzero(a)
    if not len(a):
        return np.empty(0, dtype=int)
    if a.dtype.kind not in "iu" or np.any(a < -n) or np.any(a >= n):
        raise ValueError("projected DOS needs valid atom indices")
    a = a.astype(np.intp) % n
    if len(np.unique(a)) != len(a):
        raise ValueError("atom indices must be distinct within a projection")
    return a


def projected_dos(result, groups, kpts, becs, dielectric, verbose):
    """Project all requested groups from one set of Cartesian modes per panel."""
    from ase.dft.kpoints import monkhorst_pack
    from ase.spectrum.dosdata import RawDOSData

    n = len(result.atoms)
    selected = [_selection(g, n) for g in groups]
    if not selected:
        raise ValueError("provide at least one projection")
    qpoints = monkhorst_pack(_mesh(kpts))
    analysis = result._nac(becs, dielectric)
    nq, branches = len(qpoints), 3 * n
    batch = max(1, _WORK_BYTES // (48 * branches**2))
    energies = np.empty((nq, branches))
    weights = np.empty((len(selected), nq, branches))
    for i in range(0, nq, batch):
        span = slice(i, i + batch)
        e, u = analysis.band_structure(qpoints[span], modes=True, verbose=verbose)
        energies[span] = e
        # Cartesian displacements, including the inverse square root
        # of the masses, need normalisation separately for each mode.
        size = np.sum(np.abs(u)**2, axis=-1)
        denominator = size.sum(axis=-1) * nq
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            raise ValueError("invalid phonon displacement norm")
        for j, group in enumerate(selected):
            part = size[..., group[0]] if len(group) == 1 else size[..., group].sum(axis=-1)
            weights[j, span] = part / denominator
    return [RawDOSData(energies.ravel(), w.ravel()) for w in weights]
