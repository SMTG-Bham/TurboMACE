"""Native batched supercell forces with ASE phonon analysis."""

from dataclasses import dataclass, field

import numpy as np

from ._displacement_evaluation import DisplacementStats
from ._displacement_run import run_displacements, validate_settings
from ._simulation import _SimulationConfig

__all__ = ["Phonons", "PhononResult", "PhononStats"]


@dataclass
class PhononStats(DisplacementStats):
    """Native compute submissions, cache hits and force-evaluation time for one run."""


@dataclass
class PhononResult:
    """ASE phonon postprocessing independent of the temporary force cache.

    ``atoms`` and ``energy`` refer to the input cell, not the repeated supercell.
    Bands use ASE's signed-energy convention for unstable modes, in eV. Total DOS
    weights sum to 3N for N atoms in that input cell. Failed results have no bands.
    """

    atoms: object
    energy: float
    failed: bool = False
    error: str | None = None
    _analysis: object = field(default=None, repr=False)
    _dos_scales: dict = field(default_factory=dict, repr=False)
    _projected_dos_supported: bool | None = field(default=None, repr=False)

    def _require_analysis(self):
        if self.failed or self._analysis is None:
            raise RuntimeError(f"phonon calculation failed: {self.error or 'incomplete result'}")
        return self._analysis

    def _response_inputs(self, caller, becs, dielectric):
        """Validated (volume, masses, becs, symmetric dielectric) of a neutral, fully periodic input cell."""
        from .embedding import ALIASES, system_value

        atoms = self.atoms
        charge = system_value(atoms.info, ("total_charge", *ALIASES["total_charge"]), 0.0)
        if not atoms.pbc.all() or float(charge) != 0.0:
            raise ValueError(f"{caller} requires a neutral, fully periodic input cell")
        volume = atoms.cell.volume
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError(f"{caller} requires a positive finite cell volume")
        masses = atoms.get_masses()
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError(f"{caller} requires positive finite atomic masses")
        z = _real_array(becs, (len(atoms), 3, 3), "becs")
        if np.any(np.abs(z.sum(axis=0)) > 1e-5):
            raise ValueError("becs must obey the acoustic sum rule (sum over atoms within 1e-5 e)")
        eps = _real_array(dielectric, (3, 3), "dielectric")
        if not np.allclose(eps, eps.T, rtol=1e-8, atol=1e-10):
            raise ValueError("dielectric must be symmetric")
        eps = (eps + eps.T) / 2
        if np.linalg.eigvalsh(eps)[0] <= 0:
            raise ValueError("dielectric must be positive definite")
        return volume, masses, z, eps

    def _nac(self, becs, dielectric):
        """The analysis to use: ASE's, or with ``becs`` and ``dielectric`` its non-analytic (LO-TO) version."""
        analysis = self._require_analysis()
        if becs is None and dielectric is None:
            return analysis
        if becs is None or dielectric is None:
            raise ValueError("the non-analytic correction needs both becs and dielectric")
        if getattr(analysis, "use_mean_minimum_images", False) or getattr(analysis, "_use_mean_minimum_images", False):
            raise NotImplementedError("the non-analytic correction interpolates with ASE's plain lattice sum; it is "
                                      "not available for results run with use_mean_minimum_images=True")
        _, _, z, eps = self._response_inputs("the non-analytic correction", becs, dielectric)
        return _NacAnalysis(self, analysis, z, eps)

    def band_structure(self, qpoints, modes=False, verbose=False, *, becs=None, dielectric=None):
        """Return energies (and optionally modes) at scaled reciprocal coordinates.

        With ``becs`` and ``dielectric`` (as in :meth:`gamma_limit`) the dipole-dipole interaction of the Born charges
        is treated as in Gonze and Lee (Phys. Rev. B 55, 10355, 1997): its Ewald sum, for the supercell's own lattice,
        is subtracted from the force constants, the remainder is interpolated as usual, and the full Ewald sum at each
        q is added back. This gives LO-TO splitting at every q near Gamma; it leaves commensurate points of the
        supercell unchanged. At exactly Gamma (or a reciprocal lattice vector) the direction is undefined and the
        analytic result is returned: use :meth:`gamma_limit` for the directional limit.
        """
        # ASE 3.30 reads ``path_kc.shape``: q-points must be an array, not a list
        qpoints = np.asarray(qpoints, dtype=float)
        return self._nac(becs, dielectric).band_structure(qpoints, modes=modes, verbose=verbose)

    def gamma_limit(self, direction, *, becs, dielectric, modes=False):
        """Return signed phonon energies (eV) as q approaches Gamma along a Cartesian direction.

        The stored force constants must describe the analytic (short-circuit) Gamma limit
        of a neutral 3D insulator. Supply its clamped-ion relative dielectric tensor
        ``dielectric`` (3, 3). ``becs[i, a, b]`` is the Born charge in e for
        field axis a and displacement axis b, in input-cell atom order. Each
        component must sum to zero over atoms within 1e-5 e.
        A nonzero ``direction`` is in Cartesian reciprocal space. For a direction in
        fractional reciprocal coordinates use ``hkl @ atoms.cell.reciprocal()``.

        With ``modes=True`` also return Cartesian displacements of shape (3N, N, 3),
        normalized to unit mass norm. The correction applies only to this Gamma limit.
        """
        from ase.units import Bohr, Hartree

        from .units import hbar

        self._require_analysis()
        atoms = self.atoms
        volume, masses, z, eps = self._response_inputs("gamma_limit", becs, dielectric)
        direction = _real_array(direction, (3,), "direction")
        scale = np.abs(direction).max()
        if scale == 0:
            raise ValueError("direction must be nonzero")
        q = direction / scale  # only the direction enters the ratio

        # Gonze-Lee q -> 0 dipolar force constants; Hartree * Bohr = e²/(4 pi eps0) in eV Å.
        projected = np.einsum("a,iab->ib", q, z).ravel()
        gamma = self._force_constant_blocks().sum(axis=0)
        gamma = (gamma + gamma.T) / 2
        gamma += (4 * np.pi * Hartree * Bohr / (volume * (q @ eps @ q))) * np.outer(projected, projected)
        inv_sqrt_mass = np.repeat(masses**-0.5, 3)
        dynamical = inv_sqrt_mass[:, None] * gamma * inv_sqrt_mass
        if modes:
            squared, eigenvectors = np.linalg.eigh(dynamical)
        else:
            squared = np.linalg.eigvalsh(dynamical)
        energies = hbar * np.sign(squared) * np.sqrt(np.abs(squared))
        if modes:
            return energies, (eigenvectors.T * inv_sqrt_mass).reshape(-1, len(atoms), 3)
        return energies

    def get_band_structure(self, path, modes=False, verbose=False, *, becs=None, dielectric=None):
        """Return ASE BandStructure for an ASE BandPath, optionally with modes (``becs``, ``dielectric``: the
        non-analytic correction of :meth:`band_structure`)."""
        return self._nac(becs, dielectric).get_band_structure(path, modes=modes, verbose=verbose)

    def get_dos(self, kpts=(10, 10, 10), indices=None, verbose=False, *, becs=None, dielectric=None):
        """Return ASE RawDOSData in eV, optionally projected onto selected atoms.

        ``becs`` and ``dielectric`` add the non-analytic correction of :meth:`band_structure` (the Gamma point of an
        odd mesh keeps its analytic modes).

        Projection requires an ASE implementation that honors ``indices``; older
        releases accepting but ignoring it raise NotImplementedError here.
        """
        import inspect
        from ase.spectrum.dosdata import RawDOSData

        analysis = self._nac(becs, dielectric)
        options = dict(kpts=kpts, indices=indices)
        # ASE 3.23 has the same DOS data API but no verbosity keyword.
        if "verbose" in inspect.signature(analysis.get_dos).parameters:
            options["verbose"] = verbose
        if indices is not None:
            if self._projected_dos_supported is None:
                # A public behavioral check avoids coupling this adapter to ASE
                # release numbers: an empty projection must carry zero weight.
                probe = analysis.get_dos(**dict(options, kpts=(1, 1, 1), indices=[]))
                self._projected_dos_supported = bool(np.all(probe.get_weights() == 0))
            if not self._projected_dos_supported:
                raise NotImplementedError("this ASE version does not implement projected DOS; "
                                          "omit indices for total DOS or upgrade ASE")
        raw = analysis.get_dos(**options)
        mesh = tuple(kpts)
        if indices is None or mesh not in self._dos_scales:
            # Older ASE releases sum q-point weights rather than averaging them.
            # Derive the global scale from the TOTAL spectrum: independently
            # normalizing projected weights would change their physical meaning.
            total = raw if indices is None else analysis.get_dos(**dict(options, indices=None))
            weight = float(total.get_weights().sum())
            if not np.isfinite(weight) or weight <= 0:
                raise RuntimeError("ASE returned an invalid total DOS normalization")
            self._dos_scales[mesh] = 3 * len(analysis.atoms) / weight
        return RawDOSData(raw.get_energies(), raw.get_weights() * self._dos_scales[mesh],
                          info=dict(raw.info))

    def get_force_constants(self):
        """Return corrected real-space blocks, shape (cells, 3N, 3N), in eV/Angstrom^2."""
        return self._force_constant_blocks().copy()

    def _force_constant_blocks(self):
        analysis = self._require_analysis()
        getter = getattr(analysis, "get_force_constants", None)
        constants = getter() if getter is not None else analysis.get_force_constant()
        constants = np.asarray(constants)
        if constants.ndim == 5:
            n = len(self.atoms) * 3
            constants = constants.transpose(2, 0, 1, 3, 4).reshape(-1, n, n)
        return constants


class Phonons(_SimulationConfig):
    """Reusable, read-only phonon settings with ASE numerical postprocessing.

    Parameters
    ----------
    model : TurboMACE or path-like
        Native model or model path, loaded lazily once.
    supercell : tuple of three positive integers
        Required repeats along the input cell's lattice vectors.
    delta : float
        Positive two-point displacement in Angstrom (default 0.01).
    method : {"standard", "Frederiksen"}
        ASE force correction (default "Frederiksen").
    symmetrize : int
        Nonnegative number of ASE symmetry iterations (default 3).
    acoustic : bool
        Apply ASE's acoustic sum-rule correction (default True).
    use_mean_minimum_images : bool
        Average equivalent shortest-image phases on ASE versions supporting it.
        False preserves the legacy convention across supported ASE versions;
        True raises NotImplementedError if the installed ASE lacks the option.
    max_atoms : int or None
        Atom target per native batch; a larger single geometry runs alone.
    max_batch : int or None
        Maximum displaced structures per native compute submission.
    coloring : bool
        If True, group two-point displacements with disjoint force supports on
        eligible local fp64 models. Otherwise use ordinary batching (default).
        Ineligible structures always use ordinary batching.

    Requires ASE and PyTorch. Cells must be fully periodic and unconstrained.
    The N-cell supercell carries the total charge N q and the spin multiplicity
    N (M - 1) + 1 of the cell's q and M. No automatic relaxation is done.
    """

    _run_options = frozenset(("return_stats", "checkpoint_dir"))
    _hip_host_compute = True
    _stats_type = PhononStats
    _result_type = PhononResult

    def __init__(self, model, *, supercell, delta=0.01, method="Frederiksen", symmetrize=3,
                 acoustic=True, use_mean_minimum_images=False, max_atoms=None, max_batch=None, coloring=False):
        validate_settings(delta, max_atoms, max_batch, method, coloring)
        try:
            repeats = tuple(supercell)
        except TypeError as exc:
            raise ValueError("supercell must be three positive integers") from exc
        if len(repeats) != 3 or any(isinstance(v, (bool, np.bool_)) or
                                   not isinstance(v, (int, np.integer)) or v < 1 for v in repeats):
            raise ValueError("supercell must be three positive integers")
        if (isinstance(symmetrize, (bool, np.bool_)) or not isinstance(symmetrize, (int, np.integer))
                or symmetrize < 0):
            raise ValueError("symmetrize must be a nonnegative integer")
        if not isinstance(acoustic, (bool, np.bool_)) or not isinstance(use_mean_minimum_images, (bool, np.bool_)):
            raise ValueError("acoustic and use_mean_minimum_images must be booleans")
        self._configure(model, dict(supercell=tuple(int(v) for v in repeats), delta=float(delta),
                                    method=method, symmetrize=int(symmetrize), acoustic=bool(acoustic),
                                    use_mean_minimum_images=bool(use_mean_minimum_images),
                                    max_atoms=max_atoms, max_batch=max_batch, coloring=bool(coloring), domains=None))

    def run(self, structures, *, return_stats=False, checkpoint_dir=None):
        """Calculate independent phonon results in input order.

        Accept one ASE Atoms or an iterable. ``return_stats`` also returns native
        submission statistics. ``checkpoint_dir`` retains validated force records
        and resumes missing jobs; physical settings and inputs must match.
        Returned band/DOS operations do not require the temporary ASE cache.
        """
        return run_displacements(self, structures, kind="phonons", return_stats=return_stats,
                                 checkpoint_dir=checkpoint_dir)


def _real_array(value, shape, name):
    value = np.asarray(value)
    if (value.shape != shape or not np.issubdtype(value.dtype, np.number)
            or np.iscomplexobj(value) or not np.isfinite(value).all()):
        raise ValueError(f"{name} must be a finite real array with shape {shape}")
    return value.astype(float, copy=False)


def _lattice_points(cell, radius):
    """Integer triples n whose translation n @ cell can lie within ``radius`` of the origin (a superset)."""
    recip = np.linalg.inv(cell).T  # rows: b_i / (2 pi)
    bound = np.ceil(radius * np.linalg.norm(recip, axis=1)).astype(int) + 1
    axes = [np.arange(-b, b + 1) for b in bound]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _dipole_dipole(atoms, z, eps, q_cart, lam=None, tol=36.0):
    """Dipole-dipole force constants of the Born charges in ASE's lattice convention.

    Returns the complex (3N, 3N) matrix ``sum_R Phi(a 0, b R) exp(-i q.R)`` (eV / Angstrom^2) of point dipoles
    ``p = Z u`` (``z[a, field, displacement]``) in a medium of relative permittivity ``eps``, by Ewald summation
    (Gonze and Lee, Phys. Rev. B 55, 10355, 1997): a reciprocal sum over ``K = q + G != 0`` with the Gaussian factor
    ``exp(-K.eps.K / (4 lam^2))``, a real-space sum of the ``erfc`` remainder over the anisotropic distance
    ``D = sqrt(r.eps^-1.r)``, and the self term. The result does not depend on ``lam``; ``tol`` sets both cutoffs
    (``exp(-tol)``). The ``K = 0`` term is left out, so ``q`` equal to a reciprocal lattice vector gives the
    analytic (zero-field) part.
    """
    from math import erfc, sqrt, pi

    from .electrostatics import COULOMB

    cell = np.asarray(atoms.cell.array, dtype=float)
    pos = np.asarray(atoms.positions, dtype=float)
    n = len(atoms)
    volume = abs(np.linalg.det(cell))
    if lam is None:
        lam = sqrt(pi) / volume ** (1 / 3)
    eps_inv = np.linalg.inv(eps)
    det = np.linalg.det(eps)
    lo, hi = np.linalg.eigvalsh(eps)[[0, -1]]
    out = np.zeros((n, 3, n, 3), dtype=complex)

    # reciprocal sum: K = q + G with K.eps.K / (4 lam^2) < tol
    kmax = 2 * lam * sqrt(tol / lo)
    recip = 2 * pi * np.linalg.inv(cell).T  # rows b_i
    g = _lattice_points(recip, kmax + np.linalg.norm(q_cart)) @ recip
    k = q_cart + g
    kek = np.einsum("ka,ab,kb->k", k, eps, k)
    keep = (kek > 1e-24) & (kek / (4 * lam**2) < tol)
    k, kek = k[keep], kek[keep]
    w = (4 * pi / volume) * np.exp(-kek / (4 * lam**2)) / kek  # [K]
    v = np.einsum("ka,iab->kib", k, z) * np.exp(-1j * (k @ pos.T))[:, :, None]  # (K.Z_a) e^{-i K.tau_a}
    out += np.einsum("k,kai,kbj->aibj", w, v, v.conj())

    # real-space sum over r = R + tau_b - tau_a, D(r) < tol^(1/2) / lam, excluding r = 0
    rmax = sqrt(tol) / lam * sqrt(hi)
    shifts = _lattice_points(cell, rmax + np.ptp(pos, axis=0).max() + 1.0) @ cell
    rnorm = 1.0 / sqrt(det)
    for a in range(n):
        for b in range(n):
            r = shifts + (pos[b] - pos[a])
            d2 = np.einsum("ra,ab,rb->r", r, eps_inv, r)
            sel = (d2 > 1e-20) & (d2 < tol / lam**2)
            if not sel.any():
                continue
            rs, d = r[sel], np.sqrt(d2[sel])
            phase = np.exp(-1j * ((rs - (pos[b] - pos[a])) @ q_cart))  # exp(-i q.R)
            x = lam * d
            ec = np.array([erfc(t) for t in x])
            gauss = (2 * lam / sqrt(pi)) * np.exp(-x * x)
            h1 = -ec / d**2 - gauss / d                       # d/dD [erfc(lam D) / D]
            h2 = 2 * ec / d**3 + gauss * (2 / d**2 + 2 * lam**2)  # second derivative
            u = rs @ eps_inv  # eps^-1 r
            # -d_alpha d_beta of erfc(lam D) / (sqrt(det eps) D)
            f = -(h2[:, None, None] - h1[:, None, None] / d[:, None, None]) * \
                np.einsum("ra,rb->rab", u, u) / (d * d)[:, None, None] - (h1 / d)[:, None, None] * eps_inv
            fq = np.einsum("r,rab->ab", phase, f) * rnorm
            out[a, :, b, :] += z[a].T @ fq @ z[b]
    # self term of the Gaussian charge cloud: -(4 lam^3 / (3 sqrt(pi) sqrt(det eps))) eps^-1 per atom
    self_t = (4 * lam**3 / (3 * sqrt(pi) * sqrt(det))) * eps_inv
    for a in range(n):
        out[a, :, a, :] -= z[a].T @ self_t @ z[a]
    return COULOMB * out.reshape(3 * n, 3 * n)


class _NacAnalysis:
    """ASE phonon analysis with the non-analytic dipole-dipole correction of Gonze and Lee.

    The supercell's dipole-dipole force constants (the Ewald sum sampled on the supercell's commensurate q-points and
    transformed back to its lattice vectors) are subtracted from the force constants; the remainder is interpolated
    by ASE's plain lattice sum and the Ewald sum at q is added back. ``get_band_structure`` and ``get_dos`` are ASE's
    own methods, run on this ``band_structure``.
    """

    def __init__(self, result, analysis, z, eps):
        self.atoms = analysis.atoms
        self.indices = analysis.indices
        if len(self.indices) != len(result.atoms):
            raise NotImplementedError("the non-analytic correction needs the force constants of every atom")
        self._atoms, self._z, self._eps = result.atoms, z, eps
        if hasattr(analysis, "get_lattice_vectors"):  # ASE >= 3.30: (cells, 3)
            lattice = analysis.get_lattice_vectors().T
        else:
            lattice = getattr(analysis, "_lattice_vectors_array", None)
            lattice = lattice if lattice is not None else analysis.compute_lattice_vectors()
        self._R = np.asarray(lattice)  # (3, cells)
        # ASE >= 3.30 Fourier-sums over atom-to-atom vectors, exp(+2 pi i q.(R + s_b - s_a)) in scaled coordinates,
        # where earlier releases used exp(-2 pi i q.R): the same energies, modes conjugated and rephased per atom.
        # Follow the installed ASE so that the corrected modes are ASE's: s_b - s_a is the vector to the reference cell.
        vectors = getattr(analysis, "atom2atom_vectors", None)
        self._relative = None if vectors is None else np.asarray(vectors[:, analysis.refcell_offset], dtype=float)
        self._C = result._force_constant_blocks()
        self._supercell = tuple(int(x) for x in np.asarray(analysis.supercell if hasattr(analysis, "supercell")
                                                           else analysis.N_c))
        self._m_inv = np.repeat(self._atoms.get_masses()[self.indices] ** -0.5, 3)
        self._recip = 2 * np.pi * np.linalg.inv(self._atoms.cell.array).T  # rows b_i, q_cart = q_c @ recip
        # the supercell's own dipole-dipole force constants: C_dd[R] = 1/Nq sum_q D_dd(q) exp(+2 pi i q.R)
        grid = np.stack(np.meshgrid(*[np.arange(s) / s for s in self._supercell], indexing="ij"), -1).reshape(-1, 3)
        cdd = np.zeros(self._C.shape, dtype=complex)
        for qc in grid:
            d = self._dd(qc)
            cdd += np.exp(2j * np.pi * (qc @ self._R))[:, None, None] * d[None]
        cdd /= len(grid)
        if np.abs(cdd.imag).max() > 1e-8 * max(1.0, np.abs(cdd.real).max()):
            raise RuntimeError("non-analytic correction: the supercell dipole-dipole force constants are not real")
        self._short = self._C - cdd.real

    def _dd(self, q_c):
        return _dipole_dipole(self._atoms, self._z, self._eps, np.asarray(q_c, dtype=float) @ self._recip)

    def dynamical_matrix(self, q_c):
        """The mass-weighted dynamical matrix (eV / Angstrom^2 / amu) at scaled q, with the correction, in the
        installed ASE's phase convention."""
        q_c = np.asarray(q_c, dtype=float)
        if self._relative is None:
            return self._lattice_sum(q_c)
        phase = np.repeat(np.repeat(np.exp(2j * np.pi * (self._relative @ q_c)), 3, axis=0), 3, axis=1)
        return self._lattice_sum(-q_c) * phase

    def _lattice_sum(self, q_c):
        """The dynamical matrix in the convention of ASE before 3.30, sum_R D(R) exp(-2 pi i q.R)."""
        phase = np.exp(-2j * np.pi * (q_c @ self._R))
        c = np.einsum("n,nij->ij", phase, self._short) + self._dd(q_c)
        # (not symmetrised: as ASE, band_structure reads the upper triangle; the lattice sum of an even supercell is
        # not exactly Hermitian away from its commensurate points)
        return self._m_inv[:, None] * c * self._m_inv[None, :]

    def band_structure(self, path_kc, modes=False, born=False, verbose=False):
        from ase import units

        if born:
            raise ValueError("born=True is ASE's own correction; this analysis applies Gonze and Lee's")
        omega, vecs = [], []
        for q_c in np.atleast_2d(np.asarray(path_kc, dtype=float)):
            d = self.dynamical_matrix(q_c)
            if modes:
                w2, u = np.linalg.eigh(d, UPLO="U")
                order = w2.argsort()
                vecs.append((self._m_inv[:, None] * u[:, order]).T.reshape(-1, len(self.indices), 3))
            else:
                w2 = np.linalg.eigvalsh(d, UPLO="U")
            w2 = np.sort(w2)
            omega.append(np.sign(w2) * np.sqrt(np.abs(w2)))
        s = units._hbar * 1e10 / np.sqrt(units._e * units._amu)  # sqrt(eV / Angstrom^2 / amu) -> eV, as ASE
        omega = s * np.asarray(omega)
        return (omega, np.asarray(vecs)) if modes else omega

    def get_band_structure(self, path, modes=False, verbose=False):
        from ase.phonons import Phonons as ASEPhonons

        return ASEPhonons.get_band_structure(self, path, modes=modes)

    def get_dos(self, kpts=(10, 10, 10), indices=None, verbose=False):
        from ase.phonons import Phonons as ASEPhonons

        return ASEPhonons.get_dos(self, kpts=kpts, indices=indices)