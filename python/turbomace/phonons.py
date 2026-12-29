"""Native batched supercell forces with ASE phonon analysis."""

from dataclasses import dataclass, field

import numpy as np

from ._displacement_evaluation import DisplacementStats
from ._displacement_run import _check_symprec, run_displacements, validate_settings
from ._simulation import _SimulationConfig

__all__ = ["Phonons", "PhononResult", "PhononStats", "CommensuratePhonons", "CommensuratePhononResult",
           "CommensurateSupercell", "commensurate_supercell"]


@dataclass
class PhononStats(DisplacementStats):
    """Native compute submissions, cache hits and force-evaluation time for one run."""


@dataclass
class PhononResult:
    """ASE phonon postprocessing independent of the temporary force cache.

    ``atoms`` and ``energy`` refer to the input cell, not the repeated supercell.
    Bands use ASE's signed-energy convention for unstable modes, in eV. Total DOS
    weights sum to 3N for N atoms in that input cell. Failed results have no bands.
    ``coloring_error`` is set only with ``coloring_hops``: the largest difference in eV/Angstrom^2 between raw force
    constants from grouped displacements and the same ones evaluated alone, for one atom of each element.
    """

    atoms: object
    energy: float
    failed: bool = False
    error: str | None = None
    coloring_error: float | None = None
    _analysis: object = field(default=None, repr=False)
    _nac_cache: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def _require_analysis(self):
        if self.failed or self._analysis is None:
            raise RuntimeError(f"phonon calculation failed: {self.error or 'incomplete result'}")
        return self._analysis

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
        _, _, z, eps = _response_inputs(self.atoms, "the non-analytic correction", becs, dielectric)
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
        self._require_analysis()
        return _gamma_limit(self.atoms, lambda: self._force_constant_blocks().sum(axis=0), direction, becs, dielectric,
                            modes)

    def get_band_structure(self, path, modes=False, verbose=False, *, becs=None, dielectric=None):
        """Return ASE BandStructure for an ASE BandPath, optionally with modes (``becs``, ``dielectric``: the
        non-analytic correction of :meth:`band_structure`)."""
        return self._nac(becs, dielectric).get_band_structure(path, modes=modes, verbose=verbose)

    def get_dos(self, kpts=(10, 10, 10), indices=None, verbose=False, *, becs=None, dielectric=None, method="auto"):
        """Return ASE RawDOSData in eV, optionally projected onto selected atoms.

        For the total DOS use :meth:`mesh_energies`. Projected weights use
        the Cartesian mode amplitudes on the selected atoms. Use
        :meth:`get_projected_dos` to share the eigenvectors among several
        selections. The total weight is 3N for N atoms in the input cell.
        With a polar correction the Gamma point of an odd mesh keeps
        its analytic modes. The method choices match :meth:`mesh_energies`.
        Verbose output uses the full band calculation. For degenerate
        modes compare the whole subspace or set ``method="ase"`` to use
        the ASE choice of eigenvectors.
        """
        from ase.spectrum.dosdata import RawDOSData

        if indices is not None:
            return self.get_projected_dos([indices], kpts=kpts, verbose=verbose, becs=becs,
                                          dielectric=dielectric, method=method)[0]
        if verbose:
            if method not in ("ase", "auto"):
                raise ValueError("verbose requires mesh method 'auto' or 'ase'")
            from ase.dft.kpoints import monkhorst_pack

            e = self.band_structure(monkhorst_pack(kpts), verbose=True, becs=becs, dielectric=dielectric)
        else:
            e = self.mesh_energies(kpts, becs=becs, dielectric=dielectric, method=method)
        return RawDOSData(e.ravel(), np.full(e.size, 1. / len(e)))

    def get_projected_dos(self, groups, kpts=(10, 10, 10), verbose=False, *, becs=None, dielectric=None, method="auto"):
        """Compute several projected densities from a common set of modes.

        Parameters
        ----------
        groups : iterable of index lists or boolean masks
            Each group selects atoms of the input cell. Groups may overlap.
        kpts, verbose, becs, dielectric, method
            Mesh and response options of :meth:`get_dos`.

        Returns
        -------
        list of ase.spectrum.dosdata.RawDOSData
            One raw spectrum in eV per group, in the same order. Groups
            partitioning all atoms give the total when their weights are
            summed. Individual weights inside a degenerate eigenspace
            depend on the eigenvectors chosen by the diagonalisation.
        """
        from ._phonon_mesh import projected_dos

        return projected_dos(self, groups, kpts, becs, dielectric, verbose, method)

    def get_force_constants(self):
        """Return corrected real-space blocks, shape (cells, 3N, 3N), in eV/Angstrom^2."""
        return self._force_constant_blocks().copy()

    def mode_error_bound(self, reference, *, iterations=8):
        """Bound differences of signed squared mode energies at every common q (eV²).

        Compare the full corrected force constants with another PhononResult
        on the same cell and lattice images. Both results must use the
        same setting of ``use_mean_minimum_images``. Excludes polar corrections.
        Use the returned bound's ``intervals`` and
        ``uncertain`` on the signed energies from either calculation.
        Use up to ``iterations`` positive weight updates to tighten the bound.
        Set ``iterations=0`` to use the largest unweighted row sum.
        """
        from ._mode_error import phonon_bound

        if not isinstance(reference, PhononResult):
            raise TypeError("reference must be a PhononResult")
        return phonon_bound(self, reference, iterations=iterations)

    def mesh_energies(self, kpts=(10, 10, 10), *, method="auto", becs=None, dielectric=None):
        """Return signed phonon energies (eV) in Monkhorst-Pack order.

        Parameters
        ----------
        kpts : tuple of three int
            Positive mesh dimensions.
        method : {"auto", "fft", "direct", "ase"}
            Auto uses a shifted FFT when the work arrays are small and
            direct sums in panels for larger meshes. Both share opposite
            wave vectors. The ASE method uses :meth:`band_structure` on the
            full mesh. Auto selects it for a non-analytic correction or
            averaged minimum images.
        becs, dielectric
            Optional polar response as for :meth:`band_structure`.

        Returns
        -------
        numpy.ndarray
            Shape (number of q-points, 3 times the atoms per input cell).
        """
        from ._phonon_mesh import mesh_energies

        return mesh_energies(self, kpts, method, becs, dielectric)

    def thermochemistry(self, temperature, *, kpts=(10, 10, 10), formula_units=1, imaginary="raise",
                        zero_cutoff=1.e-7, becs=None, dielectric=None, method="auto"):
        """Sum the total raw DOS and static cell energy at temperatures in K.

        The mesh, method and optional polar correction have the meaning of
        :meth:`mesh_energies`. The remaining options and return value follow
        :func:`turbomace.thermochemistry.crystal_thermo`. No broadening
        or additional force evaluation is needed.
        """
        from .thermochemistry import crystal_thermo

        energies = self.mesh_energies(kpts, method=method, becs=becs, dielectric=dielectric)
        return crystal_thermo(energies, temperature,
                              potentialenergy=self.energy, formula_units=formula_units,
                              imaginary=imaginary, zero_cutoff=zero_cutoff)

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
    coloring_hops : {None, 2, 3}
        Message-passing hops within which ``coloring=True`` assumes that an atom affects forces. None (default) takes
        all that the model can reach, four for its two layers, which is exact. 2 or 3 groups more atoms, but the
        force constants are then approximate: compare ``coloring_error`` of the result with your tolerance.
    symmetry : bool
        If True, evaluate only displacements that no operation of the crystal and
        its supercell lattice relates, and rotate those forces onto the others
        before ASE's corrections (default False: evaluate all six per atom).
        Forces of a direction that no single operation supplies, such as y from x
        under a threefold axis, are combined from rotated ones, with the same
        ``delta**2`` error as the finite difference. All displacements are still
        evaluated without symmetry, in an external field, and for atoms that
        differ in a per-atom model input. A potential of your own must be
        invariant under rotations, reflections and translations. All
        displacements are evaluated for it if the atoms carry vectors, such as
        magnetic moments.
    symprec : float
        Largest distance in Angstrom between an atom and the image that an
        operation maps onto it (default 1e-5).

    Requires ASE and PyTorch. Cells must be fully periodic and unconstrained.
    The N-cell supercell carries the total charge N q and the spin multiplicity
    N (M - 1) + 1 of the cell's q and M. No automatic relaxation is done.
    """

    _run_options = frozenset(("return_stats", "checkpoint_dir"))
    _hip_host_compute = True
    _stats_type = PhononStats
    _result_type = PhononResult

    def __init__(self, model, *, supercell, delta=0.01, method="Frederiksen", symmetrize=3,
                 acoustic=True, use_mean_minimum_images=False, max_atoms=None, max_batch=None, coloring=False,
                 coloring_hops=None, symmetry=False, symprec=1e-5):
        validate_settings(delta, max_atoms, max_batch, method, coloring, coloring_hops)
        if not isinstance(symmetry, (bool, np.bool_)):
            raise ValueError("symmetry must be a boolean")
        _check_symprec(symprec)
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
                                    max_atoms=max_atoms, max_batch=max_batch, coloring=bool(coloring),
                                    coloring_hops=None if coloring_hops is None else int(coloring_hops),
                                    symmetry=bool(symmetry), symprec=float(symprec), domains=None))

    def run(self, structures, *, return_stats=False, checkpoint_dir=None):
        """Calculate independent phonon results in input order.

        Accept one ASE Atoms or an iterable. ``return_stats`` also returns native
        submission statistics. ``checkpoint_dir`` retains validated force records
        and resumes missing jobs; physical settings and inputs must match.
        Returned band/DOS operations do not require the temporary ASE cache.
        """
        return run_displacements(self, structures, kind="phonons", return_stats=return_stats,
                                 checkpoint_dir=checkpoint_dir)


def _response_inputs(atoms, caller, becs, dielectric):
    """Validated (volume, masses, becs, symmetric dielectric) of a neutral, fully periodic input cell."""
    from .embedding import ALIASES, system_value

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


def _gamma_limit(atoms, force_constants, direction, becs, dielectric, modes):
    """Phonon energies (and modes) of the limit q -> 0 along ``direction``. ``force_constants()`` returns the analytic
    (3N, 3N) ones at Gamma, once the inputs are checked."""
    from ase.units import Bohr, Hartree

    from .units import hbar

    volume, masses, z, eps = _response_inputs(atoms, "gamma_limit", becs, dielectric)
    direction = _real_array(direction, (3,), "direction")
    scale = np.abs(direction).max()
    if scale == 0:
        raise ValueError("direction must be nonzero")
    q = direction / scale  # only the direction enters the ratio

    # Gonze-Lee q -> 0 dipolar force constants; Hartree * Bohr = e²/(4 pi eps0) in eV Å.
    projected = np.einsum("a,iab->ib", q, z).ravel()
    gamma = force_constants()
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


def _real_array(value, shape, name):
    value = np.asarray(value)
    if (value.shape != shape or not np.issubdtype(value.dtype, np.number)
            or np.iscomplexobj(value) or not np.isfinite(value).all()):
        raise ValueError(f"{name} must be a finite real array with shape {shape}")
    return value.astype(float, copy=False)


def _lattice_points(basis, radius, padding):
    """Integer coefficients in a metric ball, enlarged by a fractional shift along each basis vector."""
    bound = np.floor(radius * np.linalg.norm(np.linalg.inv(basis), axis=0) + padding).astype(int)
    axes = [np.arange(-b, b + 1) for b in bound]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


class _DipoleSum:
    """Ewald sum for one structure and response, shared by the supercell grid and requested waves."""

    # The force constants themselves can be large. Stream the images for unusually large bases
    # instead of allocating a further (translations, 3N, 3N) array without a bound.
    cache_bytes = 64 << 20

    def __init__(self, atoms, z, eps, lam=None, tol=36.):
        self.cell = atoms.cell.array.copy()
        self.positions = np.array(atoms.positions, dtype=float)
        self.z, self.eps = z.copy(), eps.copy()
        self.n, self.tol = len(z), tol
        self.volume = abs(np.linalg.det(self.cell))
        self.inv = np.linalg.inv(eps)
        self.root_det = np.sqrt(np.linalg.det(eps))
        # In the isotropic Ewald coordinates eps^(-1/2) r the volume is V / sqrt(det eps).
        self.lam = np.sqrt(np.pi) * (self.root_det / self.volume) ** (1 / 3) if lam is None else lam
        self.recip = 2 * np.pi * np.linalg.inv(self.cell).T
        # Wrap even unwrapped inputs to keep the image list bounded. Restore their phase at the end.
        fractional = self.positions @ (self.recip.T / (2 * np.pi))
        offsets = np.floor(fractional)
        self.translations = offsets @ self.cell if offsets.any() else None
        self.pos = self.positions if self.translations is None else self.positions - self.translations
        # For all q folded into [-1/2, 1/2]^3, the same reciprocal lattice list suffices.
        metric = self.recip @ np.linalg.cholesky(eps)
        self.g = _lattice_points(metric, 2 * self.lam * np.sqrt(tol), .5) @ self.recip
        transform = np.linalg.cholesky(self.inv)
        metric = self.cell @ transform
        width = np.ptp(fractional - offsets, axis=0)
        radius = np.sqrt(tol) / self.lam
        lattice = _lattice_points(metric, radius, width)
        # Discard corners of the bounding box unreachable by any basis pair.
        diameter = np.linalg.norm(np.ptp(self.pos @ transform, axis=0))
        keep = np.linalg.norm(lattice @ metric, axis=1) <= radius + diameter
        self.shifts = lattice[keep] @ self.cell
        self.images = None
        size = 3 * self.n
        if len(self.shifts) * size**2 * 8 <= self.cache_bytes:
            blocks = np.zeros((len(self.shifts), self.n, 3, self.n, 3))
            for a, b, sel, value in self._blocks():
                blocks[sel, a, :, b, :] = value
                if a != b:  # Phi_ba(-R) = Phi_ab(R)^T, and the lattice list is inversion symmetric
                    blocks[sel[::-1], b, :, a, :] = value[::-1].transpose(0, 2, 1)
            self.images = blocks.reshape(len(self.shifts), -1)
        self.self_term = (4 * self.lam**3 / (3 * np.sqrt(np.pi) * self.root_det)) * (
            self.z.transpose(0, 2, 1) @ self.inv @ self.z)

    def matches(self, atoms, z, eps):
        """Compare values rather than object identities because callers can edit arrays in place."""
        return (np.array_equal(self.cell, atoms.cell.array) and np.array_equal(self.positions, atoms.positions)
                and np.array_equal(self.z, z) and np.array_equal(self.eps, eps))

    def _blocks(self):
        """Real-space remainder, projected onto the displacement axes with the Born charges."""
        from scipy.special import erfc

        for a in range(self.n):
            for b in range(a, self.n):
                r = self.shifts + (self.pos[b] - self.pos[a])
                u = r @ self.inv
                d2 = (r * u).sum(1)
                sel = (d2 > 1e-20) & (d2 < self.tol / self.lam**2)
                if not sel.any():
                    continue
                d, u = np.sqrt(d2[sel]), u[sel]
                x = self.lam * d
                ec = erfc(x)
                gauss = (2 * self.lam / np.sqrt(np.pi)) * np.exp(-x * x)
                h1 = -ec / d**2 - gauss / d  # first and second derivatives of erfc(lam D)/D
                h2 = 2 * ec / d**3 + gauss * (2 / d**2 + 2 * self.lam**2)
                # Negative Hessian in the dielectric metric.
                f = -((h2 - h1 / d) / d**2)[:, None, None] * (u[:, :, None] * u[:, None, :])
                f -= (h1 / d)[:, None, None] * self.inv
                yield a, b, sel, (self.z[a].T @ f @ self.z[b]) / self.root_det

    def __call__(self, q_cart):
        from .electrostatics import COULOMB

        q = q_cart - np.rint(self.cell @ q_cart / (2 * np.pi)) @ self.recip
        k = q + self.g
        kek = ((k @ self.eps) * k).sum(1)
        keep = (kek > 1.e-24) & (kek < 4 * self.lam**2 * self.tol)
        k, kek = k[keep], kek[keep]
        w = (4 * np.pi / self.volume) * np.exp(-kek / (4 * self.lam**2)) / kek
        v = np.einsum("ka,iab->kib", k, self.z) * np.exp(-1j * (k @ self.pos.T))[:, :, None]
        modes = (np.sqrt(w)[:, None, None] * v).reshape(len(k), 3 * self.n)
        out = modes.T @ modes.conj()
        angle = self.shifts @ q
        if self.images is not None:
            # Keep the large block array real. The only q dependence is exp(-i q.R).
            real, imag = np.stack((np.cos(angle), -np.sin(angle))) @ self.images
            out += (real + 1j * imag).reshape(out.shape)
        else:
            phase = np.exp(-1j * angle)
            for a, b, sel, value in self._blocks():
                block = np.einsum("r,rab->ab", phase[sel], value)
                i, j = slice(3 * a, 3 * a + 3), slice(3 * b, 3 * b + 3)
                out[i, j] += block
                if a != b:
                    out[j, i] += block.conj().T
        i = np.arange(self.n)
        out.reshape(self.n, 3, self.n, 3)[i, :, i, :] -= self.self_term
        if self.translations is not None:
            phase = np.repeat(np.exp(-1j * (self.translations @ q)), 3)
            out *= phase[:, None] * phase.conj()
        return COULOMB * out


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
    return _DipoleSum(atoms, z, eps, lam=lam, tol=tol)(q_cart)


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
        self._atoms = result.atoms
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
        # Reuse only the response. Masses and short-range force constants may have changed.
        if result._nac_cache is not None:
            dipoles, supercell, lattice, cdd = result._nac_cache
            if (supercell == self._supercell and np.array_equal(lattice, self._R)
                    and dipoles.matches(self._atoms, z, eps)):
                self._dipoles, self._short = dipoles, self._C - cdd
                return
            result._nac_cache = None
        self._dipoles = _DipoleSum(self._atoms, z, eps)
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
        images = self._dipoles.images
        if images is not None and images.nbytes + cdd.real.nbytes <= self._dipoles.cache_bytes:
            result._nac_cache = self._dipoles, self._supercell, self._R.copy(), cdd.real.copy()

    def _dd(self, q_c):
        return self._dipoles(np.asarray(q_c, dtype=float) @ self._recip)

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

# ---------------------------------------------------------------------------------------------------------------------
# Phonons at selected commensurate wave vectors in non-diagonal supercells (#782)


def _rational_qpoints(qpoints, max_denominator):
    """Exact fractions in [0, 1) of scaled wave vectors, as an (n, 3) integer numerator array and a common
    denominator per point."""
    from fractions import Fraction
    from math import lcm

    q = np.asarray(qpoints, dtype=float)
    if q.ndim == 1:
        q = q[None]
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all():
        raise ValueError("qpoints must be a finite (n, 3) array of scaled reciprocal coordinates")
    out = []
    for row in q:
        fr = [Fraction(float(x)).limit_denominator(max_denominator) for x in row]
        if any(abs(float(f) - x) > 1e-8 for f, x in zip(fr, row)):
            raise ValueError(f"q-point {row.tolist()} is not a fraction with denominator at most {max_denominator}: "
                             "it is not commensurate with a supercell of that size")
        den = lcm(*(f.denominator for f in fr))
        out.append((tuple(int((f * den).numerator) % den for f in fr), den))
    return out


def _reduced(num, den):
    """The exact point num / den in the form of :func:`_rational_qpoints`: numerators in [0, den), lowest terms."""
    from math import gcd

    num = [int(x) % den for x in num]
    g = gcd(den, *num)
    return tuple(x // g for x in num), den // g


def _hnf_rows(rows):
    """A basis (3 rows) of the integer lattice spanned by ``rows`` (full rank), in upper-triangular Hermite form."""
    a = [list(map(int, r)) for r in rows]
    basis = []
    for col in range(3):
        while True:
            nz = [r for r in a if r[col] != 0]
            if len(nz) <= 1:
                break
            nz.sort(key=lambda r: abs(r[col]))
            pivot = nz[0]
            for r in nz[1:]:
                f = r[col] // pivot[col]
                for k in range(3):
                    r[k] -= f * pivot[k]
            a = [r for r in a if any(r)]
        pivot = next(r for r in a if r[col] != 0)
        if pivot[col] < 0:
            pivot = [-x for x in pivot]
        a = [r for r in a if r[col] == 0]
        basis.append(pivot)
    for i in range(3):  # reduce entries above each pivot
        for j in range(i):
            f = basis[j][i] // basis[i][i]
            basis[j] = [x - f * y for x, y in zip(basis[j], basis[i])]
    # A shared denominator can exceed int64 even for a small final basis.
    return np.array(basis, dtype=object)


def _commensurate_index(points):
    """Index of Z^3 in the group generated by Z^3 and the given exact q-points: the smallest supercell size."""
    from math import lcm

    den = lcm(*(d for _, d in points))
    gens = [[den if i == j else 0 for j in range(3)] for i in range(3)]
    gens += [[n * (den // d) for n in num] for num, d in points]
    b = _hnf_rows(gens)
    return den**3 // (b[0, 0] * b[1, 1] * b[2, 2]), den, b


def commensurate_supercell(qpoints, cell=None, *, max_denominator=64):
    """The smallest integer supercell matrix ``M`` (rows: supercell vectors in units of the input cell's) with
    ``M @ q`` integral for every scaled wave vector ``q`` given.

    Its determinant is the order of the group the points generate modulo reciprocal lattice vectors, so the cell is
    also commensurate with every integer multiple of each point, including ``-q``. For q = (1, 2, 1)/5 that is 5, not
    the 125 of a diagonal 5 x 5 x 5 cell. With ``cell`` (rows: the input cell's vectors in Angstrom), the result is
    Minkowski-reduced: the same superlattice with the shortest vectors. The basis is constructed with exact
    integers before any geometric reduction. A matrix outside the range of int64 raises ``ValueError``.
    """
    points = _rational_qpoints(qpoints, max_denominator)
    index, den, b = _commensurate_index(points)
    # B is upper triangular with positive diagonal. Solve B M^T = den I
    # in Python integers so even a very large common denominator is exact.
    mt = den * np.eye(3, dtype=object)
    for i in (2, 1, 0):
        for j in range(i + 1, 3):
            mt[i] -= b[i, j] * mt[j]
        assert not np.any(mt[i] % b[i, i])
        mt[i] //= b[i, i]
    m = mt.T
    assert m[0, 0] * m[1, 1] * m[2, 2] == index
    if cell is not None:
        from ase.geometry.minkowski_reduction import minkowski_reduce

        _, op = minkowski_reduce(m.astype(float) @ np.asarray(cell, dtype=float))
        m = np.asarray(op, dtype=object) @ m
        if np.linalg.det(op) < 0:
            m = -m
    for num, d in points:
        assert not np.any((m @ np.array(num, dtype=object)) % d)
    try:
        return m.astype(np.int64)
    except OverflowError as exc:
        raise ValueError("commensurate supercell matrix exceeds int64") from exc


@dataclass
class CommensurateSupercell:
    """One supercell of a :class:`CommensuratePhonons` plan: ``matrix`` (rows: supercell vectors in units of the
    input cell's), its ``size`` (determinant, input cells) and the indices of the requested q-points it serves."""

    matrix: np.ndarray
    size: int
    qpoints: list


@dataclass
class CommensuratePhononResult:
    """Phonon energies at the requested wave vectors.

    ``energies`` has shape (q-points, 3N), in eV, sorted, with ASE's signed convention for unstable modes (negative
    for an imaginary frequency). ``modes`` (only with ``modes=True``) has shape (q-points, 3N, N, 3): Cartesian
    displacement patterns in the cell-periodic convention of :meth:`dynamical_matrix`, normalised to unit mass norm.
    ``supercells`` is the plan that was run. ``evaluations`` counts displaced structures and ``atoms_evaluated``
    their atoms. ``hermitian_error`` is the largest ``|D - D^H| / |D|`` over the computed points before the
    Gamma projection and symmetrisation (finite-displacement noise that vanishes for exact force constants).
    """

    atoms: object
    qpoints: np.ndarray
    energies: np.ndarray
    supercells: list
    evaluations: int
    atoms_evaluated: int
    hermitian_error: float
    modes: np.ndarray | None = None
    equivalent: np.ndarray | None = field(default=None, repr=False)
    _dynamical: dict = field(default_factory=dict, repr=False)

    def thermochemistry(self, temperature, *, weights=None, potentialenergy=0., formula_units=1,
                        imaginary="raise", zero_cutoff=1.e-7):
        """Sum a quadrature mesh of commensurate q-points at temperatures in K.

        Supply relative q-point weights for a reduced mesh. The default
        gives every requested point equal weight. Use a Brillouin-zone
        quadrature mesh, as a band path generally samples a different
        distribution. The default gives the vibrational contribution.
        Pass the static input cell energy in eV to include it. See
        :func:`turbomace.thermochemistry.crystal_thermo`.
        """
        from .thermochemistry import crystal_thermo

        return crystal_thermo(self.energies, temperature, weights=weights, potentialenergy=potentialenergy,
                              formula_units=formula_units, imaginary=imaginary, zero_cutoff=zero_cutoff)

    def dynamical_matrix(self, index):
        """The mass-weighted dynamical matrix (eV / Angstrom^2 / amu) of requested point ``index`` (computed
        directly, not by symmetry): ``sum_R Phi(a 0, b R) exp(-2 pi i q.R) / sqrt(m_a m_b)``, the lattice-vector
        convention of ASE before 3.30."""
        if index not in self._dynamical:
            raise KeyError(f"q-point {index} was obtained by symmetry from q-point {int(self.equivalent[index])}")
        return self._dynamical[index].copy()


class CommensuratePhonons:
    """Phonons at a few commensurate wave vectors, each from the smallest supercell that contains its phases.

    A diagonal ``supercell=(n, n, n)`` serves every point of an n x n x n grid. A single point q = p/n needs only a
    cell of n input cells (:func:`commensurate_supercell`), and its multiples, including ``-q``, come with it. This
    plans the supercells for a requested set, displaces each atom of one input cell by ``+-delta`` along x, y and z
    in every supercell, and Fourier-transforms the force constants at the requested points. At a commensurate point
    that is the exact harmonic dynamical matrix, up to the finite displacement: there is no interpolation.

    Parameters
    ----------
    model : TurboMACE or path-like
        The potential (anything with TurboMACE's ``compute``).
    delta : float
        Two-point displacement in Angstrom (default 0.01).
    plan : {"auto", "nondiagonal", "diagonal"}
        ``"nondiagonal"`` groups the points into the fewest atoms in total: a point joins another's cell when one
        cell for both is no larger than the two. ``"diagonal"`` uses one diagonal cell commensurate with every point
        (the plan of :class:`Phonons`). ``"auto"`` (default) takes whichever of the two evaluates fewer atoms.
    symmetry : bool
        Use the crystal's symmetry (default True). One point is computed per set of points related by rotations and
        time reversal, and the others get its energies (not with ``modes=True``). In each supercell, only displacements
        that its symmetry does not relate are evaluated, as with ``symmetry=True`` in :class:`Phonons`. Rotations that
        exchange isotopes relate displacements but not points.
    symprec : float
        Largest distance in Angstrom between an atom and the image that an operation maps onto it (default 1e-5).
    acoustic : bool
        Impose the translational sum rule on each supercell's force constants (default True). At Gamma also
        project out the mass-weighted translations on both sides of the dynamical matrix to preserve the three
        zero modes through symmetrisation.
    max_atoms : int
        Atoms per native ``compute`` call (default 3000).
    max_denominator : int
        Largest denominator of a requested coordinate (default 64). The supercells and phases use the resulting
        fractions modulo reciprocal lattice vectors. Coordinates must agree with the fractions to within 1e-8.

    Notes
    -----
    The input cell must be periodic, unconstrained, and relaxed with the same model. The polar non-analytic
    correction is zero at every point a supercell contains except Gamma, so these energies are complete for
    q != 0; for the direction-dependent Gamma limit use :meth:`PhononResult.gamma_limit`. The energies are those
    at the requested points only: for a smooth band structure or a DOS on a dense mesh, use :class:`Phonons`, whose
    force constants interpolate anywhere.
    """

    def __init__(self, model, *, delta=0.01, plan="auto", symmetry=True, symprec=1e-5, acoustic=True, max_atoms=3000,
                 max_denominator=64):
        from .model import resolve_potential

        if plan not in ("auto", "nondiagonal", "diagonal"):
            raise ValueError('plan must be "auto", "nondiagonal" or "diagonal"')
        if not (isinstance(delta, (int, float)) and np.isfinite(delta) and delta > 0):
            raise ValueError("delta must be a positive finite number")
        _check_symprec(symprec)
        for name, value in (("max_atoms", max_atoms), ("max_denominator", max_denominator)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.model = resolve_potential(model, "CommensuratePhonons", needs=("compute",))
        self.delta, self.plan_kind, self.symmetry, self.acoustic = float(delta), plan, bool(symmetry), bool(acoustic)
        self.symprec = float(symprec)
        self.max_atoms, self.max_denominator = int(max_atoms), int(max_denominator)

    def _operations(self, atoms):
        from ._displacement_symmetry import crystal_operations

        if not self.symmetry:
            return None
        reference = (getattr(self.model, "models", None) or [self.model])[0]
        return crystal_operations(atoms, model=reference, symprec=self.symprec)

    def _classes(self, atoms, points, operations):
        """For each point, the index of the first equivalent point (rotations and time reversal), or itself."""
        inverses = np.eye(3, dtype=np.int64)[None]
        if operations is not None:
            masses = atoms.get_masses()  # they do not affect the forces, but the energies at a point
            keep = np.isclose(masses[operations.perm], masses).all(axis=1)
            inverses = np.unique(np.rint(np.linalg.inv(operations.integer[keep])).astype(np.int64), axis=0)
        keys = {}
        rep = []
        for i, (num, den) in enumerate(points):
            v = np.array(num, dtype=np.int64)
            orbit = set()
            for inv in inverses:
                w = v @ inv  # q' = q R^-1 (row vector)
                for s in (1, -1):
                    orbit.add((tuple(int(x) for x in (s * w) % den), den))
            hit = next((keys[o] for o in orbit if o in keys), None)
            if hit is None:
                keys[(tuple(int(x) for x in v % den), den)] = i
                rep.append(i)
            else:
                rep.append(hit)
        return np.array(rep)

    def plan(self, atoms, qpoints, *, modes=False):
        """The supercells :meth:`run` would use, and for each requested point the point it is computed at.

        The sizes count input cells, without constructing the atoms. For mixed denominators, check the sizes
        before running a diagonal plan, which takes the least common multiple along each axis.
        """
        points = _rational_qpoints(qpoints, self.max_denominator)
        return self._plan(atoms, points, modes, self._operations(atoms))

    def _plan(self, atoms, points, modes, operations):
        from math import gcd, lcm, prod

        from ._displacement_symmetry import displacement_count

        equivalent = (self._classes(atoms, points, operations) if self.symmetry and not modes
                      else np.arange(len(points)))
        needed = sorted(set(equivalent.tolist()))
        cell = np.asarray(atoms.cell.array, dtype=float)
        # Individual denominators can be small even when the volume of
        # the common diagonal cell exceeds int64. Keep its cost exact.
        diag = [lcm(*(d // gcd(n[k], d) for n, d in (points[i] for i in needed))) for k in range(3)]
        volume = prod(diag)

        def diagonal():
            if max(diag) > np.iinfo(np.int64).max:
                raise ValueError("diagonal supercell repeats exceed int64")
            return [CommensurateSupercell(np.diag(diag).astype(np.int64), volume, needed)]

        if self.plan_kind == "diagonal":
            return diagonal(), equivalent
        # a point in the cyclic group of another shares its cell; then merge two groups while one cell for both is
        # no larger than the two cells (greedy, for up to 64 groups: beyond that the gain rarely pays for the search)
        groups, orbits = [], []
        for i in sorted(needed, key=lambda i: -_commensurate_index([points[i]])[0]):
            hit = next((g for g, orbit in zip(groups, orbits) if points[i] in orbit), None)
            if hit is not None:
                hit.append(i)
                continue
            groups.append([i])
            orbits.append({_reduced([k * x for x in points[i][0]], points[i][1]) for k in range(points[i][1])})
        sizes = [_commensurate_index([points[g[0]]])[0] for g in groups]
        joint = {}

        def joined(a, b):
            key = (tuple(groups[a]), tuple(groups[b]))
            if key not in joint:
                joint[key] = _commensurate_index([points[i] for i in groups[a] + groups[b]])[0]
            return joint[key]

        while 1 < len(groups) <= 64:
            best = None
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    size = joined(a, b)
                    gain = sizes[a] + sizes[b] - size
                    if gain >= 0 and (best is None or (gain, -size) > (best[0], -best[3])):
                        best = (gain, a, b, size)
            if best is None:
                break
            _, a, b, size = best
            groups[a] = sorted(groups[a] + groups.pop(b))
            sizes[a] = size
            sizes.pop(b)
        smallest = [CommensurateSupercell(commensurate_supercell([_qpoint_row(points[i]) for i in g], cell,
                                                                 max_denominator=self.max_denominator),
                                          s, sorted(g)) for g, s in zip(groups, sizes)]

        def evaluated(cells):  # a small cell can have less symmetry and so more distinct displacements
            return sum(c.size * displacement_count(operations, c.matrix, len(atoms)) for c in cells)

        if self.plan_kind == "auto":
            cost = evaluated(smallest)
            # The diagonal needs at least one displacement. Skip building
            # its matrix if even this lower bound loses to the small cells.
            if volume <= cost:
                candidate = diagonal()
                if evaluated(candidate) <= cost:
                    return candidate, equivalent
        return smallest, equivalent

    def run(self, atoms, qpoints, *, modes=False):
        """Energies (and with ``modes=True`` displacement patterns) at the scaled wave vectors ``qpoints``."""
        from ase import units
        from ase.build import make_supercell

        from ._displacement_run import _inputs, _supercell_info
        from ._displacement_symmetry import displacement_symmetry

        (atoms,), _, _, _ = _inputs([atoms], "phonons", None)
        q = np.atleast_2d(np.asarray(qpoints, dtype=float))
        operations = self._operations(atoms)
        points = _rational_qpoints(q, self.max_denominator)
        cells, equivalent = self._plan(atoms, points, modes, operations)
        gamma = np.array([self.acoustic and den == 1 for _, den in points])
        n = len(atoms)
        masses = atoms.get_masses()
        frac0 = atoms.get_scaled_positions(wrap=False)
        prim = np.asarray(atoms.cell.array, dtype=float)
        every = [(b, axis, sign) for b in range(n) for axis in range(3) for sign in (1, -1)]
        jobs, layout = [], []
        for c, plan in enumerate(cells):
            if plan.size * n * 3 * np.dtype(float).itemsize > np.iinfo(np.intp).max:
                raise ValueError("supercell positions exceed the maximum array size")
            sc = make_supercell(atoms, plan.matrix.astype(float), order="cell-major", wrap=False)
            sc.info = _supercell_info(atoms.info, (plan.size,))
            # each supercell atom as (basis atom, integer translation in input cells)
            basis = np.arange(len(sc)) % n
            t = sc.positions @ np.linalg.inv(prim) - frac0[basis]
            trans = np.rint(t).astype(np.int64)
            if np.abs(t - trans).max() > 1e-6:
                raise RuntimeError("commensurate supercell: atoms are not at lattice translations of the input cell")
            ref = [int(np.flatnonzero(basis == b)[0]) for b in range(n)]
            reduced = displacement_symmetry(operations, plan.matrix, basis, trans, ref)
            layout.append((basis, trans, ref, reduced))
            for b, axis, sign in every if reduced is None else reduced.computed:
                d = sc.copy()
                d.positions[ref[b], axis] += sign * self.delta
                jobs.append((c, (b, axis, sign), d))
        structures = [job[-1] for job in jobs]
        if any(reduced is not None for *_, reduced in layout):
            structures.append(atoms)  # forces at rest: a supercell's are copies of the input cell's
        forces = self._forces(structures)
        evaluated = [{} for _ in cells]
        for (c, displacement, _), f in zip(jobs, forces):
            evaluated[c][displacement] = f
        # raw force constants per supercell: phi[c][b, axis, atom, beta] = -dF / du
        phi = [np.zeros((n, 3, len(layout[c][0]), 3)) for c in range(len(cells))]
        for c, (basis, _, _, reduced) in enumerate(layout):
            for b, axis, sign in every:
                f = (evaluated[c][b, axis, sign] if reduced is None
                     else reduced.forces((b, axis, sign), forces[-1][basis], evaluated[c].__getitem__))
                phi[c][b, axis] -= sign * f / (2 * self.delta)
        if self.acoustic:
            for c in range(len(cells)):
                basis, _, ref, _ = layout[c]
                total = phi[c].sum(axis=2)  # (n, 3, 3): should vanish
                for b in range(n):
                    phi[c][b, :, ref[b], :] -= total[b]
        inv_sqrt = np.repeat(masses ** -0.5, 3)
        dyn, herm = {}, 0.0
        for c, plan in enumerate(cells):
            basis, trans, ref, _ = layout[c]
            onehot = np.zeros((len(basis), n))
            onehot[np.arange(len(basis)), basis] = 1.0
            # Use the same reduced fractions as the planner. Forming the
            # phase from q + G loses precision for large reciprocal shifts.
            qs = np.asarray([_qpoint_row(points[i]) for i in plan.qpoints])
            d = np.zeros((len(qs), n, 3, n, 3), dtype=complex)
            for b in range(n):
                phase = np.exp(-2j * np.pi * (qs @ (trans - trans[ref[b]]).T))  # [q, supercell atom]
                d[:, b] = np.einsum("qa,ac,xay->qxcy", phase, onehot, phi[c][b], optimize=True)
            d = d.reshape(len(qs), 3 * n, 3 * n) * inv_sqrt[None, :, None] * inv_sqrt[None, None, :]
            for i, di in zip(plan.qpoints, d):
                scale = max(np.abs(di).max(), 1e-300)
                herm = max(herm, float(np.abs(di - di.conj().T).max() / scale))
                if gamma[i]:
                    # The real-space correction fixes row sums. The adjoint
                    # can reintroduce translation components from column
                    # sums at finite delta. Project both sides before averaging.
                    t = np.kron(np.sqrt(masses / masses.sum())[:, None], np.eye(3))
                    di = di - (di @ t) @ t.T
                    di -= t @ (t.T @ di)
                dyn[i] = (di + di.conj().T) / 2
        factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
        energies = np.zeros((len(q), 3 * n))
        vectors = np.zeros((len(q), 3 * n, n, 3), dtype=complex) if modes else None
        for i in range(len(q)):
            d = dyn[int(equivalent[i])]
            if modes:
                w2, u = np.linalg.eigh(d)
                vectors[i] = (inv_sqrt[:, None] * u).T.reshape(3 * n, n, 3)
            else:
                w2 = np.linalg.eigvalsh(d)
            energies[i] = factor * np.sign(w2) * np.sqrt(np.abs(w2))
        return CommensuratePhononResult(atoms=atoms, qpoints=q.copy(), energies=energies, supercells=cells,
                                        evaluations=len(jobs), atoms_evaluated=sum(len(j[-1]) for j in jobs),
                                        hermitian_error=herm, modes=vectors, equivalent=equivalent,
                                        _dynamical=dyn)

    def _forces(self, structures):
        out, batch, count = [], [], 0

        def flush():
            if not batch:
                return
            res = self.model.compute(batch, forces=True, stress=False, max_atoms=self.max_atoms)
            f = np.asarray(res["forces"], dtype=float)
            if f.shape != (sum(len(s) for s in batch), 3) or not np.isfinite(f).all():
                raise ValueError("CommensuratePhonons needs finite forces for every displaced structure")
            offsets = np.cumsum([0] + [len(s) for s in batch])
            out.extend(f[a:b] for a, b in zip(offsets[:-1], offsets[1:]))

        for s in structures:
            if batch and count + len(s) > self.max_atoms:
                flush()
                batch, count = [], 0
            batch.append(s)
            count += len(s)
        flush()
        return out


def _qpoint_row(point):
    num, den = point
    return [x / den for x in num]
