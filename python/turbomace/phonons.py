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

    def band_structure(self, qpoints, modes=False, verbose=False):
        """Return energies (and optionally modes) at scaled reciprocal coordinates."""
        return self._require_analysis().band_structure(qpoints, modes=modes, verbose=verbose)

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

        from .embedding import ALIASES, system_value
        from .units import hbar

        self._require_analysis()
        atoms = self.atoms
        charge = system_value(atoms.info, ("total_charge", *ALIASES["total_charge"]), 0.0)
        if not atoms.pbc.all() or float(charge) != 0.0:
            raise ValueError("gamma_limit requires a neutral, fully periodic input cell")
        volume = atoms.cell.volume
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("gamma_limit requires a positive finite cell volume")
        masses = atoms.get_masses()
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("gamma_limit requires positive finite atomic masses")

        def real_array(value, shape, name):
            value = np.asarray(value)
            if (value.shape != shape or not np.issubdtype(value.dtype, np.number)
                    or np.iscomplexobj(value) or not np.isfinite(value).all()):
                raise ValueError(f"{name} must be a finite real array with shape {shape}")
            return value.astype(float, copy=False)

        direction = real_array(direction, (3,), "direction")
        scale = np.abs(direction).max()
        if scale == 0:
            raise ValueError("direction must be nonzero")
        q = direction / scale  # only the direction enters the ratio
        z = real_array(becs, (len(atoms), 3, 3), "becs")
        if np.any(np.abs(z.sum(axis=0)) > 1e-5):
            raise ValueError("becs must obey the acoustic sum rule (sum over atoms within 1e-5 e)")
        eps = real_array(dielectric, (3, 3), "dielectric")
        if not np.allclose(eps, eps.T, rtol=1e-8, atol=1e-10):
            raise ValueError("dielectric must be symmetric")
        eps = (eps + eps.T) / 2
        if np.linalg.eigvalsh(eps)[0] <= 0:
            raise ValueError("dielectric must be positive definite")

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

    def get_band_structure(self, path, modes=False, verbose=False):
        """Return ASE BandStructure for an ASE BandPath, optionally with modes."""
        return self._require_analysis().get_band_structure(path, modes=modes, verbose=verbose)

    def get_dos(self, kpts=(10, 10, 10), indices=None, verbose=False):
        """Return ASE RawDOSData in eV, optionally projected onto selected atoms.

        Projection requires an ASE implementation that honors ``indices``; older
        releases accepting but ignoring it raise NotImplementedError here.
        """
        import inspect
        from ase.spectrum.dosdata import RawDOSData

        analysis = self._require_analysis()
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

    Requires ASE and PyTorch. Cells must be fully periodic and unconstrained.
    The N-cell supercell carries the total charge N q and the spin multiplicity
    N (M - 1) + 1 of the cell's q and M (#431). No automatic relaxation is done.
    """

    _run_options = frozenset(("return_stats", "checkpoint_dir"))
    _hip_host_compute = True
    _stats_type = PhononStats
    _result_type = PhononResult

    def __init__(self, model, *, supercell, delta=0.01, method="Frederiksen", symmetrize=3,
                 acoustic=True, use_mean_minimum_images=False, max_atoms=None, max_batch=None):
        validate_settings(delta, max_atoms, max_batch, method)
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
                                    max_atoms=max_atoms, max_batch=max_batch, domains=None))

    def run(self, structures, *, return_stats=False, checkpoint_dir=None):
        """Calculate independent phonon results in input order.

        Accept one ASE Atoms or an iterable. ``return_stats`` also returns native
        submission statistics. ``checkpoint_dir`` retains validated force records
        and resumes missing jobs; physical settings and inputs must match.
        Returned band/DOS operations do not require the temporary ASE cache.
        """
        return run_displacements(self, structures, kind="phonons", return_stats=return_stats,
                                 checkpoint_dir=checkpoint_dir)
