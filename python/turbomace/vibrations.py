"""Native batched finite-displacement forces with ASE vibrational analysis."""

from dataclasses import dataclass, field

import numpy as np

from ._displacement_evaluation import DisplacementStats
from ._displacement_run import _check_symprec, run_displacements, validate_settings
from ._simulation import _SimulationConfig

__all__ = ["Vibrations", "VibrationResult", "VibrationStats"]


@dataclass
class VibrationStats(DisplacementStats):
    """Native compute submissions, cache hits and force-evaluation time for one run."""


@dataclass
class VibrationResult:
    """One input's energy and self-contained ASE normal-mode data.

    ``atoms`` is a copy with equilibrium energy/raw forces in a single-point
    calculator. ``energy`` is in eV; failed calculations contain no usable modes.
    Imaginary energies and frequencies remain complex. No modes are discarded.
    ``coloring_error`` is set only with ``coloring_hops``: the largest difference in eV/Angstrom^2 between raw force
    constants from grouped displacements and the same ones evaluated alone, for one atom of each element.
    """

    atoms: object
    energy: float
    failed: bool = False
    error: str | None = None
    coloring_error: float | None = None
    _data: object = field(default=None, repr=False)

    def _require_data(self):
        if self.failed or self._data is None:
            raise RuntimeError(f"vibration calculation failed: {self.error or 'incomplete result'}")
        return self._data

    def get_energies(self):
        """Return harmonic mode energies in eV, retaining imaginary modes."""
        return self._require_data().get_energies().copy()

    def mode_error_bound(self, reference, *, iterations=8):
        """Bound differences of ordered signed squared mode energies (eV²).

        Compare with another VibrationResult at identical geometry, masses
        and active directions. The bound also holds after a common orthogonal
        projection in mass-weighted coordinates, as in get_internal_energies.
        Use its ``intervals`` and ``uncertain`` on either result's energies.
        Use up to ``iterations`` positive weight updates to tighten the bound.
        Set ``iterations=0`` to use the largest unweighted row sum.
        """
        from ._mode_error import vibration_bound

        if not isinstance(reference, VibrationResult):
            raise TypeError("reference must be a VibrationResult")
        return vibration_bound(self, reference, iterations=iterations)

    def harmonic_thermo(self, temperature, **options):
        """Return harmonic properties for the calculated modes at one or more temperatures (K).

        Uses this result's equilibrium energy in eV. For mode policies
        see :func:`turbomace.thermochemistry.harmonic_thermo`. No rigid
        translations or rotations are projected from the spectrum.
        """
        from .thermochemistry import harmonic_thermo

        return harmonic_thermo(self.get_energies(), temperature, potentialenergy=self.energy, **options)

    def harmonic_tst(self, saddle, temperature, **options):
        """Rate from this minimum to a saddle with the same active coordinates.

        Both results must use the same model, settings and atom order.
        The static barrier is computed from their energies. See
        :func:`turbomace.thermochemistry.harmonic_tst` for the remaining
        options and the treatment of rigid and imaginary modes.
        """
        from ._constrained_vibrations import ConstrainedVibrationsData, free_bases
        from .thermochemistry import harmonic_tst

        def active(result):
            data = result._require_data()
            ix = data.indices if isinstance(data, ConstrainedVibrationsData) else data.get_indices()
            bases = free_bases(result.atoms)
            return np.sort(ix), np.asarray([bases[i] @ bases[i].T for i in sorted(ix)])

        if not isinstance(saddle, VibrationResult):
            raise TypeError("saddle must be a VibrationResult")
        i, left = active(self)
        j, right = active(saddle)
        a, b = self.atoms, saddle.atoms
        if (not np.array_equal(a.numbers, b.numbers) or not np.array_equal(a.get_masses(), b.get_masses())
                or not np.array_equal(a.pbc, b.pbc) or not np.array_equal(a.cell.array, b.cell.array)
                or not np.array_equal(i, j) or not np.allclose(left, right, atol=1.e-12, rtol=0)):
            raise ValueError("minimum and saddle need matching species, masses, cell and active coordinates")
        return harmonic_tst(self.get_energies(), saddle.get_energies(), temperature,
                            barrier=saddle.energy - self.energy, **options)

    def get_frequencies(self):
        """Return mode frequencies in cm^-1, retaining imaginary modes."""
        return self._require_data().get_frequencies().copy()

    def get_internal_energies(self):
        """Return signed internal mode energies (eV) for a free molecule.

        Project rigid translations and rotations from the mass-weighted
        Hessian. Requires a field-free isolated molecule with every atom
        displaced. Negative values identify imaginary internal modes.
        """
        from .thermochemistry import _internal_energies

        return _internal_energies(self.atoms, self._require_data())

    def ideal_gas_thermo(self, temperature, **options):
        """Return ideal-gas properties after projecting out rigid motion.

        Uses this result's equilibrium energy in eV. Temperatures are
        in K and pressures in Pa. Set the molecule's symmetry number and
        spin as in :func:`turbomace.thermochemistry.ideal_gas_thermo`.
        """
        from .thermochemistry import ideal_gas_thermo

        return ideal_gas_thermo(self.atoms, self.get_internal_energies(), temperature,
                                potentialenergy=self.energy, **options)

    def get_modes(self, all_atoms=False):
        """Return Cartesian modes; optionally include zero rows for frozen atoms."""
        return self._require_data().get_energies_and_modes(all_atoms=all_atoms)[1].copy()

    def get_ir_intensities(self, becs, units="km/mol"):
        """Infrared intensities of the modes from Born effective charges.

        ``becs`` is ``(N, 3, 3)`` with ``becs[i, a, b] = dF_{i,b}/dE_a`` (``compute(atoms, response=True)["becs"]``, or
        ``calc.get_property("becs")``), for all N atoms of the structure, at the equilibrium geometry. The intensity of
        mode ``n`` is ``|dmu/dQ_n|^2`` with ``dmu_a/dQ_n = sum_{i,b} Z[i, a, b] u_n[i, b]`` for the mode displacements
        ``u_n`` (``get_modes(all_atoms=True)``: ASE's modes are displacements, the eigenvectors of the mass-weighted
        Hessian divided by the square root of the masses) in ``units`` ``"km/mol"`` (default) or ``"e^2/amu"``
        (1 e^2/amu = 974.87 km/mol; a Born charge in e, a displacement in Angstrom). Imaginary modes give their
        value as for the real ones; the three translations come out ~0 for a neutral cell (the acoustic sum rule)."""
        modes = self.get_modes(all_atoms=True)
        z = np.asarray(becs, dtype=float)
        if z.shape != (modes.shape[1], 3, 3):
            raise ValueError(f"becs must have shape ({modes.shape[1]}, 3, 3), got {z.shape}")
        modes = modes.real
        masses = np.asarray(self.atoms.get_masses(), dtype=float)
        norm = np.sqrt(np.einsum("i,nib,nib->n", masses, modes, modes))  # displacements per unit Q: sum m u^2 = 1
        modes = modes / np.where(norm > 0, norm, 1.0)[:, None, None]
        dmu = np.einsum("iab,nib->na", z, modes)
        inten = (dmu ** 2).sum(axis=1)
        if units == "e^2/amu":
            return inten
        if units == "km/mol":
            return inten * 974.8742
        raise ValueError("units must be 'km/mol' or 'e^2/amu'")

    def to_ase(self):
        """Return an independent public ASE VibrationsData object.

        For a structure with partly constrained atoms (FixCartesian, FixedPlane, FixedLine) its Hessian is the
        free-direction Hessian in Cartesian coordinates: the same modes, plus one zero-energy mode per constrained
        direction of a vibrated atom (ASE's VibrationsData has no notion of partial constraints)."""
        from copy import deepcopy
        data = self._require_data()
        return data.to_ase() if hasattr(data, "to_ase") else deepcopy(data)


class Vibrations(_SimulationConfig):
    """Reusable, read-only vibration settings, matching Relaxation and MD.

    Parameters
    ----------
    model : TurboMACE or path-like
        Loaded native model, or a model path loaded lazily once.
    delta : float
        Positive displacement in Angstrom (default 0.01).
    nfree : {2, 4}
        Central finite-difference stencil, evaluated and assembled by ASE.
    method : {"standard", "Frederiksen"}
        ASE's force correction convention (default "standard").
    max_atoms : int or None
        Atom target per native batch; an oversized geometry runs alone.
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
        Use point symmetry in an isolated molecule or space-group symmetry in a fully
        periodic cell to reconstruct equivalent forces for either stencil. Requires all
        atoms active and no constraints. Off by default.
    symprec : float
        Site matching tolerance in Angstrom. Keep small compared to the displacement.

    Model calls sharing a native model must run sequentially. Requires ASE and
    PyTorch. Inputs are not relaxed automatically; check displacement convergence
    for the model's precision and radial settings before using thermochemistry.
    """

    _run_options = frozenset(("indices", "return_stats", "checkpoint_dir"))
    _hip_host_compute = True
    _stats_type = VibrationStats
    _result_type = VibrationResult

    def __init__(self, model, *, delta=0.01, nfree=2, method="standard", max_atoms=None, max_batch=None, coloring=False,
                 coloring_hops=None, symmetry=False, symprec=1e-5):
        validate_settings(delta, max_atoms, max_batch, method, coloring, coloring_hops)
        if isinstance(nfree, (bool, np.bool_)) or nfree not in (2, 4):
            raise ValueError("nfree must be 2 or 4")
        if not isinstance(symmetry, (bool, np.bool_)):
            raise ValueError("symmetry must be a boolean")
        _check_symprec(symprec)
        self._configure(model, dict(delta=float(delta), nfree=int(nfree), method=method,
                                    symmetry=bool(symmetry), symprec=float(symprec),
                                    max_atoms=max_atoms, max_batch=max_batch, coloring=bool(coloring),
                                    coloring_hops=None if coloring_hops is None else int(coloring_hops), domains=None))

    def run(self, structures, *, indices=None, return_stats=False, checkpoint_dir=None):
        """Calculate modes for fresh inputs, returning one result or an ordered list.

        ``indices`` selects the same atom indices in each input; by default all
        atoms not fixed by constraints are active. FixAtoms removes atoms;
        FixCartesian, FixedPlane and FixedLine keep an atom's free directions
        only: it is displaced along them and has one mode per free direction.
        Other constraints and overlap with fixed atoms are rejected.
        ``return_stats`` returns ``(results, stats)``.
        ``checkpoint_dir`` retains validated native force records for resume;
        changing the model, input or physical settings requires a new directory.
        Temporary ASE caches are isolated and removed before this method returns.
        """
        return run_displacements(self, structures, kind="vibrations", indices=indices,
                                 return_stats=return_stats, checkpoint_dir=checkpoint_dir)
