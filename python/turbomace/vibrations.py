"""Native batched finite-displacement forces with ASE vibrational analysis."""

from dataclasses import dataclass, field

import numpy as np

from ._displacement_evaluation import DisplacementStats
from ._displacement_run import run_displacements, validate_settings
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
    """

    atoms: object
    energy: float
    failed: bool = False
    error: str | None = None
    _data: object = field(default=None, repr=False)

    def _require_data(self):
        if self.failed or self._data is None:
            raise RuntimeError(f"vibration calculation failed: {self.error or 'incomplete result'}")
        return self._data

    def get_energies(self):
        """Return harmonic mode energies in eV, retaining imaginary modes."""
        return self._require_data().get_energies().copy()

    def get_frequencies(self):
        """Return mode frequencies in cm^-1, retaining imaginary modes."""
        return self._require_data().get_frequencies().copy()

    def get_modes(self, all_atoms=False):
        """Return Cartesian modes; optionally include zero rows for frozen atoms."""
        return self._require_data().get_energies_and_modes(all_atoms=all_atoms)[1].copy()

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

    Model calls sharing a native model must run sequentially. Requires ASE and
    PyTorch. Inputs are not relaxed automatically; check displacement convergence
    for the model's precision and radial settings before using thermochemistry.
    """

    _run_options = frozenset(("indices", "return_stats", "checkpoint_dir"))
    _hip_host_compute = True
    _stats_type = VibrationStats
    _result_type = VibrationResult

    def __init__(self, model, *, delta=0.01, nfree=2, method="standard", max_atoms=None, max_batch=None):
        validate_settings(delta, max_atoms, max_batch, method)
        if isinstance(nfree, (bool, np.bool_)) or nfree not in (2, 4):
            raise ValueError("nfree must be 2 or 4")
        self._configure(model, dict(delta=float(delta), nfree=int(nfree), method=method,
                                    max_atoms=max_atoms, max_batch=max_batch, domains=None))

    def run(self, structures, *, indices=None, return_stats=False, checkpoint_dir=None):
        """Calculate modes for fresh inputs, returning one result or an ordered list.

        ``indices`` selects the same atom indices in each input; by default all
        atoms not fixed by constraints are active. FixAtoms removes atoms;
        FixCartesian, FixedPlane and FixedLine keep an atom's free directions
        only: it is displaced along them and has one mode per free direction
        (#431). Other constraints and overlap with fixed atoms are rejected.
        ``return_stats`` returns ``(results, stats)``.
        ``checkpoint_dir`` retains validated native force records for resume;
        changing the model, input or physical settings requires a new directory.
        Temporary ASE caches are isolated and removed before this method returns.
        """
        return run_displacements(self, structures, kind="vibrations", indices=indices,
                                 return_stats=return_stats, checkpoint_dir=checkpoint_dir)
