"""Versioned configuration of a path-integral run.

Everything that defines the sampled ensemble and the trajectory is recorded: the model's identity, the bead count,
temperatures, timestep, masses, cells and periodicity, the thermostat, the seed and noise policy, the structure
ids, the bias (and the PLUMED inputs and versions), and the output and checkpoint cadence. A checkpoint stores it,
and a restart refuses a configuration that would change the ensemble or the noise (:meth:`PIMDConfig.mismatches`);
the run length and the output cadence may change.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

__all__ = ["CONFIG_SCHEMA", "CONFIG_VERSION", "PIMDConfig", "array_digest", "model_identity"]

CONFIG_SCHEMA = "turbomace.pimd.config"
CONFIG_VERSION = 3

# fields a restart must keep: they define the ensemble, the dynamics or the noise
_FIXED = ("beads", "temperature", "timestep", "thermostat", "seed", "noise", "structure_ids", "numbers", "masses",
          "cells", "pbc", "model", "bias", "dispersion", "walker_inputs",
          "beads_in_trajectory",  # the frame files' layout
          "initial_beads", "freeze_centroid",  # digests of the starting paths and frozen-coordinate masks
          "sampling_masses",  # digest of the momenta's own masses
          "mode_state", "combine_thermostat", "free_ring", "splitting",  # the free ring-polymer step and the order of a step's parts
          "cayley_half_step",  # of BCOCB with the Cayley step: None in checkpoints with Cayley steps over dt/2 (#1065)
          "constrain_centroid",  # the centroid's collective-variable constraint
          "contraction",  # ring-polymer contraction of a correction: P2 and the full model
          "path_integral", "omega_max", "fd_epsilon",  # the spring frequencies: Trotter or Eco and its cutoff
          "kinetic_cv_tensors",  # the frame files' kinetic-energy tensors
          "fixed",  # digest of the fixed coordinates (FixAtoms, FixCartesian)
          "log_stress",  # the model's strain derivative at every step
          "barostat",  # the path-integral barostat
          "exchange",  # replica exchange: its interval, kind and groups
          "fix_com")  # the structure ids with a fixed centroid centre of mass (FixCom)
# ``frequencies`` (the Eco tables a run fitted) is not compared: a restart takes the saved tables instead of fitting
# again, since a refit need not reproduce them bit for bit on another machine (turbomace.pimd.eco)


def array_digest(*arrays) -> str:
    """SHA-256 of the bytes of float64/int64 arrays (for masses, cells and atomic numbers in the config)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def model_identity(tm) -> dict:
    """Identity of the model: class, device, precision, radial mode, cutoff, elements and a SHA-256 of the program
    (metadata, ops and weights) for a :class:`turbomace.TurboMACE`. For a stand-in record class, cutoff
    and any explicit checkpoint fingerprint.
    A spline table can fall back to the exact radial function when it exceeds the memory budget."""
    out = {"class": type(tm).__name__, "r_max": float(tm.r_max)}
    program = getattr(tm, "program", None)
    if program is None:
        if getattr(tm, "checkpoint_fingerprint", None) is not None:
            from .._displacement_store import model_identity as fingerprint

            out["fingerprint_sha256"] = fingerprint(tm)
        return out
    h = hashlib.sha256()
    h.update(json.dumps({"meta": program.meta, "ops": [o.to_json() for o in program.ops]}, sort_keys=True,
                        default=str).encode())
    for name in sorted(program.tensors):
        a = np.ascontiguousarray(program.tensors[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    out.update(device=str(tm.device), precision=getattr(tm, "precision", "fp64"), radial=getattr(tm, "radial", None),
               spline_tol=getattr(tm, "spline_tol", None), atomic_numbers=list(getattr(tm, "atomic_numbers", [])),
               program_sha256=h.hexdigest())
    if out["radial"] == "spline":
        out["spline_mem_budget"] = getattr(tm, "spline_mem_budget", None)
        if getattr(tm, "_metal_auto_budget", False):
            out["metal_auto_budget"] = True  # different cubic limit even for the same public byte count
    return out


def _legacy_model(version, sampled, candidate):
    """Are the only differences settings that older records omitted? Check the endpoint in that case."""
    added = ("spline_mem_budget", "metal_auto_budget", "fingerprint_sha256")
    return (version < 3 and sampled != candidate
            and sampled == {k: v for k, v in candidate.items() if k not in added})


def dispersion_identity(tm):
    """The resolved additive correction (including numerical cutoffs), apart from walker-specific charges."""
    disp = getattr(tm, "dispersion", None)
    if disp is None:
        return None
    return dict(model=disp.model, parameters=disp.resolved_parameters, ewald=disp.ewald, skin=disp.skin)


def _versions():
    import platform

    import torch

    from .. import __version__

    return {"turbomace": __version__, "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version()}


@dataclass
class PIMDConfig:
    """Configuration record of :func:`turbomace.pimd.pimd` (JSON through :meth:`to_dict`)."""

    beads: int
    temperature: list
    timestep: float
    thermostat: Optional[dict]
    seed: int
    structure_ids: list
    numbers: str
    masses: str
    cells: str
    pbc: list
    n_atoms: list
    model: dict
    init: str = "classical"
    skin: float = 1.0
    steps: int = 0
    log_interval: int = 10
    trajectory_interval: int = 0
    beads_in_trajectory: bool = False
    checkpoint_interval: int = 0
    bias: Optional[dict] = None
    initial_beads: Optional[str] = None
    free_ring: str = "exact"
    splitting: str = "obabo"
    cayley_half_step: Optional[str] = None
    sampling_masses: Optional[str] = None
    freeze_centroid: Optional[str] = None
    constrain_centroid: Optional[dict] = None
    contraction: Optional[dict] = None
    path_integral: str = "trotter"
    omega_max: Optional[float] = None
    fd_epsilon: Optional[float] = None
    frequencies: Optional[list] = None
    kinetic_cv_tensors: bool = False
    fixed: Optional[str] = None
    log_stress: bool = False
    barostat: Optional[dict] = None
    exchange: Optional[dict] = None
    fix_com: Optional[list] = None
    dispersion: Optional[dict] = None
    walker_inputs: Optional[list] = None
    noise: str = "counter-based (structure id, mode, atom, step)"
    units: str = "Angstrom, eV, amu, fs (timestep), K"
    versions: dict = field(default_factory=_versions)
    schema: str = CONFIG_SCHEMA
    version: int = CONFIG_VERSION
    mode_state: bool = False
    combine_thermostat: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PIMDConfig":
        if d.get("schema") != CONFIG_SCHEMA:
            raise ValueError(f"not a path-integral configuration (schema {d.get('schema')!r})")
        version = int(d.get("version", 1))
        if version > CONFIG_VERSION:
            raise ValueError(f"configuration version {d['version']} is newer than this TurboMACE reads "
                             f"({CONFIG_VERSION})")
        if version >= 2 and not {"dispersion", "walker_inputs"}.issubset(d):
            raise ValueError(f"version-{version} PIMD configuration is missing dispersion or walker input provenance")
        if version >= 3:
            for model in (d["model"], (d.get("contraction") or {}).get("full", {})):
                if model.get("radial") == "spline" and "spline_mem_budget" not in model:
                    raise ValueError("version-3 PIMD configuration is missing the spline memory budget")
        return cls(**{**d, "version": version})

    def mismatches(self, other: "PIMDConfig") -> list:
        """Names of the fields that differ and that a restart must keep."""
        a, b = self.to_dict(), other.to_dict()
        return [k for k in _FIXED if json.dumps(a[k], sort_keys=True) != json.dumps(b[k], sort_keys=True)]

    def _restart_checks(self, other: "PIMDConfig"):
        """Return incompatible fields and whether the saved endpoint must be checked before continuing."""
        bad = self.mismatches(other)
        # Version 1 recorded corrections and walker inputs in the contraction alone.
        replay = self.version < 2 and self.contraction is None
        if self.version < 2:
            bad = [k for k in bad if k not in ("dispersion", "walker_inputs")]
        if _legacy_model(self.version, self.model, other.model):
            bad.remove("model")
            replay = True
        if self.contraction and other.contraction:
            old, new = self.contraction, other.contraction
            if (_legacy_model(self.version, old.get("full"), new["full"])
                    and dict(old, full=new["full"]) == new):
                bad.remove("contraction")
                replay = True
        return bad, replay
