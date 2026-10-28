"""Optional native CUDA D3(BJ)/D4 corrections, in the same call as MACE.

Public geometry and cutoffs use Angstrom. Damping parameters retain the
published atomic-unit convention (in particular, ``a2`` is in bohr).
"""

from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from numbers import Real
from types import MappingProxyType
from typing import Mapping, Optional

import numpy as np

_BOHR = 0.5291772105638411
_D3_FIELDS = ("s6", "s8", "a1", "a2", "s9", "alp")
_D4_FIELDS = _D3_FIELDS + ("ga", "gc", "wf")


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


@lru_cache(maxsize=2)
def _methods(model):
    filename = "d3bj_methods.json" if model == "d3" else "d4_methods.json"
    return json.loads(files("turbomace").joinpath("data", "dispersion", filename).read_text())


def _method_key(name, model):
    # Match the pinned tables' byte-oriented ASCII normalization.
    raw = name.encode("utf-8")
    raw = raw.replace(b"-", b"") if model == "d3" else raw.split(b"/", 1)[0]
    out, quote = bytearray(raw), 0
    for index, byte in enumerate(raw):
        if not quote and byte in (34, 39):
            quote = byte
        elif quote and byte == quote:
            quote = 0
        elif not quote and 65 <= byte <= 90:
            out[index] = byte + 32
    return bytes(out).rstrip(b" ").decode("utf-8")


@dataclass(frozen=True)
class Dispersion:
    """Configure an additive CUDA dispersion correction.

    ``model`` is ``"d3"`` (BJ damping) or ``"d4"``. Supply a functional
    ``method``, or a complete ``parameters`` mapping in atomic units. With a
    method, ``atm=None`` selects False for D3 and True for D4. Explicit
    parameters include their own ``s9`` and cannot be mixed with ``atm``.

    ``cutoff`` optionally overrides ``cn``, ``disp2`` and ``disp3`` in
    Angstrom; ``skin`` is also in Angstrom. D4 ``charge=None`` takes explicit
    per-system charges supplied at evaluation, or zero. An explicit scalar
    charge fixes the charge of every system and rejects conflicting inputs.
    ASE supplies charges from ``atoms.info['total_charge']`` or ``['charge']``;
    atomic initial charges are not interpreted as a total charge. D4 accepts
    only fully periodic or fully nonperiodic systems.
    """

    model: str = "d3"
    method: Optional[str] = None
    atm: Optional[bool] = None
    parameters: Optional[Mapping[str, float]] = None
    cutoff: Optional[Mapping[str, float]] = None
    skin: float = 0.5
    charge: Optional[float] = None
    ewald: str = "upstream"
    _resolved: Mapping[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.model not in ("d3", "d4"):
            raise ValueError("dispersion model must be 'd3' or 'd4'")
        if self.atm is not None and not isinstance(self.atm, bool):
            raise ValueError("atm must be True, False or None")
        if self.ewald not in ("upstream", "converged"):
            raise ValueError("ewald must be 'upstream' or 'converged'")
        skin = _finite(self.skin, "skin")
        if skin < 0:
            raise ValueError("skin must be nonnegative")
        object.__setattr__(self, "skin", skin)
        if self.charge is not None:
            object.__setattr__(self, "charge", _finite(self.charge, "charge"))
            if self.model == "d3":
                raise ValueError("charge is only meaningful for D4")
        if self.model == "d3" and self.ewald != "upstream":
            raise ValueError("ewald is only meaningful for D4")
        fields = _D3_FIELDS if self.model == "d3" else _D4_FIELDS
        if self.parameters is not None:
            if self.method is not None or self.atm is not None:
                raise ValueError("pass either method/atm or explicit parameters, not both")
            if set(self.parameters) != set(fields):
                raise ValueError(f"{self.model} parameters must contain exactly {', '.join(fields)}")
            values = {k: _finite(self.parameters[k], k) for k in fields}
            object.__setattr__(self, "parameters", MappingProxyType(values.copy()))
        else:
            if not isinstance(self.method, str) or not self.method:
                raise ValueError("dispersion requires a method name or explicit parameters")
            table = _methods(self.model)
            canonical = table["aliases"].get(_method_key(self.method, self.model))
            atm = self.model == "d4" if self.atm is None else self.atm
            if self.model == "d3":
                entry = table["methods"].get(canonical)
            else:
                order = ("bjatm", "bj") if atm else ("bj", "bjatm")
                entry = next((table["tables"][name][canonical] for name in order
                              if canonical in table["tables"][name]), None)
            if entry is None:
                raise ValueError(f"unknown {self.model} dispersion method {self.method!r}")
            values = {key: float(entry[key]) for key in _D3_FIELDS if key != "s9"}
            values["s9"] = 1.0 if atm else 0.0
            if self.model == "d4":
                values.update(ga=3.0, gc=2.0, wf=6.0)
            object.__setattr__(self, "atm", atm)
        if values["alp"] <= 0 or (self.model == "d4" and values["wf"] <= 0):
            raise ValueError("dispersion alp and D4 wf must be positive")
        cutoffs = {"cn": 40.0 if self.model == "d3" else 30.0, "disp2": 60.0, "disp3": 40.0}
        if self.cutoff is not None:
            if not set(self.cutoff) <= set(cutoffs):
                raise ValueError("cutoff keys must be cn, disp2 or disp3")
            overrides = {k: _finite(v, f"cutoff {k}") for k, v in self.cutoff.items()}
            if any(v <= 0 for v in overrides.values()):
                raise ValueError("dispersion cutoffs must be positive")
            cutoffs.update({k: v / _BOHR for k, v in overrides.items()})
            object.__setattr__(self, "cutoff", MappingProxyType(overrides))
        values.update({"cutoff_" + k: v for k, v in cutoffs.items()})
        object.__setattr__(self, "_resolved", MappingProxyType(values))

    @property
    def resolved_parameters(self):
        """A copy of the resolved native parameters, including cutoffs in bohr."""
        return dict(self._resolved)

    def create_context(self, numbers, device=0, *, charge=None, indices=None):
        """Create a persistent native context for standalone checks or a batch system."""
        from . import _core
        if not getattr(_core, "has_dispersion", False):
            raise RuntimeError("turbomace was built without CUDA dispersion support")
        numbers = np.asarray(numbers)
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or np.any((numbers < 1) | (numbers > 118)):
            raise ValueError("atomic numbers must be a one-dimensional integer array in [1, 118]")
        if isinstance(device, (bool, np.bool_)):
            raise ValueError("device must be a nonnegative int32-sized integer")
        try:
            device_index = operator.index(device)
        except TypeError:
            raise ValueError("device must be a nonnegative int32-sized integer") from None
        if not 0 <= device_index <= np.iinfo(np.int32).max:
            raise ValueError("device must be a nonnegative int32-sized integer")
        kwargs = {}
        if indices is not None:
            raw_indices = _host(indices)
            if (raw_indices.ndim != 1 or raw_indices.shape != numbers.shape
                    or raw_indices.dtype.kind not in "iu"
                    or np.any(raw_indices < 0) or np.any(raw_indices > np.iinfo(np.int32).max)):
                raise ValueError("indices must be a one-dimensional integer array with one nonnegative "
                                 "int32-sized entry per atom")
            kwargs["indices"] = np.ascontiguousarray(raw_indices, dtype=np.int32)
        q = self.total_charges(1, charge)[0]
        return _core.DispersionContext(
            np.ascontiguousarray(numbers, dtype=np.int32), self.model, self.resolved_parameters,
            device_index, self.skin, float(q), self.ewald, **kwargs)

    def total_charges(self, n_systems, supplied=None):
        """Validate per-system total charges without guessing from atomic charges."""
        default = 0.0 if self.charge is None else self.charge
        if supplied is None:
            return np.full(n_systems, default, dtype=np.float64)
        raw = _host(supplied)
        if raw.dtype.kind not in "iuf":
            raise ValueError("total_charges must contain finite real numbers")
        values = np.asarray(raw, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(n_systems, float(values))
        if values.shape != (n_systems,) or not np.isfinite(values).all():
            raise ValueError("total_charges must be finite with one value per system")
        if self.charge is not None and np.any(values != self.charge):
            raise ValueError("total_charges conflict with the fixed Dispersion charge")
        return np.ascontiguousarray(values)

    def charges_from_atoms(self, atoms_list):
        if self.model == "d3":
            return None
        values = [at.info.get("total_charge", at.info.get("charge",
                  0.0 if self.charge is None else self.charge)) for at in atoms_list]
        return self.total_charges(len(atoms_list), values)


def _host(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class _DispersionState:
    """Persistent contexts for each system; native code dispatches the batch."""

    def __init__(self, config, atomic_numbers, device):
        self.config = config
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=np.int32)
        self.device = device
        self.contexts = []
        self._key = None
        self._numbers = []
        self._indices = []
        self._flat_numbers = None
        self._charges = None

    def prepare(self, species, system, n_systems, version, cells, pbc,
                atomic_numbers=None, total_charges=None):
        if cells is None or pbc is None:
            raise ValueError("dispersion requires cells and pbc; a short-range graph is insufficient")
        cell = np.asarray(_host(cells), dtype=np.float64)
        periodic = _host(pbc)
        if cell.shape == (3, 3) and n_systems == 1:
            cell = cell[None]
        if periodic.shape == (3,):
            periodic = np.broadcast_to(periodic, (n_systems, 3))
        if cell.shape != (n_systems, 3, 3) or not np.isfinite(cell).all():
            raise ValueError("dispersion cells must be finite with shape (n_systems, 3, 3)")
        if periodic.shape != (n_systems, 3) or periodic.dtype.kind != "b":
            raise ValueError("dispersion pbc must be boolean with shape (n_systems, 3) or (3,)")
        if self.config.model == "d4" and np.any(periodic.any(axis=1) != periodic.all(axis=1)):
            raise ValueError("D4 dispersion supports only fully periodic or nonperiodic systems; partial PBC is unsupported")
        charges = self.config.total_charges(n_systems, total_charges)
        key = (version, len(species), n_systems)
        rebuild = version < 0 or key != self._key
        if rebuild:
            sp, sy = _host(species), _host(system)
            if sp.dtype.kind not in "iu" or np.any((sp < 0) | (sp >= len(self.atomic_numbers))):
                raise ValueError("dispersion species index is outside the model element table")
            if sy.dtype.kind not in "iu" or sy.shape != sp.shape or np.any((sy < 0) | (sy >= n_systems)):
                raise ValueError("dispersion system indices must be in [0, n_systems)")
            numbers = self.atomic_numbers[sp]
        else:
            numbers = self._flat_numbers
        if atomic_numbers is not None:
            supplied = _host(atomic_numbers)
            if supplied.dtype.kind not in "iu" or not np.array_equal(supplied, numbers):
                raise ValueError("atomic_numbers disagree with the model species indices")
        if rebuild:
            indices = [np.flatnonzero(sy == s).astype(np.int32) for s in range(n_systems)]
            per_system = [numbers[idx] for idx in indices]
            contexts = []
            for s, (idx, nums) in enumerate(zip(indices, per_system)):
                same = (s < len(self.contexts) and np.array_equal(idx, self._indices[s])
                        and np.array_equal(nums, self._numbers[s]))
                contexts.append(self.contexts[s] if same else self.config.create_context(
                    nums, self.device, charge=float(charges[s]), indices=idx))
            self.contexts, self._indices, self._numbers = contexts, indices, per_system
            self._flat_numbers = numbers.copy()
            self._key = key
        if self.config.model == "d4":
            for s, context in enumerate(self.contexts):
                if self._charges is None or s >= len(self._charges) or charges[s] != self._charges[s]:
                    context.set_charge(float(charges[s]))
        self._charges = charges.copy()
        return self.contexts, np.ascontiguousarray(cell), np.ascontiguousarray(periodic)

    @property
    def stats(self):
        return [dict(c.stats() if callable(c.stats) else c.stats) for c in self.contexts]
