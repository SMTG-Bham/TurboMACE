"""Optional DFT-D2, D3 and D4 corrections on the host, CUDA or experimental HIP.

Public geometry and cutoffs use Angstrom. Damping parameters retain the
published atomic-unit convention (in particular, ``a2`` is in bohr).
"""

from __future__ import annotations

import json
import math
import operator
import os
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from numbers import Real
from types import MappingProxyType
from typing import Mapping, Optional

import numpy as np

from ._warn import TurboMACEWarning

# CPU D4 contexts above this size warn about the dense O(N^2)/O(N^3) host EEQ solve.
_HOST_EEQ_WARN_ATOMS = 10000

_BOHR = 0.5291772105638411
_INT32_MAX = np.iinfo(np.int32).max
_D3_FIELDS = ("s6", "s8", "a1", "a2", "s9", "alp")
_D4_FIELDS = _D3_FIELDS + ("ga", "gc", "wf")
_ZERO_FIELDS = ("s6", "s8", "rs6", "rs8", "s9", "alp")
_ZEROM_FIELDS = _ZERO_FIELDS + ("bet",)
_D2_FIELDS = ("s6", "d")


def _finite(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


@lru_cache(maxsize=2)
def _methods(model: str) -> dict:
    filename = "d3bj_methods.json" if model == "d3" else "d4_methods.json"
    return json.loads(files("turbomace").joinpath("data", "dispersion", filename).read_text(encoding="utf-8"))


def _method_key(name: str, model: str) -> str:
    # Match the pinned tables' byte-oriented ASCII normalization.
    raw = name.encode("utf-8")
    raw = raw.replace(b"-", b"") if model == "d3" else raw.split(b"/", 1)[0]
    out = bytearray(raw)
    quote = 0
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
    """Configure an additive correction for CPU, CUDA, Metal or HIP models.

    ``model`` is ``"d3"``, ``"d4"`` or ``"d2"`` (DFT-D2, Grimme 2006). D3 takes ``damping="bj"`` (default,
    Becke-Johnson), ``"zero"`` (zero damping, Grimme 2010), ``"zerom"`` (D3M(0)) or ``"bjm"`` (D3M(BJ); Smith et
    al. 2016); D4 has BJ damping only, D2 its own Fermi damping.
    Supply a functional ``method``, or a complete ``parameters`` mapping in atomic units: ``s6, s8, a1, a2, s9,
    alp`` (BJ and ``bjm``), ``s6, s8, rs6, rs8, s9, alp`` (zero damping: ``rs6`` and ``rs8`` scale the reference
    radii, the exponents are ``alp`` and ``alp + 2``), the same plus ``bet`` (``zerom``: the damping argument is
    ``r / (rs R0) + bet R0``) or ``s6, d`` (D2). With a method, ``atm=None`` selects False for D3
    and True for D4; D2 has no three-body term. Explicit parameters include their own ``s9`` and cannot be
    mixed with ``atm``. The BJ tables are the pinned ones; the zero, D3M and D2 tables are in
    ``turbomace._dispersion_tables`` (D3M for b2plyp, b3lyp, b97d, blyp, bp86, lcwpbe, pbe, pbe0).

    ``cutoff`` optionally overrides ``cn``, ``disp2`` and ``disp3`` in
    Angstrom; ``skin`` is also in Angstrom. D4 ``charge=None`` takes explicit
    per-system charges supplied at evaluation, or zero. An explicit scalar
    charge fixes the charge of every system and rejects conflicting inputs.
    ASE supplies charges from ``atoms.info['total_charge']`` or ``['charge']``;
    atomic initial charges are not interpreted as a total charge. D4 accepts
    any periodicity: the pair, coordination and three-body sums take images
    along the periodic axes only, but its charge model (EEQ) uses a
    three-dimensional Ewald sum for any periodic system, so give a slab or
    wire a cell of non-zero volume (a vacuum vector along each open axis) and
    check convergence with the vacuum thickness.
    """

    model: str = "d3"
    method: Optional[str] = None
    atm: Optional[bool] = None
    parameters: Optional[Mapping[str, float]] = None
    cutoff: Optional[Mapping[str, float]] = None
    skin: float = 0.5
    charge: Optional[float] = None
    ewald: str = "upstream"
    damping: Optional[str] = None
    _resolved: Mapping[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.model not in ("d2", "d3", "d4"):
            raise ValueError("dispersion model must be 'd2', 'd3' or 'd4'")
        damping = self.damping
        if self.model == "d3":
            damping = "bj" if damping is None else damping
            if damping not in ("bj", "zero", "zerom", "bjm"):
                raise ValueError("D3 damping must be 'bj', 'zero', 'zerom' or 'bjm'")
        elif self.model == "d4":
            if damping not in (None, "bj"):
                raise ValueError("D4 has BJ damping only")
            damping = "bj"
        else:
            if damping not in (None, "d2"):
                raise ValueError("DFT-D2 has its own damping: leave damping unset")
            damping = "d2"
            if self.atm:
                raise ValueError("DFT-D2 has no three-body term")
        object.__setattr__(self, "damping", damping)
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
            if self.model != "d4":
                raise ValueError("charge is only meaningful for D4")
        if self.model != "d4" and self.ewald != "upstream":
            raise ValueError("ewald is only meaningful for D4")
        fields = {"d3": _D3_FIELDS, "d4": _D4_FIELDS, "d2": _D2_FIELDS}[self.model]
        if damping == "zero":
            fields = _ZERO_FIELDS
        elif damping == "zerom":
            fields = _ZEROM_FIELDS
        extra = {"d2": {"damping": 2.0, "s8": 0.0, "s9": 0.0, "alp": 14.0}, "zero": {"damping": 1.0},
                 "zerom": {"damping": 3.0}}.get("d2" if self.model == "d2" else damping, {})
        if self.parameters is not None:
            if self.method is not None or self.atm is not None:
                raise ValueError("pass either method/atm or explicit parameters, not both")
            if set(self.parameters) != set(fields):
                raise ValueError(f"{self.model} parameters must contain exactly {', '.join(fields)}")
            values = {k: _finite(self.parameters[k], k) for k in fields}
            object.__setattr__(self, "parameters", MappingProxyType(values.copy()))
            values.update(extra)
        else:
            if not isinstance(self.method, str) or not self.method:
                raise ValueError("dispersion requires a method name or explicit parameters")
            atm = (self.model == "d4") if self.atm is None else self.atm
            if self.model == "d2" or damping in ("zero", "zerom", "bjm"):
                from . import _dispersion_tables as tables

                name = tables.key(self.method)
                if self.model == "d2":
                    if name not in tables.D2_S6:
                        raise ValueError(f"unknown d2 dispersion method {self.method!r}")
                    values = {"s6": tables.D2_S6[name], "d": 20.0}
                elif damping == "zerom":
                    if name not in tables.D3M_ZERO:
                        raise ValueError(f"unknown d3 zerom-damping dispersion method {self.method!r}")
                    s6, rs6, s8, bet = tables.D3M_ZERO[name]
                    values = {"s6": s6, "s8": s8, "rs6": rs6, "rs8": 1.0, "s9": 1.0 if atm else 0.0, "alp": 14.0,
                              "bet": bet}
                elif damping == "bjm":
                    if name not in tables.D3M_BJ:
                        raise ValueError(f"unknown d3 bjm-damping dispersion method {self.method!r}")
                    s6, s8, a1, a2 = tables.D3M_BJ[name]
                    values = {"s6": s6, "s8": s8, "a1": a1, "a2": a2, "s9": 1.0 if atm else 0.0, "alp": 14.0}
                else:
                    if name not in tables.D3_ZERO:
                        raise ValueError(f"unknown d3 zero-damping dispersion method {self.method!r}")
                    rs6, s8 = tables.D3_ZERO[name]
                    values = {"s6": 1.0, "s8": s8, "rs6": rs6, "rs8": 1.0, "s9": 1.0 if atm else 0.0, "alp": 14.0}
                values.update(extra)
            else:
                table = _methods(self.model)
                canonical = table["aliases"].get(_method_key(self.method, self.model))
                if self.model == "d3":
                    entry = table["methods"].get(canonical)
                else:
                    order = ("bjatm", "bj") if atm else ("bj", "bjatm")
                    entry = next(
                        (table["tables"][name][canonical] for name in order
                         if canonical in table["tables"][name]),
                        None,
                    )
                if entry is None:
                    raise ValueError(f"unknown {self.model} dispersion method {self.method!r}")
                values = {key: float(entry[key]) for key in _D3_FIELDS if key != "s9"}
                values["s9"] = 1.0 if atm else 0.0
                if self.model == "d4":
                    values.update(ga=3.0, gc=2.0, wf=6.0)
            object.__setattr__(self, "atm", atm)
        if values["alp"] <= 0 or (self.model == "d4" and values["wf"] <= 0):
            raise ValueError("dispersion alp and D4 wf must be positive")
        if damping in ("zero", "zerom") and (values["rs6"] <= 0 or (values["s8"] != 0 and values["rs8"] <= 0)):
            raise ValueError("zero-damping rs6 and rs8 must be positive")
        if self.model == "d2" and values["d"] <= 0:
            raise ValueError("D2 steepness d must be positive")
        cutoffs = {"cn": 30.0 if self.model == "d4" else 40.0, "disp2": 60.0, "disp3": 40.0}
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
    def resolved_parameters(self) -> dict[str, float]:
        """A copy of the resolved native parameters, including cutoffs in bohr."""
        return dict(self._resolved)

    def create_context(self, numbers, device=0, *, charge=None, indices=None, single_pairs=False, molecules=None):
        """Create a persistent native context for standalone checks or a batch system.

        ``device`` is a CUDA device index, ``"cpu"`` for the host (OpenMP, float64)
        or ``"hip:N"`` for an experimental AMD context on device N. HIP host
        evaluations are synchronous. Resident calls use the caller's ROCm stream.
        ``single_pairs`` (CUDA): D3 and D2 without a neighbour list evaluate the terms of the atom pairs, and D3 and D4
        those of the three-body term, in float32 and add them up in float64. ``TM_D3_FP32`` overrides it.
        ``molecules`` is for CUDA ``compute_ptr`` only. Give the first atom of each isolated molecule followed by
        the number of atoms, e.g. ``[0, 3, 5]`` for molecules of three and two atoms. Each gets its own energy and virial.
        """
        from . import _core

        hip = isinstance(device, str) and (device == "hip" or device.startswith("hip:"))
        host = isinstance(device, str) and not hip
        native_model = "d4" if self.model == "d4" else "d3"  # DFT-D2 and the D3 dampings share the D3 context
        if host and device != "cpu":
            raise ValueError("device must be 'cpu', 'hip:N' or a nonnegative int32-sized CUDA device index")
        if molecules is not None and (host or hip):
            raise ValueError("molecules can only be used with a CUDA dispersion context")
        if hip:
            from ._hip_backend import initialize_loaded_torch, load_backend

            index = "0" if device == "hip" else device[4:]
            if not index.isascii() or not index.isdecimal() or int(index) > _INT32_MAX:
                raise ValueError("device must be hip or hip:N with a nonnegative int32 index")
            device = int(index)
            initialize_loaded_torch()
            native = load_backend()
            if not getattr(native, "has_experimental_dispersion", False):
                raise RuntimeError("rebuild the HIP extension with dispersion enabled")
        else:
            native = _host_module() if host else _core
        if host and not getattr(native, "has_host_dispersion", False):
            raise RuntimeError("turbomace was built without dispersion support (TURBOMACE_DISPERSION=OFF)")
        if not host and not hip and not getattr(_core, "has_dispersion", False):
            raise RuntimeError("turbomace was built without CUDA dispersion support")
        numbers = np.asarray(numbers)
        if (numbers.ndim != 1 or numbers.dtype.kind not in "iu"
                or np.any((numbers < 1) | (numbers > 118))):
            raise ValueError("atomic numbers must be a one-dimensional integer array in [1, 118]")
        if not host:
            if isinstance(device, (bool, np.bool_)):
                raise ValueError("device must be a nonnegative int32-sized integer")
            try:
                device_index = operator.index(device)
            except TypeError:
                raise ValueError("device must be a nonnegative int32-sized integer") from None
            if not 0 <= device_index <= _INT32_MAX:
                raise ValueError("device must be a nonnegative int32-sized integer")
        if indices is not None:
            indices = _host(indices)
            if (indices.ndim != 1 or indices.shape != numbers.shape
                    or indices.dtype.kind not in "iu"
                    or np.any(indices < 0) or np.any(indices > _INT32_MAX)):
                raise ValueError("indices must be a one-dimensional integer array with one nonnegative "
                                 "int32-sized entry per atom")
            indices = np.ascontiguousarray(indices, dtype=np.int32)
        total_charge = float(self.total_charges(1, charge)[0])
        if host and self.model == "d4" and numbers.size > _HOST_EEQ_WARN_ATOMS:
            warnings.warn(
                f"CPU D4 dispersion of {numbers.size} atoms: the host charge model (EEQ) keeps an N x N "
                f"matrix (O(N^2) memory: {4 * numbers.size ** 2 / 2**30:.1f} GiB packed for MINRES, twice "
                "that for the dense LU of TM_EEQ_MINRES=0) and takes O(N^2) time per step to build it "
                "(O(N^3) with the LU); use a CUDA model or D3 for large systems",
                TurboMACEWarning, stacklevel=2)
        if host:
            return native.HostDispersionContext(
                np.ascontiguousarray(numbers, dtype=np.int32), native_model, self.resolved_parameters,
                self.skin, total_charge, self.ewald, indices=indices)
        extra = {"single_pairs": True} if single_pairs and not hip else {}
        if molecules is not None:
            first = _host(molecules)
            if (first.ndim != 1 or first.size < 2 or first.dtype.kind not in "iu"
                    or first[0] != 0 or first[-1] != numbers.size or first[-1] > _INT32_MAX
                    or np.any(first[1:] < first[:-1])):
                raise ValueError("molecules must be nondecreasing integer offsets from 0 to the number of atoms")
            extra["molecules"] = first.tolist()
        return native.DispersionContext(
            np.ascontiguousarray(numbers, dtype=np.int32), native_model, self.resolved_parameters,
            device_index, self.skin, total_charge, self.ewald, indices=indices, **extra)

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
        if self.model != "d4":
            return None
        from .embedding import ALIASES, system_inputs_from_atoms

        default = 0.0 if self.charge is None else self.charge
        # a key present with None is kept (and rejected by total_charges), unlike the polar inputs
        values = system_inputs_from_atoms(atoms_list, {"total_charge": ("total_charge",) + ALIASES["total_charge"]},
                                          {"total_charge": default}, keep_none=True)["total_charge"]
        return self.total_charges(len(atoms_list), values)


def _host_module():
    """The extension module of the host contexts: the selected CPU ISA module (``turbomace._isa``) when it
    has them, else ``_core``."""
    from . import _core
    try:
        from . import _isa
        module = _isa.cpu
    except Exception:  # noqa: BLE001 - fall back to the baseline module
        return _core
    if getattr(module, "has_host_dispersion", False) and getattr(_core, "has_host_dispersion", False):
        return module
    return _core


def _host(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class _Molecules:
    """All molecules of a CUDA batch in one native context, in the interface of the native ``DispersionBatch``."""

    def __init__(self, config, numbers, system, n_systems, device, options):
        order = np.argsort(system, kind="stable").astype(np.int32)
        first = np.append(0, np.cumsum(np.bincount(system, minlength=n_systems)))
        self._context = config.create_context(numbers[order], device, indices=order, molecules=first, **options)
        self._cell = np.zeros((3, 3))
        self._charges = None if config.model == "d4" else np.zeros(0)  # None: unknown to the context

    def set_cells(self, cells, pbc):
        return not pbc.any()

    def set_charges(self, charges):
        """The total charge of each molecule (D4)."""
        if self._charges is None or (len(self._charges) and not np.array_equal(charges, self._charges)):
            self._charges = None  # a failed call must set them again
            self._context.set_charges(charges.tolist())
            self._charges = charges.copy()

    def prepare(self, positions, stream):
        """Begin an evaluation, so that it runs beside what the caller queues next. Returns the keyword arguments with
        which :meth:`compute_ptr` continues it."""
        self._context.prepare_ptr(positions, self._cell, [False] * 3, stream)
        return {"prepared": True}

    def compute_ptr(self, positions, energy, forces, virial, node_energy, stream, **prepared):
        self._context.compute_ptr(positions, self._cell, [False] * 3, energy, forces, virial, node_energy, 0, stream, True,
                                  **prepared)

    def check(self):
        """Nothing to do: a context raises when it evaluates."""

    @property
    def stats(self):
        return self._context.stats


class _DispersionState:
    """Persistent contexts for each system; native code dispatches the batch.

    On CUDA one evaluator takes all systems of a batch when it can: a native ``DispersionBatch`` for D3 with rational
    damping and no three-body term, and :class:`_Molecules` for the other forms of D2, D3 and D4 if no system is periodic.
    :meth:`prepare` then leaves it in ``batch`` and returns no contexts. ``single``: the model beside
    the correction runs in fp32 or mixed precision, so the contexts on CUDA may take the terms of D2 and D3's pairs and
    of D3 and D4's three-body term in fp32."""

    def __init__(self, config, atomic_numbers, device, single=False):
        self.config = config
        self._context_options = {"single_pairs": True} if single and config.model in ("d2", "d3", "d4") else {}
        self.element_numbers = np.asarray(atomic_numbers, dtype=np.int32)
        self.device = device
        self.contexts = []
        self._graph_key = None
        self._system_numbers = []
        self._system_indices = []
        self._input_numbers = None
        self._charges = None
        self._input_systems = None  # the system of each atom
        self._matched = False  # the contexts belong to the current systems
        self.batch = None  # the batch evaluator of the last prepare, or None
        self._batch = None  # (evaluator, atomic numbers, systems, number of systems)
        self._cells = None  # pinned host memory for the cells of read_ahead

    def read_ahead(self, version, n_atoms, n_systems, cells, pbc):
        """Start copying the ``cells`` of a CUDA call to the host if the batch evaluator of the last call has this
        call's atoms, as in MD or a relaxation with a variable cell. Returns a function that waits for the copy and
        gives the host cells for :meth:`prepare`, else ``None``. The work the caller queues before it waits keeps the
        device busy."""
        if (self.batch is None or version < 0 or (version, n_atoms, n_systems) != self._graph_key
                or not getattr(cells, "is_cuda", False) or getattr(pbc, "is_cuda", False)):
            return None
        import torch

        if self._cells is None or self._cells.shape != cells.shape:
            self._cells = torch.empty(cells.shape, dtype=torch.float64, pin_memory=True)
        host = self._cells.copy_(cells.detach(), non_blocking=True)
        copied = torch.cuda.current_stream(cells.device).record_event()

        def wait():
            copied.synchronize()
            return host.numpy()

        return wait

    def _make_batch(self, numbers, system, n_systems, periodic):
        """The native evaluator of a whole CUDA batch (kept while its atoms are the same), or None where the systems
        need a context each."""
        from . import _core

        native = getattr(_core, "DispersionBatch", None)
        if (native is None or isinstance(self.device, str) or self.config.model not in ("d2", "d3", "d4")
                or os.environ.get("TM_D3_IMAGES", "").strip() == "0"):
            return None
        sizes = np.bincount(system, minlength=1)
        images = self.config.model == "d3" and native.supports(self.config.resolved_parameters)
        if images:
            if sizes.max() > native.max_atoms(int(sizes.min())):
                return None
        elif (n_systems < 2 or periodic.any() or sizes.max() > _core.DispersionContext.largest_molecule(
                "d4" if self.config.model == "d4" else "d3", self.device)):
            return None
        kept, self._batch = self._batch, None
        if (kept is not None and kept[3] == n_systems and np.array_equal(kept[1], numbers)
                and np.array_equal(kept[2], system)):
            return kept
        del kept  # frees its memory first
        if images:
            batch = native(numbers, system, n_systems, self.config.resolved_parameters, self.device, **self._context_options)
        else:
            batch = _Molecules(self.config, numbers, system, n_systems, self.device, self._context_options)
        return batch, numbers, system, n_systems

    def check(self):
        """Raise if the last evaluation of the batch met coincident sites (contexts raise when they evaluate)."""
        if self.batch is not None:
            self.batch.check()

    def prepare(self, species, system, n_systems, version, cells, pbc,
                atomic_numbers=None, total_charges=None, start_cells=None):
        """Validate geometry and reuse contexts while system membership and species match."""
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
        # A polar model may itself use a nonzero total charge with D2 or D3.
        charges = self.config.total_charges(n_systems, total_charges if self.config.model == "d4" else None)
        key = (version, len(species), n_systems)
        rebuild = version < 0 or key != self._graph_key
        if rebuild:
            species_indices, system_indices = _host(species), _host(system)
            if (species_indices.dtype.kind not in "iu"
                    or np.any((species_indices < 0) | (species_indices >= len(self.element_numbers)))):
                raise ValueError("dispersion species index is outside the model element table")
            if (system_indices.dtype.kind not in "iu" or system_indices.shape != species_indices.shape
                    or np.any((system_indices < 0) | (system_indices >= n_systems))):
                raise ValueError("dispersion system indices must be in [0, n_systems)")
            numbers = self.element_numbers[species_indices]
        else:
            numbers = self._input_numbers
        if atomic_numbers is not None:
            supplied = _host(atomic_numbers)
            if supplied.dtype.kind not in "iu" or not np.array_equal(supplied, numbers):
                raise ValueError("atomic_numbers disagree with the model species indices")
        # _make_batch can release the cached evaluator before allocating its
        # replacement only if the previous call no longer holds it here too.
        self.batch = None
        if rebuild:
            self._graph_key = None
            self._input_numbers = np.ascontiguousarray(numbers, dtype=np.int32).copy()
            self._input_systems = np.ascontiguousarray(system_indices, dtype=np.int32).copy()
            self._matched = False
            self._batch = self._make_batch(self._input_numbers, self._input_systems, n_systems, periodic)
            self._graph_key = key
        cell, periodic = np.ascontiguousarray(cell), np.ascontiguousarray(periodic)
        if self._batch is not None and self._batch[0].set_cells(cell, periodic):
            self.batch = self._batch[0]
            if self.config.model == "d4":
                self.batch.set_charges(charges)
            self.contexts, self._system_indices, self._system_numbers, self._matched = [], [], [], False
            self._charges = charges.copy()
            return self.contexts, cell, periodic
        if not self._matched:
            numbers, system_indices = self._input_numbers, self._input_systems
            indices = [np.flatnonzero(system_indices == s).astype(np.int32) for s in range(n_systems)]
            system_numbers = [numbers[idx] for idx in indices]
            contexts = []
            for s, (atom_indices, atom_numbers) in enumerate(zip(indices, system_numbers)):
                same = (s < len(self.contexts)
                        and np.array_equal(atom_indices, self._system_indices[s])
                        and np.array_equal(atom_numbers, self._system_numbers[s]))
                if same:
                    context = self.contexts[s]
                else:
                    context = self.config.create_context(
                        atom_numbers, self.device, charge=float(charges[s]), indices=atom_indices,
                        **self._context_options)
                contexts.append(context)
            self.contexts = contexts
            self._system_indices = indices
            self._system_numbers = system_numbers
            self._matched = True
        if self.config.model == "d4":
            previous, self._charges = self._charges, None  # a failed batch must retry every charge
            for s, context in enumerate(self.contexts):
                if previous is None or s >= len(previous) or charges[s] != previous[s]:
                    context.set_charge(float(charges[s]))
        elif self.config.model == "fourier_d3":  # set on every call: a context outlives a run
            if start_cells is not None:
                start_cells = np.ascontiguousarray(start_cells, dtype=np.float64)
                if start_cells.shape != (n_systems, 3, 3) or not np.isfinite(start_cells).all():
                    raise ValueError("start_cells must be finite with shape (n_systems, 3, 3)")
            for s, context in enumerate(self.contexts):
                context.set_start_cell(None if start_cells is None else start_cells[s])
        self._charges = charges.copy()
        return self.contexts, cell, periodic

    @property
    def stats(self):
        return [context.stats for context in ([self.batch] if self.batch is not None else self.contexts)]

    def add_host(self, contexts, cells, pbc, positions, energy, forces=None, virial=None, node_energy=None):
        """Add each system's dispersion to float64 C-contiguous NumPy outputs in place."""
        if isinstance(self.device, str) and self.device.startswith("hip:"):
            # Host-array calls use the native synchronous evaluation. Never pass
            # a NumPy address to a resident context's device entry point.
            for s, (idx, context) in enumerate(zip(self._system_indices, contexts)):
                result = context.evaluate(positions[idx], cells[s], pbc[s].tolist(),
                                          forces is not None, virial is not None, node_energy is not None)
                energy[s] += result["energy"]
                if forces is not None:
                    forces[idx] += result["forces"]
                if virial is not None:
                    virial[s] += result["virial"]
                if node_energy is not None:
                    node_energy[idx] += result["node_energy"]
            return
        ptr = lambda a: 0 if a is None else a.ctypes.data  # noqa: E731
        pos, e, f, w, ne = ptr(positions), ptr(energy), ptr(forces), ptr(virial), ptr(node_energy)
        for s, context in enumerate(contexts):
            context.compute_ptr(pos, cells[s], [bool(v) for v in pbc[s]], e + 8 * s, f, 0 if virial is None else w + 72 * s,
                                ne, 0, 0, True)
