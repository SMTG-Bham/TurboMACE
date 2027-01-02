"""ASE calculator backed by a TurboMACE model.

Energies are in eV, forces in eV/Angstrom and stresses in eV/Angstrom^3 (ASE units).
"""

from __future__ import annotations

import copy
import os
from functools import partial

import numpy as np
from ase.calculators.calculator import Calculator, all_changes, equal
from ase.stress import full_3x3_to_voigt_6_stress

from . import _core
from ._host_tiling import starts_cut
from .embedding import features_from_atoms
from ._env import env_get
from .model import _PACKED_IO_MAX_ATOMS, _REGEN_CHECK_ATOMS, _check_pending_result, resolve_potential
from ._threads import omp_threads
from ._stress import stress_volume
from .neighbors import (ASE_INNER_DELAY, AUTO_SKIN_ATOMS, AUTO_SKIN_SMALL, SkinGraphBuilder, check_neighbor_backend,
                        packed_skin)

#: The keywords of ASE's ``Calculator.__init__`` the calculator passes on; any other raises ``TypeError``.
_ASE_KEYWORDS = frozenset(("restart", "ignore_bad_restart_file", "label", "atoms", "directory"))
_ENERGIES = frozenset(("energy", "free_energy", "energies"))


def _refresh_atoms(target, atoms) -> bool:
    """Make ``target`` (an earlier ``Atoms.copy()``) equal to ``atoms.copy()`` in place; ``False`` if it cannot be.

    ``Atoms.copy`` builds a new object on every call (about 50 us at any size, mostly the constructor), which is 5% of
    a 135-atom GPU step. Structures of one layout (same arrays, shapes and types, no constraints or fixed
    atoms) only need their values copied. Also refresh the cell, periodic flags, cell displacement, info
    and any fixed-atom constraints. Keep the general path for other constraint callbacks."""
    if type(target) is not type(atoms) or target.arrays.keys() != atoms.arrays.keys():
        return False
    if atoms.constraints or target.constraints:
        from ase.constraints import FixAtoms

        if (len(atoms.constraints) != len(target.constraints)
                or any(type(c) is not FixAtoms for a in (atoms, target) for c in a.constraints)):
            return False
    for name, a in atoms.arrays.items():
        t = target.arrays[name]
        if t.shape != a.shape or t.dtype != a.dtype:
            return False
    for name, a in atoms.arrays.items():
        np.copyto(target.arrays[name], a)
    target.cell.array[...] = atoms.cell.array
    target.pbc = atoms.pbc
    target.set_celldisp(atoms.get_celldisp())
    target.info = dict(atoms.info)
    if atoms.constraints:
        target.set_constraint(copy.deepcopy(atoms.constraints))
    return True


def _voigt(s):
    """ASE's ``full_3x3_to_voigt_6_stress`` (``[xx, yy, zz, yz, xz, xy]``, off-diagonal pairs averaged), with the same
    bits: for one float64 3x3 matrix the same IEEE additions and halvings on its elements as Python floats, in a
    quarter of the time (ASE's builds six indexed views and transposes a list of them)."""
    if type(s) is np.ndarray and s.shape == (3, 3) and s.dtype == np.float64:
        (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = s.tolist()
        return np.array([xx, yy, zz, (yz + zy) / 2, (xz + zx) / 2, (xy + yx) / 2])
    return full_3x3_to_voigt_6_stress(s)


def _launch_first() -> bool:
    return env_get("TM_ASE_LAUNCH_FIRST") != "0"


_ARRAY_CHANGES = tuple(c for c in all_changes if c not in ("cell", "pbc"))
_INF = float("inf")


def _differs(a, b, tol) -> bool:
    """``not ase.calculators.calculator.equal(a, b, atol=tol)`` for two arrays, without ``np.allclose``.

    ``equal`` is ``np.allclose(a, b, rtol=0, atol=tol)``: 4 to 5 array temporaries and a ``float(any)`` per call, 30-40 us
    each. Identical arrays are equal; float64 arrays with one finite largest difference are equal exactly when that
    difference is within ``tol`` (``|a - b| <= tol``, the test ``isclose`` makes for finite values); anything else
    (other dtypes, NaN or infinity involved: ``isclose`` treats equal infinities as close) is left to ``equal``.
    Integer and boolean arrays of one dtype are equal exactly when their bytes are; float64 arrays are compared with
    ``==`` (``np.array_equal`` without its argument handling: this runs 8 times per ASE force-and-stress call)."""
    if a.shape != b.shape:
        return True
    if (a.dtype == b.dtype and a.dtype.kind in "biu"
            and (a.size < 16384 or a.dtype.kind == "b" or type(a) is not np.ndarray or type(b) is not np.ndarray)):
        if a.tobytes() == b.tobytes():
            return False
    elif a.dtype == np.float64 and b.dtype == np.float64:
        if (a == b).all():  # also an empty array
            return False
    elif a.size == 0 or np.array_equal(a, b):
        return False
    if a.dtype == np.float64 and b.dtype == np.float64:
        m = np.abs(a - b).max()
        if m <= tol:
            return False
        if m < _INF:  # finite: no NaN and no infinity among the differences, so none among the values
            return True
    return not equal(a, b, atol=tol)


class _Calculator(Calculator):
    def get_spin_polarized(self):
        """``False``. ASE keeps a bound method on every calculator whose class has none. Such a cycle would hold the
        model and its GPU memory after the last use, until Python collects garbage."""
        return False


class TurboMACECalculator(_Calculator):
    """Evaluate a TurboMACE model through the ASE calculator interface.

    The calculator recomputes when ASE detects a change of positions, cell, numbers or pbc, or
    when the model's per-system input features (for models with a joint embedding, e.g.
    ``total_charge`` and ``total_spin`` read from ``atoms.info``) have changed. Geometry and
    outputs are float64.

    Parameters
    ----------
    model : TurboMACE or str or path-like
        A loaded :class:`~turbomace.model.TurboMACE`, or the path of a ``.tmace`` file that is
        loaded with the options below (on the CPU by default).
    radial, spline_tol, device, precision, dispersion, elements, spline_mem_budget, num_threads, head : optional
        The options of :func:`turbomace.load` (``head``: one head of a multi-head file), by one rule for every
        front end
        (:func:`~turbomace.model.as_model`): they configure a model loaded from a path
        (``precision`` defaults to ``"fp32"`` on ``device="metal"``, else ``"fp64"``), and for a
        loaded model a value that differs from its configuration raises ``ValueError``
        (``device="cuda"`` matches any CUDA device). D4 dispersion reads the total charge from
        ``atoms.info`` and invalidates cached results when it changes.
    skin : float or "auto", optional
        Verlet skin in Angstrom. The default ``"auto"`` is up to 2.0 where the engine reads only the
        edges inside the cutoff (:func:`~turbomace.neighbors.packed_skin`: fully periodic structures
        of 8 to 65536 atoms with most spline models on SM80 or SM100). Elsewhere it
        is 1.0 for a structure of under 1024 atoms on a CUDA model and 0.5 otherwise (larger
        structures, other devices): a small GPU evaluation is limited by its launches, not by its
        pairs, so the wider skin costs little there and saves most of the list rebuilds. The
        neighbour list is built out to
        ``r_max + skin`` and reused across calls while no pair can have entered the cutoff,
        including under a changing cell (see :class:`~turbomace.neighbors.SkinGraphBuilder`), so
        MD, relaxations and finite-difference loops rebuild it only now and then. The extra edges
        between ``r_max`` and ``r_max + skin`` cost a little engine time. ``0`` rebuilds the
        list on every call. For large CUDA graphs eligible for tiled edge
        regeneration, the default and zero skin use the model's capacity-aware
        neighbour search. An explicit positive skin retains Verlet reuse.
        With automatic skin and a fixed cell, dense CUDA systems of
        2048 to 65536 atoms can try a second 0.1 Angstrom list on call 16
        at almost unchanged positions. SM80 starts this trial at 64 atoms.
        Below 2048 atoms other devices wait for 128 calls from 384 atoms,
        except that SM100 waits for 256 calls at 64 to 1023 atoms.
        For larger displacements, a 1.0 Angstrom list can instead shrink
        to 0.625 around its original positions. An immediate miss on a
        0.5 Angstrom list can try a wider skin up to 1.25 Angstroms at
        that same reference. An explicit skin disables these trials.
    neighbor_backend : str, optional
        ``"native"`` (C++ on the CPU), ``"vesin"``, ``"cuda"`` (NVIDIA) or ``"hip"`` (experimental
        AMD device search with ROCm PyTorch). The default is ``"cuda"`` on NVIDIA and
        ``"native"`` otherwise. See :func:`~turbomace.neighbors.build_graph`.
    energy_only : bool, optional
        If true, skip forces and stress on requests for energy, free energy or
        per-atom energies alone. A later force or stress request evaluates the
        derivatives and caches them together. The default is false so that a
        typical MD or optimisation step needs only one model evaluation.
    **kwargs
        Passed to :class:`ase.calculators.calculator.Calculator`: ``restart``,
        ``ignore_bad_restart_file``, ``label``, ``atoms`` and ``directory``. Any other keyword
        (a misspelt option, say) raises ``TypeError`` instead of being stored in ``parameters``.

    Attributes
    ----------
    model : TurboMACE
        The model used for the evaluation.
    results : dict
        ASE results after a calculation. ``"energy"`` and ``"free_energy"`` are floats in eV,
        ``"forces"`` (when evaluated) has shape ``(N, 3)`` in eV/Angstrom, ``"energies"`` (per-atom energies, shape
        ``(N,)``, eV) is stored only when requested, and ``"stress"`` (Voigt, shape ``(6,)``,
        eV/Angstrom^3) is cached with forces when the cell spans a positive volume (also slabs,
        wires and molecules in a box; polar models only when periodic in all three directions). ``"stresses"`` (per-atom stresses, Voigt, shape ``(N, 6)``, eV/Angstrom^3) is stored only when
        requested when ``"stress"`` is: ASE's convention (that of its
        Lennard-Jones calculator and of mace-torch's), each atom's virial share divided by the cell volume, so the
        atoms sum to ``"stress"`` (``atoms.get_stresses().sum(0) == atoms.get_stress()``). Polar models, MACELES models, models with
        a dispersion correction and HIP models do not list it. Polar models also store ``"charges"``
        (atomic charges, shape ``(N,)``, e) and ``"dipole"`` (the total dipole ``sum_i (q_i r_i + p_i)``, shape
        ``(3,)``, e Angstrom) on every evaluation, so ``atoms.get_charges()`` and ``atoms.get_dipole_moment()``
        work. MACELES returns its latent charges as ``"charges"``. MACEField returns a field-derived dipole.
        Polar and MACEField models also accept requests for ``"becs"`` and ``"polarizability"``.

    Raises
    ------
    ValueError
        If a load option conflicts with an already loaded model.
    TypeError
        If a keyword is neither an option above nor one of ASE's, or if ``model`` is not a TurboMACE model or a path (``SumModel``, ``Electrostatics`` and ``MultiGPU`` run in
        ``MD`` and ``Relaxation``, not in this calculator).

    Notes
    -----
    Stress is evaluated together with the forces whenever the cell spans a positive volume: the virial over
    the cell volume, for fully periodic structures and also for vacuum-padded slabs, wires and molecules in a
    box. Without such a cell (or for a polar model that is not periodic in all three directions) the
    stress is not computed, so asking for it makes ASE raise its usual error for a missing property.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress", "energies", "stresses"]

    def __init__(self, model, radial: str | None = None, spline_tol: float | None = None,
                 skin="auto", neighbor_backend: str | None = None,
                 dispersion=None, device: str | None = None, precision: str | None = None, elements=None,
                 spline_mem_budget: int | None = None, num_threads: int | None = None, head=None,
                 *, energy_only: bool = False, **kwargs):
        if not isinstance(energy_only, (bool, np.bool_)):
            raise TypeError("energy_only must be a boolean")
        self.energy_only = bool(energy_only)
        unknown = sorted(set(kwargs) - _ASE_KEYWORDS)
        if unknown:
            raise TypeError(f"TurboMACECalculator got unexpected keyword argument(s) {', '.join(map(repr, unknown))} "
                            f"(ASE's own are {', '.join(sorted(_ASE_KEYWORDS))})")
        super().__init__(**kwargs)
        self.model = resolve_potential(model, "TurboMACECalculator", radial=radial, spline_tol=spline_tol,
                                       dispersion=dispersion, device=device, precision=precision, elements=elements,
                                       spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head)
        props = list(type(self).implemented_properties)
        try:  # per-atom stresses: CPU, CUDA and Metal models without polar terms or dispersion
            self.model._check_atom_virial()
        except (AttributeError, ValueError, NotImplementedError):  # AttributeError: a stand-in without the check
            props.remove("stresses")
        if getattr(self.model, "is_polar", False):
            props += ["charges", "dipole", "becs", "polarizability"]  # the last two: field response
        elif getattr(self.model, "is_field", False):  # MACEField: the dipole -dE/dfield and the field response
            props += ["dipole", "becs", "polarizability"]
        elif getattr(self.model, "is_les", False):  # MACELES: the latent charges
            props += ["charges"]
        if props != type(self).implemented_properties:
            self.implemented_properties = props
        if neighbor_backend is None:
            neighbor_backend = "cuda" if str(self.model.device).startswith("cuda") else "native"
        check_neighbor_backend(neighbor_backend)
        if getattr(self.model, "is_hip", False) and neighbor_backend == "cuda":
            raise NotImplementedError("neighbor_backend='cuda' selects the NVIDIA implementation. "
                                      "HIP models use host neighbour lists by default or explicit neighbor_backend='hip'")
        self.neighbors = SkinGraphBuilder(self.model.r_max, self.model.species_of, skin=skin,
                                          cuda=bool(getattr(self.model, "is_cuda", False)),
                                          backend=neighbor_backend)
        if neighbor_backend == "hip":
            if not getattr(self.model, "is_hip", False):
                raise ValueError("neighbor_backend='hip' requires a HIP model")
            self.neighbors.hip_device = int(self.model.device.split(":")[1])
        if (getattr(self.model, "is_cuda", False) and getattr(self.model, "dispersion", None) is None
                and not getattr(self.model, "takes_system_inputs", False)):
            self.neighbors.device_lists = _PACKED_IO_MAX_ATOMS  # the CUDA fast path's structures (_compute_skin_cuda)
            self.neighbors.wider = partial(packed_skin, self.model)
        self._feature_state = None
        self._dispersion_charge_state = None
        self._polar_state = None

    def autotune(self, atoms, *, cache_dir=None, refresh=False):
        """Choose a CUDA fp32 forward schedule for a representative ASE structure.

        Time repeated evaluations on an idle GPU before starting a long run. The
        choice belongs to the loaded model, including other calculators sharing it.
        Only matching, untiled graphs use it. A new call replaces the last choice.

        Parameters
        ----------
        atoms : ase.Atoms
            Nonempty structure to evaluate with the current skin and neighbour backend.
        cache_dir : path-like, optional
            Directory for validated choices. Defaults to ``turbomace/forward`` under
            ``XDG_CACHE_HOME`` or ``~/.cache``.
        refresh : bool, optional
            Repeat the search even if a matching choice exists.

        Returns
        -------
        dict
            ``schedule`` (``"auto"`` keeps the default), ``cached`` (a cache hit),
            ``timings_ms`` (screening medians), ``screen_calls`` (16 or 32
            samples per completed screen), ``pruned_calls``
            (sample counts for eliminated schedules), ``confirmation_ms`` (up to two
            fresh comparisons with the default, empty on a cache hit)
            and ``seconds`` (total elapsed time including preparation). The top-level
            choice applies to the original list. When ASE can build a shorter
            one, ``inner`` reports its choice and ``first_call`` gives its
            earliest possible use. A hit then requires both entries.
        """
        _check_pending_result(self.model)
        from ._cuda_tune import autotune

        return autotune(self, atoms, cache_dir=cache_dir, refresh=refresh)

    def __copy__(self):
        """A calculator sharing the model, with its own copy of the cached atoms and results, its own snapshot and
        its own neighbour list (#980).

        A plain shallow copy shared ``_last_snapshot``, which :meth:`_snapshot` refreshes in place, so evaluating one
        copy rewrote the geometry the others had last seen. Their cached results then looked stale, and
        ``ase.io.write`` stored none for such images (for example ASE NEB endpoints, each image with
        ``copy.copy(calc)``). The copy keeps the results it was made with, which stay valid for the cached atoms.
        """
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.results = dict(self.results)
        new.parameters = type(self.parameters)(self.parameters)
        new.atoms = None if self.atoms is None else self.atoms.copy()
        new._last_snapshot = None
        new.neighbors = copy.copy(self.neighbors)
        return new

    def _snapshot(self, atoms):
        """ASE's ``self.atoms = atoms.copy()`` of :meth:`Calculator.calculate`, without a new object when the copy
        this calculator made last has the same layout. ASE drops ``self.atoms`` whenever the structure has
        changed (``reset`` and ``get_property`` set it to ``None``), so the calculator keeps its own reference to
        that copy and refreshes it. ``self.atoms`` then is the same object from one calculation to the next, holding
        the new values; :meth:`get_atoms` still returns a copy. Only a copy made here is ever written to: an object
        someone else assigned to ``self.atoms`` is left alone. ``TM_ASE_SNAPSHOT=0`` copies every time (A/B)."""
        last = getattr(self, "_last_snapshot", None)
        target = last if self.atoms is None or self.atoms is last else None
        if (target is None or target is atoms or os.environ.get("TM_ASE_SNAPSHOT", "") == "0"
                or not _refresh_atoms(target, atoms)):
            target = atoms.copy()
        self.atoms = self._last_snapshot = target

    def _geometry_changes(self, atoms, tol):
        """ASE's ``compare_atoms(self.atoms, atoms, tol)``: the same set of change names, from the same comparisons,
        for every kind of change (positions, numbers, cell, pbc, initial charges and magnetic moments, an array present
        on one side only). ``cell`` and ``pbc`` come first, then the arrays in ``all_changes`` order (ASE's own
        order of the arrays follows a set). ASE's check cost 115-145 us per call, this one 14-19 us.
        ``TM_ASE_CHECK=0`` calls ASE's check (A/B)."""
        last = self.atoms
        if last is None or os.environ.get("TM_ASE_CHECK", "") == "0":
            return super().check_state(atoms, tol=tol)
        # ASE's Calculator.check_state ignores use_cache (Calculator.__init__ turns it off) and skips ignored_changes
        ignored = getattr(self, "ignored_changes", ())
        changes = []
        if "cell" not in ignored and _differs(last.cell.array, atoms.cell.array, tol):
            changes.append("cell")
        if "pbc" not in ignored and _differs(last.pbc, atoms.pbc, tol):
            changes.append("pbc")
        a1, a2 = last.arrays, atoms.arrays
        for name in _ARRAY_CHANGES:
            if name in ignored:
                continue
            x, y = a1.get(name), a2.get(name)
            if x is None or y is None:
                if x is not y:
                    changes.append(name)
            elif name in ("numbers", "positions") and (type(x) is not np.ndarray or type(y) is not np.ndarray):
                # The model consumes the raw values, even under a NumPy mask.
                if _differs(np.asarray(x), np.asarray(y), tol):
                    changes.append(name)
            elif _differs(x, y, tol):
                changes.append(name)
        return changes

    def check_state(self, atoms, tol=1e-15):
        """Return the list of changes that require a new calculation.

        Extends ASE's check with the model's per-system input features: ``"features"`` is added
        if they differ from those used in the last calculation (and likewise ``"polar_inputs"`` and
        ``"dispersion_charge"``). These are read from ``atoms.info`` only when ASE's own check finds no
        change: any change already means a new calculation, so the list then holds ASE's changes alone.

        Parameters
        ----------
        atoms : ase.Atoms
            Structure about to be evaluated.
        tol : float, optional
            Tolerance of ASE's comparison of positions and cell.

        Returns
        -------
        list of str
            ASE change names, plus ``"features"`` if the input features changed.
        """
        changes = self._geometry_changes(atoms, tol)
        if changes:  # a new calculation anyway: skip reading the inputs from atoms.info
            return changes
        meta = self.model.program.meta
        if self.atoms is not None and (meta.get("embedding") or len(meta.get("program_heads") or ()) > 1):
            features = features_from_atoms(self.model.program, [atoms])  # also atoms.info["head"]
            if (self._feature_state is None
                    or features.keys() != self._feature_state.keys()
                    or any(not np.array_equal(v, self._feature_state[k])
                           for k, v in features.items())):
                changes.append("features")
        if self.atoms is not None and getattr(self.model, "takes_system_inputs", False):
            from .polar import inputs_from_atoms, inputs_key

            if inputs_key(inputs_from_atoms([atoms])) != self._polar_state:
                changes.append("polar_inputs")
        correction = self.model.dispersion
        if self.atoms is not None and correction is not None and correction.model == "d4":
            charge = correction.charges_from_atoms([atoms])
            if (self._dispersion_charge_state is None
                    or not np.array_equal(charge, self._dispersion_charge_state)):
                changes.append("dispersion_charge")
        return changes

    def _large_cuda_search(self, n):
        """Avoid constructing a stored ASE graph before the model can count its edges."""
        from .model import TurboMACE
        from ._driver_graph import _regen_cells

        return (self.neighbors.backend == "cuda"
                and (self.neighbors._auto or self.neighbors.skin == 0)
                and isinstance(self.model, TurboMACE) and self.model.dispersion is None
                and not self.model.takes_system_inputs and _regen_cells(self.model, n, gate=False))

    def _short_ase(self, atoms, properties):
        """Submit the currently valid list and collect packed results directly for a small fixed cell."""
        nl, model = self.neighbors, self.model
        outer = nl._ref
        if (outer is None or not outer.get("ase_short") or not nl._auto or not nl._cuda or nl.skin < AUTO_SKIN_SMALL
                or not 64 <= outer["n"] < AUTO_SKIN_ATOMS or "shell" in outer or "try_wider" in outer
                or "ase_fixed" not in (getattr(model, "_skin_rec", None) or ())
                or env_get("TM_DETERMINISTIC") not in (None, "", "0")
                or "energies" in properties or "stresses" in properties or "becs" in properties
                or "polarizability" in properties or model.dispersion is not None or model.takes_system_inputs
                or model.program.meta.get("embedding") or model.program.meta.get("program_heads")):
            return False
        # While waiting for the shorter-list trial, use the original list
        # with its own spherical motion bound. The due call must still pass
        # through _ase_inner, including after a failed direct launch.
        state = outer.get("inner")
        age = None
        if isinstance(state, dict):
            if not state.get("contained") or "contained" in outer:
                return False
            active, limit, motion = state, state["contained"], nl._small_motion
        elif isinstance(state, int):
            if state >= outer.get("inner_delay", ASE_INNER_DELAY):
                return False
            age = state
            limit = outer.get("ase_limit")
            if limit is None:
                if ("roundoff" not in outer or not outer["pos"].flags.c_contiguous
                        or not outer["condition"] * np.sqrt(np.finfo(float).eps) < 1):
                    return False
                limit = nl._ase_limit(outer, nl.skin)
                if not limit > 0:
                    return False
                outer["ase_limit"] = limit
            active, motion = outer, _core._skin_fixed_motion
        elif state is None and outer.get("contained"):
            active, limit, motion = outer, outer["contained"], nl._small_motion
        else:
            return False
        signature = outer.get("ase_signature")
        if signature is None:
            # Same anchor checks as _ase_topology. Keep bytes of the reference only.
            # The volume and topology then need just one cell and pbc comparison.
            cell, flags, numbers = outer["cell"], outer["pbc"], outer["numbers"]
            volume = stress_volume(cell, flags, model.is_polar)
            signature = (cell.tobytes(), flags.tobytes(), numbers.tobytes(), numbers.dtype, volume)
            outer["ase_signature"] = signature
        box, flags, species, dtype, volume = signature
        pos, cell, pbc, numbers = np.asarray(atoms.positions), atoms.cell.array, atoms.pbc, np.asarray(atoms.numbers)
        if (not volume > 0 or pos.dtype != np.float64 or not pos.flags.c_contiguous
                or pos.shape != active["pos"].shape or numbers.dtype != dtype or numbers.ndim != 1
                or cell.dtype != np.float64 or pbc.dtype != np.bool_ or cell.tobytes() != box
                or pbc.tobytes() != flags or numbers.tobytes() != species
                or not motion(pos, active["pos"], limit)):
            return False
        # Recheck the prepared topology, pinned buffers and stream on every call.
        pending = model._launch_fixed_ase(active, cell, pbc, pos, volume)
        if pending is None:
            return False
        model._result_pending = True
        try:
            try:
                self._snapshot(atoms)
            finally:
                model._finish_skin_io(pending[0])
            hv = pending[-1]["h_out"]
            out = self.results
            out["energy"] = out["free_energy"] = float(hv["e"][0])
            out["forces"] = hv["f"].copy()
            # Divide each component before averaging, as in _collect_skin_cuda and _voigt.
            (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = hv["w"][0].tolist()
            out["stress"] = np.array([xx / volume, yy / volume, zz / volume,
                                      (yz / volume + zy / volume) / 2, (xz / volume + zx / volume) / 2,
                                      (xy / volume + yx / volume) / 2])
        finally:
            model._result_pending = False
        self._feature_state = {}
        if age is not None:
            outer["inner"] = age + 1
        return True

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        """Evaluate the requested properties, caching derivatives together when computed.

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Structure to evaluate.
        properties : sequence of str, optional
            Requested properties. The stress is always computed together with the forces when the cell spans a
            positive volume, so that ASE caches it and a later
            ``get_stress()`` (for example from a barostat) does not trigger a second evaluation;
            ``"energies"`` returns per-atom energies and ``"stresses"`` per-atom stresses (only when the stress is
            computed).
        system_changes : list of str, optional
            Changes since the last calculation, as given by ASE.
        """
        _check_pending_result(self.model)
        # Direct calculate() callers can bypass ASE's get_property cache
        # invalidation. A new geometry must not inherit optional results.
        if system_changes:
            self.results = {}
        try:
            # ASE's Calculator.calculate keeps a copy of the atoms (self.atoms) and makes sure the directory exists. On the
            # CUDA fast path the engine is launched first, from ``atoms`` itself (the copy has the same values), and the
            # copy is made while the device runs (TM_ASE_LAUNCH_FIRST=0: the copy first, A/B)
            src = self.atoms if atoms is None else atoms
            if getattr(self, "_directory_seen", None) != self._directory:  # looked at once per value, not every step
                os.makedirs(self._directory, exist_ok=True)
                self._directory_seen = self._directory
            if atoms is not None and not _launch_first():
                self._snapshot(atoms)
                atoms, src = None, self.atoms
            if self.model.is_cuda:
                import torch

                # The native launch and graph preparation select the engine GPU.
                # Restore the caller's device after the whole evaluation, including
                # short-list hits and errors. Leave same-device callbacks alone.
                index = self.model._cuda_index()
                if torch.cuda.current_device() != index:
                    with torch.cuda.device(index):
                        return self._calculate(atoms, src, properties)
            self._calculate(atoms, src, properties)
        except BaseException:
            # The snapshot may already describe the failed geometry while
            # the device is finishing. A later getter must retry the call.
            self.reset()
            raise

    def _calculate(self, atoms, src, properties):
        derivatives = not (self.energy_only and _ENERGIES.issuperset(properties))
        # Both packed CUDA launch paths include the backward pass.
        if (derivatives and atoms is not None and self.model.is_cuda and 64 <= len(atoms) < AUTO_SKIN_ATOMS
                and env_get("TM_ASE_SHORT_IO") != "0" and self._short_ase(atoms, properties)):
            return
        # the stress volume (a 3x3 determinant) changes only with the cell, the periodic flags or the model: kept
        cell_array, pbc = src.cell.array, src.pbc
        key = (cell_array.tobytes(), pbc.tobytes(), cell_array.dtype, pbc.dtype, self.model.is_polar)
        held = getattr(self, "_volume_held", None)
        if held is not None and held[0] == key:
            volume = held[1]
        else:
            volume = stress_volume(cell_array, pbc, self.model.is_polar)
            self._volume_held = (key, volume)
        want_stress = derivatives and volume > 0
        want_energies = "energies" in properties
        want_stresses = want_stress and "stresses" in properties  # per-atom stresses
        # the features are read from atoms.info once per calculation: for the engine and as the state compared by
        # check_state (features_from_atoms returns new arrays, never views of atoms.info or atoms.arrays)
        features = features_from_atoms(self.model.program, [src])
        res = pending = None
        # Decide before topology() allocates the full edge list. A large compute
        # builds the cell list once and can regenerate edges tile by tile.
        large = (self.model.is_cuda and len(src) > _REGEN_CHECK_ATOMS and self._large_cuda_search(len(src))
                 or starts_cut(self.model, len(src)))
        if derivatives and not large and self.model.is_cuda and self.neighbors.skin > 0 and not want_stresses:
            search = (self.neighbors._ase_topology if not want_energies and 64 <= len(src) <= 65536
                      else self.neighbors.topology)
            ref, cell, pbc, pos = search(src)
            if (want_stress and not want_energies and not features and isinstance(ref, dict)
                    and self.model.dispersion is None and not self.model.takes_system_inputs):
                pending = self.model._launch_fixed_ase(ref, cell, pbc, pos, volume)
            if pending is None:
                pending = self.model._launch_skin_cuda(src, ref, cell, pbc, pos, want_stress, want_energies,
                                                       features=features, volume=volume)
        if pending is not None:
            self.model._result_pending = True
            try:
                try:
                    if atoms is not None:
                        self._snapshot(atoms)
                finally:
                    # Drain the transfer even if copying the atoms failed.
                    res = self.model._collect_skin_cuda(pending)
            finally:
                # finish_io releases the GIL. These slots belong to this
                # call until the host arrays have been copied out.
                self.model._result_pending = False
        elif atoms is not None:
            self._snapshot(atoms)
        if large:
            res = self.model.compute(self.atoms, forces=derivatives, stress=want_stress,
                                     node_energy=want_energies, atom_virial=want_stresses)
        if res is None and self.neighbors._kept is not None and derivatives and not want_energies and not want_stresses:
            res = self.model._compute_kept(self.neighbors, self.atoms, want_stress)
        if res is None:
            with omp_threads(self.model):  # the model's num_threads
                g, cells, pbcs = self.neighbors(self.atoms)
            if getattr(self.model, "_keep_list", None) is not None:  # (the Gaudi model has none)
                self.model._keep_list(self.neighbors, self.atoms, g)
            res = self.model._compute_built([self.atoms], g, cells, pbcs, derivatives, want_stress, want_energies, True,
                                            features=features, **({"atom_virial": True} if want_stresses else {}))
        self.results["energy"] = self.results["free_energy"] = float(res["energy"])
        if derivatives:
            self.results["forces"] = res["forces"]
        if want_energies:
            self.results["energies"] = res["node_energy"]
        if want_stress:
            self.results["stress"] = _voigt(res["stress"])
        if want_stresses:  # ASE's per-atom stress: the atom's virial share over the cell volume, summing to "stress"
            vol = abs(np.linalg.det(self.atoms.cell.array))
            w = res["atom_virial"] / vol if vol > 1e-10 else np.zeros_like(res["atom_virial"])  # as compute's stress
            self.results["stresses"] = full_3x3_to_voigt_6_stress(w)
        if "charges" in res:  # polar models
            self.results["charges"] = res["charges"]
            self.results["dipole"] = res["dipole"]
        elif "dipole" in res:  # MACEField: -dE/dfield
            self.results["dipole"] = res["dipole"]
        if "latent_charges" in res:  # MACELES: mace-torch's latent charges as ASE's charges
            self.results["charges"] = res["latent_charges"]
        if "becs" in properties or "polarizability" in properties:  # field response, only when asked
            from .response import compute_with_response

            r = compute_with_response(self.model, [self.atoms], True, forces=False, stress=False)
            self.results["becs"] = r["becs"]
            self.results["polarizability"] = r["polarizability"]
        self._remember_inputs(features)

    def _remember_inputs(self, features):
        # ASE's atom comparison omits atoms.info, whose values can also be
        # mutated in place. Keep independent copies of the effective inputs.
        self._feature_state = {k: v.copy() for k, v in features.items()}
        correction = self.model.dispersion
        if correction is not None and correction.model == "d4":
            self._dispersion_charge_state = correction.charges_from_atoms([self.atoms]).copy()
        if getattr(self.model, "takes_system_inputs", False):
            from .polar import inputs_from_atoms, inputs_key

            self._polar_state = inputs_key(inputs_from_atoms([self.atoms]))


class FieldContributionCalculator(_Calculator):
    """ASE energy, forces and stress induced by a uniform electric field on a polar or MACEField model.

    Subtract the zero-field prediction at the same geometry (and, for polar models, charge and spin) from the
    prediction at the field: ``atoms.info["external_field"]`` (V/Angstrom), or ``electric_field`` when given. The
    difference can be added to another zero-field potential with ASE's ``SumCalculator``, for a field acting on a model
    that has no field input of its own. Stress requires a cell of positive volume. Polar models also require full periodicity.

    Parameters
    ----------
    model : TurboMACE or path-like
        Polar model, or MACEField model, or the path of its exported file.
    electric_field : array_like of 3 floats, optional
        The field in V/Angstrom. A given field overrides ``atoms.info["external_field"]``.
    skin, neighbor_backend : optional
        Neighbour-list settings for both evaluations, as in :class:`TurboMACECalculator`.
    **load_options
        Options of :func:`turbomace.load` for the field-sensitive model.

    Notes
    -----
    ``results`` holds ``"energy"`` (= ``"free_energy"``), ``"forces"`` and, for a cell of positive volume, ``"stress"``
    (Voigt, eV/Angstrom^3): all of them differences ``X(field) - X(0)``. Use ``TurboMACECalculator`` to request a MACEField
    dipole, Born effective charges or polarizability.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, *, electric_field=None, skin="auto", neighbor_backend=None, **load_options):
        from .model import as_model

        super().__init__()
        self.model = as_model(model, **load_options)
        if not (self.model.is_polar or getattr(self.model, "is_field", False)):
            raise ValueError("FieldContributionCalculator requires a polar or MACEField model with an external field "
                             "input")
        self.electric_field = None
        if electric_field is not None:
            f = np.asarray(electric_field, dtype=float)
            if f.shape != (3,) or not np.all(np.isfinite(f)):
                raise ValueError("electric_field must be three finite numbers (V/Angstrom)")
            self.electric_field = f
        # Share the weights and engine. Independent ASE caches keep the zero-field result
        # available for a field sweep at fixed geometry.
        self._field = TurboMACECalculator(self.model, skin=skin, neighbor_backend=neighbor_backend)
        self._zero = TurboMACECalculator(self.model, skin=skin, neighbor_backend=neighbor_backend)

    def __copy__(self):
        """A calculator sharing the model, with its own inner calculators, cached atoms and results (#980)."""
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.results = dict(self.results)
        new.parameters = type(self.parameters)(self.parameters)
        new.atoms = None if self.atoms is None else self.atoms.copy()
        new._field, new._zero = copy.copy(self._field), copy.copy(self._zero)
        return new

    def _at_field(self, atoms):
        if self.electric_field is None:
            return atoms
        on = atoms.copy()
        on.info["external_field"] = [float(x) for x in self.electric_field]
        return on

    def check_state(self, atoms, tol=1e-15):
        # Includes charge, spin, embedding inputs and in-place edits of the applied field.
        return self._field.check_state(self._at_field(atoms), tol=tol)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        on = self._at_field(self.atoms)
        zero = self.atoms.copy()
        zero.info["external_field"] = [0.0, 0.0, 0.0]
        # One energy call also fills forces, free_energy and any supported cell stress.
        self._field.get_potential_energy(on)
        self._zero.get_potential_energy(zero)
        self.results = {k: self._field.results[k] - self._zero.results[k]
                        for k in self.implemented_properties if k in self._field.results}
