"""ASE calculator backed by a TurboMACE model.

Energies are in eV, forces in eV/Angstrom and stresses in eV/Angstrom^3 (ASE units).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from ase.calculators.calculator import Calculator, all_changes, equal
from ase.stress import full_3x3_to_voigt_6_stress

from .embedding import features_from_atoms
from .model import resolve_potential
from ._threads import omp_threads
from ._stress import stress_volume
from .neighbors import SkinGraphBuilder, check_neighbor_backend

#: The keywords of ASE's ``Calculator.__init__`` the calculator passes on; any other raises ``TypeError`` (#474).
_ASE_KEYWORDS = frozenset(("restart", "ignore_bad_restart_file", "label", "atoms", "directory"))


def _refresh_atoms(target, atoms) -> bool:
    """Make ``target`` (an earlier ``Atoms.copy()``) equal to ``atoms.copy()`` in place; ``False`` if it cannot be.

    ``Atoms.copy`` builds a new object on every call (about 50 us at any size, mostly the constructor), which is 5% of
    a 135-atom GPU step. Structures of one layout (same arrays, shapes and types, no constraints) only need their
    values copied. Everything ``Atoms.copy`` carries is written: every array, the cell, the periodic flags, the cell
    displacement and a shallow copy of ``info``."""
    if (type(target) is not type(atoms) or atoms.constraints or target.constraints
            or target.arrays.keys() != atoms.arrays.keys()):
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
    return True


_ARRAY_CHANGES = tuple(c for c in all_changes if c not in ("cell", "pbc"))
_INF = float("inf")


def _differs(a, b, tol) -> bool:
    """``not ase.calculators.calculator.equal(a, b, atol=tol)`` for two arrays, without ``np.allclose``.

    ``equal`` is ``np.allclose(a, b, rtol=0, atol=tol)``: 4 to 5 array temporaries and a ``float(any)`` per call, 30-40 us
    each. Identical arrays are equal; float64 arrays with one finite largest difference are equal exactly when that
    difference is within ``tol`` (``|a - b| <= tol``, the test ``isclose`` makes for finite values); anything else
    (other dtypes, NaN or infinity involved: ``isclose`` treats equal infinities as close) is left to ``equal``."""
    if a.shape != b.shape:
        return True
    if a.size == 0 or np.array_equal(a, b):
        return False
    if a.dtype == np.float64 and b.dtype == np.float64:
        m = np.abs(a - b).max()
        if m <= tol:
            return False
        if m < _INF:  # finite: no NaN and no infinity among the differences, so none among the values
            return True
    return not equal(a, b, atol=tol)


class TurboMACECalculator(Calculator):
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
        The options of :func:`turbomace.load` (``head``, #549: one head of a multi-head file), by one rule for every
        front end
        (:func:`~turbomace.model.as_model`, #474): they configure a model loaded from a path
        (``precision`` defaults to ``"fp32"`` on ``device="metal"``, else ``"fp64"``), and for a
        loaded model a value that differs from its configuration raises ``ValueError``
        (``device="cuda"`` matches any CUDA device). D4 dispersion reads the total charge from
        ``atoms.info`` and invalidates cached results when it changes.
    skin : float or "auto", optional
        Verlet skin in Angstrom. The default ``"auto"`` is 1.0 for a structure of under 1024
        atoms on a CUDA model and 0.5 otherwise (larger structures, other devices): a small GPU
        evaluation is limited by its launches, not by its pairs, so the wider skin costs little
        there and saves most of the list rebuilds. The neighbour list is built out to
        ``r_max + skin`` and reused across calls while no pair can have entered the cutoff,
        including under a changing cell (see :class:`~turbomace.neighbors.SkinGraphBuilder`), so
        MD, relaxations and finite-difference loops rebuild it only now and then. The extra edges
        between ``r_max`` and ``r_max + skin`` cost a little engine time. ``0`` rebuilds the
        list on every call.
    neighbor_backend : str, optional
        ``"native"`` (C++ on the CPU), ``"vesin"`` or ``"cuda"`` (the GPU cell list, needs a
        CUDA build and device); another name raises ``ValueError``. The default is ``"cuda"`` for a
        model on the GPU and ``"native"`` otherwise. See :func:`~turbomace.neighbors.build_graph`.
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
        ``"forces"`` has shape ``(N, 3)`` in eV/Angstrom, ``"energies"`` (per-atom energies, shape
        ``(N,)``, eV) is stored only when requested, and ``"stress"`` (Voigt, shape ``(6,)``,
        eV/Angstrom^3) is stored only when requested and the cell spans a positive volume (#552: also slabs,
        wires and molecules in a box; polar models only when periodic in all three directions). ``"stresses"`` (per-atom stresses, Voigt, shape ``(N, 6)``, eV/Angstrom^3) is stored only when
        requested when ``"stress"`` is (#477): ASE's convention (that of its
        Lennard-Jones calculator and of mace-torch's), each atom's virial share divided by the cell volume, so the
        atoms sum to ``"stress"`` (``atoms.get_stresses().sum(0) == atoms.get_stress()``). Polar models, models with
        a dispersion correction and Metal and HIP models do not list it. Polar models also store ``"charges"``
        (atomic charges, shape ``(N,)``, e) and ``"dipole"`` (the total dipole ``sum_i (q_i r_i + p_i)``, shape
        ``(3,)``, e Angstrom) on every evaluation, so ``atoms.get_charges()`` and ``atoms.get_dipole_moment()``
        work; other models do not list these properties.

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
    box (#552). Without such a cell (or for a polar model that is not periodic in all three directions) the
    stress is not computed, so asking for it makes ASE raise its usual error for a missing property.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress", "energies", "stresses"]

    def __init__(self, model, radial: Optional[str] = None, spline_tol: Optional[float] = None,
                 skin="auto", neighbor_backend: Optional[str] = None,
                 dispersion=None, device: Optional[str] = None, precision: Optional[str] = None, elements=None,
                 spline_mem_budget: Optional[int] = None, num_threads: Optional[int] = None, head=None, **kwargs):
        unknown = sorted(set(kwargs) - _ASE_KEYWORDS)
        if unknown:
            raise TypeError(f"TurboMACECalculator got unexpected keyword argument(s) {', '.join(map(repr, unknown))} "
                            f"(ASE's own are {', '.join(sorted(_ASE_KEYWORDS))})")
        super().__init__(**kwargs)
        self.model = resolve_potential(model, "TurboMACECalculator", radial=radial, spline_tol=spline_tol,
                                       dispersion=dispersion, device=device, precision=precision, elements=elements,
                                       spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head)
        props = list(type(self).implemented_properties)
        try:  # per-atom stresses: CPU and CUDA models without polar terms or dispersion (#477)
            self.model._check_atom_virial()
        except (AttributeError, ValueError, NotImplementedError):  # AttributeError: a stand-in without the check
            props.remove("stresses")
        if getattr(self.model, "is_polar", False):
            props += ["charges", "dipole", "becs", "polarizability"]  # the last two: field response (#545)
        elif getattr(self.model, "is_field", False):  # MACEField: the dipole -dE/dfield and the field response (#545)
            props += ["dipole", "becs", "polarizability"]
        if props != type(self).implemented_properties:
            self.implemented_properties = props
        if neighbor_backend is None:
            neighbor_backend = "cuda" if str(self.model.device).startswith("cuda") else "native"
        check_neighbor_backend(neighbor_backend)
        if getattr(self.model, "is_hip", False) and neighbor_backend == "cuda":
            raise NotImplementedError("HIP models use host neighbour lists; neighbor_backend='cuda' "
                                      "selects the NVIDIA implementation")
        self.neighbors = SkinGraphBuilder(self.model.r_max, self.model.species_of, skin=skin,
                                          cuda=bool(getattr(self.model, "is_cuda", False)),
                                          backend=neighbor_backend)
        self._feature_state = None
        self._dispersion_charge_state = None
        self._polar_state = None

    def _snapshot(self, atoms):
        """ASE's ``self.atoms = atoms.copy()`` of :meth:`Calculator.calculate`, without a new object when the copy
        this calculator made last has the same layout (#104). ASE drops ``self.atoms`` whenever the structure has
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
        order of the arrays follows a set). ASE's check cost 115-145 us per call (#505), this one 14-19 us.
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
        if changes:  # a new calculation anyway: skip reading the inputs from atoms.info (#522)
            return changes
        meta = self.model.program.meta
        if self.atoms is not None and (meta.get("embedding") or len(meta.get("program_heads") or ()) > 1):
            features = features_from_atoms(self.model.program, [atoms])  # also atoms.info["head"] (#516)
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

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        """Evaluate energy and forces, and stress or per-atom energies if requested.

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Structure to evaluate.
        properties : sequence of str, optional
            Requested properties. The stress is always computed together with the forces when the cell spans a
            positive volume (#552), so that ASE caches it and a later
            ``get_stress()`` (for example from a barostat) does not trigger a second evaluation;
            ``"energies"`` returns per-atom energies and ``"stresses"`` per-atom stresses (only when the stress is
            computed).
        system_changes : list of str, optional
            Changes since the last calculation, as given by ASE.
        """
        # ASE's Calculator.calculate: keep a copy of the atoms and make sure the directory exists (the directory is
        # looked at once per value rather than on every step)
        if atoms is not None:
            self._snapshot(atoms)
        if getattr(self, "_directory_seen", None) != self._directory:
            os.makedirs(self._directory, exist_ok=True)
            self._directory_seen = self._directory
        want_stress = stress_volume(self.atoms.cell.array, self.atoms.pbc, self.model.is_polar) > 0  # (#552)
        want_energies = "energies" in properties
        want_stresses = want_stress and "stresses" in properties  # per-atom stresses (#477)
        # the features are read from atoms.info once per calculation: for the engine and as the state compared by
        # check_state (#522; features_from_atoms returns new arrays, never views of atoms.info or atoms.arrays)
        features = features_from_atoms(self.model.program, [self.atoms])
        res = None
        if self.model.is_cuda and self.neighbors.skin > 0 and not want_stresses:
            ref, cell, pbc, pos = self.neighbors.topology(self.atoms)
            res = self.model._compute_skin_cuda(self.atoms, ref, cell, pbc, pos, want_stress, want_energies,
                                                features=features)
        if res is None:
            with omp_threads(self.model):  # the model's num_threads (#505)
                g, cells, pbcs = self.neighbors(self.atoms)
            res = self.model._compute_built([self.atoms], g, cells, pbcs, True, want_stress, want_energies, True,
                                            features=features, **({"atom_virial": True} if want_stresses else {}))
        self.results["energy"] = self.results["free_energy"] = float(res["energy"])
        self.results["forces"] = res["forces"]
        if want_energies:
            self.results["energies"] = res["node_energy"]
        if want_stress:
            self.results["stress"] = full_3x3_to_voigt_6_stress(res["stress"])
        if want_stresses:  # ASE's per-atom stress: the atom's virial share over the cell volume, summing to "stress"
            vol = abs(np.linalg.det(self.atoms.cell.array))
            w = res["atom_virial"] / vol if vol > 1e-10 else np.zeros_like(res["atom_virial"])  # as compute's stress
            self.results["stresses"] = full_3x3_to_voigt_6_stress(w)
        if "charges" in res:  # polar models
            self.results["charges"] = res["charges"]
            self.results["dipole"] = res["dipole"]
        elif "dipole" in res:  # MACEField: -dE/dfield (#545)
            self.results["dipole"] = res["dipole"]
        if "becs" in properties or "polarizability" in properties:  # field response, only when asked (#545)
            from .response import compute_with_response

            r = compute_with_response(self.model, [self.atoms], True, forces=False, stress=False)
            self.results["becs"] = r["becs"]
            self.results["polarizability"] = r["polarizability"]
        # ASE's atom comparison omits atoms.info, whose values can also be
        # mutated in place. Keep independent copies of the effective inputs.
        self._feature_state = {k: v.copy() for k, v in features.items()}
        correction = self.model.dispersion
        if correction is not None and correction.model == "d4":
            self._dispersion_charge_state = correction.charges_from_atoms([self.atoms]).copy()
        if getattr(self.model, "takes_system_inputs", False):
            from .polar import inputs_from_atoms, inputs_key

            self._polar_state = inputs_key(inputs_from_atoms([self.atoms]))


class FieldContributionCalculator(Calculator):
    """What a uniform electric field adds to a MACEField model: the energy, forces and stress at the field minus those
    at zero field (#545, part B).

    The result can be added to another calculator's, for a field acting on a model that has no field input of its own:
    ``SumCalculator([base, FieldContributionCalculator(model, electric_field=(0, 0, 0.1))])`` (``ase.calculators.mixing``).
    Both evaluations run as one batch of two structures of the same model.

    Parameters
    ----------
    model : TurboMACE or path-like
        A MACEField model (a program exported from a mace-field checkpoint).
    electric_field : array_like of 3 floats, optional
        The field in V/Angstrom. Default: ``atoms.info["external_field"]`` of each structure (as for the other models
        that take a field), zero when it has none. A given field overrides ``atoms.info``.
    radial, spline_tol, device, precision, elements, spline_mem_budget, num_threads : optional
        As for :class:`TurboMACECalculator` (MACEField models run on the CPU only so far).

    Notes
    -----
    ``results`` holds ``"energy"`` (= ``"free_energy"``), ``"forces"`` and, for a cell of positive volume, ``"stress"``
    (Voigt, eV/Angstrom^3): all of them differences ``X(field) - X(0)``. The dipole, polarisation, Born charges and
    susceptibility belong to the model itself: ``TurboMACECalculator`` returns them (``results["dipole"]``,
    ``"becs"``, ``"polarizability"``).
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, electric_field=None, radial: Optional[str] = None, spline_tol: Optional[float] = None,
                 device: Optional[str] = None, precision: Optional[str] = None, elements=None,
                 spline_mem_budget: Optional[int] = None, num_threads: Optional[int] = None, **kwargs):
        unknown = sorted(set(kwargs) - _ASE_KEYWORDS)
        if unknown:
            raise TypeError(f"FieldContributionCalculator got unexpected keyword argument(s) "
                            f"{', '.join(map(repr, unknown))} (ASE's own are {', '.join(sorted(_ASE_KEYWORDS))})")
        super().__init__(**kwargs)
        self.model = resolve_potential(model, "FieldContributionCalculator", radial=radial, spline_tol=spline_tol,
                                       dispersion=None, device=device, precision=precision, elements=elements,
                                       spline_mem_budget=spline_mem_budget, num_threads=num_threads)
        if not getattr(self.model, "is_field", False):
            raise ValueError("FieldContributionCalculator needs a MACEField model (one exported from a mace-field "
                             "checkpoint)")
        self.electric_field = None if electric_field is None else self._check_field(electric_field)
        self._field_state = None

    @staticmethod
    def _check_field(field):
        f = np.asarray(field, dtype=float)
        if f.shape != (3,) or not np.all(np.isfinite(f)):
            raise ValueError("electric_field must be three finite numbers (V/Angstrom)")
        return f

    def _field_of(self, atoms):
        if self.electric_field is not None:
            return self.electric_field
        v = atoms.info.get("external_field")
        return np.zeros(3) if v is None else self._check_field(v)

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if not changes and self.atoms is not None:
            f = self._field_of(atoms)
            if self._field_state is None or not np.array_equal(f, self._field_state):
                changes.append("electric_field")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        at = self.atoms
        field = self._field_of(at)
        on, off = at.copy(), at.copy()
        on.info = dict(at.info, external_field=[float(x) for x in field])
        off.info = dict(at.info, external_field=[0.0, 0.0, 0.0])
        want_stress = stress_volume(at.cell.array, at.pbc, False) > 0
        with omp_threads(self.model):
            res = self.model.compute([on, off], forces=True, stress=want_stress)
        n = len(at)
        self.results["energy"] = self.results["free_energy"] = float(res["energy"][0] - res["energy"][1])
        self.results["forces"] = res["forces"][:n] - res["forces"][n:]
        if want_stress:
            self.results["stress"] = full_3x3_to_voigt_6_stress(res["stress"][0] - res["stress"][1])
        self._field_state = field.copy()