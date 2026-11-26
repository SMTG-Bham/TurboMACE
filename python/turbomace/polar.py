"""Per-system inputs of polar models (mace-torch's ``PolarMACE``, MACE-POLAR).

A polar model adds long-range electrostatics to the local MACE energy: spin-resolved atomic multipoles,
equilibrated to each system's total charge and spin, interact through Gaussian-type-orbital potentials (k-space
for systems with a periodic direction, real space for open ones), optionally in a uniform external field. The
engine therefore needs, per system, the cell and periodic flags, the total charge, the spin multiplicity
(``2S + 1``) and the external field.

Attributes
----------
KEYS : dict of str to tuple of str
    ``atoms.info`` keys read for each input, in order of preference (mace-torch's calculator reads ``charge``,
    ``spin`` and ``external_field``).
DEFAULTS : dict of str to object
    Values used when an input is not given: neutral, singlet (multiplicity 1), no field.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .embedding import system_inputs_from_atoms

KEYS = {
    "total_charge": ("total_charge", "charge"),
    "total_spin": ("total_spin", "spin"),
    "external_field": ("external_field",),
}
DEFAULTS = {"total_charge": 0.0, "total_spin": 1.0, "external_field": (0.0, 0.0, 0.0)}


def is_polar(program) -> bool:
    """Whether a program has the long-range ops of a polar model."""
    return "polar" in getattr(program, "meta", {})


OPEN_CELLS = ("box", "given")


def open_cell(program) -> str:
    """The cell of an open structure under ``pbc_handling`` ``"pbc"`` or ``"slab"`` in a polar program: ``"box"``
    (mace-torch's box around the atoms; also for programs that do not say) or ``"given"`` (#511)."""
    for op in program.ops:
        if op.op in ("lr_feat", "lr_energy"):
            return str(op.attrs.get("open_cell", "box"))
    return "box"


def open_cell_applies(program) -> bool:
    """Whether ``polar_open_cell`` changes anything for ``program``: a polar program exported with ``pbc_handling``
    ``"pbc"`` or ``"slab"`` (#511)."""
    return any(op.op in ("lr_feat", "lr_energy") and op.attrs.get("mode") in ("pbc", "slab") for op in program.ops)


def with_open_cell(program, value: str):
    """``program`` with the long-range ops' ``open_cell`` set to ``value`` (``"box"`` or ``"given"``, #511): a shallow
    copy (meta and tensors shared) when it changes anything, else ``program`` itself.

    Under ``pbc_handling`` ``"pbc"`` and ``"slab"`` an open structure (no periodic flag) runs its k-space sum in
    mace-torch's box around the atoms (``"box"``: their extent plus ``2 r_max + 1`` along x, y and z, as mace-torch's
    calculator does) or in the cell given with it (``"given"``: TurboMACE before #511). Other handlings ignore it.
    """
    import copy
    from dataclasses import replace

    if value not in OPEN_CELLS:
        raise ValueError(f"polar_open_cell must be one of {OPEN_CELLS} or None, got {value!r}")
    if not is_polar(program) or open_cell(program) == value:
        return program
    out = copy.copy(program)
    out.ops = [replace(op, attrs={**op.attrs, "open_cell": value}) if op.op in ("lr_feat", "lr_energy") else op
               for op in program.ops]
    return out


def inputs_from_atoms(atoms_list) -> Dict[str, np.ndarray]:
    """Total charge, spin multiplicity and external field of each structure, from ``atoms.info``.

    Parameters
    ----------
    atoms_list : sequence of ase.Atoms
        Structures in batch order.

    Returns
    -------
    dict of str to numpy.ndarray
        ``"total_charge"`` ``(S,)``, ``"total_spin"`` ``(S,)`` and ``"external_field"`` ``(S, 3)``, float64.

    Raises
    ------
    ValueError
        If a value is not real and finite, or an external field is not a 3-vector.
    """
    out = system_inputs_from_atoms(atoms_list, KEYS, DEFAULTS)  # a key present with None counts as absent
    return check_inputs(len(atoms_list), out["total_charge"], out["total_spin"], out["external_field"])


def check_inputs(n_systems: int, total_charges=None, total_spins=None, external_fields=None) -> Dict[str, np.ndarray]:
    """Validate the per-system inputs (``None`` takes the defaults) and return them as float64 arrays."""
    S = int(n_systems)

    def arr(name, v, shape):
        if v is None:
            return np.broadcast_to(np.asarray(DEFAULTS[name], dtype=np.float64), shape).copy()
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        a = np.asarray(v)
        if np.iscomplexobj(a) or a.dtype == object:
            raise ValueError(f"{name} must contain real values")
        a = np.asarray(a, dtype=np.float64)
        if a.size == int(np.prod(shape)):
            a = a.reshape(shape)
        elif name == "external_field" and a.shape == (3,):
            a = np.broadcast_to(a, shape).copy()
        else:
            raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite")
        return np.ascontiguousarray(a)

    return {"total_charge": arr("total_charge", total_charges, (S,)),
            "total_spin": arr("total_spin", total_spins, (S,)),
            "external_field": arr("external_field", external_fields, (S, 3))}


def set_inputs(engine, n_systems: int, cells, pbc, total_charges=None, total_spins=None,
               external_fields=None) -> None:
    """Hand the per-system inputs of the next evaluation to a polar engine.

    Parameters
    ----------
    engine : object
        A CPU, CUDA or Metal engine of a polar model.
    n_systems : int
        Number of systems.
    cells : array_like
        Row-vector cells ``(S, 3, 3)`` in Angstrom (also for open systems, where they are not used).
    pbc : array_like
        Periodic flags ``(S, 3)`` (or ``(3,)`` for all systems).
    total_charges, total_spins, external_fields : array_like, optional
        Total charge ``(S,)`` in e, spin multiplicity ``(S,)`` and external field ``(S, 3)`` (or ``(3,)``) in
        V/Angstrom; defaults :data:`DEFAULTS`.

    Raises
    ------
    ValueError
        If ``cells`` or ``pbc`` is missing or has the wrong shape, or an input is invalid.
    """
    S = int(n_systems)
    if cells is None or pbc is None:
        raise ValueError("polar models need the cells and periodic flags of every system (cells=, pbc=)")
    c = cells.detach().cpu().numpy() if hasattr(cells, "detach") else np.asarray(cells)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 3, 3) if np.size(c) == 9 * S else None
    if c is None:
        raise ValueError(f"cells must have shape ({S}, 3, 3)")
    p = pbc.detach().cpu().numpy() if hasattr(pbc, "detach") else np.asarray(pbc)
    p = np.asarray(p, dtype=bool)
    if p.shape == (3,):
        p = np.broadcast_to(p, (S, 3))
    if p.size != 3 * S:
        raise ValueError(f"pbc must have shape ({S}, 3) or (3,)")
    x = check_inputs(S, total_charges, total_spins, external_fields)
    engine.set_system_inputs(S, np.ascontiguousarray(c.reshape(-1)), np.ascontiguousarray(p.reshape(-1), dtype=np.float64),
                             x["total_charge"], x["total_spin"], x["external_field"].reshape(-1))


def inputs_key(inputs: Optional[Dict[str, np.ndarray]]):
    """A comparable copy of :func:`inputs_from_atoms` output (for calculators' change checks)."""
    if inputs is None:
        return None
    return tuple((k, inputs[k].tobytes()) for k in sorted(inputs))


def reconcile_charges(d4_charges, total_charge):
    """The total charges of a model with D4 dispersion and polar electrostatics: one value per system serves both.

    ``d4_charges`` (``Dispersion.charges_from_atoms``; ``None`` without D4 charges, e.g. D3) must equal the polar
    model's ``total_charge``, which is returned.

    Raises
    ------
    ValueError
        If the two differ (e.g. a fixed ``Dispersion(charge=...)`` with no charge in ``atoms.info``).
    """
    if d4_charges is not None and not np.array_equal(np.asarray(d4_charges), total_charge):
        raise ValueError("the D4 total charge and the polar model's total charge differ")
    return total_charge


def system_inputs(atoms_list, dispersion=None, polar=False) -> Dict[str, np.ndarray]:
    """The per-system keyword arguments of an engine call on ``atoms_list`` (``compute_graph``, ``compute_torch``):
    D4 total charges (``dispersion``, a :class:`~turbomace.Dispersion` or ``None``) and, with ``polar``, the polar
    model's charges, spin multiplicities and external fields, with the charges reconciled
    (:func:`reconcile_charges`). Empty for a model with neither."""
    kw = {}
    charges = None
    if dispersion is not None:
        charges = kw["total_charges"] = dispersion.charges_from_atoms(atoms_list)
    if polar:
        x = inputs_from_atoms(atoms_list)
        kw.update(total_charges=reconcile_charges(charges, x["total_charge"]), total_spins=x["total_spin"],
                  external_fields=x["external_field"])
    return kw
