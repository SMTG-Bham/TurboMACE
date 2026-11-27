"""Field response of polar models: Born effective charges, polarisability and polarisation (#545, part A).

A polar model (mace-torch's ``PolarMACE``) takes a uniform external electric field ``E`` (``atoms.info["external_field"]``,
V/Angstrom) and returns forces and the total dipole ``mu = sum_i (q_i r_i + p_i)`` (e Angstrom) with it. The response
properties are derivatives in the field, here by **central finite differences in the field** (six extra evaluations of
the batch, one pair per field axis; the exact path through the field input is not done):

* Born effective charges ``Z*[i, a, b] = dF_{i,b} / dE_a`` (e), equal to ``dmu_a / dr_{i,b}``: ``a`` the field (and
  dipole) axis, ``b`` the force (and displacement) axis;
* polarisability ``alpha[a, b] = dmu_a / dE_b`` (e Angstrom^2 / V);
* polarisation ``P = mu / V`` (e / Angstrom^2) for a cell periodic in all three directions (``nan`` otherwise).

**Polarisation branch.** ``mu`` is taken from the positions as given, with no wrapping: ``P`` is the dipole of the
atoms in the cell as written, one branch of the multivalued polarisation of a periodic crystal, which changes by
``e R / V`` (``R`` a lattice vector) when an atom's image is chosen differently. Differences of ``P`` between
structures with continuously moved atoms (and the BECs and ``alpha``, which are derivatives at fixed positions) do
not depend on the branch; an absolute ``P`` does. :func:`polarization_quantum` returns the three quanta ``e a_i / V``.
The sum of a charged cell's dipole also depends on the origin.

Neutral periodic cells obey the acoustic sum rule ``sum_i Z*[i] = 0`` (the model's forces sum to zero at any field).

The step is ``1e-3`` V/Angstrom in float64 and ``1e-2`` in float32 (the error of a central difference is
``O(step^2)``, the rounding of the forces ``eps F / step``).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

__all__ = ["compute_with_response", "polarization_quantum"]

DEFAULT_STEP = {"fp64": 1e-3, "fp32": 1e-2}
EPSILON_0 = 0.0055263494  #: vacuum permittivity in e / (V Angstrom) (8.8541878128e-12 F/m)


def polarization_quantum(atoms) -> np.ndarray:
    """The polarisation quanta ``e a_i / V`` (rows ``i``, e / Angstrom^2) of a periodic cell: ``P`` is defined modulo
    their integer combinations."""
    cell = np.asarray(atoms.cell.array, dtype=float)
    vol = abs(np.linalg.det(cell))
    if vol < 1e-10:
        raise ValueError("the polarisation quantum needs a cell of non-zero volume")
    return cell / vol


def _copy_with_field(at, field):
    a = at.copy()
    a.info.update(at.info)
    a.info["external_field"] = [float(x) for x in field]
    return a


def compute_with_response(model, atoms_list, single, *, step: Optional[float] = None, **kw) -> Dict[str, np.ndarray]:
    """``model.compute(atoms_list, **kw)`` plus ``"becs"`` ``(N, 3, 3)``, ``"polarizability"`` ``(B, 3, 3)`` and
    ``"polarization"`` ``(B, 3)`` (the first two without the batch axis for a single structure). See the module
    docstring for the definitions and units."""
    is_field = bool(getattr(model, "is_field", False))
    if not (getattr(model, "is_polar", False) or is_field):
        raise ValueError("compute(response=True) needs a polar model (PolarMACE) or a MACEField model: field response "
                         "is a derivative in the external field")
    drop_forces = False
    if is_field and not kw.get("forces", True):  # a MACEField's dipole -dE/dfield comes from the backward pass
        kw = dict(kw, forces=True)
        drop_forces = True
    if step is None:
        step = DEFAULT_STEP["fp32" if getattr(model, "precision", "fp64") == "fp32" else "fp64"]
    step = float(step)
    if not (step > 0 and np.isfinite(step)):
        raise ValueError("the field step must be a positive finite number")
    base = model.compute(atoms_list[0] if single else list(atoms_list), **kw)
    B = len(atoms_list)
    counts = [len(a) for a in atoms_list]
    offs = np.concatenate([[0], np.cumsum(counts)])
    shifted = []
    for sign in (+1.0, -1.0):
        for axis in range(3):
            for at in atoms_list:
                f0 = np.asarray(at.info.get("external_field", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
                d = np.zeros(3)
                d[axis] = sign * step
                shifted.append(_copy_with_field(at, f0 + d))
    res = model.compute(shifted, forces=True, stress=False, node_energy=False, max_atoms=kw.get("max_atoms"))
    F = np.asarray(res["forces"], dtype=float)
    mu = np.asarray(res["dipole"], dtype=float).reshape(6 * B, 3)
    N = int(offs[-1])
    becs = np.zeros((N, 3, 3))
    alpha = np.zeros((B, 3, 3))
    # forces of block k (k = sign*3 + axis, B structures each) start at k * N
    for axis in range(3):
        kp, km = axis, 3 + axis
        fp = F[kp * N:(kp + 1) * N]
        fm = F[km * N:(km + 1) * N]
        becs[:, axis, :] = (fp - fm) / (2.0 * step)  # Z[i, a, b] = dF_{i,b} / dE_a
        alpha[:, :, axis] = (mu[kp * B:(kp + 1) * B] - mu[km * B:(km + 1) * B]) / (2.0 * step)  # alpha[a, b] = dmu_a / dE_b
    pol = np.full((B, 3), np.nan)
    chi = np.full((B, 3, 3), np.nan)
    for s, at in enumerate(atoms_list):
        vol = abs(np.linalg.det(np.asarray(at.cell.array, dtype=float)))
        if all(at.pbc) and vol > 1e-10:
            pol[s] = np.asarray(base["dipole"], dtype=float).reshape(B, 3)[s] / vol
            chi[s] = alpha[s] / (vol * EPSILON_0)
    out = dict(base)
    out["becs"], out["polarizability"], out["polarization"], out["susceptibility"] = becs, alpha, pol, chi
    if drop_forces:
        out.pop("forces", None)
    if single:
        out["polarizability"] = alpha[0]
        out["polarization"] = pol[0]
        out["susceptibility"] = chi[0]
    return out
