"""Find actual committee members spanning the final scalar readouts of a shared program."""
from fractions import Fraction

import numpy as np

from ._committee_mean import _linear_parts, CommitteeMergeError


def _weights(matrix, targets):
    """Solve a small square system against all targets using the exact binary input values."""
    n = len(matrix)
    rows = [list(lhs) + list(rhs) for lhs, rhs in zip(matrix, targets)]
    for col in range(n):
        pivot = next((i for i in range(col, n) if rows[i][col]), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [v / divisor for v in rows[col]]
        for i, row in enumerate(rows):
            if i != col and row[col]:
                rows[i] = [v - row[col]*p for v, p in zip(row, rows[col])]
    return list(zip(*(row[n:] for row in rows)))


def certified_basis(rows):
    """Return actual member indices and affine coefficients, or None for direct evaluation."""
    from scipy.linalg import qr

    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or len(rows) < 2 or not np.isfinite(rows).all():
        return None
    with np.errstate(over="ignore"):
        delta = rows - rows[0]
    scale = np.max(np.abs(delta), axis=0)
    if not np.isfinite(scale).all():
        return None
    varying = scale > 0
    if not varying.any():
        return np.array([0]), np.ones((len(rows), 1))
    design = delta[:, varying] / scale[varying]
    _, r, pivots = qr(design.T, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = np.count_nonzero(diagonal > max(design.shape) * np.finfo(float).eps * diagonal[0])
    indices = np.r_[0, pivots[:rank]]
    if len(indices) >= len(rows):
        return None
    basis = design[indices[1:]]
    if np.linalg.cond(basis) > 1e7:
        return None
    columns = qr(basis, mode="economic", pivoting=True)[2][:rank]
    exact = [[Fraction(v) for v in row] for row in rows[:, varying]]
    diff = [[v - a for v, a in zip(row, exact[0])] for row in exact]
    tails = _weights([[diff[i][j] for i in indices[1:]] for j in columns],
                     [[row[j] for row in diff] for j in columns])
    if tails is None:
        return None
    coefficients = []
    for target, tail in zip(diff, tails):
        terms = (1-sum(tail), *tail)
        if sum(map(abs, terms)) > 8:
            return None
        if any(sum(w * diff[i][j] for i, w in zip(indices[1:], tail)) != value
               for j, value in enumerate(target)):
            return None
        coefficients.append(terms)
    return indices, np.asarray(coefficients, dtype=float)


def model_basis(models):
    """Only final, single-use scalar linears may vary. All other parameters must agree exactly."""
    from .model import TurboMACE

    reference = models[0]
    if any(type(m) is not TurboMACE or m.takes_system_inputs or m.dispersion is not None
           or m.program.meta.get("program_heads") or m.atomic_numbers != reference.atomic_numbers
           or any(getattr(m, k) != getattr(reference, k)
                  for k in ("precision", "device", "radial", "spline_tol", "_spline_budget_option"))
           for m in models):
        return None
    programs = [m.program for m in models]
    ref = reference.program
    metadata = {k: v for k, v in ref.meta.items() if k != "head"}
    if any({k: v for k, v in p.meta.items() if k != "head"} != metadata or p.ops != ref.ops
           for p in programs[1:]):
        return None
    energies = [op for op in ref.ops if op.op == "energy"]
    if len(energies) != 1:
        return None
    readouts, shared = set(), set()
    for op in ref.ops:
        params = set(op.params.values())
        if (op.op == "linear" and op.output in energies[0].inputs
                and sum(o.inputs.count(op.output) for o in ref.ops) == 1):
            try:
                _, _, width = _linear_parts(ref, op, "committee affine basis")
            except CommitteeMergeError:
                return None
            if width == 1:
                readouts.update(params)
                continue
        shared.update(params)
    columns = [[] for _ in models]
    for name in sorted(shared | readouts):
        tensors = [np.asarray(p.tensors[name]) for p in programs]
        if any(t.shape != tensors[0].shape or t.dtype != tensors[0].dtype for t in tensors):
            return None
        if all(np.array_equal(t, tensors[0]) for t in tensors[1:]):
            continue
        if name in shared or tensors[0].dtype.kind != "f":
            return None
        for row, tensor in zip(columns, tensors):
            row.append(tensor.ravel())
            if reference.precision != "fp64" and tensor.dtype.itemsize > 4:
                # Include the rounded engine weights as well. Independent rounding of
                # several readout coordinates can break a relation present in the export.
                row.append(tensor.astype(np.float32).ravel())
    return certified_basis([np.concatenate(row) if row else np.empty(0) for row in columns])
