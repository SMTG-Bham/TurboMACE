"""Stable compaction of the exporter's sparse symmetric contractions."""

from collections import Counter
from dataclasses import replace

import numpy as np


def compact_symcon(mono, uidx, weights):
    """Keep referenced rows and their parents, in original order.

    Input monomials are unique, prefix-closed and padded with -1. The two
    selectors map new indices back to old ones (docs/accuracy.md links the proof).
    Never inspect weight values or change the order of the coefficient stream.
    """
    used = np.unique(uidx[:, 1])
    ks = np.unique(uidx[:, 2])
    if len(used) == len(mono):
        ms = used
    else:
        # Intermediate products need not have a coefficient of their own.
        rows = [tuple(x for x in row if x >= 0) for row in mono.tolist()]
        live = {rows[i][:d] for i in used for d in range(1, len(rows[i]) + 1)}
        ms = np.flatnonzero([row in live for row in rows])

    if len(ms) == len(mono) and len(ks) == weights.shape[1]:
        return mono, uidx, weights, ms, ks

    index = uidx.copy()
    if len(ms) != len(mono):
        mono = mono[ms]
        index[:, 1] = np.searchsorted(ms, uidx[:, 1])
    if len(ks) != weights.shape[1]:
        weights = np.take(weights, ks, axis=1)
        index[:, 2] = np.searchsorted(ks, uidx[:, 2])
    return mono, index, weights, ms, ks


def _combine(a, b, exact):
    """Add two signed slices in binary64, or decline the entire merge."""
    # Stay clear of subnormals even for the low part of TwoSum on hosts
    # that flush them. From 2**-970 the binary64 spacing is at least 2**-1022.
    # Compare bits so a subnormal input cannot look like zero.
    minimum = np.float64(2.0**-970).view(np.uint64)
    for x in (a, b):
        magnitude = x.view(np.uint64) & 0x7fffffffffffffff
        if not np.isfinite(x).all() or np.any((magnitude != 0) & (magnitude < minimum)):
            return None
    with np.errstate(over="ignore"):
        total = a + b
    if not np.isfinite(total).all():
        return None
    if exact:
        # Knuth's TwoSum. Each operation rounds independently in NumPy.
        part = total - a
        if np.any((a - (total - part)) + (b - part)):
            return None
    return total


def merge_columns(index, values, weights, *, exact):
    """Merge only complete equal or sign-reversed sparse columns, in K order.

    Return the retained indices, coefficients, weights and the sequence of
    (representative, removed, subtract) steps for the optional Lean checker.
    """
    if (weights.dtype != np.float64 or values.dtype != np.float64 or
            not np.isfinite(values).all() or not np.all(values)):
        return index, values, weights, []
    columns = [[] for _ in range(weights.shape[1])]
    for (out, mono, k), value in zip(index.tolist(), values.tolist(), strict=True):
        columns[k].append((out, mono, value))

    first = {}
    updates = {}
    steps = []
    keep = np.ones(len(columns), dtype=bool)
    for k, column in enumerate(columns):
        if not column:
            continue
        negative = column[0][2] < 0
        key = tuple((o, m, -v if negative else v) for o, m, v in column)
        if key not in first:
            first[key] = k, negative
            continue
        j, sign = first[key]
        subtract = negative != sign
        a = updates.get(j, weights[:, j])
        b = weights[:, k]
        total = _combine(a, -b if subtract else b, exact)
        if total is not None:
            updates[j] = total
            keep[k] = False
            steps.append((j, k, subtract))

    if not steps:
        return index, values, weights, steps
    remap = np.cumsum(keep) - 1
    packed = np.take(weights, np.flatnonzero(keep), axis=1)
    for j, total in updates.items():
        packed[:, remap[j]] = total
    live = keep[index[:, 2]]
    reduced = index[live]
    reduced[:, 2] = remap[reduced[:, 2]]
    return reduced, values[live], packed, steps


def merge_symcon(program, *, mode="exact"):
    """Return an inference program with duplicate symmetric contraction paths folded.

    Only identical or opposite coupling columns are eligible. In ``"exact"``
    mode every weight addition must be representable in float64. Mode
    ``"fp64"`` also accepts rounded sums. Both can change evaluation rounding
    and the trainable parameterisation. The input is unchanged. Unmodified
    tensors and metadata are shared. Blocks with shared parameters are skipped.
    """
    if mode not in ("exact", "fp64"):
        raise ValueError("mode must be 'exact' or 'fp64'")
    uses = Counter(name for op in program.ops for name in op.params.values())
    tensors = program.tensors.copy()
    for op in program.ops:
        if op.op != "symcon":
            continue
        for b in range(len(op.attrs["blocks"])):
            keys = [op.params[f"{role}{b}"] for role in ("uidx", "uval", "w")]
            if any(uses[key] != 1 for key in keys):
                continue
            index, values, weights, _ = merge_columns(
                *(tensors[key] for key in keys), exact=mode == "exact")
            tensors.update(zip(keys, (index, values, weights)))
    return replace(program, tensors=tensors)
