"""Share quadratic moment products in third-order symmetric contractions."""

from collections import Counter
from dataclasses import replace

import numpy as np


def _parents(terms):
    """Choose one common quadratic prefix per cubic across all output blocks."""
    # A pair required by a quadratic term costs nothing extra. Otherwise
    # choose the pair that covers the most remaining cubics. Store the
    # leftover factor explicitly so repeated indices retain multiplicity.
    required = {t for t in terms if len(t) == 2}
    options = {}
    for t in sorted(terms):
        if len(t) == 3:
            a, b, c = t
            options[t] = {(a, b): c, (a, c): b, (b, c): a}
    parents = {}
    for t, choices in options.items():
        for pair in choices:
            if pair in required:
                parents[t] = pair + (choices[pair],)
                break
    pending = [t for t in options if t not in parents]
    while pending:
        counts = Counter(pair for t in pending for pair in options[t])
        pair = max(counts, key=counts.get)
        for t in pending:
            if pair in options[t]:
                parents[t] = pair + (options[t][pair],)
        pending = [t for t in pending if t not in parents]
    return parents


def _rows(mono):
    return [tuple(i for i in row if i >= 0) for row in mono.tolist()]


def _factor_blocks(blocks):
    """Return new (mono, uidx) pairs only when the union walk shrinks."""
    if any(mono.shape[1] > 3 for mono, _ in blocks):
        return None
    rows = [_rows(mono) for mono, _ in blocks]
    original = set().union(*rows)
    if any(tuple(sorted(t)) != t for t in original):
        return None  # already factored or noncanonical input
    used = [[block[i] for i in np.unique(index[:, 1])] for block, (_, index) in zip(rows, blocks)]
    parents = _parents(set().union(*used))
    if not parents:
        return None
    paths = []
    for terms in used:
        direct = [parents.get(t, t) for t in terms]
        paths.append({t[:d] for t in direct for d in range(1, len(t) + 1)})
    union = set().union(*paths)
    if (len(union) >= len(original) or
            sum(len(t) == 2 for t in union) >= sum(len(t) == 2 for t in original) or
            sum(map(len, paths)) > sum(map(len, rows))):
        return None

    result = []
    for (mono, index), block, path in zip(blocks, rows, paths):
        # Keep direct terms in their original canonical order, with parents
        # preceding children. Only the monomial lookup column changes.
        ordered = sorted(path, key=lambda t: (len(t), sorted(t)))
        lookup = {tuple(sorted(t)): i for i, t in enumerate(ordered)}
        packed = np.full((len(ordered), mono.shape[1]), -1, dtype=mono.dtype)
        for i, term in enumerate(ordered):
            packed[i, :len(term)] = term
        remapped = index.copy()
        remapped[:, 1] = [lookup[block[i]] for i in index[:, 1]]
        result.append((packed, remapped))
    return result


def factor_symcon(program):
    """Return a program sharing second-order products across cubic moment terms.

    The input program is unchanged. Coefficients, learned weights and the
    sparse term stream keep their order. Reassociation of products and
    traversal order can change rounding. Higher orders, shared index tables
    and contractions without a smaller common product tree are left alone.
    """
    uses = Counter(name for op in program.ops for name in op.params.values())
    tensors = program.tensors.copy()
    ops = program.ops.copy()
    for i, op in enumerate(ops):
        if op.op != "symcon":
            continue
        blocks = op.attrs["blocks"]
        keys = [(op.params[f"mono{b}"], op.params[f"uidx{b}"]) for b in range(len(blocks))]
        if any(uses[k] != 1 for pair in keys for k in pair):
            continue
        result = _factor_blocks([(tensors[m], tensors[u]) for m, u in keys])
        if result is None:
            continue
        updated = []
        for block, (m, u), (mono, index) in zip(blocks, keys, result):
            tensors[m], tensors[u] = mono, index
            updated.append(dict(block, n_mono=len(mono)))
        ops[i] = replace(op, attrs=dict(op.attrs, blocks=updated))
    return replace(program, ops=ops, tensors=tensors)
