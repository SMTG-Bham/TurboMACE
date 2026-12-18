"""Stable compaction of the exporter's sparse symmetric contractions."""

import numpy as np


def compact_symcon(mono, uidx, weights):
    """Keep referenced rows and their parents, in original order.

    Input monomials are unique, prefix-closed and padded with -1. The two
    selectors map new indices back to old ones (proofs/Symcon.lean). Never
    inspect weight values or change the order of the coefficient stream.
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
