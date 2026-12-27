"""Checks shared by the precision contracts and architecture qualification."""

import numpy as np


def output_pair(base, got, key, shape=None, select=None):
    """Require the requested output on both sides before subtraction can broadcast a missing row."""
    assert key in base and key in got, f"missing {key}"
    a, b = np.asarray(base[key], dtype=np.float64), np.asarray(got[key], dtype=np.float64)
    expected = a.shape if shape is None else shape
    assert a.shape == b.shape == expected, f"{key} shapes {a.shape} and {b.shape}, expected {expected}"
    if select is not None:
        a, b = a[select], b[select]
    assert np.isfinite(a).all() and np.isfinite(b).all(), f"nonfinite {key}"
    return a, b


def energy_force_errors(o, r):
    """Maximum per-atom energy and component force errors, with the fp32 contract scales."""
    n = o["n_systems"]
    counts = np.bincount(o["batch"])
    assert counts.shape == (n,) and np.all(counts > 0), (counts, n)
    e, er = output_pair(o, r, "energy", (n,))
    f, fr = output_pair(o, r, "forces", (len(o["batch"]), 3))
    errors = np.abs((e - er) / counts).max(), np.abs(f - fr).max()
    scales = max(1.0, np.abs(e / counts).max()), max(1.0, np.abs(f).max())
    return errors, scales


def parity_errors(o, r):
    """Include stress on every fully periodic system, regardless of the order of the structures."""
    errors, scales = energy_force_errors(o, r)
    n, periodic = o["n_systems"], o["periodic"]
    assert periodic.shape == (n,) and periodic.dtype == bool and periodic.any()
    s, sr = output_pair(o, r, "stress", (n, 3, 3), select=periodic)
    return (*errors, np.abs(s - sr).max()), (*scales, max(1.0, np.abs(s).max()))


def graph_stress(result, oracle):
    """The volume division would broadcast a single strain derivative across the whole batch."""
    strain = result["dE_dstrain"]
    assert strain.shape == (oracle["n_systems"], 3, 3), ("dE_dstrain", strain.shape)
    vol = np.abs(np.linalg.det(oracle["cell"]))
    return strain / vol[:, None, None]
