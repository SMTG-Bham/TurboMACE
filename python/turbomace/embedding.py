"""Joint embedding of per-system / per-atom features (e.g. total charge, spin).

Position independent, so it is evaluated here (numpy) once per call and handed
to the engine as the per-atom input ``hx`` added to the first-layer features.

Attributes
----------
DEFAULTS : dict of str to float
    Value used for a per-system feature that is not supplied: ``total_charge`` is ``0.0`` and
    ``total_spin`` is ``1.0``. Any other feature has no default.
ALIASES : dict of str to tuple of str
    Alternative ``atoms.info`` keys accepted for a feature (``charge`` for ``total_charge``,
    ``spin`` for ``total_spin``).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

DEFAULTS = {"total_charge": 0.0, "total_spin": 1.0}
ALIASES = {"total_charge": ("charge",), "total_spin": ("spin",)}


def _act(x, spec):
    f = spec["fn"]
    y = {"silu": lambda v: v / (1 + np.exp(-v)), "tanh": np.tanh, "abs": np.abs,
         "sigmoid": lambda v: 1 / (1 + np.exp(-v)), "identity": lambda v: v}[f](x)
    return spec["cst"] * y


def _feature_array(value, feature, n_rows, width):
    """Validate feature rows before broadcasting graph features to atoms."""
    name = feature["name"]
    value = np.asarray(value)
    if np.iscomplexobj(value):
        raise ValueError(f"feature '{name}' must contain real values")
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0 and n_rows == width == 1:
        value = value.reshape(1, 1)
    elif feature["per"] != "graph" and value.ndim == 1 and value.size == n_rows * width:
        value = value.reshape(n_rows, width)
    if (value.ndim == 0 or value.shape[0] != n_rows
            or np.prod(value.shape[1:], dtype=np.int64) != width):
        raise ValueError(f"feature '{name}' needs {n_rows} per-{feature['per']} rows "
                         f"with {width} value(s) each; got shape {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"feature '{name}' must contain only finite values")
    return value.reshape(n_rows, width)


def joint_embedding(program, system: np.ndarray, n_systems: int,
                    features: Optional[Dict[str, np.ndarray]] = None) -> Optional[np.ndarray]:
    """Evaluate the joint embedding of a model for the engine's ``hx`` input.

    Features have one row per system or atom, as declared by the model. Scalar
    features accept vectors or columns; a single row also accepts a scalar.
    Categorical values plus their metadata offset must be valid integer indices.

    Parameters
    ----------
    program : Program
        Model program; the embedding is described by ``program.meta["embedding"]`` and its
        weights by ``program.tensors``.
    system : numpy.ndarray
        One-dimensional array of shape ``(N,)`` with the system index of each atom, integers (or
        integer-valued floats) in ``[0, n_systems)``.
    n_systems : int
        Number of systems in the batch.
    features : dict of str to numpy.ndarray, optional
        Feature values by name. A feature declared per system needs ``n_systems`` rows and a
        feature declared per atom needs ``N`` rows, each with the feature's width (1 for
        categorical features). Missing ``total_charge`` and ``total_spin`` are filled from
        :data:`DEFAULTS`.

    Returns
    -------
    numpy.ndarray or None
        C-contiguous float64 array of shape ``(N, D)`` holding the per-atom embedding added to
        the first-layer node features, or ``None`` if the model has no joint embedding.

    Raises
    ------
    ValueError
        If ``system`` is not a one-dimensional array of valid integer indices in
        ``[0, n_systems)``, if a required feature other than ``total_charge`` or ``total_spin``
        is missing, if a feature is complex, non-finite or has the wrong number of rows or
        values per row, or if a categorical index (including the model's offset) is not an
        integer inside the embedding table.
    """
    spec = program.meta.get("embedding")
    if not spec:
        return None
    T = program.tensors
    features = features or {}
    system = np.asarray(system)
    if system.ndim != 1 or system.dtype.kind not in "iuf":
        raise ValueError("system must be a one-dimensional array of integer indices")
    if system.dtype.kind == "f" and (not np.isfinite(system).all()
                                    or not np.equal(system, np.floor(system)).all()):
        raise ValueError("system must be a one-dimensional array of integer indices")
    if (system < 0).any() or (system >= n_systems).any():
        raise ValueError(f"system indices must be in [0, {n_systems})")
    system = system.astype(np.int64, copy=False)
    embs = []
    for f in spec["features"]:
        name = f["name"]
        v = features.get(name)
        if v is None:
            if name not in DEFAULTS:
                raise ValueError(f"model needs per-{f['per']} feature '{name}'")
            v = np.full(n_systems if f["per"] == "graph" else len(system), DEFAULTS[name])
        n_rows = n_systems if f["per"] == "graph" else len(system)
        width = 1 if f["type"] == "categorical" else T[f["w1"]].shape[0]
        v = _feature_array(v, f, n_rows, width)
        if f["type"] == "categorical":
            table = T[f["table"]]
            idx = v[:, 0] + f["offset"]
            if not np.isfinite(idx).all() or not np.equal(idx, np.floor(idx)).all():
                raise ValueError(f"categorical feature '{name}' must give finite integer "
                                 "indices after applying its offset")
            if (idx < 0).any() or (idx >= len(table)).any():
                raise ValueError(f"categorical feature '{name}' indices must be in "
                                 f"[0, {len(table)}) after applying its offset")
            idx = idx.astype(np.int64)
            embs.append(table[idx[system] if f["per"] == "graph" else idx])
        else:
            x = v[system] if f["per"] == "graph" else v
            h = x @ T[f["w1"]] + (T[f["b1"]] if "b1" in f else 0.0)
            h = _act(h, f["act"])
            embs.append(h @ T[f["w2"]] + (T[f["b2"]] if "b2" in f else 0.0))
    x = np.concatenate(embs, axis=-1)
    return np.ascontiguousarray(_act(x @ T[spec["proj"]], spec["proj_act"]))


def features_from_atoms(program, atoms_list) -> Dict[str, np.ndarray]:
    """Collect the per-system embedding features of ASE structures from ``atoms.info``.

    Each feature is looked up by its name and then by its aliases (see :data:`ALIASES`); a
    missing ``total_charge`` or ``total_spin`` takes its value from :data:`DEFAULTS`. Features
    declared per atom are not read here.

    Parameters
    ----------
    program : Program
        Model program whose ``meta["embedding"]`` declares the features.
    atoms_list : sequence of ase.Atoms
        Structures, one per system, in batch order.

    Returns
    -------
    dict of str to numpy.ndarray
        Float64 array with one row per structure for every per-system feature, keyed by feature
        name. Empty if the model has no joint embedding.

    Raises
    ------
    ValueError
        If a feature without a default is missing from ``atoms.info`` or contains complex
        values.
    """
    spec = program.meta.get("embedding")
    if not spec:
        return {}
    out = {}
    for f in spec["features"]:
        if f["per"] != "graph":
            continue
        name = f["name"]
        vals = []
        for at in atoms_list:
            v = at.info.get(name)
            for alias in ALIASES.get(name, ()):
                v = at.info.get(alias, v) if v is None else v
            if v is None:
                if name not in DEFAULTS:
                    raise ValueError(f"model needs per-{f['per']} feature '{name}'")
                v = DEFAULTS[name]
            vals.append(v)
        vals = np.asarray(vals)
        if np.iscomplexobj(vals):
            raise ValueError(f"feature '{name}' must contain real values")
        out[name] = np.asarray(vals, dtype=np.float64)
    return out
