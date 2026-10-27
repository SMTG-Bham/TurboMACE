"""Joint embedding of per-system / per-atom features (e.g. total charge, spin).

Position independent, so it is evaluated here (numpy) once per call and handed
to the engine as the per-atom input ``hx`` added to the first-layer features.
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


def joint_embedding(program, system: np.ndarray, n_systems: int,
                    features: Optional[Dict[str, np.ndarray]] = None) -> Optional[np.ndarray]:
    """[N, D] input for the 'hx' node_input op, or None if the model has none."""
    spec = program.meta.get("embedding")
    if not spec:
        return None
    T = program.tensors
    features = features or {}
    system = np.asarray(system, dtype=np.int64)
    embs = []
    for f in spec["features"]:
        name = f["name"]
        v = features.get(name)
        if v is None:
            if name not in DEFAULTS:
                raise ValueError(f"model needs per-{f['per']} feature '{name}'")
            v = np.full(n_systems if f["per"] == "graph" else len(system), DEFAULTS[name])
        v = np.asarray(v, dtype=np.float64)
        if f["per"] == "graph":
            v = v[system]
        if f["type"] == "categorical":
            idx = (v.reshape(len(system)) + f["offset"]).astype(np.int64)
            embs.append(T[f["table"]][idx])
        else:
            x = v.reshape(len(system), -1)
            h = x @ T[f["w1"]] + (T[f["b1"]] if "b1" in f else 0.0)
            h = _act(h, f["act"])
            embs.append(h @ T[f["w2"]] + (T[f["b2"]] if "b2" in f else 0.0))
    x = np.concatenate(embs, axis=-1)
    return np.ascontiguousarray(_act(x @ T[spec["proj"]], spec["proj_act"]))


def features_from_atoms(program, atoms_list) -> Dict[str, np.ndarray]:
    """Per-system features from ase ``atoms.info`` (keys or their aliases)."""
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
            vals.append(DEFAULTS.get(name, 0.0) if v is None else v)
        out[name] = np.asarray(vals, dtype=np.float64)
    return out
