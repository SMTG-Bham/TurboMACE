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

from collections.abc import Mapping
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


def per_system(program) -> bool:
    """Whether every joint-embedding feature of ``program`` is declared per system (graph).

    Then the embedding is a function of the system alone and :func:`graph_embedding` gives it as one
    row per system, which the CPU, CUDA and Metal engines gather to the atoms themselves.
    """
    spec = program.meta.get("embedding")
    return bool(spec) and all(f["per"] == "graph" for f in spec["features"])


def _embed_rows(program, spec, rows, n_rows):
    """Embedding of ``n_rows`` rows whose validated feature values are ``rows`` (name -> (n_rows, w))."""
    T = program.tensors
    embs = []
    for f in spec["features"]:
        v = rows[f["name"]]
        if f["type"] == "categorical":
            embs.append(T[f["table"]][rows["#idx:" + f["name"]]])
        else:
            h = v @ T[f["w1"]] + (T[f["b1"]] if "b1" in f else 0.0)
            h = _act(h, f["act"])
            embs.append(h @ T[f["w2"]] + (T[f["b2"]] if "b2" in f else 0.0))
    x = np.concatenate(embs, axis=-1) if embs else np.zeros((n_rows, 0))
    return np.ascontiguousarray(_act(x @ T[spec["proj"]], spec["proj_act"]))


def _validated_features(program, spec, n_systems, n_atoms, features):
    """Validate every feature (rows, width, finiteness, categories); per-feature arrays and indices."""
    T = program.tensors
    out = {}
    for f in spec["features"]:
        name = f["name"]
        v = features.get(name)
        n_rows = n_systems if f["per"] == "graph" else n_atoms
        if v is None:
            if name not in DEFAULTS:
                raise ValueError(f"model needs per-{f['per']} feature '{name}'")
            v = np.full(n_rows, DEFAULTS[name])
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
            out["#idx:" + name] = idx.astype(np.int64)
        out[name] = v
    return out


def graph_embedding(program, n_systems: int,
                    features: Optional[Dict[str, np.ndarray]] = None) -> Optional[np.ndarray]:
    """Evaluate a joint embedding whose features are all per system, one row per system.

    The rows equal those :func:`joint_embedding` gives the atoms of each system (#23: the
    engines gather them to the atoms, so the per-call work and upload scale with the number of
    systems instead of atoms).

    Parameters
    ----------
    program : Program
        Model program (see :func:`joint_embedding`); every feature must be declared per graph
        (:func:`per_system`).
    n_systems : int
        Number of systems in the batch.
    features : dict of str to numpy.ndarray, optional
        Per-system feature values by name, validated as in :func:`joint_embedding`.

    Returns
    -------
    numpy.ndarray or None
        C-contiguous float64 array of shape ``(n_systems, D)``, or ``None`` if the model has no
        joint embedding.

    Raises
    ------
    ValueError
        As :func:`joint_embedding` for the features, or if a feature is declared per atom.
    """
    spec = program.meta.get("embedding")
    if not spec:
        return None
    if not per_system(program):
        raise ValueError("graph_embedding needs every embedding feature declared per graph")
    rows = _validated_features(program, spec, n_systems, 0, features or {})
    return _embed_rows(program, spec, rows, n_systems)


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
    rows = _validated_features(program, spec, n_systems, len(system), features)
    if per_system(program):  # embed each system once, then gather its row to the atoms (#23)
        return np.ascontiguousarray(_embed_rows(program, spec, rows, n_systems)[system])
    for f in spec["features"]:  # per-atom rows: broadcast the per-system features first
        if f["per"] == "graph":
            rows[f["name"]] = rows[f["name"]][system]
            if "#idx:" + f["name"] in rows:
                rows["#idx:" + f["name"]] = rows["#idx:" + f["name"]][system]
    return _embed_rows(program, spec, rows, len(system))


_ABSENT = object()


def system_value(store, keys, default=None, *, keep_none=False):
    """The value of the first of ``keys`` found in ``store``, else ``default``: the one lookup of the per-system
    inputs (total charge, spin multiplicity, external field, embedding features) of every front end.

    Parameters
    ----------
    store : mapping or object
        ``atoms.info`` or ``atoms.arrays`` (any mapping), or an object whose attributes are read (a torch-sim state).
    keys : sequence of str
        Names in lookup order, e.g. ``("total_charge", "charge")``.
    default : optional
        Returned when no key gives a value.
    keep_none : bool, optional
        How a key that is present with the value ``None`` counts. ``False`` (polar inputs, the joint embedding,
        torch-sim): as absent, the lookup goes on to the next key. ``True`` (``Dispersion.charges_from_atoms``): the
        ``None`` is returned (and then rejected by the caller's validation).
    """
    get = store.get if isinstance(store, Mapping) else (lambda key, d: getattr(store, key, d))
    for key in keys:
        v = get(key, _ABSENT)
        if v is _ABSENT or (v is None and not keep_none):
            continue
        return v
    return default


def system_inputs_from_atoms(atoms_list, keys, defaults, *, keep_none=False):
    """Per-system inputs of ASE structures from ``atoms.info``: ``{name: [value of each structure]}``.

    ``keys`` maps each name to its lookup keys (name, then aliases), ``defaults`` gives each name's value for a
    structure without one; ``keep_none`` as in :func:`system_value`.
    """
    return {name: [system_value(at.info, ks, defaults[name], keep_none=keep_none) for at in atoms_list]
            for name, ks in keys.items()}


def program_heads(program) -> list:
    """The heads of a program that selects its head per structure (#516), in program order; empty for an ordinary
    single-head program (``export_model(..., heads=...)`` makes the former)."""
    names = list(((getattr(program, "meta", None) or {}).get("program_heads")) or ())
    return names if len(names) > 1 else []


def available_heads(program) -> list:
    """The heads a program (or a ``.tmace`` path) can evaluate (#549): every head of a multi-head program, else its one
    head (``meta["head"]``; ``["Default"]`` for a program without head metadata)."""
    if not hasattr(program, "meta"):
        from .program import Program

        program = Program.load(str(program))
    return program_heads(program) or [program.meta.get("head", "Default")]


def select_head(program, head):
    """The single-head program of one head of ``program`` (#549).

    A multi-head program (:func:`program_heads`) evaluates every head's readouts and picks per structure; the program
    returned keeps the shared backbone and only ``head``'s readouts, energy scale, shift and E0, as the single-head
    export of that head does (the same ops under other value names, so the same results). A single-head program is
    returned unchanged when ``head`` is its head.

    Parameters
    ----------
    program : Program
        The program.
    head : str or int
        A head name, or an index into :func:`available_heads`.

    Returns
    -------
    Program
        A new program (the input is not modified) or ``program`` itself.

    Raises
    ------
    ValueError
        If ``head`` is not one of the program's heads.
    """
    from .program import Op, Program

    names = available_heads(program)
    j = _head_index(names, head)
    if len(names) == 1:
        return program
    energy = [o for o in program.ops if o.op == "energy" and "n_heads" in o.attrs]
    if len(energy) != 1 or energy[0].inputs[-1] != "head_index":
        raise ValueError("a multi-head program needs exactly one per-head energy op reading head_index")
    e = energy[0]
    n = int(e.attrs["n_heads"])
    terms = e.inputs[:-1]
    if n != len(names) or len(terms) % n:
        raise ValueError(f"the energy op has {len(terms)} terms for {n} heads; expected {len(names)} heads")
    per = len(terms) // n
    tensors = dict(program.tensors)
    e0 = np.asarray(tensors[e.params["e0"]])[j]
    single = Op("energy", list(terms[j * per:(j + 1) * per]), e.output,
                {"scale": float(e.attrs["scales"][j]), "shift": float(e.attrs["shifts"][j]),
                 "n_scaled": int(e.attrs["n_scaled"])}, {"e0": "e0_" + names[j]})
    tensors[single.params["e0"]] = np.ascontiguousarray(e0, dtype=np.float64)
    ops = [single if o is e else o for o in program.ops]
    # keep only what the energy (and any value the metadata names) needs: the other heads' readouts go
    live = {e.output}
    kept = []
    for o in reversed(ops):
        if o.output in live:
            kept.append(o)
            live.update(o.inputs)
    kept.reverse()
    # drop the weights only the removed ops read (the metadata names others, e.g. the joint embedding's tables)
    used = {t for o in kept for t in o.params.values()}
    dropped = {t for o in ops if o not in kept for t in o.params.values()} - used
    meta = dict(program.meta)
    meta.pop("program_heads", None)
    meta["head"] = names[j]
    out = Program(meta, [Op(o.op, list(o.inputs), o.output, dict(o.attrs), dict(o.params)) for o in kept],
                  {k: v for k, v in tensors.items() if k not in dropped})
    return out


def _head_index(names, value):
    """Program-head index of one structure's head: a name from ``names``, or an integer index into it."""
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode()
    if isinstance(value, str):
        if value not in names:
            raise ValueError(f"head {value!r} is not one of this program's heads {names}")
        return names.index(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        value = int(value)  # an index that went through a float array
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"a head must be a head name or an integer index into {names}; got {value!r}")
    if not 0 <= int(value) < len(names):
        raise ValueError(f"head index {int(value)} is out of range for the heads {names}")
    return int(value)


def head_rows(program, n_systems: int, value=None) -> np.ndarray:
    """Program-head index of every system (#516), as the engine's ``head`` input takes it.

    Parameters
    ----------
    program : Program
        A program with several heads (:func:`program_heads`).
    n_systems : int
        Number of systems.
    value : optional
        ``None`` (every system takes the default head, ``meta["head"]``), one head (a name or an index into
        :func:`program_heads`) for every system, or a sequence of ``n_systems`` of them.

    Returns
    -------
    numpy.ndarray
        int64 array ``(n_systems,)``.

    Raises
    ------
    ValueError
        If a head is not one of the program's, an index is out of range, or the number of rows is not ``n_systems``.
    """
    names = program_heads(program)
    if value is None:
        return np.full(n_systems, names.index(program.meta["head"]), dtype=np.int64)
    if hasattr(value, "cpu"):  # a torch tensor
        value = value.cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.full(n_systems, _head_index(names, arr.item() if arr.dtype.kind != "O" else value),
                       dtype=np.int64)
    if arr.shape != (n_systems,):
        raise ValueError(f"heads need one entry per system ({n_systems}); got shape {arr.shape}")
    if arr.dtype.kind == "f":  # indices that went through a float array (the PIMD drivers tile features as float64)
        if not (np.isfinite(arr).all() and np.equal(arr, np.floor(arr)).all()):
            raise ValueError(f"head indices must be integers; got {arr}")
        arr = arr.astype(np.int64)
    if arr.dtype.kind in "iu":
        if ((arr < 0) | (arr >= len(names))).any():
            raise ValueError(f"head indices must be in [0, {len(names)}) for the heads {names}")
        return arr.astype(np.int64)
    return np.fromiter((_head_index(names, v) for v in arr.tolist()), dtype=np.int64, count=n_systems)


def heads_from_atoms(program, atoms_list) -> Optional[np.ndarray]:
    """Program-head index of every structure from ``atoms.info["head"]`` (#516; mace-torch's key), the default head
    for a structure without one; ``None`` for a single-head program (which ignores ``atoms.info["head"]``)."""
    names = program_heads(program)
    if not names:
        return None
    default = names.index(program.meta["head"])
    return np.fromiter((default if (v := system_value(at.info, ("head",))) is None else _head_index(names, v)
                        for at in atoms_list), dtype=np.int64, count=len(atoms_list))


def _atoms_value(store, name):
    """The value of feature ``name`` in ``store`` (``atoms.info`` or ``atoms.arrays``), by name then alias."""
    return system_value(store, (name,) + ALIASES.get(name, ()))


def _per_atom_parts(feature, atoms_list):
    """One float64 array per structure, ``(len(atoms), width)``, of a per-atom feature from ``atoms.arrays``
    (#431); a missing array takes the feature's default on every atom when it has one."""
    name = feature["name"]
    parts = []
    for at in atoms_list:
        v = _atoms_value(at.arrays, name)
        if v is None:
            if name not in DEFAULTS:
                raise ValueError(f"model needs per-atom feature '{name}' (atoms.arrays['{name}'], one row per atom)")
            v = np.full(len(at), DEFAULTS[name])
        v = np.asarray(v)
        if np.iscomplexobj(v):
            raise ValueError(f"feature '{name}' must contain real values")
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 0 or v.shape[0] != len(at):
            raise ValueError(f"feature '{name}' needs one row per atom ({len(at)}); got shape {v.shape}")
        parts.append(v.reshape(len(at), -1))
    return parts


def features_from_atoms(program, atoms_list) -> Dict[str, np.ndarray]:
    """Collect the embedding features of ASE structures: per-system ones from ``atoms.info``, per-atom ones from
    ``atoms.arrays`` (#431).

    Each feature is looked up by its name and then by its aliases (see :data:`ALIASES`); a
    missing ``total_charge`` or ``total_spin`` takes its value from :data:`DEFAULTS` (on every atom for a per-atom
    feature). ``atoms.arrays`` travel with the atoms: copies, displaced structures and ``atoms.repeat`` supercells
    keep their rows.

    Parameters
    ----------
    program : Program
        Model program whose ``meta["embedding"]`` declares the features.
    atoms_list : sequence of ase.Atoms
        Structures, one per system, in batch order.

    Returns
    -------
    dict of str to numpy.ndarray
        Float64 array for every feature, keyed by feature name: one row per structure for a per-system feature,
        one row per atom (the structures' atoms in batch order) for a per-atom feature. For a program with several
        heads (#516) also ``"head"``: the program-head index of each structure (int64, :func:`heads_from_atoms`).
        Empty if the model has no joint embedding and one head.

    Raises
    ------
    ValueError
        If a feature without a default is missing, contains complex values, or a per-atom array has not one row
        per atom, or a structure names a head the program does not have.
    """
    heads = heads_from_atoms(program, atoms_list)
    spec = program.meta.get("embedding")
    if not spec:
        return {} if heads is None else {"head": heads}
    out = {} if heads is None else {"head": heads}
    for f in spec["features"]:
        name = f["name"]
        if f["per"] != "graph":
            parts = _per_atom_parts(f, atoms_list)
            out[name] = (np.concatenate(parts) if parts else np.zeros((0, 1)))
            continue
        vals = []
        for at in atoms_list:
            v = _atoms_value(at.info, name)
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


class PerAtom(list):
    """A per-atom feature of a workflow run (#431): one ``(n_atoms, width)`` float64 array per structure, in the
    run's structure order. :func:`select_features` concatenates the arrays of the selected structures."""


def per_atom_names(program) -> set:
    """Names of the joint-embedding features ``program`` declares per atom (empty without an embedding)."""
    spec = (getattr(program, "meta", None) or {}).get("embedding")
    return {f["name"] for f in spec["features"] if f["per"] != "graph"} if spec else set()


def driver_features(model, structures) -> Dict[str, np.ndarray]:
    """Embedding features of a workflow run (MD, relaxation, PIMD), read and checked up front.

    The batched drivers evaluate structures through ``compute_torch``, so they must hand the joint embedding the
    same values :meth:`~turbomace.model.TurboMACE.compute` reads (:func:`features_from_atoms`: per-system features
    from ``atoms.info``, per-atom ones from ``atoms.arrays``); each batch or bead expansion then selects the rows of
    its structures (:func:`select_features`). The values are validated here, before the first evaluation, so an
    invalid charge or spin fails at setup rather than mid-run.

    Parameters
    ----------
    model : TurboMACE
        Loaded model (or a stand-in; without a ``program`` it has no joint embedding).
    structures : sequence of ase.Atoms
        All structures of the run, indexed like the run's items.

    Returns
    -------
    dict
        One row per structure (a numpy array) for every per-system feature, and a :class:`PerAtom` (one array per
        structure) for every per-atom feature (#431); for a program with several heads also ``"head"``, the
        program-head index of each structure (#516). Empty if the model has no joint embedding and one head.

    Raises
    ------
    ValueError
        If a feature value is missing or invalid, or a structure names a head the program does not have.
    """
    program = getattr(model, "program", None)
    meta = getattr(program, "meta", None) or {}
    heads = heads_from_atoms(program, structures)
    spec = meta.get("embedding")
    if not spec:
        return {} if heads is None else {"head": heads}
    feats = {} if heads is None else {"head": heads}
    for f in spec["features"]:
        if f["per"] == "graph":
            continue
        feats[f["name"]] = PerAtom(_per_atom_parts(f, structures))
    per_graph = features_from_atoms(_GraphOnly(program), structures)
    feats.update(per_graph)
    # validate every structure's values before evaluation, as one batch
    if per_system(program):
        graph_embedding(program, len(structures), feats)
    else:
        counts = np.fromiter((len(a) for a in structures), dtype=np.int64, count=len(structures))
        system = np.repeat(np.arange(len(structures)), counts)
        joint_embedding(program, system, len(structures), select_features(feats, list(range(len(structures)))))
    return feats


class _GraphOnly:
    """A program view whose embedding lists only the per-system features (for :func:`driver_features`)."""

    def __init__(self, program):
        spec = dict(program.meta["embedding"])
        spec["features"] = [f for f in spec["features"] if f["per"] == "graph"]
        self.meta = {"embedding": spec}


def select_features(features: Dict[str, np.ndarray], index) -> Optional[Dict[str, np.ndarray]]:
    """The features of structures ``index`` (``None`` when there are none, for stand-in models): their rows of
    every per-structure feature, and their atoms' rows, concatenated in ``index`` order, of every per-atom feature
    (:class:`PerAtom`, #431)."""
    if not features:
        return None
    out = {}
    for k, v in features.items():
        if isinstance(v, PerAtom):
            idx = np.arange(len(v))[index] if not isinstance(index, (list, tuple)) else index
            parts = [v[int(i)] for i in np.atleast_1d(idx)]
            out[k] = np.ascontiguousarray(np.concatenate(parts) if parts else np.zeros((0, 1)))
        else:
            out[k] = np.ascontiguousarray(v[index])
    return out


def fix_features(program, **features):
    """A copy of ``program`` with its per-system joint-embedding features fixed (#429).

    The joint embedding of a model whose features are all per system (total charge, spin) adds one row to every
    atom's first-layer features. For fixed values that row is a constant, and as the first layer is a table
    lookup by element, it is folded into the element table: the copy has no ``node_input`` and no
    ``meta["embedding"]``, so it runs where per-atom inputs cannot be supplied (LAMMPS ``pair_style turbomace``)
    and gives the same results as the original model with those features (the same addition, done once).

    Parameters
    ----------
    program : Program
        A model program with a per-system joint embedding.
    **features : float
        Feature values by name, e.g. ``total_charge=1.0, total_spin=3.0`` (spin multiplicity). A feature left out
        takes its default (:data:`DEFAULTS`); the values are validated as in :func:`graph_embedding`.

    Returns
    -------
    Program
        The copy; ``meta["fixed_features"]`` records the values.

    Raises
    ------
    ValueError
        If the program has no joint embedding, declares a per-atom feature, a value is invalid, or its ops are not
        the exporter's ``embed`` + ``node_input`` + ``add`` pattern.
    """
    from copy import deepcopy

    from .program import Op, Program

    spec = program.meta.get("embedding")
    if not spec:
        raise ValueError("the model has no joint embedding: there are no features to fix")
    if not per_system(program):
        raise ValueError("only per-system features (total charge, spin) can be fixed; this model reads per-atom "
                         "features")
    names = {f["name"] for f in spec["features"]}
    unknown = set(features) - names
    if unknown:
        raise ValueError(f"unknown features {sorted(unknown)}; the model's are {sorted(names)}")
    row = graph_embedding(program, 1, {k: np.array([float(v)]) for k, v in features.items()})[0]
    inp = [o for o in program.ops if o.op == "node_input" and o.attrs.get("slot") == "joint_embedding"]
    if len(inp) != 1:
        raise ValueError("expected one joint-embedding node_input op")
    hx = inp[0].output
    add = [o for o in program.ops if o.op == "add" and hx in o.inputs]
    if len(add) != 1 or len(add[0].inputs) != 2:
        raise ValueError("expected the joint embedding to be added to the element embedding")
    base = next(v for v in add[0].inputs if v != hx)
    emb = [o for o in program.ops if o.op == "embed" and o.output == base]
    if len(emb) != 1 or sum(hx in o.inputs for o in program.ops) != 1:
        raise ValueError("expected an element-table embed op and no other use of the joint embedding")
    out = Program(meta=deepcopy(program.meta), ops=[], tensors=dict(program.tensors))
    table = program.tensors[emb[0].params["table"]]
    name = out.add_tensor("embed_fixed", table + row[None, :])
    for o in program.ops:
        if o is inp[0] or o is add[0]:
            continue
        if o is emb[0]:  # the element table with the constant row, producing the sum directly
            out.ops.append(Op("embed", [], add[0].output, deepcopy(o.attrs), {**o.params, "table": name}))
        else:
            out.ops.append(Op(o.op, list(o.inputs), o.output, deepcopy(o.attrs), dict(o.params)))
    old = emb[0].params["table"]
    if not any(old in o.params.values() for o in out.ops):
        del out.tensors[old]
    out.meta.pop("embedding")
    out.meta["fixed_features"] = {f["name"]: float(features.get(f["name"], DEFAULTS.get(f["name"], np.nan)))
                                  for f in spec["features"]}
    return out
