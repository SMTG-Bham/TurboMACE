"""One child process per environment for the CPU A/B bit-identity tests (#739, #740).

Most engine switches are read once per process (a ``static const`` at first use), so each setting needs a fresh
interpreter. ``run_child`` starts one child per distinct environment and batch, with every model, precision and
structure of the batch inside it:

- the models are exported once in the parent (``Program.save``), so the child imports neither torch nor mace;
- the child returns raw arrays keyed by (model, precision, output), one per structure, for byte comparisons;
- results are cached for the rest of the process, so tests that ask for the same environment and batch share one
  child. Under pytest-xdist the cache is per worker: share a child by asking for it within one test, or within one
  parametrised family that the same worker runs.

The cache key is the child's whole switch environment (``TM_*``, ``OMP_*`` and the BLAS thread variables, inherited
ones included) and the batch, so two runs that differ in any switch never share a result.
"""
import atexit
import hashlib
import json
import os
import pickle
import shutil
import tempfile

import numpy as np

from support.process_helpers import python_env, run_python

OUTPUTS = ("energy", "forces", "stress", "node_energy")
SWITCH_PREFIXES = ("TM_", "OMP_", "GOMP_", "KMP_", "OPENBLAS_", "MKL_", "BLIS_")

spawned = []  # the cache key of every child started, in order (the runner's own test counts them)

_dir = None
_models = {}
_results = {}

# A child that needs no torch imports turbomace alone, unless that fails on a shared library: a CUDA build finds
# cuBLAS through torch's wheel when no CUDA toolkit is on the library path, and the children that built their own
# models imported torch first, so they ran there.
IMPORT_TURBOMACE = r"""
try:
    import turbomace  # noqa: F401
except ImportError as exc:
    if ".so" not in str(exc):
        raise
    import torch  # noqa: F401 (its wheel's cuBLAS), then turbomace
"""

CHILD = IMPORT_TURBOMACE + r"""
import json, os, pickle, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from turbomace import load
spec = json.loads(sys.argv[1])
with open(spec["structures"], "rb") as f:
    structs = pickle.load(f)
out = {}
for name, path in spec["models"]:
    for precision in spec["precisions"]:
        tm = load(path, precision=precision, **spec["load"])
        for i, at in enumerate(structs):
            r = tm.compute(at, **spec["compute"])
            for k in spec["outputs"]:
                out["%s|%s|%d|%s" % (name, precision, i, k)] = np.asarray(r[k])
np.savez(spec["result"], **out)
print("SWITCHES" + json.dumps({k: v for k, v in os.environ.items() if k.startswith(tuple(spec["prefixes"]))}))
"""


def _workdir():
    global _dir
    if _dir is None:
        _dir = tempfile.mkdtemp(prefix="tm-ab-")
        atexit.register(shutil.rmtree, _dir, True)
    return _dir


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=repr).encode()).hexdigest()[:16]


def model_file(model, **export_kw):
    """The saved program of ``model``: a name in ``support.model_cases.VARIANTS``, or ``(name, make_model kwargs)``;
    ``export_kw``: ``export_model`` arguments (``head=``). Exported once per process."""
    name, kw = _model_spec(model)
    key = (name, _digest([kw, export_kw]))
    if key not in _models:
        import torch

        from support.helpers import make_model  # (its import makes float64 torch's default dtype)
        from turbomace.export.mace_export import export_model

        path = os.path.join(_workdir(), f"{name}-{key[1]}.tmace")
        # float64, as every test child that built its own model had: the weights are drawn in the default dtype, so
        # the same seed gives another model under float32
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            export_model(make_model(**kw), **export_kw).save(path)
        finally:
            torch.set_default_dtype(default)
        _models[key] = path
    return _models[key]


def _model_spec(model):
    if isinstance(model, str):
        from support.model_cases import VARIANTS

        return model, dict(VARIANTS[model])
    name, kw = model
    return name, dict(kw)


def _structures_file(structures):
    h = hashlib.sha256()
    for at in structures:
        for a in (at.numbers, at.positions, np.asarray(at.cell), at.pbc):
            h.update(np.ascontiguousarray(a).tobytes())
    path = os.path.join(_workdir(), f"structures-{h.hexdigest()[:16]}.pkl")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            pickle.dump(list(structures), f)
    return path


def switches(env):
    """The switch variables of an environment dict."""
    return {k: v for k, v in env.items() if k.startswith(SWITCH_PREFIXES)}


class Result(dict):
    """Arrays keyed by ``(model, precision, output)``, a list over the structures; ``switches`` holds the switch
    variables the child saw."""
    switches = None


def run_child(env, models, structures, *, precisions=("fp64", "fp32"), outputs=OUTPUTS, load=None, compute=None,
              remove=(), timeout=1800):
    """Every model at every precision on every structure, in one fresh interpreter with ``env`` applied over the
    inherited environment (``remove``: inherited variables to drop first). ``load``: extra ``turbomace.load``
    arguments; ``compute``: ``compute`` arguments (default: the ones ``outputs`` needs)."""
    names = [_model_spec(m)[0] for m in models]
    assert len(set(names)) == len(names), names
    if compute is None:
        compute = {k: True for k in ("forces", "stress", "node_energy") if k in outputs}
    child_env = python_env({k: str(v) for k, v in env.items()}, remove=remove)
    files = [model_file(m) for m in models]
    structs = _structures_file(structures)
    key = _digest([sorted(switches(child_env).items()), files, structs, list(precisions), list(outputs),
                   load or {}, compute])
    if key in _results:
        return _results[key]
    result = os.path.join(_workdir(), f"result-{key}.npz")
    spec = dict(models=list(zip(names, files)), precisions=list(precisions), structures=structs,
                outputs=list(outputs), load=load or {}, compute=compute, result=result, prefixes=SWITCH_PREFIXES)
    p = run_python(CHILD, json.dumps(spec), env=child_env, timeout=timeout)
    spawned.append(key)
    out = Result()
    with np.load(result) as z:
        for k in z.files:
            name, precision, i, output = k.split("|")
            out.setdefault((name, precision, output), {})[int(i)] = z[k]
    for k, v in out.items():
        out[k] = [v[i] for i in range(len(v))]
    os.remove(result)
    out.switches = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("SWITCHES")][-1][8:])
    _results[key] = out
    return out


def mismatches(a, b, keys=None):
    """The (model, precision, output, structure) entries whose arrays differ between two results in dtype, shape or
    any byte; ``keys``: only these (model, precision, output) keys. Empty when every entry is identical."""
    keys = sorted(a.keys() | b.keys()) if keys is None else keys
    bad = []
    for k in keys:
        if k not in a or k not in b or len(a[k]) != len(b[k]):
            bad.append(k)
            continue
        for i, (x, y) in enumerate(zip(a[k], b[k])):
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                bad.append(k + (i,))
    return bad


def select(result, models=None, precisions=None):
    """The keys of ``result`` for these models and precisions (all when None)."""
    return [k for k in sorted(result) if (models is None or k[0] in models)
            and (precisions is None or k[1] in precisions)]
