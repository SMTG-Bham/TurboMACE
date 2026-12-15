"""One CUDA child per environment for the conv kernel-switch tests (#745).

Conv switches are read once per process, so each setting needs a fresh interpreter. ``run`` starts one per distinct
environment, with both precisions inside it (the CUDA stage files of each precision are compiled apart, with statics
of their own) and every model, exported once in the parent. Results are cached for the module's process, so tests
that ask for the same environment share a child; ``again`` asks for a second fresh process (a reproducibility check).

Each run is the forces, virial and energy (all outputs, concatenated in key order) of a small rattled H/C/O diamond
cell for every model and graph case: (cutoff skin, systems), with skin 0.8 for dead slots past the cutoff and two
systems for a batch. Every child runs with ``TM_DEBUG=1`` and returns the engine's messages per precision.
"""
import functools
import json
import os
import pickle

import numpy as np

from support.ab_runner import _digest, _workdir, model_file
from support.process_helpers import python_env, run_python

PRECISIONS = ("fp64", "fp32")

# torch first: the CUDA module finds cuBLAS through torch's wheel where no CUDA toolkit is on the library path, as
# the children that built their own models did
CHILD = r"""
import torch  # noqa: F401
import dataclasses, json, pickle, sys
import numpy as np
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
spec = json.loads(sys.argv[1])
with open(spec["structures"], "rb") as f:
    systems = pickle.load(f)
for precision in spec["precisions"]:
    print("PRECISION " + precision, file=sys.stderr, flush=True)  # (the engine's TM_DEBUG lines follow)
    out = []
    for name, path, radial in spec["models"]:
        kw = dict(radial="exact") if radial else {}
        tm = load(path, device="cuda", precision=precision, **kw)
        for skin, n in spec["cases"]:
            g, cells, pbcs = build_graph(systems[:n], tm.r_max + skin, tm.species_of)
            g = dataclasses.replace(g, version=next_graph_version())
            r = tm.compute_graph(g, cells=cells, pbc=pbcs)
            out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
    np.save(spec["out"] + "_" + precision + ".npy", np.concatenate(out))
"""


@functools.cache
def _structures():
    from ase.build import bulk

    rng = np.random.default_rng(0)
    base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
    base.rattle(0.15, seed=1)
    other = base.copy()
    other.rattle(0.1, seed=2)
    path = os.path.join(_workdir(), "cuda_conv_structures.pkl")
    with open(path, "wb") as f:
        pickle.dump([base, other], f)
    return path


@functools.cache
def run(env_items, variants, cases, strip, again=False):
    """{precision: (results, the engine's stderr)} under the inherited environment without ``strip``, plus
    ``env_items`` (sorted (name, value) pairs). ``variants``: ((name in ``support.model_cases.VARIANTS``, "" or
    "exact" for the exact radial MLP), ...), each model with seed 3; ``cases``: ((skin, number of systems), ...)."""
    from support.model_cases import VARIANTS

    out = os.path.join(_workdir(), f"cuda_conv_{_digest([env_items, variants, cases, again])}")
    models = [(name, model_file((f"{name}_s3", dict(VARIANTS[name], seed=3))), radial) for name, radial in variants]
    spec = dict(structures=_structures(), precisions=PRECISIONS, models=models, cases=cases, out=out)
    env = python_env(dict(env_items, TM_DEBUG="1"), remove=tuple(strip))
    err = run_python(CHILD, json.dumps(spec), env=env, options=("-W", "ignore"), timeout=1800).stderr
    parts = dict(p.split("\n", 1) for p in err.split("PRECISION ")[1:])
    return {p: (np.load(f"{out}_{p}.npy"), parts[p]) for p in PRECISIONS}
