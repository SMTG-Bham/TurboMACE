"""Spatial node order of the CUDA device graph build (#109, ``TM_MORTON``).

From ``TM_MORTON_MIN`` atoms the build orders the nodes along a Morton curve of their positions within each system and
species, so atoms given in any order sit near their neighbours in memory. Only the summation order changes: results
agree with the input-order graph to rounding, in ``compute()`` (positions from the call), in ``prepare_graph`` (positions
from ``set_order_positions``) and in MD rebuilds. ``TM_MORTON`` and ``TM_DEVICE_GRAPH_EDGES`` are read once per process,
so each setting runs in a subprocess.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]

_RUN = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import sample_structures
from support.model_cases import make_variant_cases
from turbomace import load
from turbomace.md import MD, NVE
prog, _ = make_variant_cases("residual")[0]
ordered = sample_structures()[0] * (3, 3, 2)
perm = np.random.default_rng(3).permutation(len(ordered))
crystal = ordered[perm]  # atoms in random order
batch = [crystal] + sample_structures()[1:]
out = {{"perm": perm}}
keys = ("energy", "forces", "stress", "node_energy")
for precision in ("fp64", "fp32"):
    tm = load(prog, device="cuda", precision=precision)
    r = tm.compute(batch, forces=True, stress=True, node_energy=True)  # one dict for the batch, rows in input order
    out.update({{f"{{precision}}/{{k}}": np.asarray(r[k]) for k in keys}})
    r = tm.compute([ordered], forces=True, node_energy=True)
    out.update({{f"ordered/{{precision}}/{{k}}": np.asarray(r[k]) for k in ("forces", "node_energy")}})
    md = MD(tm, ensemble=NVE(), timestep=0.5).run([crystal], steps=12, temperature=300.0)[0]
    out[f"{{precision}}/md/positions"] = md.atoms.get_positions()
np.savez({out!r}, **out)
"""


def _run(tmp_path, morton):
    out = tmp_path / f"morton{morton}.npz"
    tests = os.path.join(os.path.dirname(__file__), "..", "..")
    env = dict(os.environ, TM_MORTON=str(morton), TM_DEVICE_GRAPH_EDGES="1")
    subprocess.run([sys.executable, "-c", _RUN.format(tests=tests, out=str(out))], env=env, check=True)
    return np.load(out)


def test_morton_order_matches_input_order(tmp_path):
    on, off = _run(tmp_path, 1), _run(tmp_path, 0)
    for key in off.files:
        if key == "perm":
            continue
        a, b = off[key], on[key]
        tol = 1e-10 if key.startswith("fp64") else 2e-5
        scale = max(1.0, float(np.abs(a).max()))
        assert np.abs(a - b).max() / scale < tol, (key, np.abs(a - b).max() / scale)


def test_morton_outputs_follow_the_input_order(tmp_path):
    """Per-atom outputs come back in the caller's order: atom i of a permuted structure gets the forces and energy of
    atom perm[i] of the ordered one, whatever internal order the build chose."""
    on = _run(tmp_path, 1)
    perm = on["perm"]
    n = len(perm)
    for precision in ("fp64", "fp32"):
        tol = 1e-10 if precision == "fp64" else 2e-5
        for key in ("forces", "node_energy"):
            want = on[f"ordered/{precision}/{key}"][perm]
            got = on[f"{precision}/{key}"][:n]
            scale = max(1.0, float(np.abs(want).max()))
            assert np.abs(got - want).max() / scale < tol, (precision, key)
