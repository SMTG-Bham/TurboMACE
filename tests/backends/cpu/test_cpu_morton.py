"""Spatial node order of the CPU graph build (``TM_MORTON``).

Without a halo the build orders the nodes along a Morton curve of their positions within each system and species, so
atoms given in any order sit near their neighbours in memory. Only the summation order changes: results agree with the
input-order graph to rounding, in ``compute()`` (positions from the call) and in the drivers' ``prepare_graph``
(positions passed with the graph, MD rebuilds), and per-atom outputs follow the caller's order. By default it starts
at 3072 atoms. ``TM_MORTON`` is read once per process, so each setting runs in a subprocess.
"""

import os
import subprocess
import sys

import numpy as np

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
    for threads in (1, 3):
        tm = load(prog, device="cpu", precision=precision, num_threads=threads)
        r = tm.compute(batch, forces=True, stress=True, node_energy=True)  # rows in input order
        out.update({{f"{{precision}}/t{{threads}}/{{k}}": np.asarray(r[k]) for k in keys}})
    r = tm.compute([ordered], forces=True, node_energy=True)
    out.update({{f"ordered/{{precision}}/{{k}}": np.asarray(r[k]) for k in ("forces", "node_energy")}})
    md = MD(tm, ensemble=NVE(), timestep=0.5).run([crystal], steps=12, temperature=300.0)[0]
    out[f"{{precision}}/md/positions"] = md.atoms.get_positions()
np.savez({out!r}, **out)
"""


def _run(tmp_path, morton):
    out = tmp_path / f"morton{morton}.npz"
    tests = os.path.join(os.path.dirname(__file__), "..", "..")
    env = dict(os.environ, TM_MORTON=str(morton))
    subprocess.run([sys.executable, "-c", _RUN.format(tests=tests, out=str(out))], env=env, check=True)
    return np.load(out)


def test_morton_order_matches_input_order(tmp_path):
    on, off = _run(tmp_path, 1), _run(tmp_path, 0)
    for key in off.files:
        if key == "perm":
            continue
        a, b = off[key], on[key]
        tol = 1e-10 if "fp64" in key else 2e-5
        scale = max(1.0, float(np.abs(a).max()))
        assert np.abs(a - b).max() / scale < tol, (key, np.abs(a - b).max() / scale)


def test_morton_order_is_independent_of_threads(tmp_path):
    on = _run(tmp_path, 1)
    for precision in ("fp64", "fp32"):
        for k in ("energy", "forces", "stress", "node_energy"):
            assert np.array_equal(on[f"{precision}/t1/{k}"], on[f"{precision}/t3/{k}"]), (precision, k)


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
            got = on[f"{precision}/t3/{key}"][:n]
            scale = max(1.0, float(np.abs(want).max()))
            assert np.abs(got - want).max() / scale < tol, (precision, key)


_RUN_DEFAULT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from ase.build import bulk
from support.model_cases import make_variant_cases
from turbomace import load
atoms = bulk("C", "sc", a=2.2) * (16, 16, 12)
atoms.rattle(0.1, seed=1)
atoms = atoms[np.random.default_rng(3).permutation(len(atoms))]
assert len(atoms) == 3072
tm = load(make_variant_cases("residual")[0][0], device="cpu", precision="fp32")
np.savez({out!r}, at=tm.compute([atoms])["forces"], below=tm.compute([atoms[:-1]])["forces"],
         batch=tm.compute([atoms[:1536], atoms[1536:]])["forces"])
"""


def test_morton_order_starts_at_3072_atoms(tmp_path):
    """The default orders a graph of 3072 atoms (one system or a batch) and keeps the input order one atom below: the
    fp32 forces are those of TM_MORTON=1 and of TM_MORTON=0 bit for bit, and these two differ in rounding."""
    tests = os.path.join(os.path.dirname(__file__), "..", "..")
    runs = {}
    for name, value in (("default", None), ("on", "1"), ("off", "0")):
        out = tmp_path / f"{name}.npz"
        env = {k: v for k, v in os.environ.items() if k not in ("TM_MORTON", "TM_MORTON_MIN")}
        if value is not None:
            env["TM_MORTON"] = value
        subprocess.run([sys.executable, "-c", _RUN_DEFAULT.format(tests=tests, out=str(out))], env=env, check=True)
        runs[name] = np.load(out)
    for key, same in (("at", "on"), ("batch", "on"), ("below", "off")):
        assert not np.array_equal(runs["on"][key], runs["off"][key]), key
        assert np.array_equal(runs["default"][key], runs[same][key]), key
