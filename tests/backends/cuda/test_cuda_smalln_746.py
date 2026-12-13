"""Small- and mid-graph switches of #746, each against its own switch off in a separate process (switches are read
once per process):

- TM_LIN_WT: the backward of the small-row and large-tile linear kernels reads a transposed copy of the weights
  (made once in prepare): the same values in the same order, so the same bits;
- TM_FORCES_WARP: a graph of one system takes the virial in the dE/dvec kernel and the forces by a warp per node at
  every size: forces with the same bits up to 1280 atoms (the small tail's warp sums), at rounding level above;
  the virial at rounding level;
- TM_BASIS_DIV in fp32: the conv basis path's folded node_div scaled inside the products' kernel, as the node_div
  pass does it, so the same bits;
- TM_BASIS_SMALL: fp32 small graphs run the basis products on the small-row kernel (k_lin_small);
- TM_EDGE_SUM2: MACE-MPA-0's two densities (edge_sum of one radial) in one launch each way: the same energies, the
  forces and virial at rounding level (dE/dr gets the two terms in another place of its sum).
Every configuration repeats bit for bit from call to call (TM_DETERMINISTIC=1, so atomics do not vary)."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
which = sys.argv[2]
out = {}
if which == "density":  # MACE-MPA-0's structure (density blocks, Agnesi, ZBL), 32 channels
    progs = {"density": export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                                                first_block="RealAgnosticDensityInteractionBlock",
                                                hidden="32x0e+32x1o", distance_transform="Agnesi",
                                                pair_repulsion=True))}
    systems = {"s": sample_structures(), "m": sample_structures() * 40}
else:
    progs = {n: export_model(make_model(seed=3, **VARIANTS[n])) for n in ("residual", "agnesi_zbl")}
    small = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)  # 64 atoms
    big = bulk("C", "diamond", a=3.57, cubic=True) * (6, 6, 6)  # 1728 atoms: above the small-tail limit
    for a in (small, big):
        a.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(a)))
        a.rattle(0.1, seed=1)
        a.set_cell(a.cell * [[1.01, 0.02, 0], [0, 0.99, 0.01], [0, 0, 1.0]], scale_atoms=True)
    systems = {"s": [small], "b": [big]}
for name, prog in progs.items():
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        for tag, structs in systems.items():
            g, gc, gp = build_graph(structs, tm.r_max, tm.species_of)
            for rep in range(3):  # (a direct call, then CUDA-graph capture and replay on small graphs)
                res = tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp)
                for k, v in res.items():
                    out[f"{name}/{precision}/{tag}/r{rep}/{k}"] = np.asarray(v, dtype=np.float64)
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, tag, which, env):
    path = tmp_path / f"{tag}.npz"
    run_python(SCRIPT, path, which, cwd=ROOT, env=python_env({"TM_DETERMINISTIC": "1", **env}), timeout=1800)
    res = dict(np.load(path))
    assert res
    for key in res:  # call to call (and graph replay)
        if "/r0/" in key:
            for r in ("/r1/", "/r2/"):
                assert np.array_equal(res[key], res[key.replace("/r0/", r)]), (tag, key)
    return res


def _close(new, old, key, rtol):
    scale = max(np.abs(old).max(), 1e-300)
    assert np.abs(new - old).max() <= rtol * scale, (key, np.abs(new - old).max() / scale)


def test_lin_wt_same_bits(tmp_path):
    skip_unless_cuda()
    for env in ({}, {"TM_LIN_SMALL": "0", "TM_LIN_BIG": "1"}):  # small-row kernel; large-tile kernels at any size
        new = _run(tmp_path, "wt1", "plain", env)
        old = _run(tmp_path, "wt0", "plain", {**env, "TM_LIN_WT": "0"})
        assert new.keys() == old.keys()
        for key in new:
            assert np.array_equal(new[key], old[key]), (env, key)


def test_forces_warp(tmp_path):
    skip_unless_cuda()
    new = _run(tmp_path, "fw1", "plain", {})
    old = _run(tmp_path, "fw0", "plain", {"TM_FORCES_WARP": "0"})
    assert new.keys() == old.keys()
    changed = False
    for key in new:
        if key.endswith(("/energy", "/node_energy")) or (key.endswith("/forces") and "/s/" in key):
            assert np.array_equal(new[key], old[key]), key
        else:
            _close(new[key], old[key], key, 1e-12 if "/fp64/" in key else 1e-5)
            changed = changed or not np.array_equal(new[key], old[key])
    assert changed  # the other kernels ran


@pytest.mark.parametrize("basis_small", ["0", "1"])
def test_basis_fp32_div_and_small(tmp_path, basis_small):
    skip_unless_cuda()
    common = {"TM_CONV_BASIS": "1", "TM_CONV_BASIS_MIN": "1", "TM_BASIS_SMALL": basis_small}
    new = _run(tmp_path, f"bd1{basis_small}", "density", common)
    old = _run(tmp_path, f"bd0{basis_small}", "density", {**common, "TM_BASIS_DIV": "0"})
    ref = _run(tmp_path, "bref", "density", {**common, "TM_BASIS_DIV": "0", "TM_BASIS_SMALL": "0"})
    assert new.keys() == old.keys() == ref.keys()
    for key in new:
        if "/fp64/" in key:  # (fp64 scaled in the products before: unchanged by either switch)
            assert np.array_equal(new[key], ref[key]), key
            continue
        assert np.array_equal(new[key], old[key]), key  # the scale inside the kernel: the node_div's bits
        if basis_small == "0":
            assert np.array_equal(new[key], ref[key]), key
        else:
            _close(new[key], ref[key], key, 3e-5)


def test_edge_sum2(tmp_path):
    skip_unless_cuda()
    new = _run(tmp_path, "es1", "density", {})
    old = _run(tmp_path, "es0", "density", {"TM_EDGE_SUM2": "0"})
    assert new.keys() == old.keys()
    for key in new:
        if key.endswith(("/energy", "/node_energy")):
            assert np.array_equal(new[key], old[key]), key
        else:
            _close(new[key], old[key], key, 1e-12 if "/fp64/" in key else 3e-5)
