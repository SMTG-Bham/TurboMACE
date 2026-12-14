"""Small-graph linear chunks and the fused force tail (#746).

TM_LIN_SMALL_SK / TM_LIN_SMALL_DB: with one k group the small-row linear kernel may stage shorter K chunks (and two
shared-memory stages); every output keeps its summation order, so the results equal the default kernel's bit for bit.
TM_TAIL_FUSE: k_dvec_vir and the forces' warp per node in one launch (k_dvec_vir_forces); the same arithmetic in the
same order, so energies, forces and the virial equal ``TM_TAIL_FUSE=0`` bit for bit, and repeat calls (also replayed
CUDA graphs, whose counters the kernel resets) give the same bits. Switches are read once per process: one subprocess
per configuration."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for reps in (2, 4):  # 64 and 512 atoms
    atoms = bulk("C", "diamond", a=3.57, cubic=True) * (reps, reps, reps)
    atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
    atoms.rattle(0.1, seed=1)
    atoms.set_cell(atoms.cell * [[1.01, 0.02, 0], [0, 0.99, 0.01], [0, 0, 1.0]], scale_atoms=True)
    for name in ("residual", "hidden_l2"):
        prog = export_model(make_model(seed=3, **VARIANTS[name]))
        for precision in ("fp64", "fp32"):
            tm = load(prog, device="cuda", precision=precision)
            g, gc, gp = build_graph([atoms], tm.r_max, tm.species_of)
            for rep in range(3):  # direct call, then graph capture and replay
                for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                    out[f"{reps}/{name}/{precision}/r{rep}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''

# TM_LIN_SMALL=1 and _CTA=1: the small-row kernel at 512 atoms with one k group for the wide linears
BASE = {"TM_DETERMINISTIC": "1", "TM_LIN_SMALL": "1", "TM_LIN_SMALL_CTA": "1"}
REMOVE = ("TM_LIN_SMALL_N", "TM_FUSE", "TM_TAIL_FUSE", "TM_LIN_SMALL_SK", "TM_LIN_SMALL_DB")
CASES = {
    "ref": {"TM_TAIL_FUSE": "0", "TM_LIN_SMALL_SK": "2", "TM_LIN_SMALL_DB": "0"},
    "fuse": {"TM_TAIL_FUSE": "1"},
    "fusedef": {},
    "sk4": {"TM_LIN_SMALL_SK": "4", "TM_LIN_SMALL_DB": "0"},
    "sk8db": {"TM_LIN_SMALL_SK": "8", "TM_LIN_SMALL_DB": "1"},
    "sk4db": {"TM_LIN_SMALL_SK": "4", "TM_LIN_SMALL_DB": "1"},
}


def test_cuda_smalltail_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for tag, env in CASES.items():
        path = tmp_path / f"{tag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env({**BASE, **env}, remove=REMOVE), timeout=1800)
        res[tag] = dict(np.load(path))
    ref = res["ref"]
    assert ref and any(k.endswith("dE_dstrain") for k in ref), sorted(ref)[:8]
    for tag, got in res.items():
        assert got.keys() == ref.keys(), tag
        for key in got:
            assert np.array_equal(got[key], ref[key]), (tag, key)
            if "/r0/" in key:
                for r in ("/r1/", "/r2/"):
                    assert np.array_equal(got[key], got[key.replace("/r0/", r)]), (tag, key, r)
