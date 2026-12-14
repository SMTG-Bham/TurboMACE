"""A density block's node_div folded into the linear that makes its input (TM_LIN_DIV, #751): the linear's output
kernels multiply by 1 / (a rho + b) (the small-row and TF32 kernels), or the node_div kernel runs in place (cuBLAS),
and the backward scales dE/dy in place or (the default, TF32 kernel) as the linear's backward reads it. The arithmetic
is the node_div's, so every output is bit-identical to TM_LIN_DIV=0, untiled, tiled and checkpointed, on the
small-row, TF32 (fp32 above 768 nodes) and cuBLAS (fp64 above 512 nodes) paths. The switch is read once per process,
hence one subprocess per setting. The rewrites that need the fold (#746: TM_LIN_COMPOSE_DIV, TM_SYMCON_DIV; tested in
test_cuda_density_fusions.py) are off here: they change the arithmetic to rounding."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import FEATURES, make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in ("density", "no_apply_cutoff", "embedding_density"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        for copies in (1, 40):  # 22 and 880 nodes: the small-row kernels, then TF32 (fp32) or cuBLAS (fp64)
            structs = sample_structures() * copies
            feats = {k: list(v) * copies for k, v in FEATURES.items()} if "embedding" in name else None
            g, _, _ = build_graph(structs, tm.r_max, tm.species_of)
            for mode in ("plain", "tiled", "ckpt", "energy"):
                tm.engine.tile_rows = 40 if mode == "tiled" else 0
                tm.engine.checkpointing = mode == "ckpt"
                for rep in range(2):
                    res = tm.compute_graph(g, forces=mode != "energy", virial=mode != "energy", node_energy=True,
                                           features=feats)
                    for k, v in res.items():
                        out[f"{name}/{precision}/{copies}/{mode}/{rep}/{k}"] = np.asarray(v)
            tm.engine.tile_rows = 0
            tm.engine.checkpointing = False
np.savez(sys.argv[1], **out)
'''


def test_cuda_lin_div_fold_is_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for flag in ("2", "1", "0"):  # default (fold, backward rows scaled in the TF32 kernel), fold only, off
        path = tmp_path / f"ld{flag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env({"TM_LIN_DIV": flag, "TM_LIN_COMPOSE_DIV": "0", "TM_SYMCON_DIV": "0"}), timeout=1800)
        res[flag] = dict(np.load(path))
    old = res["0"]
    for flag in ("2", "1"):
        new = res[flag]
        assert new.keys() == old.keys() and new
        for key in new:
            assert np.array_equal(new[key], old[key]), (flag, key)
            if "/0/" in key:  # run to run
                assert np.array_equal(new[key], new[key.replace("/0/", "/1/")]), (flag, key)
