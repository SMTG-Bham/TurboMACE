"""Fewer launches with the same bits (#751): an add's backward writes both input gradients in one kernel
(TM_ADD_BWD2), and on graphs above the small-tail limit the virial's last partial-sum block also finishes the sums
(TM_TAIL_FOLD, as k_sys_virial_fin did). Energies, forces, stress and node energies must equal the switches at ``0`` bit
for bit, and repeat. Environment switches are read once per process: one subprocess per configuration."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in ("residual", "density", "agnesi_zbl"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        for copies in (1, 70):  # 22 and 1540 nodes (the two-kernel tail above 1280)
            g, gc, gp = build_graph(sample_structures() * copies, tm.r_max, tm.species_of)
            for rep in range(2):
                for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                    out[f"{name}/{precision}/{copies}/{rep}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


def test_cuda_add_backward_and_virial_fold_are_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for tag, env in (("new", {}), ("old", {"TM_ADD_BWD2": "0", "TM_TAIL_FOLD": "0"})):
        path = tmp_path / f"{tag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env(env, remove=("TM_ADD_BWD2", "TM_TAIL_FOLD")), timeout=1800)
        res[tag] = dict(np.load(path))
    new, old = res["new"], res["old"]
    assert new.keys() == old.keys() and new
    assert any(k.endswith("dE_dstrain") for k in new), sorted(new)[:8]  # (the virial)
    for key in new:
        assert np.array_equal(new[key], old[key]), key
        if "/0/" in key:
            assert np.array_equal(new[key], new[key.replace("/0/", "/1/")]), key
