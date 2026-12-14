"""The virial summed by the dE/dvec kernel (#756, TM_DVEC_VIR): on a graph of one system above the small-tail limit,
k_dvec_vir sums vec (x) dE/dvec per block and its last block finishes the sums, instead of k_sys_virial_part and
k_sys_virial_fin reading both arrays back. The products are the same and only their order changes, so energies,
forces and node energies equal ``TM_DVEC_VIR=0`` bit for bit, the virial agrees to 1e-12 of its largest component, and
every result repeats bit for bit. Environment switches are read once per process: one subprocess per configuration."""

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
atoms = bulk("C", "diamond", a=3.57, cubic=True) * (6, 6, 6)  # 1728 atoms: above the small-tail limit
atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
atoms.rattle(0.1, seed=1)
atoms.set_cell(atoms.cell * [[1.01, 0.02, 0], [0, 0.99, 0.01], [0, 0, 1.0]], scale_atoms=True)
for name in ("residual", "agnesi_zbl"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        for skin in (0.0, 1.0):  # (1.0: dead skin slots)
            g, gc, gp = build_graph([atoms], tm.r_max + skin, tm.species_of)
            for rep in range(2):
                for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                    out[f"{name}/{precision}/{skin}/r{rep}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


def test_cuda_virial_in_dvec_kernel(tmp_path):
    skip_unless_cuda()
    res = {}
    # (TM_FORCES_WARP=0: the forces by k_forces either way; test_cuda_smalln_746 covers the warp kernel)
    for tag, env in (("new", {"TM_FORCES_WARP": "0"}), ("old", {"TM_DVEC_VIR": "0", "TM_FORCES_WARP": "0"})):
        path = tmp_path / f"{tag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env(env, remove=("TM_DVEC_VIR",)), timeout=1800)
        res[tag] = dict(np.load(path))
    new, old = res["new"], res["old"]
    assert new.keys() == old.keys() and new
    strain = [k for k in new if k.endswith("dE_dstrain")]
    assert strain, sorted(new)[:8]
    for key in new:
        if "/r0/" in key:
            assert np.array_equal(new[key], new[key.replace("/r0/", "/r1/")]), key
        if key in strain:
            scale = np.max(np.abs(old[key]))
            assert scale > 0 and np.max(np.abs(new[key] - old[key])) <= 1e-12 * scale, key
        else:
            assert np.array_equal(new[key], old[key]), key
