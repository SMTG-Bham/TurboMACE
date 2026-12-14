"""Fewer launches with the same bits (#756): on small graphs a gradient whose first writer adds into it is zeroed by the
backward pass's first zeroing launch instead of one of its own (TM_ZERO_EARLY). Energies, forces, stress and node
energies must equal the switch at ``0`` bit for bit, through compute_graph (exact and skin lists, below and above the
1280-node limit) and the ASE calculator's replayed graphs, and repeat. Environment switches are read once per process:
one subprocess per configuration."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in ("residual", "density", "agnesi_zbl", "att", "hidden_l2"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        tag = f"{name}/{precision}"
        for copies in (1, 20, 70):  # 22, 440 and 1540 nodes
            for skin in (0.0, 1.0):
                g, gc, gp = build_graph(sample_structures() * copies, tm.r_max + skin, tm.species_of)
                for rep in range(2):
                    for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                        out[f"{tag}/g{copies}/{skin}/r{rep}/{k}"] = np.asarray(v)
        atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
        atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
        atoms.calc = TurboMACECalculator(tm)
        rng, base = np.random.default_rng(1), atoms.positions.copy()
        for i in range(6):  # (calls 3 on replay a captured graph)
            atoms.positions = base + rng.uniform(-0.05, 0.05, size=base.shape)
            out[f"{tag}/ase/{i}/forces"] = atoms.get_forces()
            out[f"{tag}/ase/{i}/stress"] = atoms.get_stress()
            out[f"{tag}/ase/{i}/energy"] = np.asarray(atoms.get_potential_energy())
np.savez(sys.argv[1], **out)
'''

SWITCHES = ("TM_ZERO_EARLY",)


def test_cuda_fewer_launches_are_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for tag, env in (("new", {}), ("old", {k: "0" for k in SWITCHES})):
        path = tmp_path / f"{tag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env(env, remove=SWITCHES), timeout=1800)
        res[tag] = dict(np.load(path))
    new, old = res["new"], res["old"]
    assert new.keys() == old.keys() and new
    assert any(k.endswith("dE_dstrain") for k in new), sorted(new)[:8]
    for key in new:
        assert np.array_equal(new[key], old[key]), key
        if "/r0/" in key:
            assert np.array_equal(new[key], new[key.replace("/r0/", "/r1/")]), key
