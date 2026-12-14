"""Dead skin slots (#756): on a Verlet-skin list, k_geom writes no vec or Y row for the slots at or past every edge op's
cutoff and k_dvec writes their dE/dvec as zero without reading them. Every op contributes exactly zero there, so the
energies, forces, stress and node energies equal ``TM_GEO_DEAD=0`` (every slot computed) bit for bit: graphs built with
a skin, models with spline and exact radials, density normalisation, ZBL and attention edge MLPs, fp64 and fp32, and
the ASE calculator over a sequence whose pairs cross the cutoff between calls (moves and a strain inside the skin
window, a rebuild, graph replays). Environment switches are read once per process: one subprocess per configuration."""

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
for name in ("residual", "density", "agnesi_zbl", "no_apply_cutoff", "att", "chebyshev_basis"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        for radial in ("spline", "exact"):
            if radial == "exact" and name not in ("residual", "att"):
                continue
            tm = load(prog, device="cuda", precision=precision, radial=radial)
            tag = f"{name}/{precision}/{radial}"
            # a skin list: about half of the slots lie past the cutoff
            for copies in (1, 60):
                g, gc, gp = build_graph(sample_structures() * copies, tm.r_max + 1.0, tm.species_of)
                for rep in range(2):
                    for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                        out[f"{tag}/g{copies}/r{rep}/{k}"] = np.asarray(v)
            if radial == "exact":
                continue
            # the ASE fast path: pairs cross the cutoff between calls of one skin list and its replayed graph
            atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
            atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
            atoms.rattle(0.05, seed=1)
            atoms.calc = TurboMACECalculator(tm)
            rng, base = np.random.default_rng(2), atoms.positions.copy()
            for i in range(10):
                if i == 6:
                    atoms.set_cell(atoms.cell * 1.004, scale_atoms=True)
                    base = atoms.positions.copy()
                amp = 0.6 if i == 8 else 0.08  # (0.6: a rebuild)
                atoms.positions = base + rng.uniform(-amp, amp, size=base.shape)
                out[f"{tag}/ase/{i}/energy"] = np.asarray(atoms.get_potential_energy())
                out[f"{tag}/ase/{i}/forces"] = atoms.get_forces()
                out[f"{tag}/ase/{i}/stress"] = atoms.get_stress()
            out[f"{tag}/ase/builds"] = np.asarray(atoms.calc.neighbors.n_builds)
np.savez(sys.argv[1], **out)
'''


def test_cuda_dead_skin_slots_are_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for tag, env in (("new", {}), ("old", {"TM_GEO_DEAD": "0"})):
        path = tmp_path / f"{tag}.npz"
        run_python(SCRIPT, path, cwd=ROOT, env=python_env(env, remove=("TM_GEO_DEAD",)), timeout=1800)
        res[tag] = dict(np.load(path))
    new, old = res["new"], res["old"]
    assert new.keys() == old.keys() and new
    assert any(k.endswith("dE_dstrain") for k in new), sorted(new)[:8]  # (the virial)
    assert all(int(v) >= 2 for k, v in new.items() if k.endswith("/builds"))  # (the large move rebuilt the list)
    for key in new:
        assert np.array_equal(new[key], old[key]), key
        if "/r0/" in key:
            assert np.array_equal(new[key], new[key.replace("/r0/", "/r1/")]), key
