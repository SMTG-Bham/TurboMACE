"""Check degree-three harmonic staging and the deferred force/virial finish."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_RUN = r"""
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

program = export_model(make_model(zs=(14,), r_max=6.0, seed=9))
results = {}
for precision in ("fp32", "mixed"):
    model = load(program, device="cuda", precision=precision, radial="spline")
    # The larger graph has an incomplete force block. Its strain tensor
    # includes shear, so both off-diagonal reductions do real work.
    for n, repeat in ((215, (3, 3, 3)), (4097, (8, 8, 9))):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
        del atoms[n:]
        atoms.rattle(.05, seed=3)
        cell = np.array(atoms.cell)
        cell[0, 2] += .4
        atoms.set_cell(cell, scale_atoms=True)
        g, *_ = build_graph([atoms], model.r_max + .5, model.species_of)
        assert 32 * n <= len(g.sender) <= 128 * n and len(g.sender) % 32
        lengths = np.linalg.norm(g.positions[g.receiver] - g.positions[g.sender] + g.shifts, axis=1)
        assert lengths.min() < model.r_max < lengths.max()
        graph = model.device_graph(g, repeated=False)
        for i, shift in enumerate((0., .01, -.03, 0.)):
            xyz = g.positions.copy()
            xyz[1, 0] += shift
            graph.positions = xyz
            out = model.compute_graph(graph, forces=True, virial=True, node_energy=True)
            assert np.any(out["forces"]) and np.any(np.triu(out["dE_dstrain"][0], k=1))
            for key, value in out.items():
                assert np.isfinite(value).all()
                results[f"{precision}/{n}/{i}/{key}"] = np.copy(value)
np.savez(sys.argv[1], **results)
"""


def test_edge_staging_replay(tmp_path):
    """With inactive slots and partial warps, the original reduction order is preserved."""
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100")
    controls = ("TM_GEOM_VEC", "TM_GEOM_STAGE", "TM_GEO_DEAD", "TM_SPH_FIXL", "TM_DVEC_VIR",
                "TM_DVEC_DEFER", "TM_FORCES_WARP", "TM_TAIL_SMALL", "TM_TAIL_FUSE", "TM_PROFILE")
    modes = [("auto", {}), ("control", {"TM_GEOM_VEC": "0", "TM_DVEC_DEFER": "0"})]
    if torch.cuda.get_device_capability() == (8, 0):
        modes.append(("vector", {"TM_GEOM_VEC": "1"}))
    for name, opts in modes:
        env = python_env({"TM_DETERMINISTIC": "1", "TM_GRAPH": "1", "TM_DEBUG": "1",
                          "TM_CONV_BWD_FUSE": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
        vector = name == "vector" or (name == "auto" and torch.cuda.get_device_capability() == (10, 0))
        for n in (215, 4097):
            assert (f"geom: vector harmonic stores, N={n}" in child.stderr) == vector, child.stderr[-3000:]
        assert ("forces: finishing virial with six blocks, N=4097" in child.stderr) == (name != "control")
    with np.load(tmp_path / "control.npz") as ref:
        for name, _ in modes:
            if name == "control":
                continue
            with np.load(tmp_path / f"{name}.npz") as got:
                assert got.files == ref.files and got.files
                for key in got.files:
                    np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
                    if "/0/" in key:
                        np.testing.assert_array_equal(got[key], got[key.replace("/0/", "/3/")], err_msg=key)
