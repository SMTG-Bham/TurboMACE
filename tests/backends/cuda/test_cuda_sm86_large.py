"""Check forward and receiver scheduling on a partial tile and graph replay on SM86."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import sys
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
sto = sys.argv[2] == "sto"
program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(8, 22, 38) if sto else (14,),
                                  r_max=6.0, radial_MLP=(64, 64, 64)))
model = load(program, device="cuda", precision="fp32")
if sto:
    unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
                 scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
else:
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
isolated = Atoms("O" if sto else "Si", cell=[24, 24, 24])
outputs = {}
# A partial 512-row tile, then the same size at a lower density. Reuse
# the model so a shape-only dispatch or stale graph capture is visible.
for index, repeat in enumerate((4, 12, 12, 12, 12, 4) if sto else (4, 11, 11, 4)):
    atoms = unit * repeat
    if index == 2:
        atoms.set_cell(atoms.cell * 1.3, scale_atoms=True)
        del atoms[-1]  # distinct size for checking the sparse dispatch
    # Include distinct distances within the same spline interval, then
    # less regular distances. Reusing a weight instead of its coefficients
    # would give the wrong energy even when the row address is unchanged.
    atoms.rattle(0.0001 if index == 1 else 0.03, seed=9)
    skin = 0.02
    if sto and index in (3, 4):
        # Thermal skin lists just inside and outside the 100-edge limit.
        del atoms[-(index - 1):]
        skin = 0.48 if index == 3 else 0.60
    graph, _, _ = build_graph([atoms, isolated], model.r_max + skin, model.species_of)
    if sto and index in (3, 4):
        degree = len(graph.sender) / len(graph.positions)
        assert 96 < degree <= 100 if index == 3 else degree > 100
    dg = model.device_graph(graph)
    for step in range(3):
        x = graph.positions.copy()
        x[0, 0] += step * 0.0001
        dg.positions = x
        out = model.compute_graph(dg, forces=True, virial=True)
        np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
        for key, value in out.items():
            assert np.isfinite(value).all()
            outputs[f"{index}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


@pytest.mark.parametrize("material,large,small", [("si", 10649, 513), ("sto", 8641, 321)])
def test_sm86_large_replay(tmp_path, material, large, small):
    import torch

    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires SM86")
    for name, override in [("auto", {}), ("linear", {"TM_FWD_CPT": "1", "TM_RECV_STAGE": "32"})]:
        env = python_env(
            {"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **override},
            remove=[k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT",
                                                          "TM_SPLINE_PLANES", "TM_MX_H16"))],
        )
        result = run_python(_RUN, tmp_path / f"{name}.npz", material, cwd=ROOT, env=env)
        for schedule in ("SM86 slab grid", "SM86 split receiver"):
            assert (f"{schedule}, N={large}" in result.stderr) == (name == "auto"), result.stderr
            assert f"{schedule}, N={small}" not in result.stderr
        reuse = "SM86 spline row reuse"
        assert (f"{reuse}, N={large}" in result.stderr) == (name == "auto"), result.stderr
        slabs = "SM86 receiver slabs"
        assert (f"{slabs}, N={large}" in result.stderr) == (material == "sto" and name == "auto")
        ordered = "SM86 ordered receiver"
        assert (f"{ordered}, N={large}" in result.stderr) == (material == "sto" and name == "auto")
        if material == "sto":
            for schedule in ("SM86 slab grid", "SM86 split receiver", reuse, slabs, ordered):
                assert (f"{schedule}, N={large - 2}" in result.stderr) == (name == "auto")
                assert f"{schedule}, N={large - 3}" not in result.stderr
        for n in (small, large - 1):
            assert f"{ordered}, N={n}" not in result.stderr
            assert f"{slabs}, N={n}" not in result.stderr
            assert f"{reuse}, N={n}" not in result.stderr

    if material == "sto":
        # Without the permutation, the same four blocks must use list order.
        env = python_env(
            {"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_CONV_ORDER": "0"},
            remove=[k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT",
                                                          "TM_SPLINE_PLANES", "TM_MX_H16"))],
        )
        fallback = run_python(_RUN, tmp_path / "fallback.npz", material, cwd=ROOT, env=env)
        assert f"{slabs}, N={large - 2}" in fallback.stderr
        assert ordered not in fallback.stderr

    with np.load(tmp_path / "linear.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            if key.endswith("/energy") or key.endswith("/node_energy"):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                # Atomic gradient updates may arrive in a different order.
                scale = max(1.0, np.abs(ref[key]).max())
                assert np.abs(got[key] - ref[key]).max() <= 2e-5 * scale, key
