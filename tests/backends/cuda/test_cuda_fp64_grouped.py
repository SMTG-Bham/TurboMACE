"""Grouped fp64 messages on complete and partial 64-row species segments."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_RUN = """
import sys

import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
options = {}
if sys.argv[2] == "density":
    options.update(block="RealAgnosticDensityResidualInteractionBlock",
                   first_block="RealAgnosticDensityInteractionBlock", distance_transform="Agnesi")
model = make_model(seed=12, hidden="128x0e+128x1o", zs=(6, 8, 14), r_max=6.0, radial_MLP=(64, 64, 64), **options)
tm = load(export_model(model), device="cuda", precision="fp64")
outputs = {}
cases = ((192, 1), (191, 1), (192, 3), (191, 3), (193, 3))
if options:
    # Full and partial rows near the SM100 density reciprocal threshold.
    cases = ((4095, 1), (4096, 1), (4096, 3), (4097, 3))
for i, (n, species) in enumerate(cases):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * ((8, 8, 9) if options else (2, 3, 5))
    del a[n:]
    if species == 3:
        a.numbers[:64] = 6
        a.numbers[64:128] = 8
    a.rattle(0.03, seed=8)
    graph, _, _ = build_graph([a], tm.r_max + 0.1, tm.species_of)
    dg = tm.device_graph(graph, repeated=False)
    for step in range(3):
        dg.positions = graph.positions.copy()
        dg.positions[-1, 0] += 0.002 * step
        for key, value in tm.compute_graph(dg, forces=True, virial=True).items():
            assert np.isfinite(value).all()
            outputs[f"{i}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


@pytest.mark.parametrize("kind", ["plain", "density"])
def test_fp64_grouped_linear_tails(tmp_path, kind):
    """Compare the 64-column specialisation with generic tiles and cuBLAS after graph changes."""
    if kind == "density":
        import torch

        if torch.cuda.get_device_capability() != (10, 0):
            pytest.skip("SM100 full-tile density scaling")
    for name, options in (("auto", {}), ("generic", {"TM_LIN_BIG_BN": "128"}), ("blas", {"TM_LIN_BIG": "0"})):
        env = python_env(
            {"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", "TM_LIN_SMALL": "0", "TM_LIN_BIG": "1", **options},
            remove=("TM_LIN_BIG_BN", "TM_LIN_WT", "TM_CONV_BASIS"),
        )
        run_python(_RUN, tmp_path / f"{name}.npz", kind, cwd=ROOT, env=env)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "generic.npz") as tiles, np.load(
        tmp_path / "blas.npz"
    ) as blas:
        assert got.files == tiles.files == blas.files
        for key in got.files:
            np.testing.assert_array_equal(got[key], tiles[key], err_msg=key)
            np.testing.assert_allclose(got[key], blas[key], rtol=1e-11, atol=1e-11, err_msg=key)
