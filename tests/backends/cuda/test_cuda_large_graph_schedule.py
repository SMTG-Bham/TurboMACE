"""Exercise automatic channel widths and grouped edges on successive CUDA graphs."""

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
channels = int(sys.argv[3])
program = export_model(make_model(seed=9, hidden=f"{channels}x0e+{channels}x1o", zs=(6, 14),
                                  r_max=6.0, radial_MLP=(64, 64, 64)))

isolated = Atoms("Si", cell=[24, 24, 24])
outputs = {}
model = load(program, device="cuda", precision=sys.argv[2])
# Reuse one engine across the dispatch threshold. The last block is partial.
for index, repeat in enumerate((4, 8, 4)):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.numbers[::3] = 6
    atoms.rattle(0.08, seed=9)
    graph, _, _ = build_graph([atoms, isolated], model.r_max + 0.2, model.species_of)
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


@pytest.mark.parametrize("precision,channels,options", [
    ("fp32", 128, {}),
    ("fp64", 128, {}),
    ("fp64", 64, {}),
    pytest.param("fp64", 128, {"TM_SPLINE_PLANES": "0"}, id="interleaved-fp64"),
    pytest.param("fp32", 128, {"TM_CONV_ORDER": "0"}, id="unordered"),
    pytest.param("fp32", 128, {"TM_CONV_LOC": "0"}, id="no-locations"),
])
def test_large_graph_dispatch_and_replay(tmp_path, precision, channels, options):
    """Compare automatic and fallback widths with one channel per lane and ungrouped edges."""
    cases = {
        "ref": {"TM_FWD_CPT": "1", "TM_CONV_BASIS_SEG": "0"},
        "auto": {},
    }
    # Compare each ordered-record fallback to its own one-channel reference.
    # Changing the order of an edge sum can legitimately change its last bits.
    # The fp64 atomic receiver also supports the interleaved spline fallback.
    if not options or precision == "fp64":
        cases["atomic"] = {"TM_DETERMINISTIC": "0", "TM_CONV_ATOMIC": "1"}
    for name, overrides in cases.items():
        env = python_env(
            {"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", **options, **overrides},
            remove=("TM_FWD_CPT", "TM_CONV_BASIS_SEG", "TM_FWD_J", "TM_FWD_JW", "TM_FWD_STAGE",
                    "TM_CONV_FWD_BOUNDS", "TM_CONV_ATOMIC", "TM_JIT", "TM_CONV_ORDER", "TM_CONV_LOC",
                    "TM_SPLINE_PLANES"),
        )
        run_python(_RUN, tmp_path / f"{name}.npz", precision, channels, cwd=ROOT, env=env)

    with np.load(tmp_path / "ref.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    if "atomic" not in cases:
        return
    with np.load(tmp_path / "ref.npz") as ref, np.load(tmp_path / "atomic.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            scale = max(1.0, np.abs(ref[key]).max())
            tolerance = 2e-5 if precision == "fp32" else 1e-11
            assert np.abs(got[key] - ref[key]).max() <= tolerance * scale, key
