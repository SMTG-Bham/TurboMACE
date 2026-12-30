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


_BATCHES = """
import sys
import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(6, 14), r_max=6.0, radial_MLP=(64, 64, 64)))
model = load(program, device="cuda", precision=sys.argv[2])
outputs = {}
for count, repeat in ((4, (2, 1, 1)), (2, (2, 2, 2)), (3, (3, 3, 2)), (2, (4, 4, 4))):
    batch = []
    for s in range(count):  # the structures differ in cell, positions and elements
        atoms = bulk("Si", "diamond", a=5.35 + 0.05 * s, cubic=True) * repeat
        atoms.numbers[s::3 + s] = 6
        atoms.rattle(0.05, seed=s)
        batch.append(atoms)
    for name, structures in [("batch", batch)] + [(str(s), [atoms]) for s, atoms in enumerate(batch)]:
        graph, _, _ = build_graph(structures, model.r_max + 0.3, model.species_of)
        dg = model.device_graph(graph)
        for call in range(3):  # (the third call can replay a CUDA graph)
            out = model.compute_graph(dg, forces=True, virial=True)
        for key in ("energy", "forces", "dE_dstrain"):
            outputs[f"{count}x{len(batch[0])}/{name}/{key}"] = out[key]
np.savez(sys.argv[1], **outputs)
"""


@pytest.mark.parametrize("precision,bspline", [
    pytest.param("fp32", False, id="fp32"),
    pytest.param("mixed", False, id="mixed"),
    pytest.param("fp64", False, id="fp64"),
    pytest.param("fp64", True, id="fp64-bspline"),
])
def test_batches_take_the_schedules_of_single_systems(tmp_path, precision, bspline):
    """A batch gives the results of its structures alone, with and without the schedules tuned on single ones."""
    tolerance = 1e-11 if precision == "fp64" else 3e-5
    runs = {}
    # B-spline rows can use the fp64 receiver path without paired cubic
    # planes. Exercise the skin list with both choices of batch schedule.
    options = {"TM_BSPLINE": "1", "TM_SKIN_ROWS": "1", "TM_DEBUG": "1"} if bspline else {}
    for setting in ("0", "1"):
        env = python_env({"TM_BATCH_SCHEDULES": setting, **options},
                         remove=("TM_JIT", "TM_GRAPH", "TM_DETERMINISTIC", "TM_BSPLINE", "TM_CUDA_QUINTIC",
                                 "TM_TABLE_DEVICE", "TM_SPLINE_PLANES", "TM_CONV_ATOMIC", "TM_SKIN_ROWS"))
        child = run_python(_BATCHES, tmp_path / f"{setting}.npz", precision, cwd=ROOT, env=env)
        if bspline:
            assert "CUDA radial: bspline," in child.stderr, child.stderr[-2000:]
        with np.load(tmp_path / f"{setting}.npz") as f:
            runs[setting] = {key: f[key] for key in f.files}
    for setting, run in runs.items():
        for key in [key for key in run if "/batch/" in key]:
            alone = [run[key.replace("batch", str(s))] for s in range(int(key.split("x")[0]))]
            for want in (np.concatenate(alone), runs["0"][key]):
                scale = max(1.0, np.abs(want).max())
                assert np.abs(run[key] - want).max() <= tolerance * scale, (setting, key)
