"""CUDA joint angular receiver selection, replay and fallback checks."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from ase import Atoms
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision=sys.argv[4] if len(sys.argv) > 4 else "fp32")
sto = sys.argv[3] == "sto"
unit = (Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
              cell=[3.905]*3, pbc=True) if sto else bulk("Si", "diamond", a=5.43, cubic=True))
out = {}
cases = [(2, 1.), (5, 1.), (5, 1.8), (5, 1.), (7, 1.), (8, 1.), (8, 1.8), (2, 1.)]
if sys.argv[3] == "compact":
    # Cross the size threshold in both directions. The expanded cell also
    # switches from block sums to warp atomics in SM80 fp32.
    cases = [(2, 1.), (7, 1.), (7, 1.8), (4, 1.), ((8, 8, 4), 1.), (2, 1.)]
if sys.argv[3] == "radial":
    unit = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    cases = [(1, 1.), (7, 1.), (1, 1.)]
if sys.argv[3] == "dense":
    unit = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    cases = [(2, 1.), (2, 1.8), (2, 1.)]
if sys.argv[3] == "binary":
    cases = [(1, 1.), (3, 1.), (3, 1.8), (5, 1.), (5, 1.8), (3, 1.), (1, 1.)]
for i, (repeat, scale) in enumerate(cases):
    a = unit * repeat
    if sys.argv[3] != "dense":
        del a[-1]
    if sys.argv[3] == "binary":
        # Two species keep the separate ordered receiver out of this comparison.
        a.numbers[::2] = 8
    a.set_cell(a.cell * scale, scale_atoms=True)
    a.rattle(.03, seed=7)
    graph, *_ = build_graph([a], model.r_max + .1, model.species_of)
    if isinstance(repeat, tuple) or repeat >= 3:
        assert (len(graph.sender) >= 32 * len(a)) == (scale == 1.)
    print("JOINT CASE", i, file=sys.stderr, flush=True)
    dg = model.device_graph(graph, repeated=False)
    for j, dx in enumerate((0., .01, 0.)):
        pos = graph.positions.copy()
        pos[0, 0] += dx
        dg.positions = pos
        virial = sys.argv[3] != "compact" or scale == 1.
        result = model.compute_graph(dg, forces=True, virial=virial)
        for key, value in result.items():
            scale_out = a.get_volume() if key == "dE_dstrain" else len(a) if key == "energy" else 1
            assert np.isfinite(value).all()
            out[f"{i}/{j}/{key}"] = np.array(value) / scale_out
    assert not np.array_equal(out[f"{i}/0/forces"], out[f"{i}/1/forces"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("material,checkpoint", [
    ("dense", "TM_REPEATED_MPA0"), ("dense", "TM_OMAT_TMACE"),
    ("binary", "TM_REPEATED_MPA0"), ("si", "TM_REPEATED_MPA0"), ("sto", "TM_OMAT_TMACE"),
])
def test_small_joint_receiver(tmp_path, material, checkpoint):
    """Check changing density and size, an explicit override and deterministic replay."""
    import torch

    sm80 = torch.cuda.get_device_capability() == (8, 0)
    if material not in ("binary", "dense") and not sm80:
        pytest.skip("SM80 two-block schedule")
    if not os.getenv(checkpoint):
        pytest.skip(f"requires {checkpoint} pointing to the medium model")
    expected = [False, True, False, True, material == "sto", False, False, False]
    if material == "dense":
        expected = [True, False, True]
    if material == "binary":
        # 215 atoms fit the 3060 and 999 fit the B200. Exercise both
        # bounds on the same device, with a sparse control at each size.
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        upper = 2047 if sm80 else 12 * sms
        medium = 2 * sms <= 215 <= upper
        large = 2 * sms <= 999 <= upper
        expected = [False, medium, False, large, False, medium, False]
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT"))]
    for name, opts in (("auto", {}), ("reference", {"TM_CONV_ATOMIC": "1"}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ[checkpoint], material, cwd=ROOT, env=env)
        assert ("SM80 float4 joint receiver" in child.stderr) == (sm80 and name == "auto"), child.stderr
        cases = child.stderr.split("JOINT CASE ")[1:]
        selected = ["small joint receiver" in c for c in cases]
        assert selected == (expected if name == "auto" else [False] * len(expected)), child.stderr
        # The SM80 block reduction also covers rows above the small-graph cutoff.
        sums = [i for i, c in enumerate(cases) if "SM80 joint block sums" in c]
        block_cases = [4, 5] if name == "auto" and material in ("si", "sto") else []
        assert sums == block_cases, child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for k in got.files:
            np.testing.assert_allclose(got[k], ref[k], atol=1e-5 if k.endswith("/forces") else 1e-6, rtol=0, err_msg=k)
    with np.load(tmp_path / "det.npz") as det:
        for k in det.files:
            if "/0/" in k:
                np.testing.assert_array_equal(det[k], det[k.replace("/0/", "/2/")], err_msg=k)


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_joint_radial_derivative(tmp_path, checkpoint):
    """Compare both sums on a joint graph and a small fallback before and after it."""
    if not os.getenv(checkpoint):
        pytest.skip(f"requires {checkpoint} pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT"))]
    for name, opts in (("auto", {}), ("original", {"TM_RECV_RADIAL": "0"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ[checkpoint], "radial", cwd=ROOT, env=env)
        selected = ["factored joint radial derivative" in log for log in child.stderr.split("JOINT CASE ")[1:]]
        assert selected == [False, name == "auto", False], child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "original.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            tol = 1e-5 if key.endswith("/forces") else 1e-7 if key.endswith("/dE_dstrain") else 1e-6
            np.testing.assert_allclose(got[key], ref[key], rtol=0, atol=tol, err_msg=key)


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_compact_joint_gradient(tmp_path, precision):
    """Exercise both gradient strides on one model, including forces without a virial."""
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("compact joint receiver requires SM80 or SM100")
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires TM_REPEATED_MPA0 pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_MX_", "TM_JIT"))]
    sm100 = torch.cuda.get_device_capability() == (10, 0)
    short = sm100 and 3 * torch.cuda.get_device_properties(0).multi_processor_count <= 511
    for name, opts in (("compact", {} if sm100 else {"TM_RECV_COMPACT_GY": "1"}),
                       ("full", {"TM_RECV_COMPACT_GY": "0"}), ("rows", {"TM_CONV_BWD_FUSE": "0"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"], "compact", precision,
                           cwd=ROOT, env=env)
        cases = child.stderr.split("JOINT CASE ")[1:]
        selected = ["compact joint gradient" in log for log in cases]
        expected = [False, True, True, short, sm100, False] if name == "compact" else [False] * 6
        assert selected == expected, child.stderr
        if precision == "mixed":
            radial = ["factored joint radial derivative" in log for log in cases]
            assert radial == (expected if sm100 else [False] * 6), child.stderr
        if name == "compact":
            block = precision == "fp32" and torch.cuda.get_device_capability() == (8, 0)
            assert ("compact joint gradient (block)" in cases[1]) == block, child.stderr
            assert "compact joint gradient (warp)" in cases[2], child.stderr
    with np.load(tmp_path / "compact.npz") as got:
        for name in ("full", "rows"):
            with np.load(tmp_path / f"{name}.npz") as ref:
                assert got.files == ref.files and got.files
                for key in got.files:
                    tol = 1e-5 if key.endswith("/forces") else 1e-7 if key.endswith("/dE_dstrain") else 1e-6
                    np.testing.assert_allclose(got[key], ref[key], rtol=0, atol=tol, err_msg=f"{name}: {key}")
