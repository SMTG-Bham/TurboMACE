"""Forward slab ordering on Ampere, including a partial final receiver tile."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
out = {}
for n in (1023, 1024, 1080, 2047, 2048, 2049, 4091, 1023):
    print("SLAB CASE", n, file=sys.stderr, flush=True)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (8, 8, (n + 511) // 512)
    if len(a) > n:
        del a[np.random.default_rng(91).choice(len(a), len(a) - n, replace=False)]
    a.rattle(.05, seed=7)
    graph, *_ = build_graph([a], m.r_max + .12, m.species_of)
    view = m.device_graph(graph, repeated=False)
    for step in (0, 1, 0):
        xyz = graph.positions.copy()
        xyz[1, 0] += step * .03
        view.positions = xyz
        result = m.compute_graph(view, forces=True, virial=True, node_energy=True)
        for k, v in result.items():
            out[f"{len(out)}/{k}"] = np.copy(v)
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_sm80_forward_slab_tiles(tmp_path, precision):
    """Changing the warp assignment preserves per-channel arithmetic and the ordered receiver lists. The scaled fp32
    kernel multiplies the radial weight and the sender feature first, so its energies agree to rounding only."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    controls = ("TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_FWD_CPT", "TM_FWD_STAGE", "TM_FWD_SB", "TM_FWD_PF",
                "TM_FWD_J", "TM_FWD_JW", "TM_CONV_FWD_BOUNDS", "TM_CONV_LOC", "TM_CONV_ORDER", "TM_SPLINE_PLANES", "TM_MX_H16")
    for name, opts in (("auto", {}), ("original", {"TM_FWD_CPT": "1"}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env)
        cases = child.stderr.split("SLAB CASE ")[1:]
        taken = ["SM80 slab grid" in case for case in cases]
        first = 1024 if precision == "fp32" else 2048
        sizes = (1023, 1024, 1080, 2047, 2048, 2049, 4091, 1023)
        assert taken == [name == "auto" and n >= first for n in sizes]
        marked = ["SM80 scaled forward" in case for case in cases]
        if name == "auto":
            scaled = marked
        assert precision == "fp32" and name == "auto" or not any(marked)
    with (np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "original.npz") as old,
          np.load(tmp_path / "det.npz") as det):
        assert auto.files == old.files == det.files and auto.files
        per_case = len(auto.files) // len(sizes)
        for i, key in enumerate(auto.files):
            rounded = scaled[i // per_case]
            if precision == "fp32" and key.endswith(("/energy", "/node_energy")):  # both without the scaled kernel
                np.testing.assert_array_equal(det[key], old[key], err_msg=key)
            if key.endswith("/energy") and rounded:  # 5e-8 eV per atom, at most 1.3e-8 seen
                np.testing.assert_allclose(auto[key], old[key], rtol=1e-8, err_msg=key)
            elif key.endswith("/node_energy") and rounded:
                np.testing.assert_allclose(auto[key], old[key], rtol=0, atol=2e-6, err_msg=key)
            elif key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(auto[key], old[key], err_msg=key)
            else:  # floating-point receiver atomics can change the final bits
                tol = 1e-11 if precision == "fp64" else 3e-6
                np.testing.assert_allclose(auto[key], old[key], rtol=tol, atol=tol, err_msg=key)


_LARGE = r"""
import sys
import numpy as np
from ase import Atoms
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision="fp64")
sto = sys.argv[3] == "sto"
unit = (Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
              cell=[3.905]*3, pbc=True) if sto else bulk("Si", "diamond", a=5.43, cubic=True))
out = {}
# One model sees both sides of the lower size and mean degree boundaries.
# Drop one atom to exercise incomplete 128- and 2048-row tiles.
for i, (repeat, scale) in enumerate([(4, 1.), (12, 1.), (12, 1.4), (12, 1.), (4, 1.)]):
    atoms = unit * repeat
    del atoms[-1]
    atoms.set_cell(atoms.cell * scale, scale_atoms=True)
    atoms.rattle(.03, seed=7)
    g, *_ = build_graph([atoms], model.r_max + .1, model.species_of)
    degree = len(g.sender) / len(atoms)
    lo, hi = (64, 100) if sto else (32, 64)
    assert degree < lo if scale > 1 else lo <= degree <= hi, degree
    print("FP64 CASE", i, file=sys.stderr, flush=True)
    dg = model.device_graph(g, repeated=False)
    for j, dx in enumerate((0., .01, 0.)):
        pos = g.positions.copy()
        pos[0, 0] += dx
        dg.positions = pos
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for key, value in result.items():
            assert np.isfinite(value).all()
            out[f"{i}/{j}/{key}"] = np.copy(value)
    assert not np.array_equal(out[f"{i}/0/forces"], out[f"{i}/1/forces"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("material,checkpoint", [("si", "TM_REPEATED_MPA0"), ("sto", "TM_OMAT_TMACE")])
def test_sm80_large_fp64_forward(tmp_path, material, checkpoint):
    """Check the forward tile, replay, partial tiles and a return to the original dispatch."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv(checkpoint):
        pytest.skip(f"requires SM80 and {checkpoint} pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT",
                                                       "TM_SPLINE_PLANES", "TM_MX_H16"))]
    # Set the default prefetch value explicitly to disable slab scheduling
    # while keeping the automatic split for small graphs (unlike TM_FWD_CPT).
    for name, options in (("auto", {}), ("reference", {"TM_FWD_PF": "0"}),
                          ("det", {"TM_DETERMINISTIC": "1"}), ("no_order", {"TM_CONV_ORDER": "0"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **options}, remove=controls)
        child = run_python(_LARGE, tmp_path / f"{name}.npz", os.environ[checkpoint], material, cwd=ROOT, env=env)
        cases = child.stderr.split("FP64 CASE ")[1:]
        wide = ["SM80 slab grid" in c and ", rows=2048" in c for c in cases]
        assert wide == ([False, True, False, True, False] if name == "auto" else [False] * 5), child.stderr
        if name == "auto":
            assert "SM80 slab grid" in cases[2] and ", rows=128" in cases[2]
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for k in got.files:
            if k.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
            else:
                np.testing.assert_allclose(got[k], ref[k], atol=1e-11, rtol=1e-11, err_msg=k)
    with np.load(tmp_path / "det.npz") as det:
        for k in det.files:
            if "/0/" in k:
                np.testing.assert_array_equal(det[k], det[k.replace("/0/", "/2/")], err_msg=k)
