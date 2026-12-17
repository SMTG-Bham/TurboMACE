"""SM100 paired convolution receiver on irregular shells (#807)."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_CHILD = """
import os, sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

source = os.environ["TM_REPEATED_MPA0"]
if sys.argv[3] in ("changed", "changed6"):
    # Identical dimensions and path count, with a different angular map.
    from turbomace.program import Program
    source = Program.load(source)
    layer = next(op for op in source.ops if op.output == "conv1")
    name = layer.params["cg_val6" if sys.argv[3] == "changed6" else "cg_val1"]
    source.tensors[name] = source.tensors[name] * 0.9375
model = load(source, device="cuda", precision=sys.argv[2])
small = sys.argv[3] == "small"
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * ((4, 4, 5) if small else 9)
del atoms[71]
# Include multiple element pairs at similar distances on the mixed path.
if sys.argv[3] == "cached":
    # Populate the tables with a different species before returning to pure Si.
    alloy = atoms.copy()
    alloy.numbers[::5] = 6
    model.compute(alloy)
elif sys.argv[3] == "ternary":
    atoms.numbers[::5] = 6
    atoms.numbers[1::8] = 8
elif small or sys.argv[2] == "mixed" or sys.argv[3] == "alloy":
    atoms.numbers[::5] = 6
atoms.rattle(.03, seed=42)
graph, *_ = build_graph([atoms], model.r_max + 1.2, model.species_of)
# The large case needs two staging windows. The 639-row case also exercises
# the four-way atomic receiver split on B200 with inactive skin edges.
assert np.bincount(graph.receiver).max() > 74
if small:
    assert len(graph.receiver) <= 96 * len(atoms)
dg = model.device_graph(graph, repeated=False)
out = {}
for step in range(3):
    xyz = graph.positions.copy()
    xyz[0] += .01 * step
    dg.positions = xyz
    result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
    for name, value in result.items():
        out[f"{step}/{name}"] = value.copy()
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("size", ["small", "large"])
def test_paired_receiver_replay(tmp_path, precision, size):
    """Check the paired and ordinary warp-atomic kernels on the same changing graph."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    scalar = {"TM_RECV_STAGE": "0"}
    if size == "small":
        # The grouped lists bypass the specialised ungrouped first-layer reduction.
        scalar["TM_CONV_BASIS_SEG"] = "1"
    for tag, extra in (("auto", {}), ("scalar", scalar)):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **extra},
                         remove=("TM_RECV_STAGE", "TM_RECV_K", "TM_RECV_RB", "TM_RECV_CPT",
                                 "TM_RECV_Y00", "TM_RECV_WARP_ATOMIC", "TM_CONV_BWD_FUSE", "TM_MX_H16", "TM_CONV_BASIS_SEG"))
        child = run_python(_CHILD, tmp_path / f"{tag}.npz", precision, size, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr[-2000:]
        if precision == "fp64":
            # The grouped fp64 path has no paired fp32 marker.
            if tag == "auto":
                assert "recv_ga_jit" in child.stderr, child.stderr[-2000:]
            continue
        paired = "generating paired fp32 receiver FMAs" in child.stderr
        if tag == "auto" and not paired:
            pytest.skip("requires a CUDA 13 build with the paired receiver available")
        assert paired == (tag == "auto")
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "scalar.npz") as scalar:
        assert auto.files == scalar.files
        for key in scalar.files:
            assert np.isfinite(auto[key]).all()
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(auto[key], scalar[key], err_msg=key)
            else:
                scale = max(1., np.abs(scalar[key]).max())
                tol = 1e-10 if precision == "fp64" else 2e-5
                assert np.abs(auto[key] - scalar[key]).max() <= tol * scale, key


@pytest.mark.parametrize("size", ["large", "alloy", "ternary"])
def test_fp64_basis_derivative_replay(tmp_path, size):
    """Compare the SM100 MMA derivative with the single-warp scalar reduction."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the MPA-0 export")
    # A vacancy and inactive skin edges exercise partial eight-edge MMA tiles.
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_RECV_")))
    for tag, extra in (("auto", {}), ("scalar", {"TM_CONV_BASIS_J": "1"})):
        env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **extra}, remove=remove)
        run_python(_CHILD, tmp_path / f"{tag}.npz", "fp64", size, cwd=ROOT, env=env,
                   options=("-S",) if sys.flags.no_site else ())
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "scalar.npz") as scalar:
        assert auto.files == scalar.files and auto.files
        for key in auto.files:
            assert np.isfinite(auto[key]).all()
            np.testing.assert_allclose(auto[key], scalar[key], atol=1e-10, rtol=1e-11, err_msg=key)


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
@pytest.mark.parametrize("size", ["ternary", "cached"])
def test_striped_basis_replay(tmp_path, precision, size):
    """Check partial grouped harmonic copies against the ungrouped edge scan."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the MPA-0 export")
    # A vacancy, unequal populations and inactive skin edges exercise partial warps.
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_RECV_")))
    for tag, grouped in (("grouped", "1"), ("scan", "0")):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0",
                          "TM_CONV_BASIS_SEG": grouped}, remove=remove)
        child = run_python(_CHILD, tmp_path / f"{tag}.npz", precision, size, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        if size == "cached":
            assert ("conv basis: SM100 single element" in child.stderr) == (tag == "scan"), child.stderr[-2000:]
    with np.load(tmp_path / "grouped.npz") as got, np.load(tmp_path / "scan.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            assert np.isfinite(got[key]).all()
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                np.testing.assert_allclose(got[key], ref[key], atol=2e-5, rtol=2e-5, err_msg=key)


@pytest.mark.parametrize("precision,size", [
    ("fp64", "large"), ("fp64", "changed"),
    ("fp32", "large"), ("fp32", "changed"), ("fp32", "changed6"),
    ("mixed", "large"), ("mixed", "changed"), ("mixed", "changed6"),
])
def test_cartesian_receiver(tmp_path, precision, size):
    """Check register contraction against per-edge CGs with original and modified maps."""
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_RECV_")))
    for tag, mode in (("register", "1"), ("per_edge", "2")):
        # Register mode can use Cartesian identities only for the original CG map.
        # Per-edge mode always evaluates the actual coupling coefficients.
        env = python_env({"TM_GRAPH": "1", "TM_JIT": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0",
                          "TM_CONV_ATOMIC": "1", "TM_RECV_WARP_ATOMIC": "1", "TM_RECV_K": mode},
                         remove=remove)
        child = run_python(_CHILD, tmp_path / f"{tag}.npz", precision, size, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        assert "recv_ga_jit" in child.stderr, child.stderr[-2000:]
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr[-2000:]
    with np.load(tmp_path / "register.npz") as got, np.load(tmp_path / "per_edge.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            assert np.isfinite(got[key]).all()
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            elif precision == "fp64":
                np.testing.assert_allclose(got[key], ref[key], atol=1e-10, rtol=1e-11, err_msg=key)
            else:
                scale = max(1., np.abs(ref[key]).max())
                assert np.abs(got[key] - ref[key]).max() <= 2e-5 * scale, key
