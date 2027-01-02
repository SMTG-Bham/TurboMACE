"""Check SM80 FP32 rows with changing angular masks and output tiles."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision="fp32")
unit = bulk("Si", "diamond", a=5.43, cubic=True)
data = {}
for i, n in enumerate((4095, 4096, 4097, 16385, 4095)):
    a = unit * ((8, 8, 8) if n <= 4096 else (8, 8, (n + 511) // 512))
    del a[n:]
    a.rattle(.04, seed=17 + i)
    g, *_ = build_graph([a], model.r_max + .64, model.species_of)
    # Zero-degree, all-inactive, exactly sortable and unsorted rows.
    keep = g.receiver > 1
    g.sender, g.receiver, g.shifts = g.sender[keep], g.receiver[keep], g.shifts[keep]
    for r, degree in ((1, 33), (2, 256), (3, 257)):
        pad = degree - np.count_nonzero(g.receiver == r)
        assert 0 < pad < n
        g.sender = np.r_[g.sender, np.arange(pad, dtype=np.int32)]
        g.receiver = np.r_[g.receiver, np.full(pad, r, dtype=np.int32)]
        g.shifts = np.vstack((g.shifts, np.tile(3 * a.cell[0], (pad, 1))))
    order = np.random.default_rng(i + 83).permutation(len(g.sender))
    g.sender, g.receiver, g.shifts = g.sender[order], g.receiver[order], g.shifts[order]
    assert 32 * n <= len(g.sender) <= 128 * n
    print("MD CASE", n, file=sys.stderr, flush=True)
    graph = model.device_graph(g, repeated=False)
    for j, delta in enumerate((0., .007, -.009)):
        xyz = a.positions.copy()
        xyz[5, 0] += delta
        graph.positions = xyz
        result = model.compute_graph(graph, forces=True, virial=True)
        for key, scale in (("energy", n), ("forces", 1), ("dE_dstrain", a.get_volume())):
            value = np.asarray(result[key]) / scale
            assert np.isfinite(value).all()
            data[f"{i}/{j}/{key}"] = value
    assert not np.array_equal(data[f"{i}/0/forces"], data[f"{i}/2/forces"])
np.savez(sys.argv[1], **data)
"""


def test_sm80_md_rows(tmp_path):
    import torch

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires a 108-SM A100 and TM_REPEATED_MPA0")
    controls = [k for k in os.environ if k.startswith(
        ("TM_SM80_", "TM_LIN_", "TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_JIT", "TM_PROFILE", "TM_SPLINE_"))]
    for name, opts in (("ref", {"TM_SM80_MD_FWD": "0"}), ("auto", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        proc = run_python(
            _RUN, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"],
            cwd=ROOT, env=env, options=("-S",) if sys.flags.no_site else (),
        )
        assert "using the generic CUDA kernels" not in proc.stderr, proc.stderr
        cases = proc.stderr.split("MD CASE ")[1:]
        assert len(cases) == 5, proc.stderr
        for log in cases:
            n = int(log.split()[0])
            assert ("SM80 MD forward, N=" in log) == (name == "auto" and n >= 4096), log[-1800:]
        if name == "ref":
            continue
        with np.load(tmp_path / f"{name}.npz") as got, np.load(tmp_path / "ref.npz") as ref:
            assert got.files == ref.files and got.files
            for key in ref.files:
                if key.endswith("/energy"):
                    np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
                else:
                    tol = 1e-5 if key.endswith("/forces") else 1e-7
                    np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., err_msg=key)


_DENSITY = r"""
import sys
import numpy as np
from ase.build import bulk
from turbomace import load

model = load(sys.argv[2], device="cuda", precision="fp32", radial="spline")
data = {}
for i, n in enumerate((4095, 4096, 4097, 4095)):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (8, 8, 9)
    del a[n:]
    a.rattle(.035, seed=80 + i)
    print("DENSITY CASE", n, file=sys.stderr, flush=True)
    for j in range(7):
        a.positions[5, 0] += .001
        y = model.compute(a, forces=True, stress=True)
        for key in ("energy", "forces", "stress"):
            value = np.asarray(y[key]) / (n if key == "energy" else 1)
            assert np.isfinite(value).all()
            data[f"{i}/{j}/{key}"] = value
    assert not np.array_equal(data[f"{i}/0/forces"], data[f"{i}/6/forces"])
np.savez(sys.argv[1], **data)
"""


def test_sm80_density_linear(tmp_path):
    """Large graphs of one species: TF32 products by default, or on a whole A100 the split fp16 products."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    a100 = torch.cuda.get_device_properties(0).multi_processor_count == 108
    controls = [k for k in os.environ if k.startswith(
        ("TM_SM80_", "TM_LIN_", "TM_CONV_", "TM_MX_", "TM_PROFILE", "TM_GRAPH", "TM_JIT"))]
    for name, opts in (("ref", {"TM_LIN_TC": "0"}), ("auto", {}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        proc = run_python(
            _DENSITY, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"],
            cwd=ROOT, env=env, options=("-S",) if sys.flags.no_site else (),
        )
        logs = proc.stderr.split("DENSITY CASE ")[1:]
        assert len(logs) == 4, proc.stderr
        for log in logs:
            n = int(log.split()[0])
            for reverse in (0, 1):
                marker = f"SM80 compensated density, N={n}, backward={reverse}"
                assert (marker in log) == (name == "auto" and n >= 4096 and not a100), log[-1800:]
        if name != "auto":
            continue
        with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "ref.npz") as ref:
            assert got.files == ref.files and got.files
            for key in ref.files:
                tol = {"energy": 1e-6, "forces": 1e-5, "stress": 1e-7}[key.split("/")[-1]]
                np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., err_msg=key)


_UPDATE = r"""
import sys
import numpy as np
import torch
from ase.build import bulk
from turbomace import load

m = load(sys.argv[2], device="cuda", precision="fp32", radial="spline")
a = bulk("Si", "diamond", a=5.43, cubic=True) * (8, 8, 8)
a.rattle(.03, seed=41)
out = {}
stream = torch.cuda.Stream()
for step in range(36):
    if step == 9:
        a.positions[19] += a.cell[0]
    if step == 18:
        a.cell[1, 0] += .04
    if step == 27:
        a.positions[33, 2] += .45
    a.positions[80, 0] += .001
    with torch.cuda.stream(stream if step % 2 else torch.cuda.default_stream()):
        ans = m.compute(a, forces=True, stress=True)
    for key in ("energy", "forces", "stress"):
        out[f"{step}/{key}"] = np.asarray(ans[key]).copy() / (len(a) if key == "energy" else 1)
    if step:
        assert not np.array_equal(out[f"{step}/forces"], out[f"{step-1}/forces"])
np.savez(sys.argv[1], **out)
"""


def test_sm80_graph_replacement(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    controls = [k for k in os.environ if k.startswith(
        ("TM_GRAPH", "TM_JIT", "TM_SM80_", "TM_PROFILE", "TM_STATIC_IO", "TM_LIN_", "TM_SIO_"))]
    for name, opts in (("ref", {"TM_GRAPH_OVERLAP": "0"}), ("auto", {}), ("fresh", {"TM_GRAPH_UPDATE": "0"})):
        # The structure has to leave its narrow list. One of 2 A (TM_SKIN_ROWS) would last for all steps.
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **opts}, remove=controls)
        proc = run_python(
            _UPDATE, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"],
            cwd=ROOT, env=env, options=("-S",) if sys.flags.no_site else (),
        )
        assert ("cuda graph: eager replacement" in proc.stderr) == (name == "auto"), proc.stderr[-2000:]
        if name == "ref":
            continue
        with np.load(tmp_path / f"{name}.npz") as got, np.load(tmp_path / "ref.npz") as ref:
            assert got.files == ref.files and len(got.files) == 108
            for key in ref.files:
                tol = {"energy": 1e-6, "forces": 1e-5, "stress": 1e-7}[key.split("/")[-1]]
                np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., equal_nan=False, err_msg=key)
