"""Check receiver changes when the same model alternates between short and padded lists. The limits count stored edges,
so the inactive ones stay in the rows (``TM_SKIN_ROWS=0``)."""

import os
import re
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_PROGRAM = """
import os, sys
import numpy as np
from ase import Atoms
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=sys.argv[2])
unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
             scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]])
a = unit * 5
a.rattle(.03, seed=0)
out = {}
for j, skin in enumerate((.04, 1., 1.8, .04, 1.)):
    g, *_ = build_graph([a], model.r_max + skin, model.species_of)
    degree = len(g.sender)/len(a)
    assert (64 < degree <= 96 if skin == .04 else 96 < degree <= 128 if skin == 1. else degree > 128)
    print("SKIN CASE", j, file=sys.stderr, flush=True)
    dg = model.device_graph(g, repeated=False)
    for step in range(4):
        x = a.positions.copy()
        x[-1, 0] += .003 * step
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True)
        for key, value in result.items():
            scale = len(a) if key == "energy" else a.get_volume() if key == "dE_dstrain" else 1
            out[f"{j}/{step}/{key}"] = np.array(value) / scale
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_padded_receiver(tmp_path, precision):
    import torch

    sm = torch.cuda.get_device_capability()
    if sm not in ((8, 0), (10, 0)) or not os.getenv("TM_OMAT_TMACE"):
        pytest.skip("requires SM80 or SM100 and the OMAT-0 export")
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_LIN_")))
    for name, tuning in (("auto", {}), ("original", {"TM_CONV_ATOMIC": "1", "TM_LIN_SMALL_N": "768"})):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_GRAPH": "1", "TM_SKIN_ROWS": "0", **tuning},
                         remove=remove)
        child = run_python(_PROGRAM, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        cases = child.stderr.split("SKIN CASE ")[1:]
        assert len(cases) == 5
        if name == "original":
            assert all("small joint receiver" not in line for line in cases)
        elif 4 * torch.cuda.get_device_properties(0).multi_processor_count < 625:
            if sm == (10, 0):
                for i in (1, 4):
                    assert "compact joint gradient" in cases[i], cases[i]
                    assert "padded receiver, J=4" in cases[i], cases[i]
                for i in (0, 2, 3):
                    assert "padded receiver, J=4" not in cases[i], cases[i]
                # The very dense graph falls back, then padded replay must work again.
                assert "compact joint gradient" not in cases[2], cases[2]
            elif precision == "mixed":
                assert "small joint receiver" in cases[0], cases[0]
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "original.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            tol = 2.e-5 if key.endswith("forces") else 1.e-6
            np.testing.assert_allclose(got[key], ref[key], rtol=0., atol=tol, err_msg=key)


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_sm100_projected_cubic(tmp_path, precision):
    """Project only the compact adjoint, including after a dense graph used the full gradient."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_OMAT_TMACE"):
        pytest.skip("requires SM100 and the OMAT-0 export")
    controls = ("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_LIN_", "TM_SM100_", "TM_JIT", "TM_PROFILE")
    remove = tuple(k for k in os.environ if k.startswith(controls))
    marker = "conv: SM100 projected cubic adjoint"
    for name, tuning in (("base", {"TM_SM100_CUBIC": "0"}), ("projected", {}),
                         ("override", {"TM_RECV_RADIAL": "1"}), ("layout", {"TM_RECV_COMPACT_GY": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_GRAPH": "1", "TM_SKIN_ROWS": "0", **tuning},
                         remove=remove)
        child = run_python(_PROGRAM, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        cases = child.stderr.split("SKIN CASE ")[1:]
        assert len(cases) == 5 and "using the generic CUDA kernels" not in child.stderr, child.stderr
        compact = ["compact joint gradient" in case for case in cases]
        if name == "layout":
            assert marker not in child.stderr
            continue
        assert compact[0] and not compact[2] and compact[3], child.stderr
        if 4 * torch.cuda.get_device_properties(0).multi_processor_count < 625:
            assert compact[1] and compact[4], child.stderr
        for case, active in zip(cases, compact):
            assert (marker in case) == (name == "projected" and active), (name, case)
    with np.load(tmp_path / "projected.npz") as got, np.load(tmp_path / "base.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            assert np.isfinite(got[key]).all(), key
            if key.endswith("/energy"):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                tol = 1.e-5 if key.endswith("/forces") else 1.e-7
                np.testing.assert_allclose(got[key], ref[key], rtol=0., atol=tol, err_msg=key)


_SCALAR = r"""
import os
import sys

import numpy as np
from ase import Atoms
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
out = {}
for i, arg in enumerate(sys.argv[3:]):
    n, target = map(int, arg.split("/"))
    if n == 180:
        atoms = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
                      scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]]) * (3, 3, 4)
    else:
        atoms = bulk("Si", "diamond", a=6.50 if target <= 32 * n else 5.43, cubic=True) * (2, 3, (n + 47) // 48)
        del atoms[n:]
    atoms.rattle(.03, seed=8)
    g, *_ = build_graph([atoms], model.r_max + .02, model.species_of)
    if target:
        # Inactive images move the stored density across a boundary by one edge.
        assert len(g.sender) < target
        k = np.arange(target - len(g.sender), dtype=np.int32)
        g.sender = np.r_[g.sender, (k % n + 1 + k // n) % n]
        g.receiver = np.r_[g.receiver, k % n]
        g.shifts = np.vstack((g.shifts, np.tile(3 * atoms.cell[0], (len(k), 1))))
        assert len(g.sender) == target
    else:
        assert 32 * n <= len(g.sender) <= 144 * n
    print("SCALAR CASE", i, file=sys.stderr, flush=True)
    dg = model.device_graph(g, repeated=False)
    for step, delta in enumerate((0., .002, -.002)):
        xyz = atoms.positions.copy()
        xyz[-1, 0] += delta
        dg.positions = xyz
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for k, v in result.items():
            assert np.isfinite(v).all()
            out[f"{i}/{step}/{k}"] = np.array(v) / atoms.get_volume() if k == "dE_dstrain" else np.copy(v)
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm100_scalar_receiver(tmp_path, precision):
    import torch

    if (torch.cuda.get_device_capability() != (10, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 148
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires 148-SM SM100 and TM_REPEATED_MPA0")
    cases = [(n, 72 * n) for n in (159, 160, 188, 189, 199, 200, 230, 231)]
    cases += [(189, edge) for edge in (32 * 189 - 1, 32 * 189, 144 * 189, 144 * 189 + 1)]
    cases += [(n, 56 * n) for n in (175, 176, 197, 198, 222, 223, 230, 231, 236, 237, 240,
                                    246, 247, 295, 296, 297)]
    cases += [(240, edge) for edge in (32 * 240 - 1, 32 * 240, 64 * 240, 64 * 240 + 1)]
    cases += [(180, 0), (160, 72 * 160)]
    args = [f"{n}/{edges}" for n, edges in cases]
    remove = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_SM100_", "TM_JIT", "TM_PROFILE")))
    for name, overrides in (("auto", {}), ("original", {"TM_CONV_L0_RJ": "0"})):
        # Exercise the scalar fallback even when the short folded basis
        # could replace it. Its two receiver orders must agree bitwise on energy.
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0",
                          "TM_SHORT_CONV": "0", **overrides}, remove=remove)
        child = run_python(_SCALAR, tmp_path / f"{name}.npz", precision, *args, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        # Detect the CUDA specialization built into the extension.
        paired = "generating paired fp32 receiver FMAs" in child.stderr
        logs = child.stderr.split("SCALAR CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        for (n, edges), log in zip(cases, logs):
            active = (name == "auto" and 160 <= n <= (230 if precision == "mixed" else 199)
                      and (not edges or 32 * n <= edges <= 144 * n))
            short = (paired and name == "auto" and precision == "mixed" and 231 <= n < 296
                     and 32 * n <= edges <= 64 * n)
            actual = re.findall(r"SM100 scalar receiver, J=(\d+), N=(\d+)", log)
            expected = {("12" if n <= 188 else "10", str(n))} if active else set()
            if short:
                expected = {("8", str(n))}
            assert set(actual) == expected, (name, n, edges, log[-2000:])
            angular = re.findall(r"SM100 angular receiver, J=(\d+), N=(\d+)", log)
            blocks = 3 if n <= 197 else 2 if n <= 222 else 5 if n <= 236 else 4 if n <= 246 else 2
            split = (paired and name == "auto" and precision == "mixed" and 176 <= n <= 296
                     and 32 * n <= edges <= 64 * n)
            assert set(angular) == ({(str(blocks), str(n))} if split else set()), (name, n, edges, log[-2000:])
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "original.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                tol = 1.e-7 if key.endswith("/dE_dstrain") else 1.e-5
                np.testing.assert_allclose(got[key], ref[key], rtol=0., atol=tol, err_msg=key)
