"""Short mixed convolutions on a changing graph and its replays."""

import os
import re
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_RUN = """
import os, sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

precision = sys.argv[2]
m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision,
         radial="exact" if precision == "fp64" else "spline")
out = {}
for i, arg in enumerate(sys.argv[3:]):
    n, edges = map(int, arg.split("/"))
    a = bulk("Si", "diamond", a=6.50 if 0 < edges <= 32*n else 5.43, cubic=True) * (2, 3, (n+47)//48)
    del a[n:]
    a.rattle(.004, seed=8)
    g, *_ = build_graph([a], m.r_max + .02, m.species_of)
    if edges:
        # Inactive periodic images change the stored degree without adding interactions.
        assert len(g.sender) < edges
        k = np.arange(edges - len(g.sender), dtype=np.int32)
        g.sender = np.r_[g.sender, (k % n + 1 + k // n) % n]
        g.receiver = np.r_[g.receiver, k % n]
        g.shifts = np.vstack((g.shifts, np.tile(3 * a.cell[0], (len(k), 1))))
        assert len(g.sender) == edges
    else:
        assert 32*n < len(g.sender) < 64*n
    print("SHORT CASE", i, file=sys.stderr, flush=True)
    dg = m.device_graph(g, repeated=False)
    for step, dx in enumerate((0., .001, -.001, .002)):
        xyz = a.positions.copy()
        xyz[0, 0] += dx
        dg.positions = xyz
        result = m.compute_graph(dg, forces=True, virial=True)
        for key, scale in (("energy", n), ("forces", 1), ("dE_dstrain", a.get_volume())):
            assert np.isfinite(result[key]).all()
            out[f"{i}/{step}/{key}"] = np.array(result[key]) / scale
    assert not np.array_equal(out[f"{i}/2/forces"], out[f"{i}/3/forces"])
np.savez(sys.argv[1], **out)
"""


def test_sm100_short_schedule(tmp_path):
    import torch

    if (torch.cuda.get_device_capability() != (10, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 148
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires a 148-SM B200 and TM_REPEATED_MPA0")
    cases = [(n, 0) for n in (207, 208, 222, 223, 236, 237, 296, 297)]
    cases += [(240, edges) for edges in (32 * 240 - 1, 32 * 240, 64 * 240, 64 * 240 + 1)]
    args = [f"{n}/{edges}" for n, edges in cases]
    remove = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_LIN_", "TM_SM100_", "TM_JIT",
         "TM_PROFILE", "TM_SHORT_CONV", "TM_GRAPH_")))
    for name, opts in (("auto", {}), ("update", {"TM_GRAPH_UPDATE": "1"}),
                       ("prior", {"TM_SHORT_CONV": "0"}), ("exact", {"TM_GRAPH": "0"})):
        # The limits count stored edges, so the inactive ones stay in the rows.
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **opts},
                         remove=remove)
        precision = "fp64" if name == "exact" else "mixed"
        child = run_python(_RUN, tmp_path / f"{name}.npz", precision, *args, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("SHORT CASE ")[1:]
        assert len(logs) == len(cases), child.stderr
        paired = "generating paired fp32 receiver FMAs" in child.stderr
        for i, ((n, edges), log) in enumerate(zip(cases, logs)):
            active = name in ("auto", "update") and 208 <= n <= 296 and (not edges or 32*n <= edges <= 64*n)
            assert (f"conv: early basis, N={n}, Z=1" in log) == active, log
            assert ("compact joint gradient" in log) == active, log
            splits = re.findall(r"compact short receiver, N=(\d+), J=(\d+)", log)
            expected = "5" if 223 <= n <= 236 else "2"
            assert set(splits) == ({(str(n), expected)} if active else set()), log
            assert ("short SM100 forward, J=2" in log) == (active and paired and n > 222), log
            captures = re.findall(r"cuda graph: (?:instantiated|updated in place)", log)
            assert len(captures) == int(name != "exact"), log
            resized = name in ("auto", "prior") and i > 0 and n != cases[i - 1][0]
            assert ("fresh executable on resize" in log) == resized, log
    for name in ("update", "prior", "exact"):
        with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / f"{name}.npz") as ref:
            assert got.files == ref.files and ref.files
            for key in ref.files:
                tol = {"energy": 1e-6, "forces": 1e-5, "dE_dstrain": 1e-7}[key.split("/")[-1]]
                np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., err_msg=key)


def test_sm80_graph_resize_opt_out(tmp_path):
    import torch

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires a 108-SM A100 and TM_REPEATED_MPA0")
    remove = tuple(k for k in os.environ if k.startswith("TM_GRAPH_"))
    for enabled in (False, True):
        opts = {"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_GRAPH_RESIZE": str(int(enabled))}
        child = run_python(_RUN, tmp_path / f"{enabled}.npz", "mixed", "240/0", "512/0",
                           cwd=ROOT, env=python_env(opts, remove=remove),
                           options=("-S",) if sys.flags.no_site else ())
        assert ("fresh executable on resize 240 -> 512" in child.stderr) == enabled, child.stderr
    with np.load(tmp_path / "True.npz") as got, np.load(tmp_path / "False.npz") as ref:
        assert got.files == ref.files and ref.files
        for key in ref.files:
            tol = {"energy": 1e-6, "forces": 1e-5, "dE_dstrain": 1e-7}[key.split("/")[-1]]
            np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., err_msg=key)
