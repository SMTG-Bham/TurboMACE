"""SM80 joint gradients must map ordered spline records back to the original edges."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

precision = sys.argv[3]
model = load(sys.argv[2], device="cuda", precision=precision)
unit = bulk("Si", "diamond", a=5.43, cubic=True)
data = {}
for i, n in enumerate([191, 192, 224, 512, 769, 4095, 4096, 192]):
    a = unit * ((8, 8, 8) if n > 1024 else (4, 4, (n + 127) // 128))
    del a[n:]
    a.rattle(.015, seed=17 + i)
    g, *_ = build_graph([a], model.r_max + .1, model.species_of)
    if n in (512, 4096):
        # Exercise the unsorted fallback for a single long row. These
        # extra images are outside the cutoff and must have zero gradients.
        pad = 257 - np.count_nonzero(g.receiver == 0)
        assert 0 < pad < n
        g.sender = np.r_[g.sender, np.arange(pad, dtype=np.int32)]
        g.receiver = np.r_[g.receiver, np.zeros(pad, dtype=np.int32)]
        g.shifts = np.vstack((g.shifts, np.tile(3 * a.cell[0], (pad, 1))))
    order = np.random.default_rng(83).permutation(len(g.sender))
    g.sender, g.receiver, g.shifts = g.sender[order], g.receiver[order], g.shifts[order]
    print("SORTED CASE", n, file=sys.stderr, flush=True)
    dg = model.device_graph(g, repeated=False)
    for j, dx in enumerate((0., .003, -.002)):
        xyz = a.positions.copy()
        xyz[7, 1] += dx
        dg.positions = xyz
        out = model.compute_graph(dg, forces=True, virial=True)
        for key, scale in (("energy", n), ("forces", 1), ("dE_dstrain", a.get_volume())):
            value = np.array(out[key]) / scale
            assert np.isfinite(value).all()
            data[f"{i}/{j}/{key}"] = value
    assert not np.array_equal(data[f"{i}/0/forces"], data[f"{i}/2/forces"])
np.savez(sys.argv[1], **data)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_sorted_receiver(tmp_path, precision):
    import torch

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv("TM_REPEATED_MPA0")):
        pytest.skip("requires a 108-SM A100 and TM_REPEATED_MPA0")
    controls = [k for k in os.environ if k.startswith(
        ("TM_SM80_", "TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_JIT", "TM_PROFILE", "TM_SPLINE_"))]
    for name, opts in (("auto", {}), ("reference", {"TM_SM80_SORTED_RECV": "0"})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"], precision, cwd=ROOT, env=env)
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr
        cases = child.stderr.split("SORTED CASE ")[1:]
        assert len(cases) == 8, child.stderr
        selected = ["SM80 sorted receiver" in log for log in cases]
        if name == "reference":
            assert not any(selected), selected
        else:
            assert selected[1] and selected[3] and selected[7], selected
            assert not any(selected[i] for i in (0, 4, 5)), selected
            assert selected[6] == (precision == "fp32"), selected
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            if key.endswith("/energy"):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                tol = 1e-5 if key.endswith("/forces") else 1e-7
                np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0., err_msg=key)
