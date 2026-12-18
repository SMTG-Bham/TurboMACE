"""CUDA graph replay with engine-owned image shifts on SM80."""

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
import torch
from ase.build import bulk
from turbomace import load
from turbomace.ase import TurboMACECalculator

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="fp32")
calc = TurboMACECalculator(model, skin=.5)
out = {}
stream = torch.cuda.Stream()
for n in (1280, 2048, 2049):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (8, 8, 5)
    a = a[:n]
    a.rattle(.03, seed=7)
    builds = calc.neighbors.n_builds
    for i in range(14):
        print("ASE STEP", n, i, file=sys.stderr, flush=True)
        if i == 7:
            a.positions[0, 0] += .62
        if i in (5, 12):
            a.set_cell(a.cell * 1.00001, scale_atoms=True)
        a.positions[1, 1] += .002
        with torch.cuda.stream(stream if i in (6, 13) else torch.cuda.default_stream()):
            calc.calculate(a, properties=["energy", "forces", "stress"])
        assert calc.neighbors.n_builds - builds == 1 + (i >= 7)
        for k in ("energy", "forces", "stress"):
            out[f"{n}/{i}/{k}"] = np.copy(calc.results[k]) / (n if k == "energy" else 1)
        if i:
            assert not np.array_equal(out[f"{n}/{i}/forces"], out[f"{n}/{i-1}/forces"])
np.savez(sys.argv[1], **out)
"""


def test_sm80_image_replay(tmp_path):
    """Capture on the fifth use, repeat the delay after a rebuild and respect explicit limits."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    for name, options in (("auto", {}), ("limited", {"TM_GRAPH_MAX": "1280"})):
        env = python_env({"TM_DEBUG": "1", "TM_STATIC_IO": "1", "TM_DETERMINISTIC": "0", **options},
                         remove=("TM_GRAPH", "TM_GRAPH_MAX", "TM_ASE_DEVICE_LIST"))
        child = run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
        steps = child.stderr.split("ASE STEP ")[1:]
        captured = [s.splitlines()[0].strip() for s in steps if "cuda graph:" in s]
        assert captured == (["1280 4", "1280 11", "2048 4", "2048 11"] if name == "auto" else []), child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "limited.npz") as ref:
        assert got.files == ref.files and got.files
        for k in got.files:
            assert np.isfinite(got[k]).all()
            np.testing.assert_allclose(got[k], ref[k], atol=1e-5 if k.endswith("/forces") else 1e-6, rtol=0, err_msg=k)
