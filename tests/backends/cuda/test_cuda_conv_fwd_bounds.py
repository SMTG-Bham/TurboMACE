"""Launch bounds of the NVRTC conv forward kernels (TM_CONV_FWD_BOUNDS, #359).

The bounds change register allocation and instruction order only, so results must be bit-identical with and without
them, in both precisions, for spline and materialised weights (attention block, exact radial MLP) and for the split
forward kernels. Bounds so tight that the forward kernels spill (16 blocks of 128 threads: 32 registers) make the
layer compile again without them; results stay bit-identical. Each run is a fresh process (the switch is read once).
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
for name, radial in NAMES:
    model = make_model(**dict(VARIANTS[name]))
    kw = dict(radial="exact") if radial else {}
    tm = load(export_model(model), device="cuda", precision=precision, **kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}{radial}/{k}"] = v
np.savez(sys.argv[1], **out)
'''

NAMES = [("hidden_l2", ""), ("att", ""), ("residual", "exact")]


def _cuda():
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def _run(tmp_path, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{precision}_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_FWD_BOUNDS", "TM_CONV_SPLIT", "TM_DEBUG")):
            env.pop(k)
    env.update(env_extra)
    result = run_python(SCRIPT.replace("NAMES", repr(NAMES)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), (k, float(np.abs(a[k] - b[k]).max()))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fwd_bounds_bit_identical(tmp_path, precision):
    _cuda()
    ref, _ = _run(tmp_path, precision, {"TM_CONV_FWD_BOUNDS": "0"})
    _same(_run(tmp_path, precision, {})[0], ref)
    # split forward kernels (one per group of paths) carry the bounds too
    _same(_run(tmp_path, precision, {"TM_CONV_SPLIT": "1"})[0], _run(tmp_path, precision, {"TM_CONV_SPLIT": "1",
                                                                                          "TM_CONV_FWD_BOUNDS": "0"})[0])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fwd_bounds_spill_falls_back(tmp_path, precision):
    _cuda()
    ref, _ = _run(tmp_path, precision, {"TM_CONV_FWD_BOUNDS": "0"})
    got, err = _run(tmp_path, precision, {"TM_CONV_FWD_BOUNDS": "16", "TM_DEBUG": "1"})
    assert "forward kernels spill under launch bounds" in err
    _same(got, ref)
