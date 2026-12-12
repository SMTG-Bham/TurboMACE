"""K-form receiver passes of the CUDA conv (#748).

For convs whose input has l > 0 the NVRTC receiver kernels (plain, per-edge dE/dH rows, atomic) form
K[m1][m2] = sum_M cg g_M once per receiver (or per edge and path) and contract it with Y and with w h, instead of
the CG contraction twice per edge. The sums are in a different order from the previous generator (TM_RECV_K=0), so
results agree with it to rounding, not bit for bit; they are deterministic from run to run and under graph replay.
The K form is the fp32 default; fp64 keeps the previous generator unless TM_RECV_K forces it.

Each run is a fresh process (the switches are read once).
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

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
tile = int(sys.argv[3])
out = {}
for name, radial in NAMES:
    model = make_model(**dict(VARIANTS[name]))
    kw = dict(radial="exact") if radial else {}
    tm = load(export_model(model), device="cuda", precision=precision, **kw)
    if tile:
        tm.engine.tile_rows = tile
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    runs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # direct, captured, replayed
    for k, v in runs[0].items():
        out[f"{name}{radial}/{k}"] = v
        for i in (1, 2):
            out[f"{name}{radial}/{k}/run{i}"] = runs[i][k]
np.savez(sys.argv[1], **out)
'''

# spline weights at lmax 1 and 2, three layers, the attention block (materialised weights) and the exact radial MLP
NAMES = [("residual", ""), ("corr2_lmax2", ""), ("three_layers", ""), ("att", ""), ("residual", "exact")]

KMODE = "receiver K mode"


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


def _run(tmp_path, precision, env_extra, tile=0):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{precision}_{tag}_{tile}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_RECV_", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT.replace("NAMES", repr(NAMES)), path, precision, str(tile), cwd=ROOT, env=env,
                        timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol):
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


def _modes(err):
    return sorted({line.split(KMODE)[1].split(",")[0].strip() for line in err.splitlines() if KMODE in line})


@pytest.mark.parametrize("tile", [0, 7])
def test_recv_k_fp32_matches_previous_generator(tmp_path, tile):
    _cuda()
    ref, err0 = _run(tmp_path, "fp32", {"TM_RECV_K": "0"}, tile)
    assert _modes(err0) == ["0"], _modes(err0)
    got, err = _run(tmp_path, "fp32", {}, tile)
    assert any(m != "0" for m in _modes(err)), _modes(err)  # the layers on l > 0 input took the K form
    _close(got, ref, 2e-5)
    # deterministic: a second process gives the same bits, and the replays the same as the direct call
    (tmp_path / "again").mkdir()
    again, _ = _run(tmp_path / "again", "fp32", {}, tile)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


def test_recv_k_fp64_default_is_previous_generator(tmp_path):
    _cuda()
    ref, _ = _run(tmp_path, "fp64", {"TM_RECV_K": "0"}, 7)
    got, err = _run(tmp_path, "fp64", {}, 7)
    assert _modes(err) == ["0"], _modes(err)
    for k in got:
        assert np.array_equal(got[k], ref[k]), k


# the K form forced in fp64 (where it agrees with the previous generator to 1e-11), with its switches
@pytest.mark.parametrize("env", [{"TM_RECV_K": "1"}, {"TM_RECV_K": "2"}, {"TM_RECV_K": "1", "TM_RECV_STAGE": "0"},
                                 {"TM_RECV_K": "2", "TM_RECV_STAGE": "0", "TM_RECV_RB": "4"},
                                 {"TM_RECV_K": "1", "TM_CONV_GHBUF": "0"}, {"TM_RECV_K": "1", "TM_CONV_ATOMIC": "1"},
                                 {"TM_RECV_K": "2", "TM_CONV_ATOMIC": "1"}])
@pytest.mark.parametrize("tile", [0, 7])
def test_recv_k_modes_agree(tmp_path, env, tile):
    _cuda()
    ref, _ = _run(tmp_path, "fp64", {"TM_RECV_K": "0"}, tile)
    got, err = _run(tmp_path, "fp64", env, tile)
    assert any(m != "0" for m in _modes(err)), _modes(err)
    _close(got, ref, 1e-11)
