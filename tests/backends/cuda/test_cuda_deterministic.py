"""TM_DETERMINISTIC=1 (#757, fp64 #746): identical CUDA runs.

CUDA adds the layer-2 backward's dE/dH to the senders with atomics by default (untiled calls: fp32 since #757, fp64
since #746; tiled calls: both since TM_TILE_ATOMIC), so the last bits vary between runs. TM_DETERMINISTIC=1 gives identical runs: fp32 keeps the per-edge
rows and their fixed-order sum, fp64 adds dE/dH in fixed point (#766). Repeats, graph replays and separate processes
then give the same bits, and the default agrees with it to rounding. In tiled calls it keeps the rows or the pass over
the senders, and the sorted lists for the forces, as TM_TILE_ATOMIC=0 does. TM_CONV_ATOMIC=0/1 overrides both in
untiled calls.

Each run is a fresh process (the switches are read once); the suite's own TM_DETERMINISTIC=1 (tests/conftest.py)
is removed where a run takes the default.
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

precision, tile, layers = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tm = load(export_model(make_model(seed=3, num_interactions=layers)), device="cuda", precision=precision)
if tile:
    tm.engine.tile_rows = tile
atoms = bulk("C", "diamond", a=3.57, cubic=True) * (4, 4, 4)  # 512 atoms: many edges per sender
atoms.set_atomic_numbers(np.random.default_rng(0).choice([1, 6, 8], size=len(atoms)))
atoms.rattle(0.05, seed=1)
g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
runs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # direct, captured, replayed
out = {}
for k, v in runs[0].items():
    out[k] = v
    for i in (1, 2):
        out[f"{k}/run{i}"] = runs[i][k]
np.savez(sys.argv[1], **out)
'''

ATOMIC = "adds dE/dH to the senders atomically"
FIXED = "adds dE/dH to the senders in fixed point"
TILE_ATOMIC = " atomic 1 "  # (in the line of the engine's choices)
# fp64 identical runs on the fixed-point pass, also where its variant would spill and fall back to the rows (#766)
DET64 = {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"}


def _run(tmp_path, precision, env_extra, tag, tile=0, layers=2):
    pytest.importorskip("torch")
    skip_unless_cuda()
    path = tmp_path / f"{precision}_{tag}_{tile}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_DETERMINISTIC", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT, path, precision, str(tile), str(layers), cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol):
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


def test_fp32_deterministic_runs_are_identical_and_default_agrees(tmp_path):
    det, err = _run(tmp_path, "fp32", {"TM_DETERMINISTIC": "1"}, "det")
    assert ATOMIC not in err
    det2, _ = _run(tmp_path, "fp32", {"TM_DETERMINISTIC": "1"}, "det2")
    for k in det:  # another process, and the graph capture and replay, give the same bits
        assert np.array_equal(det[k], det2[k]), k
        if "/run" in k:
            assert np.array_equal(det[k], det[k.rsplit("/run", 1)[0]]), k
    default, err = _run(tmp_path, "fp32", {}, "default")
    assert ATOMIC in err
    _close(default, det, 2e-5)
    # an explicit TM_CONV_ATOMIC overrides it either way
    _, err = _run(tmp_path, "fp32", {"TM_DETERMINISTIC": "1", "TM_CONV_ATOMIC": "1"}, "det_atomic")
    assert ATOMIC in err
    off, err = _run(tmp_path, "fp32", {"TM_CONV_ATOMIC": "0"}, "atomic0")
    assert ATOMIC not in err
    for k in det:
        assert np.array_equal(off[k], det[k]), k


def test_fp64_default_is_atomic_and_deterministic_runs_are_identical(tmp_path):
    """fp64 (#746): the default adds dE/dH by atomics and agrees with TM_DETERMINISTIC=1 to rounding; with it, fixed
    point and the same bits from another process and under graph replay; TM_CONV_ATOMIC overrides it either way."""
    default, err = _run(tmp_path, "fp64", {}, "default")
    assert ATOMIC in err and FIXED not in err, err[-2000:]
    det, err = _run(tmp_path, "fp64", {**DET64}, "det")
    assert ATOMIC not in err and FIXED in err, err[-2000:]
    det2, _ = _run(tmp_path, "fp64", {**DET64}, "det2")
    for k in det:
        assert np.array_equal(det[k], det2[k]), k
        if "/run" in k:
            assert np.array_equal(det[k], det[k.rsplit("/run", 1)[0]]), k
    _close(default, det, 1e-11)
    _, err = _run(tmp_path, "fp64", {"TM_DETERMINISTIC": "1", "TM_CONV_ATOMIC": "1"}, "det_atomic")
    assert ATOMIC in err
    off, err = _run(tmp_path, "fp64", {"TM_CONV_ATOMIC": "0", "TM_RECV_SPILL_OK": "1"}, "atomic0")
    assert ATOMIC not in err and FIXED in err
    for k in det:
        assert np.array_equal(off[k], det[k]), k


@pytest.mark.parametrize("layers", [2, 1])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tiled_default_is_atomic_and_deterministic_runs_are_identical(tmp_path, precision, layers):
    """Tiled calls add to the senders with atomics by default (TM_TILE_ATOMIC) and agree with TM_DETERMINISTIC=1 to
    rounding. With that, two processes, and every call in each, give the same bits, the ones of TM_TILE_ATOMIC=0. A
    model with one layer has no dE/dH, and its forces follow the same choice. Its only layer runs inside the backward
    pass, and the first call has to take the same path there as the later ones."""
    default, err = _run(tmp_path, precision, {}, "default", tile=97, layers=layers)
    assert TILE_ATOMIC in err, err[-2000:]
    det, err = _run(tmp_path, precision, {"TM_DETERMINISTIC": "1"}, "det", tile=97, layers=layers)
    assert TILE_ATOMIC not in err and ATOMIC not in err and FIXED not in err, err[-2000:]
    _close(default, det, 1e-11 if precision == "fp64" else 2e-5)
    det2, _ = _run(tmp_path, precision, {"TM_DETERMINISTIC": "1"}, "det2", tile=97, layers=layers)
    off, err = _run(tmp_path, precision, {"TM_TILE_ATOMIC": "0"}, "off", tile=97, layers=layers)
    assert TILE_ATOMIC not in err and ATOMIC not in err and FIXED not in err, err[-2000:]
    for k in det:
        assert np.array_equal(det[k], det[k.rsplit("/run", 1)[0]]), k
        assert np.array_equal(det[k], det2[k]), k
        assert np.array_equal(det[k], off[k]), k
