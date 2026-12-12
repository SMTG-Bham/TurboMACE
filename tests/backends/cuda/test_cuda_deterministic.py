"""TM_DETERMINISTIC=1 (#757): identical CUDA runs.

CUDA fp32 adds the layer-2 backward's dE/dH to the senders with atomics by default (untiled calls), so the last bits
vary between runs. TM_DETERMINISTIC=1 keeps the per-edge rows and their fixed-order sum: repeats, graph replays and
separate processes give the same bits, and the default agrees with it to rounding. fp64 is deterministic by default.
TM_CONV_ATOMIC=0/1 overrides both.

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

precision = sys.argv[2]
tm = load(export_model(make_model(seed=3)), device="cuda", precision=precision)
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


def _run(tmp_path, precision, env_extra, tag):
    pytest.importorskip("torch")
    skip_unless_cuda()
    path = tmp_path / f"{precision}_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_DETERMINISTIC", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT, path, precision, cwd=ROOT, env=env, timeout=1800)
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


def test_fp64_default_is_deterministic(tmp_path):
    default, err = _run(tmp_path, "fp64", {}, "default")
    assert ATOMIC not in err
    det, _ = _run(tmp_path, "fp64", {"TM_DETERMINISTIC": "1"}, "det")
    for k in det:
        assert np.array_equal(default[k], det[k]), k
