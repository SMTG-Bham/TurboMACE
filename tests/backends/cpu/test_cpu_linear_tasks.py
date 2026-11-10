"""CPU linear layers as one task loop (TM_LIN_TASKS, default on with more than one thread) against the earlier loop
(TM_LIN_TASKS=0): per-element row ranges, zero/bias tasks for output blocks without a path, the first-writer beta 0
in the backward and, with a domain halo, the 2 n_el element ranges clipped at the owned rows.

The task path runs only with more than one thread (one thread takes the earlier loop), and the switch is read once
per process, so each run is a fresh process at OMP_NUM_THREADS=4. The two loops agree bit for bit with the OpenBLAS
checked (0.3.27), but that rests on how the BLAS rounds a row-chunked GEMM, so the test allows rounding-level
differences rather than asserting equality."""

import json

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

SCRIPT = r"""
import json, sys
import numpy as np
from ase.build import bulk
from support.halo_helpers import _cell, _graphs
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import _isa, load
from turbomace.export.mace_export import export_model
from turbomace.lowering import lower
from turbomace.model import TurboMACE

name, mode = sys.argv[1], sys.argv[2]
prog = export_model(make_model(**VARIANTS[name]))
out = {}
for p in ("fp64", "fp32"):
    if mode == "periodic":
        at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: several 16-row chunks per element
        rng = np.random.default_rng(5)
        at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
        at.rattle(0.08, seed=5)
        res = load(prog, precision=p).compute([at])
        out[p] = {k: np.asarray(res[k]).tolist() for k in ("energy", "forces", "stress")}
        continue
    tm = TurboMACE(prog, device="cpu", precision=p)
    _, dom = _graphs(_cell(), tm.r_max, tm.species_of)
    eng, _ = lower(prog, engine_cls=_isa.cpu.Engine if p == "fp64" else _isa.cpu.EngineF32)
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 7,
                 lambda reverse, cols, send, recv: recv.__setitem__(slice(None), send))
    N = dom["N"]
    e, f, v, ne = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)
    eng.compute(dom["pos"], dom["species"], np.zeros(N, dtype=np.int32), dom["sender"], dom["receiver"],
                dom["shifts"], 1, 1, True, True, e, f, v, ne)
    assert eng.owned_rows == dom["n_own"]
    out[p] = {"energy": e.tolist(), "forces": f.tolist(), "stress": v.tolist(), "node_energy": ne.tolist()}
print("@@" + json.dumps(out))
"""


def _run(name, mode, env_add):
    env = python_env(dict(env_add, OMP_NUM_THREADS="4"), remove=("TM_LIN_TASKS", "TM_PROFILE", "TM_SKIP_GHOSTS"))
    r = run_python(SCRIPT, name, mode, env=env)
    return json.loads(r.stdout.split("@@", 1)[1])


@pytest.mark.parametrize("name,mode", [("residual", "periodic"), ("hidden_l2", "periodic"),
                                       ("bias_readout_multihead", "periodic"), ("residual", "halo")])
def test_cpu_linear_tasks_match_earlier_loop(name, mode):
    ref = _run(name, mode, {"TM_LIN_TASKS": "0"})
    out = _run(name, mode, {})
    for p, rel in (("fp64", 1e-12), ("fp32", 1e-6)):
        for key in ref[p]:
            x, y = np.asarray(out[p][key]), np.asarray(ref[p][key])
            assert x.shape == y.shape, (name, mode, p, key)
            assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (name, mode, p, key, np.abs(x - y).max())
