"""Per-call fixed costs of the native call (#746), each switch against its own switch off in a separate process
(switches are read once per process):

- TM_RO_FB: the fused readout's forward also runs its backward (seed 1) when nothing comes between them: one launch
  less, the same bits;
- TM_GX_DEFER: compute_io (the device-graph call of compute_graph) reads the fixed-point flags of #766 after its own
  synchronisation instead of compute's extra one: the same bits, and a flagged call is still computed again on the
  per-edge rows;
- env_get: the hot paths' environment reader returns what os.environ.get returns, at once after a change.
Every configuration repeats bit for bit from call to call (TM_DETERMINISTIC=1, so atomics do not vary)."""

import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

SCRIPT = r'''
import sys
import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
progs = {n: export_model(make_model(seed=3, **VARIANTS[n])) for n in ("residual", "agnesi_zbl")}
progs["density"] = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                                           first_block="RealAgnosticDensityInteractionBlock",
                                           hidden="32x0e+32x1o", distance_transform="Agnesi", pair_repulsion=True))
small = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)  # 64 atoms (graph replay)
big = bulk("C", "diamond", a=3.57, cubic=True) * (6, 6, 6)  # 1728 atoms (direct launches)
for a in (small, big):
    a.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(a)))
    a.rattle(0.1, seed=1)
out = {}
for name, prog in progs.items():
    for precision in ("fp64", "fp32", "mixed"):
        tm = load(prog, device="cuda", precision=precision)
        for tag, a in (("s", small), ("b", big)):
            g, gc, gp = build_graph([a], tm.r_max, tm.species_of)
            dg = tm.device_graph(g)
            base = np.asarray(a.positions, dtype=np.float64)
            for rep in range(4):  # native calls: a direct call, then capture and replays (small graphs)
                dg.positions = base + 1e-3 * rep
                for k, v in tm.compute_graph(dg, forces=True, virial=True).items():
                    out[f"{name}/{precision}/{tag}/n{rep}/{k}"] = np.asarray(v, dtype=np.float64)
            if tag == "s":
                report = tm.engine.memory_report()
                assert report["cuda_graph_captures"] > 0 and report["cuda_graph_replays"] > 0, report
            for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():  # the per-array path
                out[f"{name}/{precision}/{tag}/pa/{k}"] = np.asarray(v, dtype=np.float64)
            res = tm.compute([a])  # compute(): the packed host path
            for k in ("energy", "forces", "stress"):
                out[f"{name}/{precision}/{tag}/c/{k}"] = np.asarray(res[k], dtype=np.float64)
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, tag, env):
    path = tmp_path / f"{tag}.npz"
    full = python_env({"TM_DETERMINISTIC": "1", **env},
                      remove=("TM_PROFILE", "TM_GRAPH", "TM_GRAPH_MAX", "TM_RO_FB", "TM_GX_DEFER"))
    r = run_python(SCRIPT, path, cwd=ROOT, env=full, timeout=1800)
    res = dict(np.load(path))
    assert res
    return res, r.stderr


@pytest.mark.cuda
def test_ro_fb_same_bits(tmp_path):
    skip_unless_cuda()
    new, log = _run(tmp_path, "fb1", {"TM_DEBUG": "1"})
    old, _ = _run(tmp_path, "fb0", {"TM_RO_FB": "0"})
    assert "readout: the forward runs the backward (TM_RO_FB)" in log, log[-3000:]
    assert new.keys() == old.keys()
    for key in new:
        assert np.array_equal(new[key], old[key]), key


@pytest.mark.cuda
def test_gx_defer_same_bits(tmp_path):
    skip_unless_cuda()
    new, _ = _run(tmp_path, "gx1", {})
    old, _ = _run(tmp_path, "gx0", {"TM_GX_DEFER": "0"})
    assert new.keys() == old.keys()
    for key in new:
        assert np.array_equal(new[key], old[key]), key


CHEB_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

tm = load(export_model(make_model(**VARIANTS["chebyshev_basis"])), device="cuda", precision=sys.argv[2], radial="spline")
out = {}
g, _, _ = build_graph(sample_structures() * 4, tm.r_max, tm.species_of)
dg = tm.device_graph(g)
base = np.asarray(g.positions, dtype=np.float64)
for rep in range(4):
    print(f"CALL {rep}", file=sys.stderr, flush=True)
    dg.positions = base + 1e-4 * rep
    for k, v in tm.compute_graph(dg, forces=True, virial=True).items():
        out[f"n{rep}/{k}"] = np.asarray(v)
    report = tm.engine.memory_report()
    if rep == 0:
        first_flags = report["cuda_sender_overflows"]
        assert bool(first_flags) == (sys.argv[3] != "rows"), report
    assert report["cuda_sender_overflows"] == first_flags and report["cuda_sender_rows"] > 0, report
np.savez(sys.argv[1], **out)
'''
OVER = "fixed-point dE/dH out of range"


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_gx_defer_recomputes_flagged_call(tmp_path, precision):
    """#766's Chebyshev case on the device-graph call: the first call's flags (read after compute_io's own
    synchronisation) take its convs to the per-edge rows and compute it again: finite, the rows' bits
    (TM_CONV_FIXED=0) and compute's own check's bits (TM_GX_DEFER=0), the fallback in the first call only."""
    skip_unless_cuda()
    res, errs = {}, {}
    for tag, extra in (("defer", {"TM_RECV_SPILL_OK": "1"}), ("sync", {"TM_RECV_SPILL_OK": "1", "TM_GX_DEFER": "0"}),
                       ("rows", {"TM_CONV_FIXED": "0"})):
        env = python_env(remove=("TM_PROFILE", "TM_GX_DEFER"))
        for k in list(env):
            if k.startswith(("TM_CONV_", "TM_RECV_", "TM_DEBUG", "TM_GRAPH", "TM_DETERMINISTIC")):
                env.pop(k)
        env.update(extra, TM_DETERMINISTIC="1", TM_DEBUG="1")
        env.setdefault("TM_CONV_FIXED", "1")
        path = tmp_path / f"cheb_{tag}.npz"
        r = run_python(CHEB_SCRIPT, path, precision, tag, cwd=ROOT, env=env, timeout=1800)
        res[tag], errs[tag] = dict(np.load(path)), r.stderr
    calls = errs["defer"].split("CALL ")
    assert OVER in calls[1], errs["defer"][-2000:]
    assert all(OVER not in c for c in calls[2:]), errs["defer"][-2000:]
    assert OVER not in errs["rows"]
    for k, v in res["defer"].items():
        assert np.isfinite(v).all(), k
        assert np.array_equal(v, res["sync"][k]), k
        assert np.array_equal(v, res["rows"][k]), k


def test_env_get_matches_environ(monkeypatch):
    from turbomace._env import env_get

    name = "TM_NATIVE_746_ENV_GET_TEST"
    monkeypatch.delenv(name, raising=False)
    assert env_get(name) is None
    for value in ("0", "1", " 0", "", "xé"):
        monkeypatch.setenv(name, value)
        assert env_get(name) == os.environ.get(name) == value
    monkeypatch.delenv(name)
    assert env_get(name) is None
