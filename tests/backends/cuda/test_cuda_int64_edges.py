"""Graphs beyond 2^31 edges on CUDA (#112): the counts-only graph sums its degrees in int64 and the lazily built tile
sender lists hold tile-local edge ids (GView::send_base), so a fully tiled call or an MD batch can exceed the int32
edge range; stored graphs and the lists of global edge ids refuse it with a clear error."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


def _need_cuda():
    import torch

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")


_AB = r"""
import json, sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in ("residual", "att", "agnesi_zbl"):
    for precision in ("fp64", "fp32"):
        tm = load(export_model(make_model(**VARIANTS[name])), device="cuda", precision=precision)
        g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
        e = tm.engine
        e.tile_rows = 7
        e.lazy_tile_lists = 1
        r = tm.compute_graph(g, node_energy=True)
        out[f"{name}/{precision}"] = {k: np.asarray(v).ravel().tolist() for k, v in r.items()}
json.dump(out, open(sys.argv[1], "w"))
"""


@pytest.mark.parametrize("ghbuf", ["0", "1"])
def test_tile_local_ids_are_bit_identical(tmp_path, ghbuf):
    """Lazy tile lists with tile-local ids plus the view's send_base reach the same edges as global ids
    (TM_TILE_LOCAL_IDS=0) in every sender-side consumer: the conv sender kernels (NVRTC and generic), the gH sums and
    their receiver blocks (TM_CONV_GHBUF, TM_CONV_GHBUF_SUB), the attention edge MLP and the tile forces. Bit for bit, in
    fresh processes (the switch is read once)."""
    _need_cuda()
    here = os.path.dirname(os.path.abspath(__file__))
    support = os.path.normpath(os.path.join(here, "..", ".."))
    runs = {}
    for flag in ("1", "0"):
        env = dict(os.environ, TM_TILE_LOCAL_IDS=flag, TM_CONV_GHBUF=ghbuf, PYTHONPATH=support + os.pathsep +
                   os.environ.get("PYTHONPATH", ""))
        if ghbuf == "1":
            env["TM_CONV_GHBUF_SUB"] = "3"
        path = tmp_path / f"ids{flag}.json"
        subprocess.run([sys.executable, "-c", _AB, str(path)], env=env, check=True, timeout=1200)
        runs[flag] = json.loads(path.read_text())
    assert runs["1"].keys() == runs["0"].keys()
    for case in runs["1"]:
        for k in runs["1"][case]:
            assert np.array_equal(np.asarray(runs["1"][case][k]), np.asarray(runs["0"][case][k])), (case, k)


def test_stored_graph_beyond_int32_edges_is_refused():
    """A graph from the caller's edge arrays keeps int32 edge ids: compute_torch refuses more than 2^31 edges before
    reading them (only an engine-owned counts-only graph may be larger)."""
    _need_cuda()
    import torch

    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model()), device="cuda")
    big = (1 << 31) + 5
    pos = torch.zeros((2, 3), dtype=torch.float64, device="cuda")
    z32 = torch.zeros(2, dtype=torch.int32, device="cuda")
    tm._prepared, tm._prepared_counts = (7, 2, big, 1), False
    with pytest.raises(ValueError, match="int32"):
        tm.compute_torch(pos, z32, z32, None, None, None, 1, 7, cells=torch.eye(3, dtype=torch.float64,
                                                                           device="cuda")[None])


def _dense_model(precision):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    # one element, a 10 A cutoff: diamond carbon has ~740 neighbours per atom, so 3.24M atoms make ~2.4e9 edges
    return load(export_model(make_model(hidden="8x0e+8x1o", max_ell=1, correlation=2, num_interactions=2, zs=(6,),
                                        r_max=10.0)), device="cuda", precision=precision)


def _diamond(reps):
    from ase.build import bulk

    small = bulk("C", "diamond", a=3.567, cubic=True).repeat((2, 2, 2))
    small.rattle(0.03, seed=5)
    return small, small.repeat((reps, reps, reps))


@pytest.mark.slow
@pytest.mark.parametrize("precision,tol", [("fp32", 2e-5), ("fp64", 1e-9)])
def test_compute_beyond_int32_edges(precision, tol):
    """compute() of a rattled 64-atom diamond cell replicated 37^3 times (3.24M atoms, ~2.4e9 edges with the 10 A
    cutoff): the counts-only graph and tiles past edge 2^31 give every replica atom the per-atom energy and force of
    the small cell to rounding, so no edge id wrapped."""
    _need_cuda()
    import torch

    free, _ = torch.cuda.mem_get_info()
    if free < 60 << 30:
        pytest.skip("needs a GPU with 60 GB free")
    tm = _dense_model(precision)
    small, big = _diamond(37)
    ref = tm.compute(small, forces=True, stress=False, node_energy=True)
    res = tm.compute(big, forces=True, stress=False, node_energy=True)
    rep = tm.engine.memory_report()
    assert rep["graph_counts_only"] == 1
    n0 = len(small)
    df = np.abs(np.asarray(res["forces"]).reshape(-1, n0, 3) - np.asarray(ref["forces"])[None]).max()
    de = np.abs(np.asarray(res["node_energy"]).reshape(-1, n0) - np.asarray(ref["node_energy"])[None]).max()
    assert df < tol and de < tol, (df, de)
    assert tm._prepared[2] > (1 << 31), tm._prepared


@pytest.mark.slow
def test_md_beyond_int32_edges():
    """MD on 3.24M atoms whose skin list (10 A + 0.5 A) has ~2.8e9 edges: a counts-only batch, two steps; the first
    logged potential energy per atom is the small cell's (to the motion of one 0.5 fs step at 0 K)."""
    _need_cuda()
    import torch

    free, _ = torch.cuda.mem_get_info()
    if free < 60 << 30:
        pytest.skip("needs a GPU with 60 GB free")
    from turbomace.md import MD, NVE

    tm = _dense_model("fp32")
    small, big = _diamond(37)
    e_small = float(tm.compute(small, forces=True, stress=False)["energy"]) / len(small)
    res = MD(tm, ensemble=NVE(), timestep=0.5, log_interval=1).run([big], temperature=0.0, steps=2)
    assert not res[0].failed
    e0 = float(res[0].log["energy"][0]) / len(big)  # (the first logged step: atoms moved by ~1e-5 A at most)
    assert np.isfinite(e0) and abs(e0 - e_small) < 1e-3, (e0, e_small)
