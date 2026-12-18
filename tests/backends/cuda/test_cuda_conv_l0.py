"""Scalar-input conv kernels of the CUDA backend (#767).

A conv whose paths all read l = 0 input blocks (a first layer on the species embedding) runs NVRTC kernels of its
own: one warp covers 64 channels of a node (32 x TM_CONV_L0_CPT, default 2), the forward adds (w h) k_M with k_M
the edge's coupled harmonics, and the receiver forms sum_q cg_q dE/dout once per receiver and reduces each edge's
channel sums within one warp (no barriers). The sums are in a different order from the general kernels
(TM_CONV_L0=0), so results agree with them to rounding, not bit for bit; they are deterministic from run to run and
under graph replay, and the receiver's results do not depend on how many warps split a receiver's edges.

The kernels need C a multiple of 32: the models here have 32, 64, 96 and 160 channels (one, two, one and one
channels per lane; TM_CONV_L0_CPT=3 gives c96 three). Each run is a fresh process (the switches are read once),
with TM_CONV_BASIS=0: in fp64 the conv basis path (#747) takes these first-layer convs at every size.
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
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

precision = sys.argv[2]
tile = int(sys.argv[3])
out = {}
for name, kw in CASES:
    tm = load(export_model(make_model(**kw)), device="cuda", precision=precision)
    if tile:
        tm.engine.tile_rows = tile
    g, cells, pbc = build_graph(sample_structures(), tm.r_max, tm.species_of)
    runs = [tm.compute_graph(g, forces=True, virial=True, cells=cells, pbc=pbc, node_energy=True) for _ in range(3)]
    for k, v in runs[0].items():
        out[f"{name}/{k}"] = v
        for i in (1, 2):  # captured, replayed
            out[f"{name}/{k}/run{i}"] = runs[i][k]
np.savez(sys.argv[1], **out)
'''

# 32, 64, 96 and 160 channels (1, 2, 1 and 1 channels per lane; 160: five channel groups per warp), max_ell 3 and 2
CASES = [("c32", dict(hidden="32x0e+32x1o")), ("c64_l2", dict(hidden="64x0e+64x1o", max_ell=2, correlation=2)),
         ("c96", dict(hidden="96x0e+96x1o", correlation=2)), ("c160_density", dict(
             hidden="160x0e", block="RealAgnosticDensityResidualInteractionBlock",
             first_block="RealAgnosticDensityInteractionBlock", correlation=2))]

# first-layer convs (one per model) take both kernels; c160_density's second layer (scalar input too) the forward,
# not the receiver (its input needs a gradient)
N_FWD, N_RECV = len(CASES) + 1, len(CASES)


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


def _run(tmp_path, precision, env_extra, tile=0, *, cases=CASES):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{precision}_{tag}_{tile}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_RECV_", "TM_FWD_", "TM_DEBUG", "TM_GRAPH", "TM_DETERMINISTIC")):
            env.pop(k)
    env["TM_CONV_BASIS"] = "0"  # (the first-layer convs take the basis path by default in fp64, #747)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT.replace("CASES", repr(cases)), path, precision, str(tile), cwd=ROOT, env=env,
                        timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol):
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


def _l0_used(err):
    lines = err.splitlines()
    return (sum("scalar-input forward kernel in use" in x for x in lines),
            sum("scalar-input receiver kernel in use" in x for x in lines))


@pytest.mark.parametrize("precision,rtol", [("fp64", 1e-11), ("fp32", 2e-5)])
@pytest.mark.parametrize("tile", [0, 7])
def test_l0_matches_general_kernels(tmp_path, precision, rtol, tile):
    _cuda()
    ref, err0 = _run(tmp_path, precision, {"TM_CONV_L0": "0"}, tile)
    assert _l0_used(err0) == (0, 0)
    got, err = _run(tmp_path, precision, {}, tile)
    assert _l0_used(err) == (N_FWD, N_RECV), err[-3000:]
    _close(got, ref, rtol)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_l0_deterministic(tmp_path, precision):
    _cuda()
    env = {"TM_DETERMINISTIC": "1"}
    got, _ = _run(tmp_path, precision, env)
    (tmp_path / "again").mkdir()
    again, _ = _run(tmp_path / "again", precision, env)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


def test_forward_split_shared_limit(tmp_path):
    """Three fp64 channels × 40 components × 128 threads need 120 KiB."""
    _cuda()
    import torch

    # The second layer has 40 outputs per channel. Keep only this
    # model so the decision in the debug log is unambiguous.
    cases = [case for case in CASES if case[0] == "c96"]
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert cases
    for stage in ("0", "1"):
        env = {"TM_FWD_STAGE": stage, "TM_FWD_CPT": "3", "TM_CONV_L0": "0"}
        one, _ = _run(tmp_path, "fp64", {**env, "TM_FWD_J": "1"}, cases=cases)
        split, err = _run(tmp_path, "fp64", {**env, "TM_FWD_J": "4"}, cases=cases)
        _close(split, one, 1e-11)
        limit = getattr(props, "shared_memory_per_block_optin", None)
        if limit is not None:
            assert ("forward split needs 122880 shared bytes" in err) == (limit < 122880), err[-3000:]


# channels per lane and warps per node forced: the same results to rounding (the receiver's do not depend on J)
@pytest.mark.parametrize("env", [{"TM_CONV_L0_CPT": "1"}, {"TM_CONV_L0_CPT": "2", "TM_FWD_J": "1"},
                                 {"TM_CONV_L0_CPT": "3", "TM_FWD_J": "4"}, {"TM_FWD_J": "2", "TM_CONV_LOC": "0"},
                                 {"TM_CONV_L0_LB": "0", "TM_CONV_L0_RJ": "3"}])
def test_l0_switches_agree(tmp_path, env):
    _cuda()
    ref, _ = _run(tmp_path, "fp64", {"TM_CONV_L0": "0"})
    got, err = _run(tmp_path, "fp64", env)
    assert _l0_used(err) == (N_FWD, N_RECV), err[-3000:]
    _close(got, ref, 1e-11)


# Alchemical calls scale Y (dE/dY_00 included) by per-edge weights: the scalar-input receiver keeps every component
ALCH_SCRIPT = r'''
import sys
import numpy as np
import torch
from ase import Atoms
from turbomace import TurboMACE
from turbomace._testing import make_model
from turbomace.alchemical import Alchemical
from turbomace.export.mace_export import export_model

torch.set_default_dtype(torch.float64)
precision = sys.argv[2]
atoms = Atoms("HOHOCH", positions=[[0, 0, 0], [1.1, 0.1, 0], [2, 1, 0.2], [0.2, 1.7, 0.5], [1.4, 2.2, 1.6],
                                   [2.6, 0.4, 1.9]], cell=[[3.7, 0, 0], [0.3, 4.1, 0], [0.4, 0.1, 4.3]], pbc=True)
out = {}
program = export_model(make_model(hidden="32x0e+32x1o", max_ell=3, correlation=2, r_max=3.1, seed=5))
tm = TurboMACE(program, device="cuda", precision=precision)
al = Alchemical(tm, atoms, reference_element="H", candidates=["H", "C"])
for k, v in tm.compute([atoms]).items():
    out[f"before/{k}"] = np.asarray(v)
for i, f in enumerate(([0.35, 0.65], [1.0, 0.0])):
    for k, v in al.compute(f).items():
        out[f"alch{i}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


@pytest.mark.parametrize("precision,rtol", [("fp64", 1e-11), ("fp32", 2e-5)])
def test_l0_alchemical(tmp_path, precision, rtol):
    _cuda()
    def run(env_extra):
        tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
        path = tmp_path / f"alch_{precision}_{tag}.npz"
        env = python_env()
        for k in list(env):
            if k.startswith(("TM_CONV_", "TM_RECV_", "TM_FWD_", "TM_DEBUG", "TM_GRAPH")):
                env.pop(k)
        env.update(env_extra)
        env["TM_DEBUG"] = "1"
        result = run_python(ALCH_SCRIPT, path, precision, cwd=ROOT, env=env, timeout=1800)
        return dict(np.load(path)), result.stderr
    ref, _ = run({"TM_CONV_L0": "0"})
    got, err = run({})
    assert _l0_used(err) == (1, 1), err[-3000:]
    _close(got, ref, rtol)
