"""K-form receiver passes of the CUDA conv (#748).

For convs whose input has l > 0 the NVRTC receiver kernels (plain, per-edge dE/dH rows, atomic) form
K[m1][m2] = sum_M cg g_M once per receiver (or per edge and path) and contract it with Y and with w h, instead of
the CG contraction twice per edge. The sums are in a different order from the previous generator (TM_RECV_K=0), so
results agree with it to rounding, not bit for bit; they are deterministic from run to run and under graph replay
with TM_DETERMINISTIC=1 (the fp64 legs set it; the suite does too, tests/conftest.py), since the default adds the
layer-2 dE/dH with atomics in both precisions (fp32 #757, fp64 #746).
The K form is the default in both precisions (fp64 since #758, under launch bounds of 255 registers);
TM_RECV_K=0 restores the previous generator.

Each run is a fresh process (the switches are read once), cached for the module: tests that ask for the same
precision, switches and tile share it, and the models are exported once here (#745).
"""

import functools
import os

import numpy as np
import pytest

from support.ab_runner import _digest, _workdir, model_file
from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph

precision = sys.argv[2]
tile = int(sys.argv[3])
out = {}
for name, radial, path in NAMES:
    kw = dict(radial="exact") if radial else {}
    tm = load(path, device="cuda", precision=precision, **kw)
    if tile:
        tm.engine.tile_rows = tile
    structures = sample_structures()
    if name == "att" and sys.argv[4] == "bounded":
        # The dense attention cell has per-edge contributions above the
        # fp32 fixed-point limit. Keep all three structures and reduce its density.
        a = structures[0]
        a.set_cell(1.2 * a.cell, scale_atoms=True)
    g, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    runs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # direct, captured, replayed
    rep = tm.engine.memory_report()
    print(f"MEMREP {name}{radial} {int(rep['conv_gh_edge'])} {int(rep.get('conv_gx', -1))}", file=sys.stderr)
    print("SENDREP", name+radial, *(rep["cuda_sender_"+k] for k in ("fixed", "atomic", "rows", "other", "overflows")),
          file=sys.stderr)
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


def _env(env_extra):
    env = python_env(remove=("TM_PROFILE",))
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_RECV_", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    return env


@functools.cache
def _child(precision, env_items, tile, again, cell):
    path = os.path.join(_workdir(), f"recv_k_{_digest([precision, env_items, tile, again, cell])}.npz")
    names = [(name, radial, model_file(name)) for name, radial in NAMES]
    result = run_python(SCRIPT.replace("NAMES", repr(names)), path, precision, str(tile), cell, cwd=ROOT,
                        env=_env(dict(env_items)), timeout=1800)
    return dict(np.load(path)), result.stderr


def _run(precision, env_extra, tile=0, again=False, *, cell="dense"):
    """Every model under ``env_extra`` at ``precision``: (arrays, the engine's stderr). ``again``: a second fresh
    process."""
    return _child(precision, tuple(sorted(env_extra.items())), tile, again, cell)


def _close(a, b, rtol):
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


# identical runs: the fp64 legs that compare bits or read the fixed-point path set it (#746: atomics by default)
DET = {"TM_DETERMINISTIC": "1"}


def _modes(err):
    return sorted({line.split(KMODE)[1].split(",")[0].strip() for line in err.splitlines() if KMODE in line})


@pytest.mark.parametrize("tile", [0, 7])
def test_recv_k_fp32_matches_previous_generator(tile):
    _cuda()
    ref, err0 = _run("fp32", {"TM_RECV_K": "0"}, tile)
    assert _modes(err0) == ["0"], _modes(err0)
    got, err = _run("fp32", {}, tile)
    assert any(m != "0" for m in _modes(err)), _modes(err)  # the layers on l > 0 input took the K form
    _close(got, ref, 2e-5)
    # deterministic: a second process gives the same bits, and the replays the same as the direct call
    again, _ = _run("fp32", {}, tile, again=True)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


@pytest.mark.parametrize("tile", [0, 7])
def test_recv_k_fp64_default(tile):
    """fp64 takes the K form too (#758): the previous generator's results to 1e-11, deterministic between processes
    and under graph replay."""
    _cuda()
    ref, err0 = _run("fp64", {"TM_RECV_K": "0"}, tile)
    assert _modes(err0) == ["0"], _modes(err0)
    got, err = _run("fp64", DET, tile)
    assert any(m != "0" for m in _modes(err)), _modes(err)
    assert "previous generator" not in err, err[-2000:]  # no layer fell back
    _close(got, ref, 1e-11)
    again, _ = _run("fp64", DET, tile, again=True)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


# the K form forced in fp64 (where it agrees with the previous generator to 1e-11), with its switches
@pytest.mark.parametrize("env", [{"TM_RECV_K": "1"}, {"TM_RECV_K": "2"}, {"TM_RECV_K": "1", "TM_RECV_STAGE": "0"},
                                 {"TM_RECV_K": "2", "TM_RECV_STAGE": "0", "TM_RECV_RB": "4"},
                                 {"TM_RECV_K": "1", "TM_CONV_GHBUF": "0"}, {"TM_RECV_K": "1", "TM_CONV_ATOMIC": "1"},
                                 {"TM_RECV_K": "2", "TM_CONV_ATOMIC": "1"}])
@pytest.mark.parametrize("tile", [0, 7])
def test_recv_k_modes_agree(env, tile):
    _cuda()
    ref, _ = _run("fp64", {"TM_RECV_K": "0"}, tile)
    got, err = _run("fp64", env, tile)
    assert any(m != "0" for m in _modes(err)), _modes(err)
    _close(got, ref, 1e-11)


FIXED = "adds dE/dH to the senders in fixed point"


def test_recv_k_fp64_fixed_point():
    """#766: untiled fp64 calls with TM_DETERMINISTIC=1 (the default takes the float atomics, #746) add the K-form
    receiver's dE/dH to the senders as fixed-point integers (identical runs without the per-edge rows): the rows'
    results (TM_CONV_FIXED=0) to 1e-11, the same bits from a second process and under graph replay; forced past a
    spill (TM_RECV_SPILL_OK=1) where the variant would fall back."""
    _cuda()
    got, err = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"})
    assert FIXED in err, err[-2000:]
    rows, err_r = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "0"})
    assert FIXED not in err_r
    _close(got, rows, 1e-11)
    tiled, _ = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"}, 7)  # (tiles keep the rows)
    _close(got, tiled, 1e-11)
    again, _ = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"}, again=True)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k
    default, _ = _run("fp64", DET)  # (fixed point, or the rows where the variant spills)
    _close(default, rows, 1e-11)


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
for copies in (1, 60):
    for skin in (0.0, 1.0):
        g, gc, gp = build_graph(sample_structures() * copies, tm.r_max + skin, tm.species_of)
        print(f"CALL c{copies}/s{skin}", file=sys.stderr, flush=True)
        for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
            out[f"c{copies}/s{skin}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


OVER = "fixed-point dE/dH out of range"


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_recv_k_fixed_point_large_contributions(tmp_path, precision):
    """#766: the unscaled Chebyshev radial basis (r_max 3) gives dE/dH contributions far past the fixed-point pass's
    range (forces about 1e29). The pass flags them, and compute recomputes that first call with those convs on the
    per-edge rows, which they keep: the forces are finite and equal the rows' (TM_CONV_FIXED=0) bit for bit, with the
    same bits from a second process, and only the first call falls back. (They were all NaN before.)"""
    _cuda()
    res, errs = {}, {}
    for tag, extra in (("fixed", {"TM_RECV_SPILL_OK": "1"}), ("again", {"TM_RECV_SPILL_OK": "1"}),
                       ("rows", {"TM_CONV_FIXED": "0"})):
        env = python_env(remove=("TM_PROFILE",))
        for k in list(env):
            if k.startswith(("TM_CONV_", "TM_RECV_", "TM_DEBUG", "TM_GRAPH", "TM_DETERMINISTIC")):
                env.pop(k)
        env.update(extra, TM_DETERMINISTIC="1", TM_DEBUG="1")
        if precision == "fp32":
            env.setdefault("TM_CONV_FIXED", "1")
        path = tmp_path / f"cheb_{tag}.npz"
        r = run_python(CHEB_SCRIPT, path, precision, cwd=ROOT, env=env, timeout=1800)
        assert (FIXED in r.stderr) == (tag != "rows"), r.stderr[-2000:]
        res[tag], errs[tag] = dict(np.load(path)), r.stderr
    calls = errs["fixed"].split("CALL ")
    assert OVER in calls[1], errs["fixed"][-2000:]  # (the first call falls back)
    assert all(OVER not in c for c in calls[2:]), errs["fixed"][-2000:]  # (and its convs keep the rows)
    assert OVER not in errs["rows"]
    for k, v in res["fixed"].items():
        assert np.isfinite(v).all(), k
        assert np.array_equal(v, res["again"][k]), k
        assert np.array_equal(v, res["rows"][k]), k


def _mem(err):
    """memory_report per model of a run: {model: (per-edge dE/dH row bytes, fixed-point sum bytes)}"""
    return {w[1]: (int(w[2]), int(w[3])) for w in (line.split() for line in err.splitlines()) if w[:1] == ["MEMREP"]}


def _check_sender(log, mode):
    names = set()
    selected = ("fixed", "atomic", "rows").index(mode)
    for row in log.splitlines():
        fields = row.split()
        if fields[:1] == ["SENDREP"]:
            names.add(fields[1])
            counts = list(map(int, fields[2:]))
            assert len(counts) == 5 and counts.pop(selected) > 0 and not any(counts), row
    assert names == {name + radial for name, radial in NAMES}


def test_recv_k_fp32_fixed_point():
    """#1062. One int64 per component for the opt-in path. Check the allocation
    and the direct, captured and replayed results in two fresh processes."""
    _cuda()
    run = functools.partial(_run, cell="bounded")
    options = {**DET, "TM_CONV_FIXED": "1", "TM_RECV_SPILL_OK": "1"}
    got, err = run("fp32", options)
    assert FIXED in err and "planned but not taken" not in err and OVER not in err, err[-2000:]
    _check_sender(err, "fixed")
    rows, row_log = run("fp32", DET)
    _check_sender(row_log, "rows")
    assert FIXED not in row_log and all(gh and not gx for gh, gx in _mem(row_log).values())
    _close(got, rows, 2e-5)
    again, _ = run("fp32", options, again=True)
    for k, value in got.items():
        assert np.array_equal(value, again[k]), k
        if "/run" in k:
            assert np.array_equal(value, got[k.rsplit("/run", 1)[0]]), k

    _, log64 = run("fp64", {**DET, "TM_RECV_SPILL_OK": "1"})
    mem, mem64 = _mem(err), _mem(log64)
    assert len(mem) == len(NAMES) and mem.keys() == mem64.keys()
    for k, (gh, gx) in mem.items():
        assert gh == 0 and gx > 0 and gx * 2 == mem64[k][1], (k, gh, gx, mem64[k])

    tiled, tile_log = run("fp32", options, 7)
    assert FIXED not in tile_log and all(gh and not gx for gh, gx in _mem(tile_log).values())
    _close(got, tiled, 2e-5)
    _, atomic = run("fp32", {**options, "TM_CONV_ATOMIC": "1"})
    assert FIXED not in atomic
    _check_sender(atomic, "atomic")


def test_recv_k_fp32_dense_attention_retries_on_overflow():
    """Keep the original dense workload. Only attention needs the safe row fallback."""
    _cuda()
    got, log = _run("fp32", {**DET, "TM_CONV_FIXED": "1", "TM_RECV_SPILL_OK": "1"})
    reports = {w[1]: list(map(int, w[2:])) for w in (line.split() for line in log.splitlines())
               if w[:1] == ["SENDREP"]}
    assert OVER in log and reports["att"][2] > 0, log[-2000:]
    assert {name for name, counts in reports.items() if counts[-1]} == {"att"}, reports
    rows, _ = _run("fp32", {**DET, "TM_CONV_FIXED": "0"})
    _close(got, rows, 2e-5)
    for k, value in got.items():
        if k.startswith("att/") and "/run" in k:
            np.testing.assert_array_equal(value, got[k.rsplit("/run", 1)[0]], err_msg=k)


def test_recv_k_fp64_fixed_point_plans_no_rows():
    """#766b: untiled fp64 calls whose convs all take the fixed-point receiver pass hold its sums and no per-edge
    dE/dH rows; TM_CONV_FIXED=0 and tiled calls keep the rows (and no sums), and the plan never disagrees with the
    pass taken. (TM_DETERMINISTIC=1: the fixed point is the deterministic fp64 path.)"""
    _cuda()
    _, err = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"})
    assert FIXED in err and "planned but not taken" not in err, err[-2000:]
    mem = _mem(err)
    assert len(mem) == len(NAMES), mem
    for k, (gh, gx) in mem.items():
        assert gh == 0 and gx > 0, (k, gh, gx)
    _, err_r = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "0"})
    for k, (gh, gx) in _mem(err_r).items():
        assert gh > 0 and gx == 0, (k, gh, gx)
    _, err_t = _run("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"}, 7)
    for k, (gh, gx) in _mem(err_t).items():
        assert gh > 0 and gx == 0, (k, gh, gx)


# Alchemical calls (#748): the default K-form receivers drop dE/dY_00 at compile time; alchemical calls, whose edge
# weights scale Y_00, take a second variant that keeps it (built at the first such call). max_ell 3 (NY 16: dE/dY_00
# in its own reduce) and 2 (NY 9: dE/dr in slot NY), between ordinary calls.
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
for lmax in (2, 3):
    program = export_model(make_model(hidden="8x0e+8x1o", max_ell=lmax, correlation=2, r_max=3.1, seed=5))
    tm = TurboMACE(program, device="cuda", precision=precision)
    al = Alchemical(tm, atoms, reference_element="H", candidates=["H", "C"])
    plain = lambda: tm.compute([atoms])
    for k, v in plain().items():
        out[f"l{lmax}/before/{k}"] = np.asarray(v)
    for i, f in enumerate(([0.35, 0.65], [1.0, 0.0])):
        for k, v in al.compute(f).items():
            out[f"l{lmax}/alch{i}/{k}"] = np.asarray(v)
    for k, v in plain().items():
        out[f"l{lmax}/after/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


@functools.cache
def _alch_child(precision, env_items, again):
    path = os.path.join(_workdir(), f"recv_k_alch_{_digest([precision, env_items, again])}.npz")
    result = run_python(ALCH_SCRIPT, path, precision, cwd=ROOT, env=_env(dict(env_items)), timeout=1800)
    return dict(np.load(path)), result.stderr


def _run_alch(precision, env_extra, again=False):
    return _alch_child(precision, tuple(sorted(env_extra.items())), again)


def test_recv_k_alchemical_variant():
    _cuda()
    got, err = _run_alch("fp32", {})
    assert "alchemical receiver kernels ready" in err, err[-2000:]
    one, err1 = _run_alch("fp32", {"TM_RECV_Y00": "1"})  # one variant that keeps dE/dY_00 for every call
    assert "alchemical receiver kernels ready" not in err1
    ref, _ = _run_alch("fp32", {"TM_RECV_K": "0"})
    ref64, _ = _run_alch("fp64", {"TM_RECV_K": "0"})
    for k in got:
        if "/alch" in k:  # the same generated kernel in both runs
            assert np.array_equal(got[k], one[k]), k
        else:  # ordinary calls are unchanged by the alchemical ones in between
            assert np.array_equal(got[k], got[k.replace("/after/", "/before/")]), k
        scale = max(1.0, float(np.abs(ref64[k]).max()))
        assert np.abs(got[k] - ref[k]).max() <= 2e-5 * scale, (k, float(np.abs(got[k] - ref[k]).max()))
        # no less accurate against fp64 than the previous generator (to rounding)
        e_new = float(np.abs(got[k] - ref64[k]).max())
        e_old = float(np.abs(ref[k] - ref64[k]).max())
        assert e_new <= 2 * e_old + 1e-6 * scale, (k, e_new, e_old)
    # the atomic dE/dH pass of both variants (the default without TM_DETERMINISTIC=1, #757): to rounding
    at, err2 = _run_alch("fp32", {"TM_CONV_ATOMIC": "1"})
    assert "alchemical receiver kernels ready" in err2 and "atomically" in err2, err2[-2000:]
    for k in got:
        scale = max(1.0, float(np.abs(ref64[k]).max()))
        assert np.abs(at[k] - got[k]).max() <= 2e-5 * scale, (k, float(np.abs(at[k] - got[k]).max()))
        e_at = float(np.abs(at[k] - ref64[k]).max())
        assert e_at <= 2 * float(np.abs(ref[k] - ref64[k]).max()) + 1e-6 * scale, (k, e_at)


def test_recv_k_alchemical_variant_fp64():
    """fp64 (#758): the alchemical K-form variant against the previous generator to 1e-11, deterministic with
    TM_DETERMINISTIC=1, and the ordinary calls around the alchemical ones unchanged; the same with atomic dE/dH
    (TM_CONV_ATOMIC=1, the default without TM_DETERMINISTIC=1)."""
    _cuda()
    got, err = _run_alch("fp64", DET)
    assert "alchemical receiver kernels ready, receiver K mode 1" in err, err[-2000:]
    assert "previous generator" not in err, err[-2000:]
    ref, _ = _run_alch("fp64", {"TM_RECV_K": "0"})
    again, _ = _run_alch("fp64", DET, again=True)
    at, err2 = _run_alch("fp64", {"TM_CONV_ATOMIC": "1"})
    assert "atomically" in err2, err2[-2000:]
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/after/" in k:
            assert np.array_equal(got[k], got[k.replace("/after/", "/before/")]), k
        scale = max(1.0, float(np.abs(ref[k]).max()))
        assert np.abs(got[k] - ref[k]).max() <= 1e-11 * scale, (k, float(np.abs(got[k] - ref[k]).max()))
        assert np.abs(at[k] - ref[k]).max() <= 1e-11 * scale, (k, float(np.abs(at[k] - ref[k]).max()))


def test_recv_k_alchemical_fp64_fixed_point():
    """#766b: alchemical fp64 calls take the fixed-point pass of their variant where it does not spill (forced here:
    TM_RECV_SPILL_OK=1), planned before the call, which builds that variant: the previous generator's results to
    1e-11, identical between processes, the ordinary calls around them unchanged."""
    _cuda()
    env = {"TM_DETERMINISTIC": "1", "TM_RECV_SPILL_OK": "1"}
    got, err = _run_alch("fp64", env)
    assert FIXED in err and "planned but not taken" not in err, err[-2000:]
    plans = [line.rsplit(" ", 1)[1] for line in err.splitlines() if line.startswith("choices:")]
    assert plans and set(plans) == {"1"}, plans  # every planned call, alchemical or not, took the fixed point
    ref, _ = _run_alch("fp64", {"TM_DETERMINISTIC": "1", "TM_RECV_K": "0"})
    again, _ = _run_alch("fp64", env, again=True)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/after/" in k:
            assert np.array_equal(got[k], got[k.replace("/after/", "/before/")]), k
        scale = max(1.0, float(np.abs(ref[k]).max()))
        assert np.abs(got[k] - ref[k]).max() <= 1e-11 * scale, (k, float(np.abs(got[k] - ref[k]).max()))
