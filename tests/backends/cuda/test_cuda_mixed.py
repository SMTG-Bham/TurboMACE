"""Mixed precision (precision="mixed", #746): the float32 CUDA engine with split-fp16 tensor-core linears, the basis
conv path at every size and an fp64 energy sum. It must load (engine.mixed), stay within its error bound of fp64, be
deterministic under TM_DETERMINISTIC=1 (separate processes), give the same bits with and without CUDA-graph replay,
and differ from plain fp32 (its kernels ran). Environment switches are read when the engine is made, so each
configuration runs in a fresh subprocess (cached per configuration for the module)."""

import functools
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

_CHILD = """
import sys, dataclasses, numpy as np
sys.path.insert(0, {tests!r})
from ase.build import bulk
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
from turbomace.export.mace_export import export_model
out = []
rng = np.random.default_rng(0)
base = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
base.rattle(0.15, seed=1)
for name in {variants!r}:
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    assert tm.precision == {precision!r} and tm.engine.mixed == ({precision!r} == "mixed")
    g, cells, pbcs = build_graph([base], tm.r_max, tm.species_of)
    g = dataclasses.replace(g, version=next_graph_version())
    for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        out.append(np.concatenate([np.ravel(r[k]) for k in ("energy", "forces", "dE_dstrain")]))
np.save({out!r}, np.stack(out))
"""

VARIANTS = ("corr4", "hidden_l2", "bias_readout_multihead")
_REMOVE = ("TM_PROFILE", "TM_LIN_SMALL_N", "TM_LIN_BIG", "TM_LIN_BIG_BN", "TM_LIN_BIG_N", "TM_LIN_BIG_SUM",
           "TM_LIN_COMPOSE", "TM_LIN_EMBED", "TM_FUSE", "TM_MX_LIN", "TM_MX_BN", "TM_MX_E64", "TM_MX_BASIS_MIN",
           "TM_CONV_BASIS", "TM_CONV_BASIS_MIN", "TM_LIN_TC", "TM_DETERMINISTIC", "TM_GRAPH", "TM_MX_H16",
           "TM_MX_BFWD", "TM_MX_FIX", "TM_MX_BBWD", "TM_MX_K32", "TM_FWD_CPT", "TM_CONV_BASIS_FOLD", "TM_CONV_BASIS_ELEM", "TM_LIN_COMPOSE_DIV")


@functools.cache
def _run_cached(precision, env_items, variants):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(dict(env_items), remove=_REMOVE)
        run_python(_CHILD.format(tests=tests, precision=precision, variants=list(variants), out=out), env=env,
                   options=("-W", "ignore"))
        return np.load(out)


def _run(precision, env=None, variants=VARIANTS):
    return _run_cached(precision, tuple(sorted((env or {}).items())), variants)


# the small graph (216 nodes) takes the small-row kernel by default: TM_LIN_TC=1 puts every linear on the mixed one
_FORCED = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "1"}
# the compact fp16 spline rows of the layer convs' forward and K-form receivers (the default, 2: the forward only)
_H16 = {"TM_MX_H16": "1"}
# the split-fp16 linears' row scales and fragments per 32-wide K chunk (the default), with the tables and forced linears
_K32 = {"TM_MX_K32": "1", "TM_MX_H16": "1", "TM_LIN_SMALL": "0", "TM_LIN_TC": "1"}
# the opt-outs: per-16 K chunks and the float32 spline table everywhere (the bits before the defaults changed)
_OLD = {"TM_MX_K32": "0", "TM_MX_H16": "0"}


def _rel(a, ref):  # per run and quantity: |a - ref| relative to the largest |ref| of that quantity
    return np.abs(a - ref).max() / max(np.abs(ref).max(), 1e-30)


@pytest.mark.parametrize("env", [{}, _FORCED, _H16, {"TM_MX_H16": "2"}, _K32, _OLD, {**_OLD, **_FORCED}],
                         ids=["default", "forced", "fp16_tables", "fp16_tables_forward", "k32", "k16_f32_tables",
                              "k16_f32_tables_forced"])
def test_mixed_error_bound(env):
    ref = _run("fp64", {"TM_GRAPH": "0"})
    mixed = _run("mixed", {**env, "TM_GRAPH": "0"})
    n = 216
    for run in range(len(ref)):
        e, f, s = (lambda r: (r[:1], r[1:1 + 3 * n], r[1 + 3 * n:]))(ref[run])
        em, fm, sm = (lambda r: (r[:1], r[1:1 + 3 * n], r[1 + 3 * n:]))(mixed[run])
        assert abs(em[0] - e[0]) / n <= 1e-6, (run, abs(em[0] - e[0]) / n)
        assert _rel(fm, f) <= 2e-5, (run, _rel(fm, f))
        assert _rel(sm, s) <= 2e-5, (run, _rel(sm, s))


def test_mixed_kernels_ran():
    plain = _run("fp32", {**_FORCED, "TM_LIN_TC": "0", "TM_GRAPH": "0"})
    mixed = _run("mixed", {**_FORCED, "TM_GRAPH": "0"})
    assert not np.array_equal(plain, mixed)


def test_mixed_fp16_tables_ran():
    plain = _run("mixed", {"TM_MX_H16": "0", "TM_DETERMINISTIC": "1", "TM_GRAPH": "0"})
    for h in ("1", "2"):  # (2, the default: the forward; 1: and the K-form receivers)
        h16 = _run("mixed", {"TM_MX_H16": h, "TM_DETERMINISTIC": "1", "TM_GRAPH": "0"})
        assert not np.array_equal(plain, h16), h
    assert np.array_equal(_run("mixed", {"TM_DETERMINISTIC": "1", "TM_GRAPH": "0"}),
                          _run("mixed", {"TM_MX_H16": "2", "TM_DETERMINISTIC": "1", "TM_GRAPH": "0"}))


@pytest.mark.parametrize("env", [{}, _FORCED, _H16, _K32, _OLD], ids=["default", "forced", "fp16_tables", "k32",
                                                                      "k16_f32_tables"])
def test_mixed_deterministic_and_graph_replay(env):
    eager = _run("mixed", {**env, "TM_DETERMINISTIC": "1", "TM_GRAPH": "0"})
    again = _run("mixed", {**env, "TM_DETERMINISTIC": "1", "TM_GRAPH": "0", "TM_MX_BN": "0"})  # another process
    graph = _run("mixed", {**env, "TM_DETERMINISTIC": "1", "TM_GRAPH": "1"})
    assert np.array_equal(eager, again)
    assert np.array_equal(eager, graph)


def test_mixed_k32_ran():
    """TM_MX_K32=1 (the default) takes the 32-wide K steps (other bits than the k16 ones, TM_MX_K32=0); TM_FWD_CPT=1
    against the compact rows' default of two channels per thread: the same sums up to the edge split of small graphs
    (J warps per node)."""
    k16 = _run("mixed", {**_FORCED, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_MX_K32": "0"})
    k32 = _run("mixed", {**_FORCED, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_MX_K32": "1"})
    assert not np.array_equal(k16, k32)
    assert np.array_equal(k32, _run("mixed", {**_FORCED, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1"}))
    c2 = _run("mixed", {**_H16, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1"})
    c1 = _run("mixed", {**_H16, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_FWD_CPT": "1"})
    for run in range(len(c1)):
        assert _rel(c2[run], c1[run]) <= 1e-6, (run, _rel(c2[run], c1[run]))


def test_mixed_tile_width_same_bits():
    """The 64- and 128-column tiles sum each output in the same order: the same bits."""
    a = _run("mixed", {**_FORCED, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_MX_BN": "64"})
    b = _run("mixed", {**_FORCED, "TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_MX_BN": "128"})
    assert np.array_equal(a, b)


@pytest.mark.parametrize("env", [{}, _H16], ids=["default", "fp16_tables"])
def test_mixed_engine_switch(env):
    """engine.mixed can be set on the float32 engine and back (plain fp32 again: its bits), not on the fp64 one; a
    new element set in mixed precision (new radial tables; fp16_tables: their compact rows again) stays within the
    bound of fp64."""
    tests = str(Path(__file__).resolve().parents[2])
    src = f"""
import sys, dataclasses, numpy as np
sys.path.insert(0, {tests!r})
from ase.build import bulk
from support.helpers import make_model
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
from turbomace.export.mace_export import export_model
prog = export_model(make_model(seed=3))
a = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
a.rattle(0.1, seed=2)
tm = load(prog, device="cuda", precision="fp32")
g, cells, pbcs = build_graph([a], tm.r_max, tm.species_of)
def run():
    gg = dataclasses.replace(g, version=next_graph_version())
    return tm.compute_graph(gg, cells=cells, pbc=pbcs)["forces"].copy()
f0 = run()
tm.engine.mixed = True
f1 = run()
tm.engine.mixed = False
f2 = run()
assert not np.array_equal(f0, f1) and np.array_equal(f0, f2)
t64 = load(prog, device="cuda", precision="fp64")
b = a.copy()
b.set_atomic_numbers(np.random.default_rng(4).choice([1, 6, 8], size=len(b)))
tm.engine.mixed = True
for t in (tm, t64):
    gb, cb, pb = build_graph([b], t.r_max, t.species_of)
    gb = dataclasses.replace(gb, version=next_graph_version())
    if t is tm:
        fm = t.compute_graph(gb, cells=cb, pbc=pb)["forces"].copy()
    else:
        fr = t.compute_graph(gb, cells=cb, pbc=pb)["forces"].copy()
err = np.abs(fm - fr).max() / np.abs(fr).max()
assert err <= 2e-5, err
try:
    t64.engine.mixed = True
    raise SystemExit("fp64 engine accepted mixed")
except ValueError:
    pass
"""
    run_python(src, env=python_env({"TM_LIN_SMALL": "0", "TM_LIN_TC": "1", "TM_DETERMINISTIC": "1", **env},
                                   remove=_REMOVE), options=("-W", "ignore"))


_DENSITY = r"""
import sys
import numpy as np
import torch
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
torch.set_default_dtype(torch.float64)
channels = int(sys.argv[2])
prog = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                               first_block="RealAgnosticDensityInteractionBlock", hidden=f"{channels}x0e+{channels}x1o",
                               radial_MLP=(16, 16) if channels == 32 else (64, 64, 64),
                               distance_transform="Agnesi", pair_repulsion=True))
out = {}
for precision in ("fp64", "mixed", "fp32"):
    tm = load(prog, device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 40, tm.r_max, tm.species_of)  # 880 nodes of H, C and O
    for k, v in tm.compute_graph(g, forces=True, virial=True).items():
        out[f"{precision}/{k}"] = np.asarray(v, dtype=np.float64)
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("channels", [32, 128])
def test_mixed_density_blocks_multi_element(tmp_path, channels):
    """MACE-MPA-0's density blocks (the first message linear composed into its per-element skip linear, which the
    conv basis folds in, G per receiver element: TM_CONV_BASIS_ELEM) in mixed precision on a graph of three elements:
    each element's nodes take the split-fp16 basis products with their own element's G. (They took the first
    element's for every node: MACE-MPA-0 forces off by up to 1.8x their size, #746.)"""
    path = tmp_path / "density.npz"
    env = python_env({"TM_DEBUG": "1", "TM_MX_BASIS_MIN": "1", "TM_CONV_BASIS_FOLD": "1"}, remove=_REMOVE)
    r = run_python(_DENSITY, path, str(channels), cwd=ROOT, env=env, timeout=1800, options=("-W", "ignore"))
    assert r.stderr.count(", per element)") >= 3  # Includes partial fp32 and mixed projection tiles.
    res = dict(np.load(path))
    keys = [k[len("fp64/"):] for k in res if k.startswith("fp64/")]
    assert "forces" in keys and "energy" in keys
    for k in keys:
        for precision in ("mixed", "fp32"):
            err = _rel(res[f"{precision}/{k}"], res[f"fp64/{k}"])
            assert err <= 2e-5, (precision, k, err)


_MIXED_LARGE = """
import sys
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
prog = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(6, 14),
                               r_max=6.0, radial_MLP=(64, 64, 64)))
tm = load(prog, device="cuda", precision="mixed")
result = {}
for index, repeat in enumerate((4, 8, 4)):
    # The dense cell exceeds one 74-edge receiver window. An isolated
    # atom gives an empty row and leaves a partial final block.
    atoms = bulk("Si", "diamond", a=4.5, cubic=True) * repeat
    atoms.numbers[::3] = 6
    atoms.rattle(0.05, seed=9)
    isolated = Atoms("Si", cell=[20, 20, 20])
    graph, _, _ = build_graph([atoms, isolated], tm.r_max + 0.2, tm.species_of)
    assert np.max(np.bincount(graph.receiver)) > 74
    dg = tm.device_graph(graph)
    for step in range(3):
        x = graph.positions.copy()
        x[0, 0] += step * 0.0001
        dg.positions = x
        out = tm.compute_graph(dg, forces=True, virial=True)
        np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
        for key, value in out.items():
            assert np.isfinite(value).all()
            result[f"{index}/{step}/{key}"] = value
np.savez(sys.argv[1], **result)
"""


@pytest.mark.parametrize("options", [
    pytest.param({}, id="ordered"),
    pytest.param({"TM_CONV_ORDER": "0"}, id="unordered"),
    pytest.param({"TM_CONV_LOC": "0"}, id="no-locations"),
    pytest.param({"TM_FWD_STAGE": "1"}, id="forced-staging"),
    # (B-spline tables leave the first layer to the general convolution, whose number of partial sums per atom follows
    # TM_FWD_CPT)
    pytest.param({"TM_BSPLINE": "1", "TM_FWD_J": "1"}, id="bspline"),
])
def test_mixed_large_graph_dispatch(tmp_path, options):
    """Exercise mixed receiver windows and large forward dispatch across graph recapture."""
    cases = {"ref": {"TM_RECV_STAGE": "64", "TM_FWD_CPT": "2"}, "auto": {}}
    if not options:
        cases["atomic"] = {"TM_DETERMINISTIC": "0", "TM_CONV_ATOMIC": "1"}
    for name, overrides in cases.items():
        # Keep the same edge order on both sides of the deterministic comparison.
        env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", **options, **overrides},
                         remove=(*_REMOVE, "TM_RECV_STAGE", "TM_FWD_J", "TM_FWD_JW", "TM_FWD_STAGE",
                                 "TM_CONV_FWD_BOUNDS", "TM_CONV_ATOMIC", "TM_JIT", "TM_CONV_LOC", "TM_CONV_ORDER",
                                 "TM_BSPLINE"))
        run_python(_MIXED_LARGE, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
    with np.load(tmp_path / "ref.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        for key in ref.files:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    if options:
        return
    with np.load(tmp_path / "ref.npz") as ref, np.load(tmp_path / "atomic.npz") as got:
        for key in ref.files:
            scale = max(1.0, np.abs(ref[key]).max())
            assert np.abs(got[key] - ref[key]).max() <= 2e-5 * scale, key


_MIXED_REUSE = """
import sys
import numpy as np
import torch
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
model = make_model(seed=9, zs=(14,), r_max=6.0)
tm = load(export_model(model), device="cuda", precision="mixed")
a = bulk("Si", "diamond", a=5.43, cubic=True) * 7
a.rattle(0.02, seed=5)
out = {}
for g in range(2):
    graph, _, _ = build_graph([a], tm.r_max + 0.2, tm.species_of)
    dg = tm.device_graph(graph)
    for i in range(6):
        print(f"step {g} {i}", file=sys.stderr, flush=True)
        dg.positions = graph.positions.copy()
        dg.positions[1, 0] += 0.001 * i
        result = tm.compute_graph(dg, forces=True, virial=True)
        for key, value in result.items():
            out[f"{g}/{i}/{key}"] = value
    a.positions[[2, 3]] = a.positions[[3, 2]]
np.savez(sys.argv[1], **out)
"""


def test_mixed_replay_after_reuse(tmp_path):
    """Wait for a stable resident graph, then capture it and reset on a rebuild."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or torch.cuda.get_device_properties(0).multi_processor_count < 77:
        pytest.skip("SM100 mixed replay window")
    for name, overrides in (("default", {}), ("limit", {"TM_GRAPH_MAX": "1280"})):
        env = python_env({"TM_DETERMINISTIC": "1", "TM_DEBUG": "1", **overrides},
                         remove=(*_REMOVE, "TM_GRAPH_MAX", "TM_STATIC_IO", "TM_SIO_EDGES"))
        log = run_python(_MIXED_REUSE, tmp_path / f"{name}.npz", cwd=ROOT, env=env).stderr
        for g in range(2):
            for i in range(5):
                segment = log.split(f"step {g} {i}\n", 1)[1].split(f"step {g} {i + 1}\n", 1)[0]
                assert ("static io 1)" in segment) == (name == "default" and i == 4), segment
    with np.load(tmp_path / "default.npz") as got, np.load(tmp_path / "limit.npz") as ref:
        for key in ref:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)


_WIDE_LINEAR = """
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

tm = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
# Enough rows for at least two 128-column blocks per SM even for scalars.
# The final row tile is partial and the two species have unequal counts.
atoms = bulk("Si", "diamond", a=8.5, cubic=True) * (17, 17, 17)
atoms.numbers[::3] = 6
del atoms[0]
atoms.rattle(0.03, seed=9)
graph, _, _ = build_graph([atoms], tm.r_max + 0.1, tm.species_of)
dg = tm.device_graph(graph, repeated=False)
out = {}
for step in range(3):
    dg.positions = graph.positions.copy()
    dg.positions[0, 0] += step * 0.001
    for key, value in tm.compute_graph(dg, forces=True, virial=True).items():
        assert np.isfinite(value).all()
        out[f"{step}/{key}"] = value.copy()
np.savez(sys.argv[1], **out)
"""


def test_mixed_wide_linear(tmp_path):
    """Compare automatic 128-channel specialisation with general mixed products."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0")
    # TM_MX_BN also disables the compensated scalar/vector projection on
    # multispecies graphs. Keep both runs on split FP16 so only the kernel
    # specialisation changes. Inherited tuning can bypass it on both sides.
    controls = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_")))
    common = {"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", "TM_SM100_MIXED_PROJECTION": "0", "TM_DEBUG": "1"}
    for name, overrides in (("auto", {}), ("general", {"TM_MX_BN": "128"})):
        env = python_env({**common, **overrides}, remove=(*_REMOVE, *controls))
        child = run_python(_WIDE_LINEAR, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
        assert "SM100 mixed projection 3xTF32" not in child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "general.npz") as ref:
        assert got.files == ref.files
        for key in ref:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
