"""CPU linear layers: the packed-weight kernel (the default in the v3 and v4 builds, TM_LIN_KERNEL=1 forces it)
and the OpenBLAS paths (the default on portable x86-64, TM_LIN_KERNEL=0 forces them).

OpenBLAS: the task loop (TM_LIN_TASKS, default on with more than one thread) against the earlier loop
(TM_LIN_TASKS=0): per-element row ranges, zero/bias tasks for output blocks without a path, the first-writer beta 0
in the backward and, with a domain halo, the 2 n_el element ranges clipped at the owned rows. The task path runs
only with more than one thread (one thread takes the earlier loop), and the switches are read once per process, so
each setting is a fresh process at OMP_NUM_THREADS=4, which runs every case of the file (ALL). The two loops agree bit for bit with the OpenBLAS checked
(0.3.27), but that rests on how the BLAS rounds a row-chunked GEMM, so the test allows rounding-level differences
rather than asserting equality.

Packed kernel: the same cases at 1 and 4 threads must agree bit for bit (each output element has one fixed order
of operations whatever the row split), and agree with OpenBLAS to rounding. Run the file under TM_ISA=base and v3 too:
the model runs use the ISA module of the process. The kernel itself is also checked against a long-double reference
for every row-tile and panel shape, compiled with the flags of each ISA build (tests/native/linear_kernel_test.cpp)."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.isa_helpers import build_native, default_module, isa_params, x86_packed_default

ROOT = Path(__file__).resolve().parents[3]

SCRIPT = r"""
import json, os, sys
import numpy as np
from ase.build import bulk
from support.halo_helpers import _cell, _graphs
from turbomace import _isa, load
from turbomace.lowering import lower
from turbomace.model import TurboMACE
from turbomace.program import Program


def run(prog, mode, table=None):
    out = {}
    for p in ("fp64", "fp32"):
        if mode == "periodic":
            at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: several 16-row chunks per element
            rng = np.random.default_rng(5)
            at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
            at.rattle(0.08, seed=5)
            tm = load(prog, precision=p)
            res = tm.compute([at])
            if table is not None:
                used = {k.split()[-1] for k, v in tm.engine.memory_report().items() if k.startswith("radial ") and v}
                assert used == {table}, (p, table, used)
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
    return out


result = {"isa": _isa.name}
for name, mode, path in json.loads(sys.argv[1]):
    compare_tables = name == "att" and os.environ.get("TM_LIN_KERNEL") == "0"
    result["%s|%s" % (name, mode)] = run(Program.load(path), mode, "bspline" if compare_tables else None)
    if compare_tables:
        # Keep the original cubic comparison alongside the new default.
        # TM_BSPLINE is read at each build, so reuse this process and export.
        os.environ["TM_BSPLINE"] = "0"
        result["att_cubic|%s" % mode] = run(Program.load(path), mode, "cubic")
        del os.environ["TM_BSPLINE"]
print("@@" + json.dumps(result))
"""

CASES = [("hidden_l2", "periodic"), ("bias_readout_multihead", "periodic"), ("residual", "halo")]
FIXED_NAMES = ["residual", "nonlinear", "three_layers", "att", "att_mixed"]
ALL = tuple(CASES + [(n, "periodic") for n in FIXED_NAMES])  # every child runs every case

_RUNS = {}


def _run(env_add, threads="4"):
    """One fresh process per setting, running every case: {(name, mode): result, "isa": module}. A setting several
    tests use is run once per worker process."""
    from support.ab_runner import IMPORT_TURBOMACE, model_file

    key = (tuple(sorted(env_add.items())), threads)
    if key not in _RUNS:
        env = python_env(dict(env_add, OMP_NUM_THREADS=threads),
                         remove=("TM_LIN_TASKS", "TM_LIN_KERNEL", "TM_LIN_FIXED", "TM_BSPLINE", "TM_XTABLE",
                                 "TM_PROFILE", "TM_SKIP_GHOSTS"))
        r = run_python(IMPORT_TURBOMACE + SCRIPT, json.dumps([(n, m, model_file(n)) for n, m in ALL]), env=env)
        out = json.loads(r.stdout.split("@@", 1)[1])
        _RUNS[key] = {tuple(k.split("|")) if k != "isa" else k: v for k, v in out.items()}
    return _RUNS[key]


def _close(out, ref, where):
    for p, rel in (("fp64", 1e-12), ("fp32", 1e-6)):
        for key in ref[p]:
            x, y = np.asarray(out[p][key]), np.asarray(ref[p][key])
            assert x.shape == y.shape, (where, p, key)
            # OpenBLAS rounds different row splits differently. At four threads the nonlinear model's fp32
            # forces differ by 1.63e-6 relative on an i7-14700KF and EPYC 7763. The fixed split is bitwise
            # identical at 1, 4 and 16 threads, checked separately below (#740).
            rtol = 2e-6 if where == ("nonlinear", "split") and (p, key) == ("fp32", "forces") else rel
            if where == ("att", "split") and (p, key) == ("fp32", "forces"):
                # With B-splines, Zen/Haswell OpenBLAS reaches 1.083e-6 in the largest
                # component but 7.06e-7 over the force array. Bound both. The cubic
                # case keeps its original component limit and both paths must repeat exactly.
                assert np.linalg.norm(x - y) <= rel * np.linalg.norm(y), (where, p, key)
                rtol = 1.2e-6
            err = np.abs(x - y).max()
            assert err <= rtol * max(1.0, np.abs(y).max()), (where, p, key, err)


def test_cpu_linear_tasks_match_earlier_loop():
    # the per-thread-count split (TM_LIN_FIXED=0), where TM_LIN_TASKS chooses the loop
    ref = _run({"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0", "TM_LIN_TASKS": "0"})
    out = _run({"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0"})
    for case in CASES:
        _close(out[case], ref[case], case)


def test_cpu_linear_openblas_same_bits_at_any_thread_count():
    """TM_LIN_FIXED (default): the OpenBLAS path cuts its tasks from the row layout only and runs every GEMM call inside
    a parallel region, so a 216-atom cell gives the same bits at 1, 4 and 16 threads, fp64 and fp32 (with the
    per-thread split, TM_LIN_FIXED=0, the last bits changed with the thread count at this size). TM_LIN_KERNEL=0 forces
    OpenBLAS in every ISA module (run the file under TM_ISA=base on a portable build). Agrees with TM_LIN_FIXED=0 to
    rounding."""
    by_threads = {t: _run({"TM_LIN_KERNEL": "0"}, threads=t) for t in ("1", "4", "16")}
    split = _run({"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0"})
    for name in (*FIXED_NAMES, "att_cubic"):
        case = (name, "periodic")
        for t in ("4", "16"):
            for p in ("fp64", "fp32"):
                for key in by_threads["1"][case][p]:
                    assert np.asarray(by_threads[t][case][p][key]).tobytes() == \
                        np.asarray(by_threads["1"][case][p][key]).tobytes(), (name, t, p, key)
        _close(by_threads["4"][case], split[case], (name, "split"))


def test_cpu_linear_kernel_same_bits_at_any_thread_count():
    # TM_LIN_KERNEL=1: the kernel is tested in every ISA build, also where OpenBLAS is the default (base)
    by_threads = {t: _run({"TM_LIN_KERNEL": "1"}, threads=t) for t in ("1", "4")}
    openblas = _run({"TM_LIN_KERNEL": "0"})
    for case in CASES:
        for p in ("fp64", "fp32"):
            for key in by_threads["1"][case][p]:
                assert np.array_equal(np.asarray(by_threads["4"][case][p][key]),
                                      np.asarray(by_threads["1"][case][p][key])), (case, p, key)
        _close(by_threads["4"][case], openblas[case], case + ("openblas",))


# Default of TM_LIN_KERNEL per ISA build (ops_basic.cpp, kKernelDefault): the kernel where it was measured to be faster
# and as accurate as OpenBLAS. The portable x86-64 build keeps OpenBLAS. Without FMA the kernel raises the fp32
# agnesi_zbl stress error against mace-torch from 3.9e-7 to 1.05e-6, over the parity limit of 1e-6. Linux arm64 builds
# default to the kernel. Apple arm64 keeps Accelerate. Change it only with new measurements.
_LINUX_ARM64 = sys.platform.startswith("linux") and platform.machine() in ("aarch64", "arm64")


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_linear_kernel_default_per_isa_build(isa):
    """The unset switch gives the same bits as TM_LIN_KERNEL=1 where the kernel is the default and as =0 where
    OpenBLAS is, and the two paths differ on this case (so the comparison can tell them apart)."""
    from turbomace import _isa

    # the default module without TM_ISA, so these runs are the ones the other tests make
    pick = {} if isa == default_module() and "TM_ISA" not in os.environ else {"TM_ISA": isa}
    default, on, off = (_run(dict(pick, **k)) for k in ({}, {"TM_LIN_KERNEL": "1"}, {"TM_LIN_KERNEL": "0"}))
    assert default["isa"] == isa, (default["isa"], isa)
    case = ("residual", "periodic")
    default, on, off = default[case], on[case], off[case]
    same = lambda a, b: all(np.array_equal(np.asarray(a[p][k]), np.asarray(b[p][k])) for p in ("fp64", "fp32")
                            for k in a[p])
    assert not same(on, off), "the kernel and OpenBLAS gave the same bits: the test cannot tell the default"

    # Only the compiler target determines which vector instructions are available in this module.
    name, module = _isa.select(isa)
    assert name == isa
    features = set(module.cpu_compile_features)
    if isa == "base":
        build = json.loads(module.build_info_json)
        if build["isa_variants"] and not build["native"]:
            assert not features.intersection({"avx2", "avx512f", "fma"}), "the fallback must stay portable"
        expected = _LINUX_ARM64 or x86_packed_default(isa)
    else:
        assert {"fma", "avx512f" if isa == "v4" else "avx2"} <= features
        expected = True
    assert same(default, on if expected else off), (isa, features, expected)


@pytest.mark.parametrize("isa", isa_params(compiled=True))
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_linear_kernel_native(tmp_path, precision, isa):
    """Every row-tile and panel shape of lin::gemm (linear_kernel.hpp) against a long-double reference, with zero to
    three sources, with and without bias and accumulation, and the bit identity of the same rows split into calls in
    other ways. Compiled with the flags of each ISA build; a build this CPU or compiler does not support is
    skipped."""
    exe = build_native(tmp_path, "linear_kernel_test.cpp", isa,
                       [*(["-DTM_CPU_F32"] if precision == "fp32" else []), f"-I{ROOT / 'cpp/src/cpu'}"], std="gnu++20")
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failures" in result.stdout, result.stdout
