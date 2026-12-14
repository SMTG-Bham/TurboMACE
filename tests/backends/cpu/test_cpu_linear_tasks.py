"""CPU linear layers: the packed-weight kernel (the default in the v3 and v4 builds, TM_LIN_KERNEL=1 forces it)
and the OpenBLAS paths (the default in the base build, TM_LIN_KERNEL=0 forces them).

OpenBLAS: the task loop (TM_LIN_TASKS, default on with more than one thread) against the earlier loop
(TM_LIN_TASKS=0): per-element row ranges, zero/bias tasks for output blocks without a path, the first-writer beta 0
in the backward and, with a domain halo, the 2 n_el element ranges clipped at the owned rows. The task path runs
only with more than one thread (one thread takes the earlier loop), and the switches are read once per process, so
each run is a fresh process at OMP_NUM_THREADS=4. The two loops agree bit for bit with the OpenBLAS checked
(0.3.27), but that rests on how the BLAS rounds a row-chunked GEMM, so the test allows rounding-level differences
rather than asserting equality.

Packed kernel: the same cases at 1 and 4 threads must agree bit for bit (each output element has one fixed order
of operations whatever the row split), and agree with OpenBLAS to rounding. Run the file under TM_ISA=base and v3 too:
the model runs use the ISA module of the process. The kernel itself is also checked against a long-double reference
for every row-tile and panel shape, compiled with the flags of each ISA build (tests/native/linear_kernel_test.cpp)."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

ROOT = Path(__file__).resolve().parents[3]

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
out["isa"] = _isa.name
print("@@" + json.dumps(out))
"""


_RUNS = {}


def _run(name, mode, env_add, threads="4"):
    """One fresh process per (case, settings); a run several tests use is made once per module."""
    key = (name, mode, tuple(sorted(env_add.items())), threads)
    if key not in _RUNS:
        env = python_env(dict(env_add, OMP_NUM_THREADS=threads),
                         remove=("TM_LIN_TASKS", "TM_LIN_KERNEL", "TM_LIN_FIXED", "TM_PROFILE", "TM_SKIP_GHOSTS"))
        r = run_python(SCRIPT, name, mode, env=env)
        _RUNS[key] = json.loads(r.stdout.split("@@", 1)[1])
    return _RUNS[key]


def _close(out, ref, where):
    for p, rel in (("fp64", 1e-12), ("fp32", 1e-6)):
        for key in ref[p]:
            x, y = np.asarray(out[p][key]), np.asarray(ref[p][key])
            assert x.shape == y.shape, (where, p, key)
            assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (where, p, key, np.abs(x - y).max())


CASES = [("hidden_l2", "periodic"), ("bias_readout_multihead", "periodic"), ("residual", "halo")]


@pytest.mark.parametrize("name,mode", CASES)
def test_cpu_linear_tasks_match_earlier_loop(name, mode):
    # the per-thread-count split (TM_LIN_FIXED=0), where TM_LIN_TASKS chooses the loop
    ref = _run(name, mode, {"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0", "TM_LIN_TASKS": "0"})
    out = _run(name, mode, {"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0"})
    _close(out, ref, (name, mode))


FIXED_NAMES = ["residual", "nonlinear", "three_layers", "att", "att_mixed"]


@pytest.mark.parametrize("name", FIXED_NAMES)
def test_cpu_linear_openblas_same_bits_at_any_thread_count(name):
    """TM_LIN_FIXED (default): the OpenBLAS path cuts its tasks from the row layout only and runs every GEMM call inside
    a parallel region, so a 216-atom cell gives the same bits at 1, 4 and 16 threads, fp64 and fp32 (with the
    per-thread split, TM_LIN_FIXED=0, the last bits changed with the thread count at this size). TM_LIN_KERNEL=0 forces
    OpenBLAS in every ISA module (run the file under TM_ISA=base, its default there). Agrees with TM_LIN_FIXED=0 to
    rounding."""
    by_threads = {t: _run(name, "periodic", {"TM_LIN_KERNEL": "0"}, threads=t) for t in ("1", "4", "16")}
    for t in ("4", "16"):
        for p in ("fp64", "fp32"):
            for key in by_threads["1"][p]:
                assert np.asarray(by_threads[t][p][key]).tobytes() == np.asarray(by_threads["1"][p][key]).tobytes(), \
                    (name, t, p, key)
    _close(by_threads["4"], _run(name, "periodic", {"TM_LIN_KERNEL": "0", "TM_LIN_FIXED": "0"}), (name, "split"))


@pytest.mark.parametrize("name,mode", CASES)
def test_cpu_linear_kernel_same_bits_at_any_thread_count(name, mode):
    # TM_LIN_KERNEL=1: the kernel is tested in every ISA build, also where OpenBLAS is the default (base)
    by_threads = {t: _run(name, mode, {"TM_LIN_KERNEL": "1"}, threads=t) for t in ("1", "4")}
    for p in ("fp64", "fp32"):
        for key in by_threads["1"][p]:
            assert np.array_equal(np.asarray(by_threads["4"][p][key]), np.asarray(by_threads["1"][p][key])), \
                (name, mode, p, key)
    _close(by_threads["4"], _run(name, mode, {"TM_LIN_KERNEL": "0"}), (name, mode, "openblas"))


# Default of TM_LIN_KERNEL per ISA build (ops_basic.cpp, kKernelDefault): the kernel where it was measured to be faster
# and as accurate as OpenBLAS, OpenBLAS in the base build (no FMA: fp32 agnesi_zbl stress against mace-torch 3.9e-7 ->
# 1.05e-6 with the kernel, the parity limit 1e-6). Linux arm64 builds (one "base" module) default to the kernel; Apple
# arm64 keeps Accelerate. Change it only with new measurements.
_LINUX_ARM64 = sys.platform.startswith("linux") and platform.machine() in ("aarch64", "arm64")
KERNEL_DEFAULT = {"base": _LINUX_ARM64, "v3": True, "v4": True}


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
def test_cpu_linear_kernel_default_per_isa_build(isa):
    """The unset switch gives the same bits as TM_LIN_KERNEL=1 where the kernel is the default and as =0 where
    OpenBLAS is, and the two paths differ on this case (so the comparison can tell them apart)."""
    default = _run("residual", "periodic", {"TM_ISA": isa})
    if default["isa"] != isa:
        pytest.skip(f"the {isa} module does not run on this CPU or was not built")
    on = _run("residual", "periodic", {"TM_ISA": isa, "TM_LIN_KERNEL": "1"})
    off = _run("residual", "periodic", {"TM_ISA": isa, "TM_LIN_KERNEL": "0"})
    same = lambda a, b: all(np.array_equal(np.asarray(a[p][k]), np.asarray(b[p][k])) for p in ("fp64", "fp32")
                            for k in a[p])
    assert not same(on, off), "the kernel and OpenBLAS gave the same bits: the test cannot tell the default"
    assert same(default, on if KERNEL_DEFAULT[isa] else off), (isa, KERNEL_DEFAULT[isa])


ISA_FLAGS = {"base": [], "v3": ["-march=x86-64-v3", "-mprefer-vector-width=256"],
             "v4": ["-march=x86-64-v4", "-mprefer-vector-width=256"]}
ISA_CPU = {"base": set(), "v3": {"avx2", "fma", "bmi2"}, "v4": {"avx512f", "avx512bw", "avx512dq", "avx512vl"}}


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_linear_kernel_native(tmp_path, precision, isa):
    """Every row-tile and panel shape of lin::gemm (linear_kernel.hpp) against a long-double reference, with zero to
    three sources, with and without bias and accumulation, and the bit identity of the same rows split into calls in
    other ways. Compiled with the flags of each ISA build; a build this CPU or compiler does not support is
    skipped."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    if isa != "base":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = set(next(line for line in f if line.startswith("flags")).split())
        except (OSError, StopIteration):
            pytest.skip("no x86 CPU flags to check")
        if not ISA_CPU[isa] <= cpu:
            pytest.skip(f"this CPU does not run x86-64-{isa} code")
    exe = tmp_path / "linear_kernel_test"
    command = [compiler, "-std=gnu++20", "-O3", "-Wall", *ISA_FLAGS[isa],
               *(["-DTM_CPU_F32"] if precision == "fp32" else []),
               f"-I{ROOT / 'cpp/include'}", f"-I{ROOT / 'cpp/src/cpu'}",
               str(ROOT / "tests/native/linear_kernel_test.cpp"), "-o", str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if build.returncode != 0 and isa != "base" and "-march" in build.stderr:
        pytest.skip(f"the compiler does not know -march=x86-64-{isa}")
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert " 0 failures" in result.stdout, result.stdout
