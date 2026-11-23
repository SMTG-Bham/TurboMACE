"""CPU threads (#314): the BLAS stays single-threaded inside engine calls, and a model's own thread count.

Oversubscription: a fresh process runs a model whose calls go through the BLAS (exact radial MLP, TM_LIN_KERNEL=0)
with T OpenMP threads (up to 16, as many as this process may use) and the BLAS's own thread variables unset, while a
Python thread counts the process's threads in /proc/self/task. The engine's OpenMP team adds T - 1 threads; a BLAS
that starts threads of its own inside the engine's (MKL's Intel threading layer under GNU OpenMP, a pthreads BLIS or
OpenBLAS) adds up to T (T - 1) more. Run this file against each BLAS build to check that build (the per-BLAS job of
#314 does it for OpenBLAS, MKL with both threading layers, BLIS and FlexiBLAS).

Thread-count API (TurboMACE.num_threads, Engine.num_threads): a model set to n threads in a process started with
OMP_NUM_THREADS=1 gives the same bits as the default in a process started with OMP_NUM_THREADS=n, the calling
thread's OpenMP setting and the BLAS's thread count are restored after each call, and 0 keeps OMP_NUM_THREADS."""

import json
import os
import sys

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/task is Linux only")

BLAS_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "GOTO_NUM_THREADS",
             "FLEXIBLAS_NUM_THREADS")

SCRIPT = r"""
import json, os, sys, threading, time
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import _core, _isa, load
from turbomace.export.mace_export import export_model

mode, precision, engine_threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
prog = export_model(make_model())
at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: GEMMs of 128 rows and more
rng = np.random.default_rng(3)
at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
at.rattle(0.05, seed=3)
tm = load(prog, radial="exact", precision=precision)
if engine_threads >= 0:
    tm.num_threads = engine_threads
ntask = lambda: len(os.listdir("/proc/self/task"))
out = {"isa": _isa.name, "omp_before": _isa.cpu.num_threads(), "blas_before": _isa.cpu.blas_info()}
if mode == "count":
    peak, stop = [0], threading.Event()
    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], ntask())
            time.sleep(0.0002)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    time.sleep(0.05)
    out["base"] = ntask()
    for _ in range(12):
        tm.compute([at])
    stop.set()
    th.join()
    out["peak"] = peak[0]
else:
    res = tm.compute([at])
    out["result"] = {k: np.asarray(res[k]).tolist() for k in ("energy", "forces", "stress")}
out["omp_after"] = _isa.cpu.num_threads()
out["blas_after"] = _isa.cpu.blas_info()
out["notices"] = tm.notices
print("@@" + json.dumps(out))
"""


def _threads():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return min(16, n)


def _run(mode, precision, omp, engine_threads=-1, extra=None, remove=()):
    # BLAS thread variables unset: inherited MKL_NUM_THREADS=1 (conftest) left the OpenMP count at 1 before any engine
    # call (seen in job 61720327; presumably torch, which the export imports, applies it)
    env = python_env(dict(extra or {}, OMP_NUM_THREADS=str(omp), TM_LIN_KERNEL="0"),
                     remove=("TM_PROFILE", "TM_BLAS_SCOPE", "TM_LIN_KERNEL") + BLAS_VARS + tuple(remove))
    r = run_python(SCRIPT, mode, precision, engine_threads, env=env)
    return json.loads(r.stdout.split("@@", 1)[1])


def test_blas_is_detected():
    from turbomace import _core

    info = _core.blas_info()
    assert info["name"] in ("openblas", "mkl", "blis", "aocl", "flexiblas", "accelerate", "reference"), info
    assert info["control"] in ("thread-local", "global", "none", "legacy")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_no_oversubscription(precision):
    T = _threads()
    if T < 2:
        pytest.skip("needs two or more CPUs")
    out = _run("count", precision, T)
    extra = out["peak"] - out["base"]
    # the engine's team adds T - 1 threads (none if it already exists); allow two for the runtime's helpers
    assert extra <= T + 1, (T, out)
    assert out["omp_after"] == out["omp_before"] == T
    assert out["blas_after"]["threads"] == out["blas_before"]["threads"], out  # restored on the calling thread


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_model_thread_count_matches_omp_num_threads(precision):
    n = 4
    ref = _run("values", precision, n)  # OMP_NUM_THREADS=4, default engine count
    got = _run("values", precision, 1, engine_threads=n)  # OMP_NUM_THREADS=1, model set to 4
    zero = _run("values", precision, 1, engine_threads=0)  # 0: OMP_NUM_THREADS
    one = _run("values", precision, 1)
    for key in ("energy", "forces", "stress"):
        assert np.array_equal(np.asarray(got["result"][key]), np.asarray(ref["result"][key])), key
        assert np.array_equal(np.asarray(zero["result"][key]), np.asarray(one["result"][key])), key
    assert got["omp_before"] == got["omp_after"] == 1, got  # the calling thread's setting is put back
    assert ref["omp_before"] == ref["omp_after"] == n, ref


def test_num_threads_argument():
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model())
    tm = load(prog, num_threads=3)
    assert tm.num_threads == 3 and tm.engine.num_threads == 3
    tm.num_threads = 0
    assert tm.num_threads == 0
    assert load(prog).num_threads == 0
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises(ValueError):
            tm.num_threads = bad
    with pytest.raises(ValueError):
        tm.engine.num_threads = -2


POLAR_THREADS = r"""
import sys, numpy as np
from ase.build import bulk
from support.polar_cases import structures, with_inputs
from turbomace import load

path, out, precision = sys.argv[1:4]
cell = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: row chunks of the GEMMs differ with threads
cell.set_atomic_numbers(np.random.default_rng(5).choice((1, 6, 8), size=len(cell)))
cell.rattle(0.08, seed=5)
cell.info.update(total_charge=0.0, total_spin=1.0, external_field=[0.02, 0.0, -0.1])
res = {}
for radial in ("exact", "spline"):
    tm = load(path, radial=radial, precision=precision)
    for group, ats in (("cell216", [cell]), ("small", with_inputs(structures()))):
        for k, v in tm.compute(ats, forces=True, stress=True, node_energy=True).items():
            res[f"{radial}/{group}/{k}"] = np.asarray(v)
np.savez(out, **res)
"""


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("isa", ["auto", "base"])
def test_polar_results_do_not_depend_on_thread_count(tmp_path, precision, isa):
    """Polar models (#494): energies, forces, stress, charges and dipoles of a 216-atom cell and of the five small
    polar structures are the same bits at 1, 2, 4 and 16 threads (the k-space products and the multipole mixing
    GEMMs, exact and spline radial). Measured on Ice Lake: bit-identical in fp64 and fp32 for every ISA module."""
    from support.polar_cases import oracle_skip

    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    import torch

    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    path = str(tmp_path / "polar.tmace")
    export_model(make_polar_model()).save(path)
    runs = {}
    for t in (1, 2, 4, 16):
        out = tmp_path / f"polar_{precision}_{isa}_{t}.npz"
        env = python_env({"TM_ISA": isa, "OMP_NUM_THREADS": str(t)}, remove=("TM_POLAR_PACK",))
        run_python(POLAR_THREADS, path, out, precision, env=env, timeout=1800)
        runs[t] = dict(np.load(out))
    assert "exact/cell216/charges" in runs[1] and "spline/small/dipoles" in runs[1]
    for t in (2, 4, 16):
        assert runs[t].keys() == runs[1].keys()
        for k in runs[1]:
            assert runs[t][k].tobytes() == runs[1][k].tobytes(), (t, k)