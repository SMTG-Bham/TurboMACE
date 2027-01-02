"""CPU threads: the BLAS stays single-threaded inside engine calls, and a model's own thread count.

Oversubscription: a fresh process runs a model whose calls go through the BLAS (exact radial MLP, TM_LIN_KERNEL=0)
with T OpenMP threads (up to 16, as many as this process may use) and the BLAS's own thread variables unset, while a
Python thread counts the process's threads in /proc/self/task. The engine's OpenMP team adds T - 1 threads; a BLAS
that starts threads of its own inside the engine's (MKL's Intel threading layer under GNU OpenMP, a pthreads BLIS or
OpenBLAS) adds up to T (T - 1) more. Run this file against each BLAS build to check that build (OpenBLAS, MKL with both
threading layers, BLIS and FlexiBLAS).

Thread-count API (TurboMACE.num_threads, Engine.num_threads): a model set to n threads in a process started with
OMP_NUM_THREADS=1 gives the same bits as the default in a process started with OMP_NUM_THREADS=n, the calling
thread's OpenMP setting and the BLAS's thread count are restored after each call, and 0 takes at most OMP_NUM_THREADS.

Default count: the engine tries fewer threads in its first calls and keeps the fastest count (ThreadTuner, whose choices
tests/native/thread_tuner_test.cpp checks without a clock). The results have the same bits whatever it picks."""

import json
import os
import sys
import time

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.isa_helpers import isa_params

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

# one process, every precision and engine thread count asked for, one model after the other
mode, counts = sys.argv[1], json.loads(sys.argv[2])
prog = export_model(make_model())
at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: GEMMs of 128 rows and more
rng = np.random.default_rng(3)
at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
at.rattle(0.05, seed=3)
ntask = lambda: len(os.listdir("/proc/self/task"))
result = {}
for precision in ("fp64", "fp32"):
    for engine_threads in counts:
        tm = load(prog, radial="exact", precision=precision)
        if engine_threads >= 0:
            tm.num_threads = engine_threads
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
        result["%s/%d" % (precision, engine_threads)] = out
print("@@" + json.dumps(result))
"""


def _threads():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return min(16, n)


def _run(mode, omp, counts=(-1,), extra=None, remove=()):
    """One fresh process with OMP_NUM_THREADS=omp: a model per precision and per engine thread count in ``counts``
    (-1: not set), one after the other. {(precision, count): run}."""
    # BLAS thread variables unset: inherited MKL_NUM_THREADS=1 (conftest) left the OpenMP count at 1 before any engine
    # call (presumably torch, which the export imports, applies it)
    # MKL_DYNAMIC=FALSE: pip torch shares its libgomp with _core and at import sets the OpenMP count to MKL's, which
    # by default counts physical cores (1 on a 2-vCPU hyperthreaded CI runner), not OMP_NUM_THREADS
    env = python_env(dict(extra or {}, OMP_NUM_THREADS=str(omp), TM_LIN_KERNEL="0", MKL_DYNAMIC="FALSE"),
                     remove=("TM_PROFILE", "TM_BLAS_SCOPE", "TM_LIN_KERNEL") + BLAS_VARS + tuple(remove))
    r = run_python(SCRIPT, mode, json.dumps(list(counts)), env=env)
    out = json.loads(r.stdout.split("@@", 1)[1])
    return {(k.split("/")[0], int(k.split("/")[1])): v for k, v in out.items()}


def test_blas_is_detected():
    from turbomace import _core

    info = _core.blas_info()
    assert info["name"] in ("openblas", "mkl", "blis", "aocl", "flexiblas", "accelerate", "reference"), info
    assert info["control"] in ("thread-local", "global", "none", "legacy")


def test_no_oversubscription():
    T = _threads()
    if T < 2:
        pytest.skip("needs two or more CPUs")
    runs = _run("count", T)
    for precision in ("fp64", "fp32"):  # fp32 second: its team exists already, the BLAS's threads would not
        out = runs[precision, -1]
        extra = out["peak"] - out["base"]
        # the engine's team adds T - 1 threads (none if it already exists); allow two for the runtime's helpers
        assert extra <= T + 1, (precision, T, out)
        assert out["omp_after"] == out["omp_before"] == T
        assert out["blas_after"]["threads"] == out["blas_before"]["threads"], out  # restored on the calling thread


def test_model_thread_count_matches_omp_num_threads():
    """A model set to 4 threads in a process started with OMP_NUM_THREADS=1 gives the bits of the default model with
    OMP_NUM_THREADS=4; set to 0 it gives those of the default at 1 thread. The three models of the OMP_NUM_THREADS=1
    process run one after the other (4, then 0, then unset), so each also checks that the one before it put the
    calling thread's count back."""
    n = 4
    ref = _run("values", n)  # OMP_NUM_THREADS=4, default engine count
    ones = _run("values", 1, counts=(n, 0, -1))  # OMP_NUM_THREADS=1: model set to 4, to 0 (OMP_NUM_THREADS), unset
    for precision in ("fp64", "fp32"):
        got, zero, one = (ones[precision, c] for c in (n, 0, -1))
        for key in ("energy", "forces", "stress"):
            assert np.array_equal(np.asarray(got["result"][key]), np.asarray(ref[precision, -1]["result"][key])), \
                (precision, key)
            assert np.array_equal(np.asarray(zero["result"][key]), np.asarray(one["result"][key])), (precision, key)
        assert got["omp_before"] == got["omp_after"] == 1, got  # the calling thread's setting is put back
        assert zero["omp_before"] == one["omp_before"] == 1, (zero, one)
        assert ref[precision, -1]["omp_before"] == ref[precision, -1]["omp_after"] == n, ref


LOWERED = r"""
import json, warnings
import torch
from support.helpers import make_model
from turbomace import _core, load
from turbomace.export.mace_export import export_model

prog = export_model(make_model())
found = []
for options in (dict(num_threads=2), {}, {}):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        load(prog, **options)
    found.append([str(w.message) for w in seen if "MKL_NUM_THREADS" in str(w.message)])
print(json.dumps(dict(threads=_core.num_threads(), found=found)))
"""


@pytest.mark.parametrize("omp,mkl,warns", [("3", "1", True), ("3", None, False), ("1", "3", False), (None, "1", False)])
def test_warns_when_torch_lowers_the_thread_count(omp, mkl, warns):
    """PyTorch with MKL replaces OMP_NUM_THREADS by MKL_NUM_THREADS. One warning per process, and none for a model with
    its own count."""
    import torch

    if not torch.backends.mkl.is_available():
        pytest.skip("this PyTorch does not use MKL")
    env = {k: v for k, v in (("OMP_NUM_THREADS", omp), ("MKL_NUM_THREADS", mkl)) if v}
    out = json.loads(run_python(LOWERED, env=python_env(env, remove=("OMP_NUM_THREADS", "MKL_NUM_THREADS"))
                                ).stdout.splitlines()[-1])
    own, first, second = out["found"]
    if warns and out["threads"] != 1:
        pytest.skip("this PyTorch leaves the OpenMP count alone")
    assert own == [] and second == [] and len(first) == warns, out
    assert not warns or "OMP_NUM_THREADS=3" in first[0]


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

path, out = sys.argv[1:3]
cell = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms: row chunks of the GEMMs differ with threads
cell.set_atomic_numbers(np.random.default_rng(5).choice((1, 6, 8), size=len(cell)))
cell.rattle(0.08, seed=5)
cell.info.update(total_charge=0.0, total_spin=1.0, external_field=[0.02, 0.0, -0.1])
res = {}
for precision in ("fp64", "fp32"):
    for radial in ("exact", "spline"):
        tm = load(path, radial=radial, precision=precision)
        for group, ats in (("cell216", [cell]), ("small", with_inputs(structures()))):
            for k, v in tm.compute(ats, forces=True, stress=True, node_energy=True).items():
                res[f"{precision}/{radial}/{group}/{k}"] = np.asarray(v)
np.savez(out, **res)
"""


@pytest.mark.parametrize("isa", isa_params(("base", "default")))
def test_polar_results_do_not_depend_on_thread_count(tmp_path, isa):
    """Polar models: energies, forces, stress, charges and dipoles of a 216-atom cell and of the five small
    polar structures are the same bits at 1, 2, 4 and 16 threads (the k-space products and the multipole mixing
    GEMMs, exact and spline radial), fp64 and fp32 (in one process)."""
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
        out = tmp_path / f"polar_{isa}_{t}.npz"
        env = python_env({"TM_ISA": isa, "OMP_NUM_THREADS": str(t)}, remove=("TM_POLAR_PACK",))
        run_python(POLAR_THREADS, path, out, env=env, timeout=1800)
        runs[t] = dict(np.load(out))
    assert "fp64/exact/cell216/charges" in runs[1] and "fp32/spline/small/dipoles" in runs[1]
    for t in (2, 4, 16):
        assert runs[t].keys() == runs[1].keys()
        for k in runs[1]:
            assert runs[t][k].tobytes() == runs[1][k].tobytes(), (t, k)


# ---- the host neighbour search and the host dispersion follow the model's num_threads ----


def test_omp_threads_scope_sets_and_restores():
    from turbomace import _core

    before = _core.num_threads()
    with _core.OmpThreads(3) as scope:
        assert scope is not None and _core.num_threads() == 3
        with _core.OmpThreads(2):
            assert _core.num_threads() == 2
        assert _core.num_threads() == 3
    assert _core.num_threads() == before
    with _core.OmpThreads(0):  # 0: the calling thread's count
        assert _core.num_threads() == before
    with pytest.raises(RuntimeError, match="boom"):
        with _core.OmpThreads(3):
            raise RuntimeError("boom")
    assert _core.num_threads() == before


def _threads_model(**kw):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model()), radial="exact", **kw)


def _record_threads(monkeypatch, tm):
    """Wrap the native neighbour searches and the model's host dispersion call: each records the OpenMP count of
    the calling thread at the moment it runs. Not timing-based, so not flaky."""
    from turbomace import _core

    seen = {"nl": [], "disp": []}
    for name in ("neighbor_list", "neighbor_list_batch"):
        real = getattr(_core, name)

        def wrapper(*a, _real=real, **k):
            seen["nl"].append(_core.num_threads())
            return _real(*a, **k)

        monkeypatch.setattr(_core, name, wrapper)
    state = tm._dispersion_state
    if state is not None:
        real_add = state.add_host

        def add_host(*a, **k):
            seen["disp"].append(_core.num_threads())
            return real_add(*a, **k)

        monkeypatch.setattr(state, "add_host", add_host)
    return seen


@pytest.mark.parametrize("dispersion", [False, True])
def test_search_and_dispersion_run_on_the_models_threads(monkeypatch, dispersion):
    """compute() and the ASE calculator build the neighbour list, and add the host dispersion, on ``num_threads``
    threads (3 here, while the process default is what the test configuration set), and put the count back."""
    from support.helpers import sample_structures
    from turbomace import _core
    from turbomace.ase import TurboMACECalculator

    kw = {}
    if dispersion:
        from turbomace.dispersion import Dispersion

        if not getattr(_core, "has_host_dispersion", False):
            pytest.skip("no host dispersion in this build")
        kw["dispersion"] = Dispersion(model="d3", method="pbe", atm=True)
    tm = _threads_model(num_threads=3, **kw)
    default = _core.num_threads()
    seen = _record_threads(monkeypatch, tm)
    at = sample_structures()[0]
    tm.compute([at, at.copy()])  # a batch: neighbor_list_batch
    tm.compute(at)  # one structure: neighbor_list
    calc = TurboMACECalculator(tm)
    at.calc = calc
    at.get_potential_energy()  # the skin list's first build
    assert seen["nl"] and set(seen["nl"]) == {3}, seen
    if dispersion:
        assert len(seen["disp"]) == 3 and set(seen["disp"]) == {3}, seen
    assert _core.num_threads() == default
    tm.num_threads = 0  # 0: the calling thread's count again
    seen["nl"].clear()
    tm.compute(at)
    assert seen["nl"] and set(seen["nl"]) == {default}, seen


def _three_sizes():
    """One atom, a small cell and a cell whose larger loops run on all threads (see tm_worth)."""
    from ase.build import bulk

    ats = [bulk("C", "sc", a=4.0), bulk("C", "diamond", a=3.57, cubic=True), bulk("C", "diamond", a=3.57, cubic=True) * (4, 4, 4)]
    for i, at in enumerate(ats):
        at.set_atomic_numbers(np.random.default_rng(i).choice((1, 6, 8), size=len(at)))
        at.rattle(0.05, seed=i)
    return ats


@pytest.mark.parametrize("radial", ["spline", "exact"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_the_engine_chooses_its_threads_and_keeps_the_bits(precision, radial):
    """Each call gives the bits of one thread, with fixed counts and in the calls that search. The search starts after
    100 calls on one structure. The count is at most the caller's, the caller's is put back, and another thread count of
    the caller is searched anew."""
    from support.helpers import make_model
    from turbomace import _core, load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model())
    kw = dict(radial=radial, precision=precision, spline_tol=1e-6)
    tm, one = load(prog, **kw), load(prog, num_threads=1, **kw)
    fixed = [load(prog, num_threads=n, **kw) for n in (2, 3, 6)]
    assert tm.engine.auto_threads and tm.engine.host_threads == 0 and one.engine.host_threads == 1
    for calls, at in zip((124, 12, 12), _three_sizes(), strict=True):
        ref = one.compute(at, node_energy=True, skin=0.5)

        def same(got, what):
            for key in ("energy", "forces", "stress", "node_energy"):
                assert np.asarray(got[key]).tobytes() == np.asarray(ref[key]).tobytes(), (what, key)

        for model in fixed:
            same(model.compute(at, node_energy=True, skin=0.5), model.num_threads)
        other = at.repeat((2, 1, 1))
        for most in (6, 2):
            tm.compute(other)  # ends the run on `at`
            seen = []
            with _core.OmpThreads(most):
                for _ in range(calls):
                    got = tm.compute(at, node_energy=True, skin=0.5)
                    seen.append(tm.engine.host_threads)
                    same(got, (most, seen))
                assert _core.num_threads() == most
            assert seen[:100] == [most] * min(calls, 100) and set(seen) <= {most, most // 2, 1}, seen


def test_models_that_keep_all_threads(monkeypatch):
    """A fixed count, ``auto_threads = False`` and dispersion whose last bits depend on the count are not searched.
    The pair terms of D3 have the same bits with any count, so their time counts in the search."""
    from ase.build import bulk
    from turbomace import _core
    from turbomace.dispersion import Dispersion

    at = bulk("C", "diamond", a=3.57, cubic=True)
    tm = _threads_model()

    def counts(model, calls=12):
        seen = _record_threads(monkeypatch, model)
        with _core.OmpThreads(4):
            used = []
            for _ in range(calls):
                model.compute(at, skin=0.5)
                used.append(model.engine.host_threads)
        return used, seen["disp"]

    used, _ = counts(tm, 108)  # the engine's choice, in a run of 100 calls or more
    assert used[:100] == [4] * 100 and set(used) <= {4, 2, 1}
    tm.engine.auto_threads = False
    assert set(counts(tm)[0]) == {0}  # the caller's count
    tm.num_threads = 3
    assert set(counts(tm)[0]) == {3}
    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("no host dispersion in this build")
    for kw, auto in ((dict(model="d3"), True), (dict(model="d3", atm=True), False), (dict(model="d4"), False)):
        model = _threads_model(dispersion=Dispersion(method="pbe", **kw))
        assert model.engine.auto_threads is auto
        used, disp = counts(model, 108 if auto else 12)
        assert disp == (used if auto else [4] * 12), (kw, used, disp)


@pytest.mark.parametrize("value, auto", [("0", False), ("1", True)])
def test_auto_threads_environment(value, auto):
    script = ("from support.helpers import make_model; from turbomace import load; "
              "from turbomace.export.mace_export import export_model; "
              "print('@@', load(export_model(make_model())).engine.auto_threads)")
    out = run_python(script, env=python_env({"TM_AUTO_THREADS": value})).stdout
    assert out.split("@@")[1].split() == [str(auto)]


def test_d3_pair_terms_have_the_same_bits_at_every_thread_count():
    from turbomace import _core
    from turbomace.dispersion import Dispersion

    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("no host dispersion in this build")
    for kw in (dict(model="d3"), dict(model="d3", damping="zero"), dict(model="d2")):
        tm = _threads_model(dispersion=Dispersion(method="pbe", **kw))
        for at in _three_sizes():
            ref = None
            for n in (1, 2, 3, 7):
                tm.num_threads = n
                out = tm.compute(at, node_energy=True)
                bits = [np.asarray(out[k]).tobytes() for k in ("energy", "forces", "stress", "node_energy")]
                ref = ref or bits
                assert bits == ref, (kw, len(at), n)


def test_neighbour_list_is_the_same_at_every_thread_count():
    """The search cuts its work into fixed tasks and writes each task's edges at a fixed offset, so edges, their
    order and the image indices are the same bits at any thread count (large enough to take every parallel stage:
    512 atoms, 16384 candidate image points)."""
    from ase.build import bulk
    from turbomace import _core
    from turbomace.neighbors import build_graph

    at = bulk("C", "diamond", a=3.57, cubic=True) * (4, 4, 4)
    at.rattle(0.05, seed=1)
    small = bulk("C", "diamond", a=3.57, cubic=True)
    small.rattle(0.02, seed=2)
    species_of = lambda z: np.zeros(len(z), dtype=np.int32)  # noqa: E731

    def graphs():
        out = []
        for atoms_list in ([at], [at, small, small], [small]):
            for images in (True, False):
                g, cells, pbcs = build_graph(atoms_list, 5.0, species_of, images=images)
                out.append((g.sender, g.receiver, g.shifts, g.positions, np.stack(cells)))
        return out

    ref = graphs()
    assert len(ref[0][0]) > 10000
    for n in (1, 2, 3, 7):
        with _core.OmpThreads(n):
            got = graphs()
        for a, b in zip(ref, got):
            for x, y in zip(a, b):
                assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), n


DISPERSION_THREADS = r"""
import json, sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import _core, load
from turbomace.dispersion import Dispersion
from turbomace.export.mace_export import export_model

kind, counts = sys.argv[1], json.loads(sys.argv[2])
prog = export_model(make_model())
at = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
at.set_atomic_numbers(np.random.default_rng(3).choice((1, 6, 8), size=len(at)))
at.rattle(0.05, seed=3)
out = {}
for engine_threads in counts:  # one model after the other
    tm = load(prog, radial="exact", dispersion=Dispersion(model=kind, method="pbe", atm=True))
    if engine_threads >= 0:
        tm.num_threads = engine_threads
    r = tm.compute([at])
    d = np.asarray
    out[str(engine_threads)] = {"omp_after": _core.num_threads(), "e": r["energy"].tolist(),
                                "f": d(r["forces"]).tolist(), "s": d(r["stress"]).tolist()}
print("@@" + json.dumps(out))
"""


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_model_threads_give_the_dispersion_bits_of_that_omp_count(kind):
    """What is guaranteed. The D3/D4 sums add per-thread partial results in thread order (ATM term, EEQ
    gradient), so a result depends on the thread count: a model set to n threads in a process started with
    OMP_NUM_THREADS=1 gives the same bits (search, dispersion and engine) as the default model in a process
    started with OMP_NUM_THREADS=n, and the calling thread's count is put back. Against another thread count the
    total agrees to rounding only."""
    from turbomace import _core

    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("no host dispersion in this build")
    n = 4

    def run(omp, counts=(-1,)):
        env = python_env({"OMP_NUM_THREADS": str(omp), "MKL_DYNAMIC": "FALSE"},  # MKL_DYNAMIC: as in _run
                         remove=("TM_PROFILE", "TM_NL_PAR") + BLAS_VARS)
        out = run_python(DISPERSION_THREADS, kind, json.dumps(list(counts)), env=env, timeout=900)
        return {int(k): v for k, v in json.loads(out.stdout.split("@@", 1)[1]).items()}

    ref = run(n)[-1]
    ones = run(1, (n, -1))  # OMP_NUM_THREADS=1: the model set to n, then the default one (after n is put back)
    got, one = ones[n], ones[-1]
    assert got["omp_after"] == one["omp_after"] == 1 and ref["omp_after"] == n
    for key in ("e", "f", "s"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(ref[key])), key
        np.testing.assert_allclose(np.asarray(one[key]), np.asarray(ref[key]), rtol=1e-9, atol=1e-10, err_msg=key)

def test_drivers_run_their_searches_on_the_models_threads(monkeypatch):
    """The relaxation preconditioner's searches (``StepContext.model``) and the MD close-contact check
    (``_rejected_of``) also run on the model's ``num_threads``; without a model they keep the caller's count.
    PIMD's centroid search and graph builds go through the same ``omp_threads(self.tm)`` scope."""
    import types

    import torch
    from ase.build import bulk
    from turbomace import _core
    from turbomace.md.driver import _rejected_of
    from turbomace.relax import Exp
    from turbomace.relax.optimizers import StepContext

    tm = _threads_model(num_threads=3)
    default = _core.num_threads()
    seen = _record_threads(monkeypatch, tm)
    at = bulk("Ar", "fcc", a=5.3, cubic=True).repeat((2, 2, 2))
    at.rattle(0.03, seed=1)
    pos = torch.tensor(at.positions)
    cell = torch.tensor(at.cell.array)[None]
    pbc = torch.tensor(at.pbc)[None]
    sysi = torch.zeros(len(at), dtype=torch.int64)

    def build(model):
        ctx = StepContext(pos, cell, pbc, sysi, len(at), torch.zeros(1), model)
        pre = Exp()
        pre._build(pre.new_state(ctx.n_atoms, 1, ctx.positions), ctx)

    build(tm)
    n_pre = len(seen["nl"])
    assert n_pre >= 2 and set(seen["nl"]) == {3}, seen  # r_nn estimate and the graph
    build(None)
    assert set(seen["nl"][n_pre:]) == {default} and len(seen["nl"]) > n_pre
    batch = types.SimpleNamespace(S=1, items=[at], offsets=[0, len(at)])
    seen["nl"].clear()
    assert _rejected_of(batch, pos, cell, 5.0, tm) == (None, None)
    assert seen["nl"] and set(seen["nl"]) == {3}, seen
    seen["nl"].clear()
    _rejected_of(batch, pos, cell, 5.0)
    assert set(seen["nl"]) == {default}
    assert _core.num_threads() == default