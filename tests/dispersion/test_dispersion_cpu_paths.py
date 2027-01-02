"""Host dispersion paths against the paths they replace: the ATM kernels over sorted columns of atoms or a list and
their roots (``TM_ATM_SIMD``), the per-atom-pair C6 table (``TM_C6_CACHE_MB``), the D3 sums over atom pairs and images
(``TM_D3_IMAGES``) or sorted columns of atoms (``TM_D3_LIST``) and those of D4, the pair sums of its charge model
(``TM_EEQ_VECTORS``), and the solution for its charges by a Cholesky factorisation (``TM_EEQ_CHOLESKY``) or MINRES
(``TM_EEQ_MINRES``). The switches are read when a context is created."""

import sys

import numpy as np
import pytest

from turbomace import Dispersion, _core
from turbomace.dispersion import _host_module

pytestmark = pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")

KEYS = ("energy", "forces", "virial", "node_energy")
SHORT = {"cn": 9, "disp2": 14, "disp3": 9}
OLD = {"TM_ATM_SIMD": "0", "TM_EEQ_MINRES": "0"}
LU = {"TM_EEQ_MINRES": "0", "TM_EEQ_CHOLESKY": "0"}
LISTED = {"TM_ATM_SIMD": "2"}
LISTS = {"TM_D3_IMAGES": "0", "TM_D3_LIST": "1", **LISTED}


def _crystal(seed, n=27, box=8.0, numbers=(1, 6, 7, 8)):
    rng = np.random.default_rng(seed)
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    positions = (grid + 0.5) * (box / side) + rng.normal(scale=0.15, size=(n, 3))
    cell = np.array([[box, 0.3, 0.0], [0.0, box * 1.05, 0.2], [0.1, 0.0, box * 0.95]])
    return rng.choice(numbers, size=n).astype(np.int32), positions, cell


def _evaluate(monkeypatch, env, config, numbers, positions, cell, pbc, derivatives=True, charge=None):
    """One evaluation in a fresh context created under ``env``; returns the result and the context's info."""
    for name in ("TM_ATM_SIMD", "TM_C6_CACHE_MB", "TM_D3_IMAGES", "TM_D3_LIST", "TM_EEQ_MINRES", "TM_EEQ_CHOLESKY",
                 "TM_EEQ_VECTORS", "TM_EEQ_MAX_BYTES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    context = config.create_context(numbers, device="cpu", charge=charge)
    result = context.evaluate(positions, cell, pbc, derivatives, derivatives, True)
    return result, dict(context.info)


def _same_bits(a, b, keys):
    for key in keys:
        np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]), err_msg=key)


def _close(a, b, keys, rtol, atol):
    for key in keys:
        np.testing.assert_allclose(a[key], b[key], rtol=rtol, atol=atol, err_msg=key)


# --------------------------------------------------------------------------- vector cube root


def _ulp_error(values, x):
    reference = np.cbrt(x.astype(np.longdouble))
    return np.abs(values.astype(np.longdouble) - reference) / np.spacing(np.abs(values)).astype(np.longdouble)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant < 63, reason="needs an 80-bit long double reference")
def test_vector_cbrt_is_correctly_rounded():
    cbrt = _host_module()._host_dispersion_cbrt
    rng = np.random.default_rng(7)
    whole = np.arange(1.0, 2049.0)
    x = np.concatenate([
        10.0 ** rng.uniform(-300, 300, 400000),       # the whole normal range
        rng.uniform(1.0, 8.0, 400000),                # one period of the exponent reduction
        10.0 ** rng.uniform(-24, 8, 400000),          # (r0 / r)^4 of ATM triangles
        2.0 ** rng.integers(-1020, 1020, 4000).astype(np.float64),
        whole ** 3, 1.0 / whole,
        np.nextafter(whole ** 3, 0), np.nextafter(whole ** 3, np.inf),
        [np.finfo(np.float64).tiny, np.finfo(np.float64).max, 1.0, 2.0, 4.0, 8.0],
    ])
    x = np.ascontiguousarray(x[: len(x) // 4 * 4])  # whole vectors: every lane takes the vector path
    values = cbrt(x)
    error = _ulp_error(values, x)
    worst = int(np.argmax(error))
    assert error[worst] <= 0.501, f"{float(error[worst]):.4f} ulp at x={x[worst]!r}"
    # exact cubes and powers of two have exact roots
    np.testing.assert_array_equal(cbrt(np.ascontiguousarray(whole ** 3)), whole)
    np.testing.assert_array_equal(cbrt(np.array([2.0 ** -300, 2.0 ** 3, 2.0 ** 999, 1.0])),
                                  [2.0 ** -100, 2.0, 2.0 ** 333, 1.0])
    # the sign is copied; a padded last vector (5 values) gives the same lanes
    np.testing.assert_array_equal(cbrt(-x[:4000]), -values[:4000])
    np.testing.assert_array_equal(cbrt(np.ascontiguousarray(x[:5])), values[:5])


def test_vector_cbrt_non_finite_zero_and_subnormal_lanes():
    cbrt = _host_module()._host_dispersion_cbrt
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -3e-310, 27.0])
    values = cbrt(special)
    reference = np.cbrt(special)
    np.testing.assert_array_equal(np.isnan(values), np.isnan(reference))
    number = ~np.isnan(reference)
    np.testing.assert_array_equal(np.signbit(values[number]), np.signbit(reference[number]))
    finite = np.isfinite(reference)
    np.testing.assert_allclose(values[finite], reference[finite], rtol=4e-16, atol=0)
    np.testing.assert_array_equal(values[~finite & ~np.isnan(reference)], reference[~finite & ~np.isnan(reference)])


# --------------------------------------------------------------------------- ATM kernel and C6 table


@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("periodic", [False, True])
def test_atm_vector_kernels_and_c6_table_against_scalar_loop(monkeypatch, model, periodic):
    numbers, positions, cell = _crystal(41)
    config = Dispersion(model=model, method="pbe", atm=True, cutoff=SHORT, skin=0.0)
    pbc = [periodic] * 3
    n = len(numbers)
    for derivatives in (True, False):
        keys = KEYS if derivatives else ("energy", "node_energy")
        run = lambda env: _evaluate(monkeypatch, {"TM_EEQ_MINRES": "0", **env}, config, numbers,  # noqa: E731
                                    positions, cell, pbc, derivatives)
        old, old_info = run({"TM_ATM_SIMD": "0"})
        vector, vector_info = run({**LISTED, "TM_C6_CACHE_MB": "0"})
        both, both_info = run({"TM_ATM_SIMD": "2"})
        k317, k317_info = run({"TM_ATM_SIMD": "1"})
        # the scalar loop is the old path and takes no table
        assert old_info["atm_simd"] == 0 and old_info["c6_cache_bytes"] == 0 and old_info["atm_kernel"] == 0
        assert vector_info["atm_simd"] == 1 and vector_info["c6_cache_bytes"] == 0
        assert both_info["atm_simd"] == 1 and both_info["c6_cache_bytes"] == (24 if derivatives else 8) * n * n
        # the newer vector kernel over a list with TM_ATM_SIMD=2, the earlier one with 1
        assert vector_info["atm_kernel"] == both_info["atm_kernel"] == 2 and k317_info["atm_kernel"] == 1
        # the table holds the products the kernel forms without it: the same bits
        _same_bits(both, vector, keys)
        # the vector kernel sums the scalar loop's terms in another order
        _close(both, old, keys, rtol=1e-12, atol=1e-12)
        # the newer kernel sums those of the earlier one in the same order; this process's threads group them
        # differently (test_atm_kernel_512_against_317_kernel compares the bits on one thread)
        _close(both, k317, keys, rtol=1e-12, atol=1e-12)
        # the same triangles
        for name in ("atm_candidates", "atm_accepted", "atm_c6_skipped"):
            assert old_info[name] == vector_info[name] == both_info[name] == k317_info[name], name
        assert both_info["atm_accepted"] > 0
        # the default: the same triangles from sorted columns of atoms, without a table or a list
        columns, columns_info = run({})
        assert columns_info["atm_kernel"] == 3 and columns_info["c6_cache_bytes"] == 0
        for name in ("atm_accepted", "atm_c6_skipped"):
            assert columns_info[name] == old_info[name], name
        _close(columns, old, keys, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("shape", ["skewed", "slab", "wire", "long", "thin", "molecule"])
def test_atm_over_columns_matches_the_list(monkeypatch, shape, model):
    """Cells thinner than the cutoff and with several columns, atoms outside them, and one atom with its images."""
    rng = np.random.default_rng(103)
    base, pbc = {"long": (np.array([[7.3, 0, 0], [2.0, 31.0, 4.0], [11.0, 3.0, 24.0]]), (True, True, True)),
                 "thin": (np.array([[2.9, 0, 0], [0.4, 3.1, 0], [0.2, 0.3, 2.8]]), (True, True, True)),
                 "molecule": (np.eye(3), (False, False, False)), **_CELLS}[shape]
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:1 if shape == "thin" else 20]
    positions = 2.4 * grid + rng.normal(scale=0.15, size=grid.shape)
    if shape == "long":
        positions = np.concatenate([positions, positions + [0.0, 11.0, 0.0], positions + [9.0, 4.0, 12.0]])
    positions += (rng.integers(-3, 4, size=positions.shape) * np.array(pbc)) @ base
    numbers = rng.choice([1, 8, 17, 29, 47], size=len(positions)).astype(np.int32)
    config = Dispersion(model=model, method="pbe", atm=True, cutoff={"cn": 8.3, "disp2": 9.7, "disp3": 9.7})
    lists, info = _evaluate(monkeypatch, {"TM_ATM_SIMD": "2"}, config, numbers, positions, base, pbc)
    got, got_info = _evaluate(monkeypatch, {}, config, numbers, positions, base, pbc)
    assert (info["atm_kernel"], got_info["atm_kernel"]) == (2, 3)
    assert got_info["atm_accepted"] == info["atm_accepted"] > 500
    _close(got, lists, KEYS, rtol=1e-11, atol=1e-12)
    for atoms in (False, True):
        monkeypatch.delenv("TM_ATM_SIMD", raising=False)
        context = config.create_context(numbers, device="cpu")
        alone = context.evaluate(positions, base, pbc, False, False, atoms)
        np.testing.assert_allclose(alone["energy"], got["energy"], rtol=1e-14)


def test_atm_vector_kernel_default_cutoffs_and_other_exponent(monkeypatch):
    # The default 40 bohr ATM cutoff over a small cell: thousands of sites per anchor with many periodic
    # images of the same atom in one group of lanes.
    numbers, positions, cell = _crystal(43, n=8, box=5.0)
    config = Dispersion(model="d3", method="pbe", atm=True, skin=0.0)
    new, info = _evaluate(monkeypatch, {}, config, numbers, positions, cell, [True] * 3)
    old, old_info = _evaluate(monkeypatch, OLD, config, numbers, positions, cell, [True] * 3)
    assert info["atm_accepted"] == old_info["atm_accepted"] > 1e6
    _close(new, old, KEYS, rtol=1e-12, atol=1e-12)
    # An ATM exponent other than 16 takes pow lane by lane instead of the cube root.
    numbers, positions, cell = _crystal(47)
    parameters = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407, "s9": 1.0, "alp": 12.0}
    config = Dispersion(model="d3", parameters=parameters, cutoff=SHORT, skin=0.0)
    new, _ = _evaluate(monkeypatch, {}, config, numbers, positions, cell, [True] * 3)
    old, _ = _evaluate(monkeypatch, OLD, config, numbers, positions, cell, [True] * 3)
    _close(new, old, KEYS, rtol=1e-12, atol=1e-12)


def test_c6_table_size_limit(monkeypatch):
    numbers, positions, cell = _crystal(53, n=216, box=16.0)
    config = Dispersion(model="d3", method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6}, skin=0.0)
    n = len(numbers)
    assert 8 * n * n < 2 ** 20 < 24 * n * n
    # 1 MiB holds the energy-only table (8 n^2 bytes) but not the one with derivatives (24 n^2)
    _, info = _evaluate(monkeypatch, {**LISTED, "TM_C6_CACHE_MB": "1"}, config, numbers, positions, cell, [True] * 3)
    assert info["c6_cache_bytes"] == 0
    _, info = _evaluate(monkeypatch, {**LISTED, "TM_C6_CACHE_MB": "1"}, config, numbers, positions, cell, [True] * 3,
                        derivatives=False)
    assert info["c6_cache_bytes"] == 8 * n * n
    limited, _ = _evaluate(monkeypatch, {**LISTED, "TM_C6_CACHE_MB": "1"}, config, numbers, positions, cell, [True] * 3)
    full, info = _evaluate(monkeypatch, {**LISTED, "TM_C6_CACHE_MB": "2"}, config, numbers, positions, cell, [True] * 3)
    assert info["c6_cache_bytes"] == 24 * n * n
    _same_bits(limited, full, KEYS)
    monkeypatch.setenv("TM_C6_CACHE_MB", "many")
    with pytest.raises(ValueError, match="TM_C6_CACHE_MB"):
        config.create_context(numbers, device="cpu")


_THREADS_SCRIPT = """
import sys, numpy as np
from turbomace import Dispersion
data = np.load(sys.argv[1])
config = Dispersion(model=sys.argv[2], method="pbe", atm=sys.argv[3] == "1",
                    cutoff={"cn": 9, "disp2": 14, "disp3": 9}, skin=0.0)
context = config.create_context(data["numbers"], device="cpu")
args = (data["positions"], data["cell"], [True] * 3, True, True, True)
out = context.evaluate(*args)
# a second call: the same neighbour list and, on several threads, the ATM anchor plan kept by the context
again = context.evaluate(*args)
np.savez(sys.argv[4], **{k: np.asarray(out[k]) for k in out}, **{"again_" + k: np.asarray(again[k]) for k in again})
"""


def _in_process(tmp_path, tag, model, atm, geometry, env):
    from support.process_helpers import python_env, run_python
    out = tmp_path / f"{tag}.npz"
    run_python(_THREADS_SCRIPT, geometry, model, int(atm), out, env=python_env(env), timeout=600)
    return np.load(out)


@pytest.mark.parametrize("kernel", ["columns", "list"])
@pytest.mark.parametrize("model", ["d3", "d4"])
def test_atm_vector_kernels_are_deterministic(model, kernel, tmp_path):
    """The kernel over columns gives the same bits for any thread count. The one over a list keeps the scalar loop's
    schedule and per-thread reductions: a thread count gives the same bits on every run, and different counts agree to
    rounding (the tolerance of the scalar loop's test)."""
    numbers, positions, cell = _crystal(59, n=40, box=9.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    runs = {}
    for tag, threads in (("t1", 1), ("t1b", 1), ("t3", 3), ("t3b", 3), ("t16", 16)):
        env = {"OMP_NUM_THREADS": str(threads), **({} if kernel == "columns" else {"TM_ATM_SIMD": "2"})}
        runs[tag] = _in_process(tmp_path, tag, model, True, geometry, env)
    _same_bits(runs["t1"], runs["t1b"], KEYS)
    _same_bits(runs["t3"], runs["t3b"], KEYS)
    # a second call of a context (the anchor plan kept from the first) gives the first call's bits
    for run in runs.values():
        _same_bits(run, {key: run["again_" + key] for key in KEYS}, KEYS)
    for tag in ("t3", "t16"):
        if kernel == "columns" and model == "d3":  # other terms of D4 add up by thread
            _same_bits(runs[tag], runs["t1"], KEYS)
        _close(runs[tag], runs["t1"], KEYS, rtol=1e-12, atol=1e-12)
        # the energy is summed per anchor, whichever thread takes it
        _same_bits(runs[tag], runs["t1"], ("energy",))


_REUSE_SCRIPT = """
import sys, numpy as np
from turbomace import Dispersion
data = np.load(sys.argv[1])
config = Dispersion(model=sys.argv[2], method="pbe", atm=True, cutoff={"cn": 9, "disp2": 14, "disp3": 9}, skin=0.0)
pos = data["positions"]
moved = pos + 0.03 * np.sin(np.arange(pos.size).reshape(pos.shape))
# (positions, forces, virial, atomic energies): the flags alternate, so that a buffer left by a call that
# wanted gradients meets one that does not, and the other way round
calls = [(pos, 1, 1, 1), (pos, 0, 0, 1), (pos, 1, 1, 0), (pos, 0, 0, 0), (moved, 1, 1, 1), (pos, 1, 1, 1),
         (moved, 0, 0, 1), (moved, 1, 1, 0)]
reused = config.create_context(data["numbers"], device="cpu")
res = {}
for k, (x, a, b, c) in enumerate(calls):
    args = (x, data["cell"], [True] * 3, bool(a), bool(b), bool(c))
    fresh = config.create_context(data["numbers"], device="cpu").evaluate(*args)
    for tag, out in (("reused", reused.evaluate(*args)), ("fresh", fresh)):
        for key in out:
            res[f"{tag}_{k}_{key}"] = np.asarray(out[key])
np.savez(sys.argv[3], **res)
"""


@pytest.mark.parametrize("kernel", ["columns", "512", "317", "scalar"])
@pytest.mark.parametrize("model", ["d3", "d4"])
def test_atm_scatter_buffers_kept_by_the_context_give_the_bits_of_a_fresh_one(model, kernel, tmp_path):
    """The per-thread scatter buffers of the ATM term live in the context and are reset on every call.
    Calls that alternate with and without gradients and atomic energies, at other positions, on one context give
    the bits of the same call on a fresh context, whatever the thread count (also more threads than atoms: some
    threads own no anchor and their buffers must not add what an earlier call left)."""
    from support.process_helpers import python_env, run_python
    env_kernel = {"columns": {}, "512": {"TM_ATM_SIMD": "2"}, "317": {"TM_ATM_SIMD": "1"},
                  "scalar": {"TM_ATM_SIMD": "0"}}[kernel]
    for n, box in ((40, 9.0), (6, 6.0)):
        numbers, positions, cell = _crystal(59, n=n, box=box)
        geometry = tmp_path / f"geometry{n}.npz"
        np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
        for threads in (1, 3, 16):
            out = tmp_path / f"reuse{n}_{threads}.npz"
            run_python(_REUSE_SCRIPT, geometry, model, out,
                       env=python_env({"OMP_NUM_THREADS": str(threads), **env_kernel}), timeout=900)
            got = np.load(out)
            keys = sorted(k[len("reused_"):] for k in got.files if k.startswith("reused_"))
            assert len(keys) >= 8 * 2
            for key in keys:
                np.testing.assert_array_equal(got["reused_" + key], got["fresh_" + key], err_msg=f"{n} {threads} {key}")


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_atm_kernel_512_against_317_kernel(model, tmp_path):
    """The vector kernel over a list (TM_ATM_SIMD=2) against the earlier one (1). On one thread it forms the
    same terms and sums them in the same order: energies, virials and atomic energies keep their bits. Its
    force sums add their products unfused; in the earlier kernel the compiler fused one of them into a fused
    multiply-add, so with hardware FMA the forces differ at the last bits (about 1e-15 of the largest force;
    builds without FMA keep every bit). On several threads it assigns the anchors by cost, which groups the
    per-thread buffers differently: rounding-level differences, the energy (summed per anchor) excepted."""
    numbers, positions, cell = _crystal(59, n=40, box=9.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    for threads in (1, 3):
        env = {"OMP_NUM_THREADS": str(threads)}
        new = _in_process(tmp_path, f"new{threads}", model, True, geometry, {**env, "TM_ATM_SIMD": "2"})
        old = _in_process(tmp_path, f"old{threads}", model, True, geometry, {**env, "TM_ATM_SIMD": "1"})
        if threads == 1:
            _same_bits(new, old, ("energy", "virial", "node_energy"))
            scale = np.abs(old["forces"]).max()
            np.testing.assert_allclose(new["forces"], old["forces"], rtol=0, atol=1e-14 * scale)
        else:
            _same_bits(new, old, ("energy",))
            _close(new, old, KEYS, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- D3 sums over atom pairs and images

# cell (Å) and periodic directions
_CELLS = {
    "cubic": (np.eye(3) * 8.0, (True, True, True)),
    "skewed": (np.array([[7.0, 0, 0], [5.5, 8.0, 0], [-4.0, 3.0, 9.0]]), (True, True, True)),
    "left-handed": (np.array([[0, 7.5, 0], [8.0, 0, 0], [0, 0, 8.5]]), (True, True, True)),
    "slab": (np.array([[8.0, 0, 0], [2.0, 7.5, 0], [0, 0, 30.0]]), (True, True, False)),
    "wire": (np.array([[20.0, 0, 0], [0, 7.8, 0], [0, 0, 25.0]]), (False, True, False)),
}


@pytest.mark.parametrize("atm", [False, True])
@pytest.mark.parametrize("shape", list(_CELLS))
def test_d3_image_sums_match_the_neighbour_lists(monkeypatch, shape, atm):
    """One context through moves within and beyond the margin of the table of images, atoms outside the cell."""
    rng = np.random.default_rng(83)
    base, pbc = _CELLS[shape]
    config = Dispersion(model="d3", method="pbe", atm=atm, cutoff={"cn": 14, "disp2": 21, "disp3": 7.9})
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:20]
    positions = 2.6 * grid + rng.normal(scale=0.15, size=grid.shape)
    positions += (rng.integers(-3, 4, size=grid.shape) * np.array(pbc)) @ base
    numbers = rng.choice([1, 8, 17, 29, 79], size=len(grid)).astype(np.int32)
    for name in LISTS:
        monkeypatch.delenv(name, raising=False)
    context = config.create_context(numbers, device="cpu")
    for strain in (0.0, 0.004, 0.06):
        deformation = np.eye(3) + strain * rng.normal(size=(3, 3))
        x, cell = (positions + strain * rng.normal(size=positions.shape)) @ deformation, base @ deformation
        lists, info = _evaluate(monkeypatch, LISTS, config, numbers, x, cell, pbc)
        assert info["images"] == info["columns"] == 0
        got = context.evaluate(x, cell, pbc, True, True, True)
        assert context.info["images"] >= 4
        _close(got, lists, KEYS, rtol=1e-11, atol=1e-13)
        alone = context.evaluate(x, cell, pbc, False, False, False)
        np.testing.assert_allclose(alone["energy"], got["energy"], rtol=1e-14)
    assert context.stats["capacity_edges"] == 0
    x[1] = x[0] + cell[1]
    with pytest.raises(RuntimeError, match="closer than 1e-6 bohr"):
        context.evaluate(x, cell, pbc, True, True, True)


def test_d3_image_sums_leave_molecules_and_large_cells_to_the_columns(monkeypatch):
    config = Dispersion(model="d3", method="pbe", cutoff=SHORT)
    numbers, positions, cell = _crystal(89)
    for pbc, scale, used in (((True,) * 3, 1.0, True), ((False,) * 3, 1.0, False), ((True,) * 3, 4.0, False)):
        _, info = _evaluate(monkeypatch, {}, config, numbers, positions, cell * scale, pbc)
        assert (info["images"] > 0) == used and (info["columns"] > 0) != used
    numbers, positions, cell = _crystal(89, n=1650, box=32.0)
    for n, used in ((850, True), (1650, False)):  # the limit depends on the width of the vectors
        _, info = _evaluate(monkeypatch, {}, Dispersion(model="d3", method="pbe", atm=False), numbers[:n],
                            positions[:n], cell, (True,) * 3, derivatives=False)
        assert (info["images"] > 0) == used and (info["columns"] > 0) != used


@pytest.mark.parametrize("env", [{}, {"TM_D3_IMAGES": "0"}], ids=["images", "columns"])
def test_d3_sums_without_a_list_do_not_depend_on_the_thread_count(tmp_path, env):
    numbers, positions, cell = _crystal(97, n=40, box=9.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    runs = [_in_process(tmp_path, f"t{threads}", "d3", False, geometry, {"OMP_NUM_THREADS": str(threads), **env})
            for threads in (1, 3, 16)]
    for run in runs[1:]:
        _same_bits(run, runs[0], KEYS)
    _same_bits(runs[0], {key: runs[0]["again_" + key] for key in KEYS}, KEYS)


# --------------------------------------------------------------------------- D3 and D2 sums over columns of atoms

_FORMS = {
    "bj": dict(model="d3", method="pbe", atm=False),
    "bj-atm": dict(model="d3", method="pbe", atm=True),
    "zero": dict(model="d3", method="pbe", damping="zero", atm=False),
    "zerom": dict(model="d3", method="pbe", damping="zerom", atm=False),
    "zerom-odd": dict(model="d3", damping="zerom",
                      parameters={"s6": 1.0, "s8": 0.9, "rs6": 1.2, "rs8": 1.0, "alp": 13.5, "bet": 0.02, "s9": 0.0}),
    "d2": dict(model="d2", method="pbe"),
}


@pytest.mark.parametrize("form", list(_FORMS))
@pytest.mark.parametrize("shape", [*_CELLS, "long", "molecule"])
def test_d3_column_sums_match_the_neighbour_lists(monkeypatch, shape, form):
    """Cells that are thinner than the cutoff or wider than a few columns, atoms outside them, and every damping."""
    rng = np.random.default_rng(101)
    base, pbc = {"long": (np.array([[7.3, 0, 0], [2.0, 31.0, 4.0], [11.0, 3.0, 24.0]]), (True, True, True)),
                 "molecule": (np.eye(3), (False, False, False)), **_CELLS}[shape]
    config = Dispersion(cutoff={"cn": 13.7, "disp2": 20.3, "disp3": 7.9}, **_FORMS[form])
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:20]
    positions = 2.4 * grid + rng.normal(scale=0.15, size=grid.shape)
    if shape == "long":
        positions = np.concatenate([positions, positions + [0.0, 11.0, 0.0], positions + [9.0, 4.0, 12.0]])
    positions += (rng.integers(-3, 4, size=positions.shape) * np.array(pbc)) @ base
    numbers = rng.choice([1, 8, 17, 29, 47], size=len(positions)).astype(np.int32)
    for name in LISTS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TM_D3_IMAGES", "0")
    context = config.create_context(numbers, device="cpu")
    for strain in (0.0, 0.05):
        deformation = np.eye(3) + strain * rng.normal(size=(3, 3))
        x, cell = (positions + strain * rng.normal(size=positions.shape)) @ deformation, base @ deformation
        lists, info = _evaluate(monkeypatch, LISTS, config, numbers, x, cell, pbc)
        assert info["columns"] == 0
        got = context.evaluate(x, cell, pbc, True, True, True)
        assert context.info["columns"] > 0 and context.info["images"] == 0
        _close(got, lists, KEYS, rtol=1e-11, atol=1e-12)
        alone = context.evaluate(x, cell, pbc, False, False, False)
        np.testing.assert_allclose(alone["energy"], got["energy"], rtol=1e-14)
    assert context.stats["capacity_edges"] == 0
    x[1] = x[0] + (cell[1] if pbc[1] else 0.0)
    with pytest.raises(RuntimeError, match="closer than 1e-6 bohr"):
        context.evaluate(x, cell, pbc, True, True, True)


@pytest.mark.parametrize("pbc", [True, False])
def test_d3_column_sums_of_one_atom(monkeypatch, pbc):
    config = Dispersion(model="d3", method="pbe", atm=False, cutoff={"cn": 11, "disp2": 17})
    arguments = config, np.array([14], dtype=np.int32), np.full((1, 3), 5.0), np.eye(3) * 2.9, (pbc,) * 3
    lists, _ = _evaluate(monkeypatch, LISTS, *arguments)
    got, info = _evaluate(monkeypatch, {"TM_D3_IMAGES": "0"}, *arguments)
    assert info["columns"] == 1
    _close(got, lists, KEYS, rtol=1e-12, atol=1e-15)
    assert (got["energy"] < 0) == pbc


# --------------------------------------------------------------------------- D4 without lists, and its charge model


@pytest.mark.parametrize("atm", [False, True])
@pytest.mark.parametrize("shape", [*_CELLS, "long", "molecule"])
def test_d4_sums_without_a_list_match_the_neighbour_lists(monkeypatch, shape, atm):
    rng = np.random.default_rng(107)
    base, pbc = {"long": (np.array([[7.3, 0, 0], [2.0, 31.0, 4.0], [11.0, 3.0, 24.0]]), (True, True, True)),
                 "molecule": (np.eye(3), (False, False, False)), **_CELLS}[shape]
    config = Dispersion(model="d4", method="pbe", atm=atm, cutoff={"cn": 9.1, "disp2": 20.3, "disp3": 7.9})
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)[:20]
    positions = 2.4 * grid + rng.normal(scale=0.15, size=grid.shape)
    if shape == "long":
        positions = np.concatenate([positions, positions + [0.0, 11.0, 0.0], positions + [9.0, 4.0, 12.0]])
    positions += (rng.integers(-3, 4, size=positions.shape) * np.array(pbc)) @ base
    numbers = rng.choice([1, 8, 17, 29, 55], size=len(positions)).astype(np.int32)
    keys = KEYS + ("charges",)
    lists, info = _evaluate(monkeypatch, LISTS, config, numbers, positions, base, pbc, charge=1.0)
    assert info["columns"] == info["images"] == 0
    for images in ("1", "0"):
        for name in LISTS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("TM_D3_IMAGES", images)
        context = config.create_context(numbers, device="cpu", charge=1.0)
        got = context.evaluate(positions, base, pbc, True, True, True)
        assert context.info["columns"] > 0
        assert (context.info["images"] > 0) == (images == "1" and shape != "molecule")
        _close(got, lists, keys, rtol=1e-11, atol=1e-12)
        alone = context.evaluate(positions, base, pbc, False, False, False)
        np.testing.assert_allclose(alone["energy"], got["energy"], rtol=1e-14)
        assert context.stats["capacity_edges"] == 0
        close = positions.copy()
        close[1] = close[0] + (base[1] if pbc[1] else 0.0)
        with pytest.raises(RuntimeError, match="closer than 1e-6 bohr"):
            context.evaluate(close, base, pbc, True, True, True)


@pytest.mark.parametrize("ewald", ["upstream", "converged"])
@pytest.mark.parametrize("shape", [*_CELLS, "small", "molecule"])
def test_d4_charge_sums_match_the_loop_over_pairs(monkeypatch, shape, ewald):
    """With atoms on the sites of a crystal, where pairs have several nearest images, and off them, outside the cell."""
    if shape == "molecule" and ewald != "upstream":
        pytest.skip("ewald applies to periodic systems")
    rng = np.random.default_rng(109)
    base, pbc = {"small": (np.array([[2.9, 0, 0], [0.4, 3.1, 0], [0.2, 0.3, 2.8]]), (True, True, True)),
                 "molecule": (np.eye(3) * 8.0, (False, False, False)), **_CELLS}[shape]
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[:1] if shape == "small" else grid
    numbers = rng.choice([1, 8, 17, 29, 55], size=len(grid)).astype(np.int32)
    config = Dispersion(model="d4", method="pbe", atm=False, ewald=ewald, cutoff={"cn": 9.1, "disp2": 11.0})
    for spread in (0.0, 0.1):
        positions = (grid / 4 + (rng.integers(-3, 4, size=grid.shape) * np.array(pbc))) @ base
        positions += rng.normal(scale=spread, size=grid.shape)
        for minres in ("0", "1"):
            env = {"TM_EEQ_MINRES": minres}
            pairs, _ = _evaluate(monkeypatch, {**env, "TM_EEQ_VECTORS": "0"}, config, numbers, positions, base, pbc,
                                 charge=-1.0)
            got, _ = _evaluate(monkeypatch, env, config, numbers, positions, base, pbc, charge=-1.0)
            _close(got, pairs, KEYS + ("charges",), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("env,n", [({}, 90), ({"TM_D3_IMAGES": "0"}, 90), ({"TM_EEQ_MINRES": "1"}, 90), ({}, 400)],
                         ids=["images", "columns", "minres", "cholesky"])
def test_d4_does_not_depend_on_the_thread_count(tmp_path, env, n):
    numbers, positions, cell = _crystal(113, n=n, box=12.0 * (n / 90) ** (1 / 3))
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    runs = [_in_process(tmp_path, f"t{threads}", "d4", True, geometry, {"OMP_NUM_THREADS": str(threads), **env})
            for threads in (1, 3, 16)]
    for run in runs[1:]:
        _same_bits(run, runs[0], KEYS + ("charges",))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux keeps threads apart by their affinity")
def test_threads_that_start_on_one_core_end_up_free():
    """They are moved to cores of their own (tests/native/thread_pool_test.cpp) without staying bound."""
    from support.process_helpers import python_env, run_python
    code = """
import os, numpy as np
from turbomace.dispersion import Dispersion
rng = np.random.default_rng(127)
numbers, cell = np.full(60, 8, np.int32), np.eye(3) * 11.0
grid = np.stack(np.meshgrid(*[np.arange(4)] * 3), -1).reshape(-1, 3)[:60]
positions = 2.75 * grid + rng.uniform(0, 2, (60, 3))
context = Dispersion(model="d4", method="pbe", atm=False).create_context(numbers, device="cpu")
run = lambda: context.evaluate(positions, cell, [True] * 3, True, True, True)["forces"]
first, cores = run(), os.sched_getaffinity(0)
tasks = [int(t) for t in os.listdir("/proc/self/task")]
for task in tasks:
    os.sched_setaffinity(task, {min(cores)})
    os.sched_setaffinity(task, cores)
np.testing.assert_array_equal(run(), first)
assert all(os.sched_getaffinity(t) == cores for t in map(int, os.listdir("/proc/self/task")))
"""
    run_python(code, env=python_env({"OMP_NUM_THREADS": "3"}), timeout=120)


# --------------------------------------------------------------------------- the charge equations


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("n", [1, 63, 65, 350])  # around one block of 64 rows, and with several in parallel
def test_d4_cholesky_matches_dense_lu(monkeypatch, n, periodic):
    numbers, positions, cell = _crystal(79, n=n, box=max(3.0, 2.6 * np.ceil(n ** (1 / 3))), numbers=(1, 6, 8, 22, 55))
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT)
    for charge in (0.0, -1.0):
        args = (config, numbers, positions, cell, [periodic] * 3)
        lu, lu_info = _evaluate(monkeypatch, LU, *args, charge=charge)
        got, info = _evaluate(monkeypatch, {}, *args, charge=charge)
        assert (lu_info["eeq_cholesky"], info["eeq_cholesky"]) == (0, 1)
        blocks = (n + 63) // 64
        assert info["eeq_matrix_bytes"] == 8 * 64 ** 2 * (blocks * (blocks + 1) // 2 + blocks)
        _close(got, lu, KEYS + ("charges",), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(got["charges"].sum(), charge, atol=1e-12)


def _two_atoms(numbers, side):
    """A cubic cell of this side with the second atom in its centre, by its primitive vectors."""
    return (np.array(numbers, dtype=np.int32), np.array([[0.0] * 3, [side / 2] * 3]), side * (np.ones((3, 3)) - np.eye(3)),
            [True] * 3)


@pytest.mark.parametrize("ewald", ["upstream", "converged"])
def test_d4_cholesky_where_the_matrix_is_singular_for_a_uniform_charge(monkeypatch, ewald):
    """The matrix without the constraint on the total charge is singular near the first spacings, which are those of
    "upstream", and not positive definite in closer cells. The solution with the constraint is regular in all of them."""
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT, ewald=ewald)
    solvers = []
    for side in (1.97002908555, 1.9700290855405778, 1.97002909, 1.971, 1.785, *np.linspace(0.7, 0.9, 41)):
        for charge in (0.0, 1.0):
            args = (config, *_two_atoms([14, 6], side))
            lu, _ = _evaluate(monkeypatch, LU, *args, charge=charge)
            got, info = _evaluate(monkeypatch, {}, *args, charge=charge)
            _close(got, lu, KEYS + ("charges",), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got["charges"].sum(), charge, atol=1e-13)
            solvers.append(info["eeq_cholesky"])
    assert min(solvers[:10]) == 1 and set(solvers) == {0, 1}  # the closest cells take the LU


def test_d4_switches_solvers_when_the_cell_changes(monkeypatch):
    """Reuse one context through a dense fallback and back to the packed factor."""
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT)
    numbers = np.array([6, 14], dtype=np.int32)
    for key in ("TM_EEQ_CHOLESKY", "TM_EEQ_MAX_BYTES", "TM_EEQ_MINRES"):
        monkeypatch.delenv(key, raising=False)
    context = config.create_context(numbers, device="cpu", charge=-1.)
    for side in (2.2, .7, 1.97002908555, .7, 2.2):
        _, positions, cell, pbc = _two_atoms(numbers, side)
        # Displace one atom to exercise the charge adjoint away from the symmetric sites.
        positions[1, 0] += .017
        got = context.evaluate(positions, cell, pbc, True, True, True)
        ref, _ = _evaluate(monkeypatch, LU, config, numbers, positions, cell, pbc, charge=-1.)
        assert context.info["eeq_cholesky"] == (side != .7)
        _close(got, ref, KEYS + ("charges",), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(got["charges"].sum(), -1., rtol=0, atol=1e-12)


def test_d4_reuse_after_the_lu_exceeds_the_memory_limit(monkeypatch):
    """The compressed cell needs the dense LU. A failed fallback must leave the context usable."""
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff={"cn": 4, "disp2": 4, "disp3": 4})
    # Three blocks of 64 atoms use nine packed tiles. The dense border needs 193 rows.
    repeats = (3, 4, 8)
    species, basis, cell, pbc = _two_atoms([14, 6], 1.0)
    origins = np.indices(repeats).reshape(3, -1).T @ cell
    positions = (origins[:, None, :] + basis).reshape(-1, 3)
    numbers = np.tile(species, len(origins))
    cell = np.diag(repeats) @ cell
    packed = 8 * 64 ** 2 * 9
    dense = 8 * (len(numbers) + 1) ** 2
    monkeypatch.delenv("TM_EEQ_CHOLESKY", raising=False)
    monkeypatch.delenv("TM_EEQ_MINRES", raising=False)
    regular = (2.2 * positions, 2.2 * cell, pbc, True, True, True)
    compressed = (0.45 * positions, 0.45 * cell, pbc, True, True, True)
    for limit in (dense, dense - 1):
        monkeypatch.setenv("TM_EEQ_MAX_BYTES", str(limit))
        context = config.create_context(numbers, device="cpu", charge=-1.)
        before = context.evaluate(*regular)
        assert context.info["eeq_cholesky"] and context.info["eeq_matrix_bytes"] == packed
        if limit == dense:
            context.evaluate(*compressed)
            assert not context.info["eeq_cholesky"] and context.info["eeq_matrix_bytes"] == dense
        else:
            with pytest.raises(RuntimeError, match="dense 193 x 193"):
                context.evaluate(*compressed)
        after = context.evaluate(*regular)
        assert context.info["eeq_cholesky"] and context.info["eeq_matrix_bytes"] == packed
        _same_bits(before, after, KEYS + ("charges",))


def test_d4_without_a_definite_matrix_or_memory_for_it_takes_the_lu(monkeypatch):
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT)
    for env, side in (({}, 0.7), ({"TM_EEQ_MAX_BYTES": "72"}, 1.785)):
        args = (config, *_two_atoms([6, 6], side))
        lu, _ = _evaluate(monkeypatch, LU, *args)
        got, info = _evaluate(monkeypatch, env, *args)
        assert info["eeq_cholesky"] == info["eeq_minres"] == 0 and info["eeq_matrix_bytes"] == 72
        _same_bits(got, lu, KEYS)


# --------------------------------------------------------------------------- MINRES on the packed matrix


def _packed_bytes(n, block=64):
    entries = parts = 0
    for b in range((n + block - 1) // block):
        entries += min(block, n - b * block) * min((b + 1) * block, n)
        parts += b * block
    return 8 * (entries + parts)


@pytest.mark.parametrize("n,box", [(27, 8.0), (150, 14.0)])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ewald", ["upstream", "converged"])
def test_d4_minres_matches_dense_lu(monkeypatch, n, box, periodic, ewald):
    if not periodic and ewald != "upstream":
        pytest.skip("ewald applies to periodic systems")
    numbers, positions, cell = _crystal(61, n=n, box=box)
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT, ewald=ewald, skin=0.0)
    pbc = [periodic] * 3
    keys = KEYS + ("charges",)
    for charge in (0.0, 1.0):
        lu, lu_info = _evaluate(monkeypatch, LU, config, numbers, positions, cell, pbc, charge=charge)
        it, info = _evaluate(monkeypatch, {"TM_EEQ_MINRES": "1"}, config, numbers, positions, cell, pbc,
                             charge=charge)
        assert lu_info["eeq_minres"] == 0 and lu_info["eeq_matrix_bytes"] == 8 * (n + 1) ** 2
        assert info["eeq_minres"] == 1 and info["eeq_matrix_bytes"] == _packed_bytes(n)
        assert 0 < info["eeq_iterations"] < 500 and 0 < info["eeq_adjoint_iterations"] < 500
        assert info["eeq_backward_error"] <= 1e-13  # EeqOptions::tolerance; the solver aims at 2^-48
        # the tolerances of the CUDA parity test (the CUDA contexts solve with the same MINRES)
        _close(it, lu, keys, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(it["charges"].sum(), charge, atol=1e-11)
    if n > 64:  # half of the dense matrix for large n; the padded diagonal blocks weigh on a small one
        assert _packed_bytes(n) < 0.75 * 8 * (n + 1) ** 2
    assert _packed_bytes(4096) < 0.52 * 8 * 4097 ** 2


def test_d4_minres_threshold_and_memory_limit(monkeypatch):
    numbers, positions, cell = _crystal(67, n=40, box=9.0)
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff=SHORT, skin=0.0)
    pbc = [True] * 3
    _, info = _evaluate(monkeypatch, {}, config, numbers, positions, cell, pbc)
    assert info["eeq_minres"] == 0  # small systems take a factorisation by default
    _, info = _evaluate(monkeypatch, {"TM_EEQ_MINRES": "41"}, config, numbers, positions, cell, pbc)
    assert info["eeq_minres"] == 0
    _, info = _evaluate(monkeypatch, {"TM_EEQ_MINRES": "40"}, config, numbers, positions, cell, pbc)
    assert info["eeq_minres"] == 1
    packed = _packed_bytes(40)
    with pytest.raises(RuntimeError, match="packed 40 x 40.*CUDA model"):
        _evaluate(monkeypatch, {"TM_EEQ_MINRES": "1", "TM_EEQ_MAX_BYTES": str(packed - 1)}, config, numbers,
                  positions, cell, pbc)
    _evaluate(monkeypatch, {"TM_EEQ_MINRES": "1", "TM_EEQ_MAX_BYTES": str(packed)}, config, numbers,
              positions, cell, pbc)
    with pytest.raises(RuntimeError, match="dense 41 x 41"):
        _evaluate(monkeypatch, {"TM_EEQ_MINRES": "0", "TM_EEQ_MAX_BYTES": str(8 * 41 ** 2 - 1)}, config, numbers,
                  positions, cell, pbc)
    monkeypatch.setenv("TM_EEQ_MINRES", "-3")
    with pytest.raises(ValueError, match="TM_EEQ_MINRES"):
        config.create_context(numbers, device="cpu")


def test_d4_minres_charges_do_not_depend_on_the_thread_count(tmp_path):
    """The packed matrix product has a fixed summation order and the MINRES recurrences are serial."""
    numbers, positions, cell = _crystal(71, n=150, box=14.0)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, numbers=numbers, positions=positions, cell=cell)
    runs = {tag: _in_process(tmp_path, tag, "d4", False, geometry,
                             {"OMP_NUM_THREADS": str(threads), "TM_EEQ_MINRES": "1"})
            for tag, threads in (("t1", 1), ("t5", 5), ("t16", 16))}
    for tag in ("t5", "t16"):
        np.testing.assert_array_equal(runs[tag]["charges"], runs["t1"]["charges"])
        _close(runs[tag], runs["t1"], KEYS, rtol=1e-12, atol=1e-12)


def test_d4_minres_derivatives_by_finite_difference(monkeypatch):
    numbers, positions, cell = _crystal(73, n=12, box=7.0)
    config = Dispersion(model="d4", method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6}, skin=0.0)
    monkeypatch.setenv("TM_EEQ_MINRES", "1")
    context = config.create_context(numbers, device="cpu")
    pbc = [True] * 3
    ref = context.evaluate(positions, cell, pbc, True, True, True)
    assert context.info["eeq_minres"] == 1 and context.info["atm_simd"] == 1
    h = 1e-5
    for atom, axis in ((0, 0), (5, 2), (9, 1)):
        e = []
        for sign in (-1, 1):
            x = positions.copy()
            x[atom, axis] += sign * h
            e.append(context.evaluate(x, cell, pbc, False, False, False)["energy"])
        np.testing.assert_allclose((e[1] - e[0]) / (2 * h), -ref["forces"][atom, axis], rtol=1e-6, atol=1e-8)
    mode = np.array([[0.6, 0.5, 0], [0.5, 0, 0], [0, 0, -0.3]])
    e = []
    for sign in (-1, 1):
        deformation = np.eye(3) + sign * h * mode
        e.append(context.evaluate(positions @ deformation, cell @ deformation, pbc, False, False, False)["energy"])
    np.testing.assert_allclose((e[1] - e[0]) / (2 * h), np.sum(ref["virial"] * mode), rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------- CPU against CUDA


@pytest.mark.cuda
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ewald", ["upstream", "converged"])
def test_host_minres_and_vector_atm_match_cuda_dispersion(monkeypatch, periodic, ewald):
    """The CUDA parity case of test_dispersion_cpu.py with the host's MINRES forced on a small system (the
    default paths of that test are the vector ATM kernel, the C6 table and, below 1024 atoms, the LU)."""
    torch = pytest.importorskip("torch")
    if not (getattr(_core, "has_dispersion", False) and torch.cuda.is_available()):
        pytest.skip("needs the CUDA dispersion build and a device")
    numbers, positions, cell = _crystal(41)
    config = Dispersion(model="d4", method="pbe", atm=True, ewald=ewald, cutoff=SHORT)
    pbc = [periodic] * 3
    host, info = _evaluate(monkeypatch, {"TM_EEQ_MINRES": "1"}, config, numbers, positions, cell, pbc)
    assert info["eeq_minres"] == 1 and info["atm_simd"] == 1
    cuda = config.create_context(numbers, 0).evaluate(positions, cell, pbc, True, True, True)
    _close(host, cuda, KEYS + ("charges",), rtol=1e-10, atol=1e-11)
