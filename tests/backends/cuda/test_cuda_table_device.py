"""Spline tables built on the GPU (the default; ``TM_TABLE_DEVICE=0`` for the host build,``cuda_table_device.cuh``).

The device build runs the host build's algorithm (column scale, level-synchronous interval search, 5/8-3/4-7/8 steps,
fill, stored-table error, budget and notices) with the radial MLP on cuBLAS and device kernels. Its values differ from
the host build at rounding level (another summation order, device exp/sin/tanh), so the two are compared within the
spline tolerance, not bit for bit; the device build is the default and ``TM_TABLE_DEVICE=0`` the host build. Over the
cubic budget both try B-spline tables (``cuda_bspline_table.cuh``) and quintic tables, then the same exact MLP if
neither fits.
"""

import os
import re

import numpy as np
import pytest

from support.model_cases import engine_on_oracle_graph
from turbomace import TurboMACEWarning, load

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def rel(a, b):
    return np.abs(a - b).max() / max(1.0, np.abs(a).max())


def _run(prog, o, precision, device_tables, monkeypatch, **kw):
    if device_tables:  # the default: unset
        monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
    else:
        monkeypatch.setenv("TM_TABLE_DEVICE", "0")
    tm = load(prog, device="cuda", precision=precision, **kw)
    r = engine_on_oracle_graph(tm, o)  # the tables are built in this first call
    monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
    return tm, r


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed", "gaussian_basis",
                                  "chebyshev_basis", "soft_transform", "density", "hidden_l2"])
@pytest.mark.parametrize("tables", ["cubic", "bspline"])
def test_device_tables_agree_with_host_tables(tables, name, precision, variant_cases, monkeypatch, capfd):
    tol = {"fp64": 1e-6, "fp32": 1e-5}[precision]
    monkeypatch.setenv("TM_BSPLINE", str(int(tables == "bspline")))
    for prog, o in variant_cases(name):
        monkeypatch.setenv("TM_DEBUG", "1")
        capfd.readouterr()
        host, a = _run(prog, o, precision, False, monkeypatch)
        assert "radial (device build)" not in capfd.readouterr().err  # TM_TABLE_DEVICE=0: the host build
        dev, b = _run(prog, o, precision, True, monkeypatch)  # TM_TABLE_DEVICE unset: the default
        monkeypatch.delenv("TM_DEBUG")
        log = capfd.readouterr().err
        assert "radial (device build)" in log  # the device build ran
        assert f"CUDA radial: {tables}," in log
        print(f"table-device {tables} {name} {precision}: " +
              " ".join(f"{k} {rel(a[k], b[k]):.2e}" for k in ("energy", "forces", "stress") if k in a) +
              f" spline_error host {host.spline_error:.3e} device {dev.spline_error:.3e}")
        for k in ("energy", "forces", "stress"):
            if k in a:
                assert rel(a[k], b[k]) < tol, (k, rel(a[k], b[k]))
        # the stored-table sampled error of both builds: the same measure of tables that differ at rounding level
        assert dev.spline_error > 0.0
        assert dev.spline_error <= max(1.5 * host.spline_error, 1.5e-7), (dev.spline_error, host.spline_error)
        assert host.spline_error <= max(1.5 * dev.spline_error, 1.5e-7), (dev.spline_error, host.spline_error)


def _atoms(numbers):
    from ase.build import bulk

    rng = np.random.default_rng(3)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice(numbers, size=len(at)))
    at.rattle(0.05, seed=4)
    return at


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "nonlinear"])
@pytest.mark.parametrize("bspline", ["0", "1"])
def test_device_tables_at_load_and_when_an_element_is_added(bspline, name, precision, monkeypatch):
    """Prepared in load(..., elements=) (CudaEngine.prepare), then again inside a call whose structure adds an
    element (the device build replaces its own table)."""
    pytest.importorskip("torch")
    monkeypatch.setenv("TM_BSPLINE", bspline)
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model(**dict(VARIANTS[name])))
    tol = {"fp64": 1e-6, "fp32": 1e-5}[precision]
    def env(device_tables):  # read at every preparation: set for the device engine's calls only
        if device_tables:  # the default: unset
            monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
        else:
            monkeypatch.setenv("TM_TABLE_DEVICE", "0")

    tms = {}
    for device_tables in (False, True):
        env(device_tables)
        tms[device_tables] = load(prog, device="cuda", precision=precision, elements=[1, 6])
        assert tms[device_tables].spline_error > 0.0  # prepared at load
    for numbers in ((1, 6), (1, 6, 8)):  # the second adds oxygen: prepared again inside the call
        at = _atoms(numbers)
        res = {}
        for k, tm in tms.items():
            env(k)
            res[k] = tm.compute(at, forces=True, stress=True)
        for key in ("energy", "forces", "stress"):
            assert rel(np.asarray(res[False][key]), np.asarray(res[True][key])) < tol, (numbers, key)
    env(False)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("tables", ["cubic", "quintic", "bspline"])
def test_tables_do_not_depend_on_the_batch_size(tables, precision, variant_cases, monkeypatch, capfd):
    """One batch for everything against the smallest ones, which split the long segments of TM_PAIR_SEGS=1."""
    monkeypatch.setenv("TM_BSPLINE", str(int(tables == "bspline")))
    if tables == "quintic":
        monkeypatch.setenv("TM_CUDA_QUINTIC", "1")
    monkeypatch.setenv("TM_TABLE_TRACE", "1")
    monkeypatch.setenv("TM_PAIR_SEGS", "1")
    prog, o = variant_cases("agnesi_zbl")[0]
    got = []
    for scratch in ("1024", "1"):
        monkeypatch.setenv("TM_TABLE_SCRATCH_MB", scratch)
        capfd.readouterr()
        _, r = _run(prog, o, precision, True, monkeypatch)
        rows, pairs, err = re.search(r"DEVICE_TABLE \w+ rows (\d+) bytes \d+ pairs (\d+) reused 0 err (\S+)",
                                     capfd.readouterr().err).groups()
        got.append((int(rows), int(pairs), float(err), r))
    (rows, pairs, err, a), (rows_b, pairs_b, err_b, b) = got
    assert (rows, pairs) == (rows_b, pairs_b)
    if tables == "cubic":
        assert rows > 1024 * pairs  # a segment that no longer fits in one batch
    assert err_b == pytest.approx(err, rel=1e-4)
    tol = {"fp64": 1e-12, "fp32": 1e-6}[precision]
    for k in ("energy", "forces", "stress"):
        assert rel(a[k], b[k]) < tol, (k, rel(a[k], b[k]))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_tables_over_budget_fall_back_like_the_host(precision, variant_cases, monkeypatch):
    prog, o = variant_cases("density")[0]
    res = {}
    for device_tables in (False, True):
        with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
            res[device_tables] = _run(prog, o, precision, device_tables, monkeypatch, spline_mem_budget=1)
    (h, a), (d, b) = res[False], res[True]
    assert h.notices == d.notices
    for k in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)  # the same exact MLP


@pytest.mark.parametrize("device_tables", [True, False])
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("smaller", ["bspline", "quintic"])
def test_budget_transitions(smaller, device_tables, precision, monkeypatch, capfd):
    """Check inclusive byte thresholds, replay and switching back to the original cubic table.

    B-spline tables replace cubic ones over the budget, and quintic tables with TM_BSPLINE=0. B-splines finer than
    spline_tol give way to those of spline_tol first."""
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model(**VARIANTS["agnesi_zbl"]))
    at = _atoms([1, 6, 8])
    monkeypatch.setenv("TM_CUDA_GRID_PRUNE", "0")
    monkeypatch.setenv("TM_TABLE_DEVICE", str(int(device_tables)))
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.delenv("TM_CUDA_QUINTIC", raising=False)
    monkeypatch.delenv("TM_BSPLINE", raising=False)
    if smaller == "quintic":
        monkeypatch.setenv("TM_BSPLINE", "0")
    tm = load(prog, device="cuda", precision=precision, spline_mem_budget=1 << 30)

    def run(budget, mode):
        capfd.readouterr()
        tm.engine.set_options(True, tm.spline_tol, budget)
        result = tm.compute(at, forces=True, stress=True)
        log = capfd.readouterr().err
        match = re.search(r"CUDA radial: (\w+), (\d+) coefficient bytes", log)
        assert match and match[1] == mode, log
        assert ("radial (device build)" in log) == (device_tables and mode != "exact")
        for key, value in tm.compute(at, forces=True, stress=True).items():
            if key in ("energy", "forces", "stress"):
                np.testing.assert_array_equal(value, result[key])
        return result, int(match[2])

    cubic, nc = run(1 << 30, "cubic")
    other, n = run(nc - 1, smaller)
    assert 0 < n < nc
    assert 0 < tm.spline_error < 2 * tm.spline_tol
    # Reuse the control model to compare both builds at inclusive thresholds.
    monkeypatch.delenv("TM_CUDA_GRID_PRUNE")
    again, _ = run(n, smaller)
    if smaller == "bspline":
        coarser, loose = run(n - 1, smaller)
        assert 0 < loose < n
        n = loose
        np.testing.assert_array_equal(run(n, smaller)[0]["forces"], coarser["forces"])
    with pytest.warns(TurboMACEWarning, match="exact radial MLP"):
        exact, _ = run(n - 1, "exact")
    restored, _ = run(nc, "cubic")
    ref = load(prog, device="cpu", precision="fp64", radial="exact").compute(at, forces=True, stress=True)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(again[key], other[key])
        np.testing.assert_array_equal(restored[key], cubic[key])
        for result in (other, exact):
            assert rel(np.asarray(result[key]), np.asarray(ref[key])) < (1e-5 if precision == "fp32" else 1e-6)


def test_cubic_prune_only_for_automatic_selection(monkeypatch, capfd, variant_cases):
    """A tiny budget cannot fit even the initial grid. Forced cubic still reports its full size."""
    prog, oracle = variant_cases("agnesi_zbl")[0]
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.delenv("TM_CUDA_QUINTIC", raising=False)
    for setting, forced, expect_prune in (("0", False, False), ("1", False, True), ("1", True, False)):
        monkeypatch.setenv("TM_CUDA_GRID_PRUNE", setting)
        if forced:
            monkeypatch.setenv("TM_CUDA_QUINTIC", "0")
        capfd.readouterr()
        with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
            model, result = _run(prog, oracle, "fp64", True, monkeypatch, spline_mem_budget=1)
        assert ("cubic minimum exceeds budget" in capfd.readouterr().err) == expect_prune
        if setting == "0":
            reference, notices = result, model.notices
        else:
            if not forced:
                assert model.notices == notices
            for key in ("energy", "forces", "stress"):
                np.testing.assert_array_equal(result[key], reference[key])


@pytest.mark.parametrize("name", ["density", "nonlinear", "residual"])
@pytest.mark.parametrize("jit", ["0", "1"])
@pytest.mark.parametrize("switch", ["TM_CUDA_QUINTIC", "TM_BSPLINE"])
def test_quintic_consumers(switch, name, jit, variant_cases, monkeypatch):
    prog, o = variant_cases(name)[0]
    monkeypatch.setenv(switch, "1")
    monkeypatch.setenv("TM_JIT", jit)
    model = load(prog, device="cuda", precision="fp32")
    ref = engine_on_oracle_graph(load(prog, device="cpu", precision="fp64", radial="exact"), o)
    for tile in (0, 4):
        model.engine.tile_rows = tile
        result = engine_on_oracle_graph(model, o)
        assert model.spline_error > 0
        for key in ("energy", "forces", "stress"):
            if key in ref:
                assert rel(result[key], ref[key]) < 1e-5, key


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("name", ["residual", "density", "corr4", "hidden_l2", "scalar_only", "bias_readout_multihead",
                                  "nonlinear_mixed", "gaussian_basis", "att"])
def test_bspline_tables_match_the_exact_radial_functions(name, precision, variant_cases, monkeypatch):
    """B-spline rows in every kind of layer. Some convolutions use faster paths for cubic tables only (basis
    products, fp16 rows, element blocks), so what replaces these is compared with the exact radial functions."""
    monkeypatch.setenv("TM_BSPLINE", "1")
    tol = 1e-6 if precision == "fp64" else 1e-5
    for prog, o in variant_cases(name):
        model = load(prog, device="cuda", precision=precision)
        ref = engine_on_oracle_graph(load(prog, device="cpu", precision="fp64", radial="exact"), o)
        for _ in range(2):
            result = engine_on_oracle_graph(model, o)
            assert {k.split()[-1] for k in model.engine.memory_report() if k.startswith("radial ")} == {"bspline"}
            for key in ("energy", "forces", "stress"):
                if key in ref:
                    assert rel(result[key], ref[key]) < tol, (key, rel(result[key], ref[key]))


@pytest.mark.parametrize("numbers", [[6], [1, 6, 8]])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_bspline_tables_in_a_large_cell(precision, numbers, monkeypatch):
    """1,000 atoms, for the paths of large graphs, against the exact radial functions in fp64."""
    from ase.build import bulk

    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_BSPLINE", "1")
    atoms = bulk("C", "diamond", a=3.57, cubic=True) * (5, 5, 5)
    atoms.set_atomic_numbers(np.random.default_rng(3).choice(numbers, size=len(atoms)))
    atoms.rattle(0.05, seed=4)
    tol = 1e-6 if precision == "fp64" else 1e-5
    for name in ("residual", "density"):
        prog = export_model(make_model(**VARIANTS[name]))
        ref = load(prog, device="cuda", precision="fp64", radial="exact").compute(atoms, forces=True, stress=True)
        model = load(prog, device="cuda", precision=precision)
        for _ in range(3):
            result = model.compute(atoms, forces=True, stress=True)
            assert abs(result["energy"] - ref["energy"]) / len(atoms) < tol
            for key in ("forces", "stress"):
                assert rel(np.asarray(result[key]), np.asarray(ref[key])) < tol, (name, key)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_quintic_energy_replay_and_width(precision, monkeypatch):
    """Alternate energy and gradient requests on the full 1,794-column table."""
    from ase.build import bulk

    path = os.getenv("TM_REPEATED_MPA0")
    if not path:
        pytest.skip("requires TM_REPEATED_MPA0 pointing to MPA-0 medium")
    monkeypatch.setenv("TM_CUDA_QUINTIC", "1")
    monkeypatch.setenv("TM_CUDA_QUINTIC_PAIRS", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.rattle(0.03, seed=2)
    start = atoms.positions.copy()
    reference = {}
    for wide in ("0", "1"):
        monkeypatch.setenv("TM_CUDA_QUINTIC_WIDE", wide)
        model = load(path, device="cuda", precision=precision, radial="spline")
        for offset in (0.0, 0.001, 0.0):
            atoms.positions[0, 0] = start[0, 0] + offset
            energy = np.copy(model.compute(atoms, forces=False, stress=False)["energy"])
            result = model.compute(atoms, forces=True, stress=True)
            assert model.spline_error > 0
            np.testing.assert_array_equal(energy, result["energy"])
            for key in ("energy", "forces", "stress"):
                ref = reference.setdefault((offset, key), np.copy(result[key]))
                np.testing.assert_array_equal(result[key], ref, err_msg=key)
    assert not np.array_equal(reference[0.0, "forces"], reference[0.001, "forces"])


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("device_tables", [True, False])
def test_quintic_paired_loads(precision, device_tables, variant_cases, monkeypatch):
    """Check scalar and paired loads on replay, partial tiles and the last column."""
    prog, oracle = variant_cases("density")[0]
    monkeypatch.setenv("TM_CUDA_QUINTIC", "1")
    monkeypatch.setenv("TM_TABLE_DEVICE", str(int(device_tables)))
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    results = {}
    for paired in ("0", "1"):
        monkeypatch.setenv("TM_CUDA_QUINTIC_PAIRS", paired)
        model = load(prog, device="cuda", precision=precision)
        for tile in (0, 4, 0):
            model.engine.tile_rows = tile
            for _ in range(2):
                actual = engine_on_oracle_graph(model, oracle)
                assert model.spline_error > 0
                for key in ("energy", "forces", "stress"):
                    reference = results.setdefault((tile, key), np.copy(actual[key]))
                    np.testing.assert_array_equal(actual[key], reference, err_msg=key)
