"""CUDA spline grid selection for the exported MPA-0 medium model (#807)."""

import os
import re

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import TurboMACEWarning, load
from turbomace.neighbors import build_graph

pytestmark = pytest.mark.cuda


def test_mpa_ampere_fp32_grid(monkeypatch, capfd):
    """Validate the automatic grid, explicit rollback and the exact memory boundary."""
    import torch
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    cap = torch.cuda.get_device_capability()
    if not path or cap not in ((8, 0), (8, 6)):
        pytest.skip("requires SM80 or SM86 and TM_REPEATED_MPA0 pointing to MPA-0 medium")
    for key in ("TM_DEBUG", "TM_TABLE_DEVICE", "TM_DETERMINISTIC"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("TM_CUDA_QUINTIC", "0")  # isolate the cubic budget boundary
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.rattle(0.03, seed=0)
    ref = load(path, device="cpu", radial="exact", precision="fp64")
    graph, *_ = build_graph([atoms], ref.r_max + 0.012, ref.species_of)
    oracle = ref.compute_graph(graph, forces=True, virial=True)
    marker = f"fixed single-pair grid on SM8{cap[1]}, 1792 intervals"
    limit = 1792 * 1794 * 4 * 4

    def run(mode=None, *, precision="fp32", **kwargs):
        if mode is None:
            monkeypatch.delenv("TM_GRID_STEPS", raising=False)
        else:
            monkeypatch.setenv("TM_GRID_STEPS", mode)
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, **kwargs)
        result = model.compute_graph(graph, forces=True, virial=True)
        log = capfd.readouterr().err
        if marker in log:
            assert 0 < model.spline_error <= model.spline_tol
        return result, log

    auto, log = run()
    assert marker in log
    assert np.max(abs(auto["energy"] - oracle["energy"])) / len(atoms) < 1e-6
    assert np.max(abs(auto["forces"] - oracle["forces"])) < 1e-5
    assert np.max(abs(auto["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-6
    tight, log = run("3", spline_mem_budget=limit)
    assert marker in log
    for key in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(tight[key], auto[key])
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
        assert marker not in run(spline_mem_budget=limit - 1)[1]
    _, adaptive = run("1")
    assert marker not in adaptive
    assert int(re.search(r"1 pair tables x (\d+) intervals", adaptive)[1]) > 1792
    assert marker not in run(elements=[8, 14])[1]
    assert marker not in run(precision="mixed")[1]
    assert marker not in run(precision="fp64")[1]


def test_mpa_single_pair_grid(monkeypatch, capfd):
    import torch
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires an SM100 GPU and TM_REPEATED_MPA0")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_TABLE_DEVICE", "1")
    monkeypatch.setenv("TM_CUDA_QUINTIC", "0")  # isolate the cubic grid and its exact fallback
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    monkeypatch.setenv("TM_SPLINE_PLANES", "1")
    monkeypatch.delenv("TM_PAIR_GRID", raising=False)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.rattle(0.02, seed=0)
    ref = load(path, device="cpu", radial="exact", precision="fp64")
    graph, *_ = build_graph([atoms], ref.r_max + 0.012, ref.species_of)
    oracle = ref.compute_graph(graph, forces=True, virial=True)
    marker = "single-pair fp64 grid search on SM100"

    def run(mode, *, budget=None, precision="fp64", elements=None):
        if mode is None:
            monkeypatch.delenv("TM_GRID_STEPS", raising=False)
        else:
            monkeypatch.setenv("TM_GRID_STEPS", mode)
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, elements=elements, spline_mem_budget=budget)
        result = model.compute_graph(graph, forces=True, virial=True)
        log = capfd.readouterr().err
        assert (marker in log) == (mode == "2" and precision == "fp64" and elements is None)
        if precision == "fp64":
            assert np.max(abs(result["energy"] - oracle["energy"])) / len(atoms) < 1e-6
            assert np.max(abs(result["forces"] - oracle["forces"])) < 1e-5
            assert np.max(abs(result["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-6
        return result, log

    def count(log):
        match = re.search(r"1 pair tables x (\d+) intervals x 1794 cols", log)
        assert match, log
        return int(match[1])

    baseline, old_log = run(None)
    for mode in ("0", "1"):
        control, control_log = run(mode)
        assert count(control_log) == count(old_log)
        for key in ("energy", "forces", "dE_dstrain"):
            np.testing.assert_array_equal(baseline[key], control[key])
    candidate, log = run("2")
    intervals = count(log)
    assert intervals < count(old_log)
    # Only the logical double coefficients fit. The accepted grid is unchanged.
    budget = intervals * 1794 * 4 * 8
    tight, tight_log = run("2", budget=budget)
    assert count(tight_log) == intervals
    for key in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(candidate[key], tight[key])
    # The smaller grid fits at exactly this limit. One byte below it both
    # policies must select the same exact radial MLP.
    fallback = []
    for mode in (None, "2"):
        with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
            fallback.append(run(mode, budget=budget - 1)[0])
    for key in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(fallback[0][key], fallback[1][key])
    run("2", elements=[8, 14])
    run("2", precision="fp32")
    run("2", precision="mixed")

    # A fixed interval budget still has to meet the ordinary tolerance
    # and respect the logical memory limit, including without row padding.
    fixed_marker = "fixed single-pair grid on SM100"
    for precision in ("fp64", "fp32", "mixed"):
        result, log = run("3", precision=precision)
        assert fixed_marker in log
        assert count(log) == 1792 < count(old_log)
        assert abs(result["energy"][0] - oracle["energy"][0]) / len(atoms) < 1e-6
        assert np.max(abs(result["forces"] - oracle["forces"])) < (2e-5 if precision == "mixed" else 1e-5)
        assert np.max(abs(result["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-6
    limit = 1792 * 1794 * 4 * 8
    assert count(run("3", budget=limit)[1]) == 1792
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
        exact, log = run("3", budget=limit - 1)
    assert fixed_marker not in log
    for key in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(exact[key], fallback[0][key])
    assert fixed_marker not in run("3", elements=[8, 14])[1]


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_mpa_multi_pair_preparation(precision, monkeypatch, capfd):
    """Check shared search endpoints across pair, segment and batch boundaries."""
    import torch
    from ase import Atoms

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires an SM100 GPU and TM_REPEATED_MPA0")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_TABLE_DEVICE", "1")
    monkeypatch.setenv("TM_PAIR_GRID", "1")
    monkeypatch.setenv("TM_GRID_STEPS", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    atoms = Atoms("BaTiO3", cell=[4.0] * 3, pbc=True,
                  scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * 2
    atoms.rattle(0.02, seed=42)
    ref = load(path, device="cpu", radial="exact", precision="fp64")
    graph, *_ = build_graph([atoms], ref.r_max + 0.012, ref.species_of)
    oracle = ref.compute_graph(graph, forces=True, virial=True)
    # Non-dyadic lengths exercise adjacent endpoints that round differently.
    monkeypatch.setenv("TM_PAIR_SEGS", "97")
    capfd.readouterr()
    model = load(path, device="cuda", precision=precision)
    result = model.compute_graph(graph, forces=True, virial=True)
    assert "radial (device build): 6 pair tables" in capfd.readouterr().err
    assert abs(result["energy"][0] - oracle["energy"][0]) / len(atoms) < 1e-6
    assert np.max(abs(result["forces"] - oracle["forces"])) < (2e-5 if precision == "mixed" else 1e-5)
    assert np.max(abs(result["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-6


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_mpa_split_grid_replay(monkeypatch, tmp_path, capfd, precision):
    """Use independent density and convolution grids through a change of elements."""
    import torch
    from ase.build import bulk

    from bench.split_radial import split_program
    from turbomace.program import Program

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires an SM100 GPU and TM_REPEATED_MPA0")
    split = str(tmp_path / "split.tmace")
    split_program(Program.load(path)).save(split)
    for name in ("TM_CONV_LOC", "TM_CONV_ORDER", "TM_FUSE", "TM_PAIR_GRID"):
        monkeypatch.delenv(name, raising=False)
    # Deterministic execution disables the two-warp ZBL path on small graphs.
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    for name in ("TM_DEBUG", "TM_TABLE_DEVICE", "TM_GRAPH"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TM_GRID_STEPS", "3")
    model = load(split, device="cuda", precision=precision)
    ref = load(path, device="cuda", precision="fp64", radial="exact")
    force_tol = {"fp64": 1e-5, "mixed": 2e-5, "fp32": 2e-4}[precision]
    rng = np.random.default_rng(29)
    for repeat, alloy, cutoff in ((4, False, 6.012), (2, False, 6.012), (2, False, 7.0),
                                   (2, False, 8.0), (8, False, 6.012), (4, True, 6.012)):
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
        atoms.rattle(0.02, seed=0)
        if alloy:
            atoms.numbers[::11] = 8
        graph, *_ = build_graph([atoms], cutoff, model.species_of)
        degree = len(graph.sender) / len(atoms)
        if cutoff == 7.0:
            assert 64 < degree <= 96
        if cutoff == 8.0:
            assert degree > 96
        capfd.readouterr()
        dg, exact = model.device_graph(graph), ref.device_graph(graph)
        for _ in range(3):
            positions = atoms.positions + rng.uniform(-0.003, 0.003, atoms.positions.shape)
            dg.positions = exact.positions = positions
            result = model.compute_graph(dg, forces=True, virial=True)
            oracle = ref.compute_graph(exact, forces=True, virial=True)
            assert np.max(abs(result["energy"] - oracle["energy"])) / len(atoms) < 1e-6
            assert np.max(abs(result["forces"] - oracle["forces"])) < force_tol
            assert np.max(abs(result["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-6
        log = capfd.readouterr().err
        if repeat == 4 and not alloy:
            assert "1792 intervals x 514 cols" in log
            assert "1536 intervals x 1280 cols" in log
        if alloy:
            assert "fixed single-pair grid on SM100" not in log
        active = repeat != 2 or (precision != "fp64" and degree <= 96)
        assert ("independent convolution grid on SM100" in log) == active
        if repeat == 8:
            assert "conv basis: SM100 single element" in log
