"""Native AMD checkpoint replay acceptance; no CPU stand-in for execution."""
from importlib import import_module
import json

import numpy as np
import pytest


pytestmark = pytest.mark.hip


@pytest.fixture(scope="module")
def hip_native():
    try:
        backend = import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("the optional HIP extension was not built")
        raise
    if backend.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    assert hasattr(backend.HipEngine, "checkpointing"), "rebuild HIP with checkpoint controls"
    return backend


def same(expected, actual):
    assert expected.keys() == actual.keys()
    for key in expected:
        assert expected[key].shape == actual[key].shape
        assert np.isfinite(expected[key]).all() and np.isfinite(actual[key]).all(), key
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


@pytest.mark.parametrize("radial,precision", [("exact", "fp64"), ("spline", "fp32")])
def test_checkpoint_all_variants_outputs_repeats_and_release(hip_native, variant_cases, precision, radial):
    from support.helpers import assert_spline_tables_used
    from support.model_cases import VARIANTS
    from turbomace import Graph, load

    for name in VARIANTS:
        for program, oracle in variant_cases(name, reference_forces=True):
            model = load(program, device="hip", precision=precision, radial=radial,
                         spline_tol=1e-10 if precision == "fp64" else 1e-7,
                         spline_mem_budget=1536 << 20)
            engine = model.engine
            assert not engine.checkpointing and engine.auto_checkpoint == 0
            sender, receiver = oracle["edge_index"]
            shifts = np.einsum("ei,eij->ej", oracle["unit_shifts"], oracle["cell"][oracle["batch"][sender]])
            graph = Graph(positions=oracle["positions"], species=oracle["species"].astype(np.int32),
                          system=oracle["batch"].astype(np.int32), sender=sender.astype(np.int32),
                          receiver=receiver.astype(np.int32), shifts=shifts,
                          n_systems=oracle["n_systems"], version=31)

            def compute():
                return model.compute_graph(graph, features=oracle.get("features"), node_energy=True)

            reference = compute()
            assert not engine.checkpoint_active
            if radial == "spline":
                assert_spline_tables_used(model)
            engine.checkpointing = True
            try:
                actual = compute()
                assert engine.checkpoint_active
                same(reference, actual)
                same(actual, compute())
                engine.release_workspace()
                same(actual, compute())
                engine.checkpointing = False
                engine.auto_checkpoint = 1
                same(actual, compute())
                assert engine.checkpoint_active
                engine.auto_checkpoint = 0
                same(reference, compute())
                assert not engine.checkpoint_active
            except AssertionError as error:
                raise AssertionError(f"HIP checkpoint {name}/{precision}/{radial}: {error}") from error


@pytest.mark.parametrize("forces,virial,node_energy,radial,precision", [(False, False, True, "exact", "fp64"),
                                                                        (True, True, True, "spline", "fp32")])
def test_checkpoint_optional_outputs_and_controls(hip_native, variant_cases, precision, radial,
                                                 forces, virial, node_energy):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    for variant in ("residual", "density", "nonlinear", "att"):
        program, _ = variant_cases(variant)[0]
        model = load(program, device="hip", precision=precision, radial=radial,
                     spline_tol=1e-10, spline_mem_budget=1536 << 20)
        graph, _, _ = build_graph(sample_structures(), model.r_max, model.species_of)
        options = dict(forces=forces, virial=virial, node_energy=node_energy)
        baseline = model.compute_graph(graph, **options)
        model.engine.checkpointing = True
        same(baseline, model.compute_graph(graph, **options))
        model.engine.checkpointing = False
        model.engine.auto_checkpoint = 1
        same(baseline, model.compute_graph(graph, **options))
        assert model.engine.checkpoint_active == (forces or virial)
        model.engine.auto_checkpoint = -1
        same(baseline, model.compute_graph(graph, **options))
        # These tiny fixtures fit comfortably on the qualification GPU.
        assert not model.engine.checkpoint_active
        for invalid in (-2, 2):
            with pytest.raises(ValueError, match="auto_checkpoint"):
                model.engine.auto_checkpoint = invalid
        assert model.engine.auto_checkpoint == -1


@pytest.mark.parametrize("radial,precision", [("spline", "fp32")])
def test_checkpoint_reduces_live_and_allocated_arena(hip_native, variant_cases, precision, radial):
    from turbomace import load
    from turbomace._testing import bulk_structures
    from turbomace.neighbors import build_graph

    program, _ = variant_cases("three_layers")[0]
    model = load(program, device="hip", precision=precision, radial=radial, spline_tol=1e-10)
    atoms = bulk_structures(512, 1, program.meta["atomic_numbers"], seed=19)
    graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
    baseline = model.compute_graph(graph, node_energy=True)
    before = model.engine.memory_report()
    model.engine.release_workspace()
    model.engine.checkpointing = True
    same(baseline, model.compute_graph(graph, node_energy=True))
    after = model.engine.memory_report()
    assert 0 < after["node_arena_used"] < before["node_arena_used"]
    assert after["node_values"] < before["node_values"]
    model.engine.checkpointing = False
    same(baseline, model.compute_graph(graph, node_energy=True))


@pytest.mark.parametrize("precision,radial", [("fp64", "exact"), ("fp32", "spline")])
@pytest.mark.parametrize("variant", ["three_layers", "embedding_density", "att"])
def test_tile_replay_inputs(hip_native, variant_cases, precision, radial, variant, request, record_testsuite_property):
    """Retaining a narrow value or rebuilding an input must not change its bits."""
    from support.helpers import FEATURES, sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    program = variant_cases(variant)[0][0]
    model = load(program, device="hip", precision=precision, radial=radial)
    e = model.engine
    assert e.keep_narrow == 0 and not e.recompute_inputs
    with pytest.raises(ValueError, match="keep_narrow"):
        e.keep_narrow = -1
    e.tile_rows = 7
    e.keep_tiles = 0
    e.checkpointing = True
    rows = []
    for version in (7, 8):
        g, _, _ = build_graph(sample_structures(seed=version), model.r_max, model.species_of)
        g.version = version
        variants = [None]
        if variant == "embedding_density":
            variants = [FEATURES, {key: list(reversed(values)) for key, values in FEATURES.items()}, FEATURES]
            # Exercise both the engine's per-system gather and the expanded per-atom rows.
            model._hx_per_system = True
            model._hx_cache = None
        e.keep_tiles, e.keep_narrow, e.recompute_inputs = 0, 0, False
        expected = [model.compute_graph(g, features=f, node_energy=True) for f in variants]
        baseline = e.memory_report()
        assert baseline["tile_layer_count"] > 0 and baseline["tile_input_replay_ops"] == 0
        if len(variants) > 1:
            assert not np.array_equal(expected[0]["energy"], expected[1]["energy"])
            same(expected[0], expected[2])
        for cols, rec, keep in ((0, False, 0), (0, True, 0), (8, False, 0), (64, False, 0),
                                (64, True, 0), (1 << 20, False, 0), (0, False, 1)):
            e.keep_tiles, e.keep_narrow, e.recompute_inputs = keep, cols, rec
            assert (e.keep_tiles, e.keep_narrow, e.recompute_inputs) == (keep, cols, rec)
            for f, want in zip(variants, expected):
                same(want, model.compute_graph(g, features=f, node_energy=True))
            report = e.memory_report()
            assert report["tile_rows_active"] == 7 and report["tile_layer_count"] == baseline["tile_layer_count"]
            assert report["tile_kept_value_bytes"] >= baseline["tile_kept_value_bytes"]
            assert report["tile_replay_ops"] <= baseline["tile_replay_ops"]
            if not rec:
                assert report["tile_input_replay_ops"] == 0
            if variant == "three_layers":
                if rec:
                    assert report["tile_input_replay_ops"] > 0
                if cols == 1 << 20 or keep:
                    assert report["tile_kept_value_bytes"] > 0 and report["tile_replay_ops"] == 0
            if len(variants) > 1:
                for per_system in (False, True):
                    model._hx_per_system = per_system
                    model._hx_cache = None  # never satisfy the new layout from the previous layout's cache
                    for f, want in zip(variants, expected):
                        same(want, model.compute_graph(g, features=f, node_energy=True))
            fields = ("tile_rows_active", "tile_layer_count", "tile_keep_mask", "tile_keep_fallbacks", "tile_arena",
                      "tile_replay_ops", "tile_input_replay_ops", "tile_kept_value_bytes", "node_arena_used", "node_values")
            assert not report["tile_keep_fallbacks"]
            rows.append(dict(version=version, atoms=len(g.positions), edges=len(g.sender), columns=cols,
                             recompute=rec, keep=keep, **{key: report[key] for key in fields}))
        e.release_workspace()
        same(expected[0], model.compute_graph(g, features=variants[0], node_energy=True))
    record_testsuite_property(f"turbomace.hip.tiling.{request.node.name}", json.dumps(rows, allow_nan=False))


@pytest.mark.parametrize("precision,radial", [("fp64", "spline"), ("fp32", "exact")])
def test_tiled_geometry_and_cutoff(hip_native, variant_cases, precision, radial):
    from ase import Atoms
    from support.helpers import assert_spline_tables_used, sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    m = load(variant_cases("residual")[0][0], device="hip", precision=precision, radial=radial)
    e = m.engine
    assert e.tile_geometry == 0 and e.node_virial == 1
    for option in ("tile_geometry", "node_virial"):
        with pytest.raises(ValueError, match=option):
            setattr(e, option, -2)
    # Skin edges bracket the exact cutoff. The last receiver group is incomplete.
    atoms = sample_structures() + [Atoms("HH", positions=[[0, 0, 0], [m.r_max + dr, 0, 0]],
                                         cell=[20] * 3) for dr in (-1.e-6, 0., 1.e-6)]
    g, _, _ = build_graph(atoms, m.r_max + .1, m.species_of)
    g.version = 23
    ref = m.compute_graph(g, node_energy=True)
    initial = e.memory_report()
    exact_bytes = initial["radial_exact_planned"]
    graph_bytes = initial["radial_graph_weights"]
    assert (graph_bytes > 0) == (radial == "exact")
    tol = 1.e-11 if precision == "fp64" else 1.e-5
    e.tile_rows = 6
    for mode, lazy in ((1, 0), (0, 0), (-1, 1), (1, 1)):
        e.tile_geometry, e.lazy_tile_lists = mode, lazy
        result = m.compute_graph(g, node_energy=True)
        report = e.memory_report()
        assert report["tile_rows_active"] == 6
        assert e.geometry_tiled == bool(report["geometry_tiled"])
        assert report["radial_graph_weights"] == report["radial_graph_derivatives"] == graph_bytes
        assert report["radial_view_weights"] == report["radial_view_derivatives"] == 0
        assert report["radial_exact_held"] == report["radial_exact_scratch"] + 2 * graph_bytes
        assert bool(report["harmonics_tiled"]) == (mode != 0)
        if radial == "spline":
            assert_spline_tables_used(m)
            assert e.geometry_tiled == (mode != 0)
        else:
            assert not e.geometry_tiled
            assert exact_bytes == report["radial_exact_planned"] > 0
        same(result, m.compute_graph(g, node_energy=True))
        for key in ref:
            np.testing.assert_allclose(result[key], ref[key], rtol=tol, atol=tol)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("systems", [1, 64, 65])
def test_hip_tiled_system_virial_limit(hip_native, variant_cases, precision, systems, request, record_testsuite_property):
    from support.helpers import assert_spline_tables_used, sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    m = load(variant_cases("residual")[0][0], device="hip", precision=precision, radial="spline")
    examples = sample_structures()
    atoms = [examples[0]] + [examples[1 + i % 2] for i in range(systems - 1)]
    g, _, _ = build_graph(atoms, m.r_max, m.species_of)
    g.version = 91
    e = m.engine
    e.tile_rows, e.tile_geometry = 7, 1
    ref = m.compute_graph(g, node_energy=True)
    assert_spline_tables_used(m)
    full = e.memory_report()
    assert e.geometry_tiled and not full["tile_virial_per_system"]
    assert full["tile_virial_bytes"] >= 72 * len(g.positions)
    volumes = np.array([at.get_volume() for at in atoms])[:, None, None]
    baseline = ref["dE_dstrain"] / volumes
    assert baseline.shape == (systems, 3, 3) and np.isfinite(baseline).all()
    rows = []
    for mode, lazy in ((1, 0), (0, 0), (-1, 0), (-1, 1), (1, 1)):
        e.node_virial, e.lazy_tile_lists = mode, lazy
        out = m.compute_graph(g, node_energy=True)
        rep = e.memory_report()
        per_system = systems <= 64 and (mode == 0 or mode < 0 and lazy == 1)
        assert rep["geometry_tiled"] and rep["tile_rows_active"] == 7 and rep["tile_lists_lazy"] == lazy
        assert bool(rep["tile_virial_per_system"]) == per_system
        if per_system:
            assert 72 * (7 + systems) <= rep["tile_virial_bytes"] < full["tile_virial_bytes"]
        else:
            assert rep["tile_virial_bytes"] >= 72 * len(g.positions)
        same(out, m.compute_graph(g, node_energy=True))
        # Switching the outputs must not change values or leave the last reduction marked active.
        for forces, virial in ((False, True), (True, False)):
            quantity = "forces" if forces else "dE_dstrain"
            subset = {"energy": out["energy"], quantity: out[quantity]}
            same(subset, m.compute_graph(g, forces=forces, virial=virial))
        stress = out["dE_dstrain"] / volumes
        tol = 1.e-11 if precision == "fp64" else 1.e-6
        np.testing.assert_allclose(stress, baseline, rtol=tol, atol=tol, equal_nan=False)
        rows.append(dict(mode=mode, lazy=lazy, per_system=rep["tile_virial_per_system"],
                         atoms=len(g.positions), systems=systems, tile_rows=rep["tile_rows_active"],
                         capacity=rep["tile_virial_bytes"], stress_max=float(np.abs(stress - baseline).max()),
                         stress_scaled=float((np.abs(stress - baseline) / (1. + np.abs(baseline))).max())))
        for key in ref:
            if key == "dE_dstrain":
                np.testing.assert_allclose(out[key], ref[key], rtol=tol, atol=tol, equal_nan=False)
            else:
                np.testing.assert_array_equal(out[key], ref[key])
        energy = m.compute_graph(g, forces=False, virial=False)
        assert list(energy) == ["energy"]
        np.testing.assert_allclose(energy["energy"], ref["energy"], rtol=tol, atol=tol, equal_nan=False)
        assert not e.memory_report()["tile_virial_per_system"]
    record_testsuite_property(f"turbomace.hip.tiling.{request.node.name}", json.dumps(rows, allow_nan=False))


def test_hip_reservation_exhaustion_and_recovery(hip_native, variant_cases):
    """Exercise the planner failure with a reservation, without filling device memory."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    m = load(variant_cases("residual")[0][0], device="hip:0", precision="fp64", radial="exact")
    g, _, _ = build_graph(sample_structures(), m.r_max, m.species_of)
    g.version = 19
    e = m.engine
    assert not e.auto_tile and not e.regrow_tiles and e.reserve_external == 0
    ref = m.compute_graph(g)
    with pytest.raises(ValueError, match="reserve_external"):
        e.reserve_external = -1
    e.auto_tile = e.regrow_tiles = True
    same(ref, m.compute_graph(g))
    before = e.memory_report()
    assert before["tile_budget_checks"] > 0 and before["tile_budget_available"] > 0
    # More than the entire device, enforced as a plan constraint only.
    e.reserve_external = 2 * hip_native.device_info(0)["total_memory"]
    with pytest.raises(hip_native.OutOfMemoryError, match="no plan fits"):
        m.compute_graph(g)
    e.reserve_external = 0
    e.release_workspace()
    assert e.auto_tile and e.regrow_tiles
    same(ref, m.compute_graph(g))
    after = e.memory_report()
    assert after["tile_budget_checks"] > before["tile_budget_checks"] and after["tile_budget_reserved"] == 0
    assert e.keep_tiles == -1 and not after["tile_keep_fallback_active"]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("prefetch", ["0", "1"])
def test_mapped_host_offload(hip_native, variant_cases, precision, prefetch, monkeypatch):
    """Force a mapped input cache with and without prefetch. A silent fallback fails this test."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_H_PREFETCH", prefetch)
    model = load(variant_cases("three_layers")[0][0], device="hip", precision=precision, radial="spline")
    graph, _, _ = build_graph(sample_structures() * 3, model.r_max, model.species_of)
    e = model.engine
    assert e.host_offload == 0 and not e.host_offload_active
    with pytest.raises(ValueError, match="host_offload"):
        e.host_offload = 2
    for rows, keep in ((7, 0), (40, 1)):
        e.tile_rows, e.keep_tiles, e.host_offload = rows, keep, 0
        expected = model.compute_graph(graph, node_energy=True)
        assert not e.host_offload_active
        e.host_offload = 1
        for _ in range(3):
            same(expected, model.compute_graph(graph, node_energy=True))
            assert e.host_offload_active
            report = e.memory_report()
            assert report["host_offload_pinned"] > 0 and report["host_offload_cache"] > 0
            assert report["host_offload_refusals"] == 0
        e.release_workspace()
        assert not e.host_offload_active and e.memory_report()["host_offload_pinned"] == 0
        same(expected, model.compute_graph(graph, node_energy=True))
        assert e.host_offload_active
    e.host_offload = -1
    same(expected, model.compute_graph(graph, node_energy=True))
    assert not e.host_offload_active and e.memory_report()["host_offload_pinned"] == 0
    e.tile_rows, e.host_offload = 0, 1
    model.compute_graph(graph)
    assert not e.host_offload_active


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_host_keep_full_partial_replay_and_offload(hip_native, variant_cases, precision, monkeypatch):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    program = variant_cases("three_layers")[0][0]
    sizes = []
    for fraction in ("1", "0.5"):
        monkeypatch.setenv("TM_TILE_HOST_FRAC", fraction)
        model = load(program, device="hip", precision=precision, radial="spline")
        e = model.engine
        assert e.tile_host_keep == 0
        with pytest.raises(ValueError, match="tile_host_keep"):
            e.tile_host_keep = -2
        graph, _, _ = build_graph(sample_structures() * 3, model.r_max, model.species_of)
        e.tile_geometry, e.tile_rows, e.keep_tiles = 1, 7, 0
        expected = model.compute_graph(graph, node_energy=True)
        assert not e.memory_report()["tile_host_keep_tiles"]
        e.tile_host_keep = 1
        for _ in range(3):
            same(expected, model.compute_graph(graph, node_energy=True))
            report = e.memory_report()
            assert report["tile_host_keep_tiles"] > 0 and not report["tile_device_keep_tiles"]
            assert report["tile_host_keep_capacity"] == report["tile_host_keep_pinned"] > 0
            assert report["tile_host_keep_pageable_transfers"] == 0
        sizes.append(report["tile_host_keep_pinned"])
        e.release_workspace()
        assert not e.memory_report()["tile_host_keep_capacity"]
        e.host_offload = 1
        same(expected, model.compute_graph(graph, node_energy=True))
        assert e.host_offload_active and not e.memory_report()["tile_host_keep_tiles"]
        e.host_offload = 0
        same(expected, model.compute_graph(graph, node_energy=True))
        assert not e.host_offload_active and e.memory_report()["tile_host_keep_tiles"]
    assert 0 < sizes[1] <= sizes[0] / 2

    monkeypatch.delenv("TM_TILE_HOST_FRAC")
    monkeypatch.setenv("TM_TILE_HOST_MB", "0")
    model = load(program, device="hip", precision=precision, radial="spline")
    e = model.engine
    e.tile_geometry, e.tile_rows, e.keep_tiles, e.tile_host_keep = 1, 7, 0, -1
    same(expected, model.compute_graph(graph, node_energy=True))
    assert not e.memory_report()["tile_host_keep_capacity"]
